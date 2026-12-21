"""Training data: manifests, sampling of clips, augmentation.

A manifest is JSONL, one track per line (paths are relative to the data folder):
  {"id": "...", "frames": 1323000, "split": "train", "vocals": "x.vocals.flac",
   "src": "x.mp3"            # the original mix, any format. Accompaniment = decoded mix - vocals
   "seek": true              # optional: seeking in src was checked to be sample accurate, so training reads only the part it needs (long tracks need this)
   "mix": "x.mix.flac"       # optional: lossless mix saved by the labelling step when src cannot be seeked accurately
   or "inst": "x.inst.flac"  # used when there is a separate accompaniment file
   "off": 5292000            # optional: this entry is a part of a track and starts at this sample (applies to src / mix / inst)
   "voff": 5292000           # optional: vocals is a file of the whole track too and is read from here; without it, from the start
   "sparse": true            # optional: soft and thin music without vocals (scripts/data/sparse.py), preferred for dry vocals
   "dry": true, "singer": "" # optional: dry studio vocals without accompaniment, only mixed over other tracks (nvs/dry.py)
   "act": [-23, -31, ...]}   # level of the vocals in every second, dB; used to prefer passages with singing

The vocals are true stems or the output of a teacher model (distillation).
"""

from __future__ import annotations

import json
import pathlib
import re
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .audio import load_source, read_crop
from .config import SAMPLE_RATE
from .dry import active_rms, produce, squeeze_gain


@dataclass(frozen=True)
class AugConfig:
    p_remix: float = 0.5                 # probability that vocals and accompaniment come from different tracks
    p_active: float = 0.85               # share of samples whose vocals are taken where somebody sings
    p_no_vocals: float = 0.08            # samples without vocals; teach the model to output silence
    p_no_inst: float = 0.02              # samples without accompaniment
    p_clean_inst: float = 0.0            # remix: probability that the accompaniment is a track known to have no vocals, or a true stem
    p_hard: float = 0.0                  # remix: probability that the accompaniment is a passage the model once took for a voice (scripts/data/mine_false.py)
    p_hard_alone: float = 0.6            # such a passage stays without vocals this often; the rest gets vocals, or the model learns to go silent whenever it hears the instrument
    active_db: float = -40.0             # a second counts as sung above this level
    clean_db: float = -50.0              # a track is known to have no vocals if every second is below this level
    remix_gain_db: tuple[float, float] = (-6.0, 3.0)
    hard: tuple[tuple[str, int], ...] = ()   # (track id, second)
    same_gain_db: tuple[float, float] = (-3.0, 3.0)
    p_dry: float = 0.0                   # share of all samples that use dry studio vocals. They replace ordinary samples, never the mined passages. The accompaniment has no vocals, so the answer is exact
    p_dry_sparse: float = 0.5            # with dry vocals: probability of a soft, thin accompaniment
    dry_ratio_db: tuple[float, float] = (-6.0, 10.0)      # dry vocals over an ordinary accompaniment, dB
    sparse_ratio_db: tuple[float, float] = (0.0, 15.0)    # dry vocals over a soft, thin accompaniment, dB
    p_glue: float = 0.3                  # probability that a dry sample also passes a mastering compressor


def load_manifest(paths: list[str], data_root: str, split: str | None = None) -> list[dict]:
    root = pathlib.Path(data_root)
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                e = json.loads(line)
                if split and e.get("split", "train") != split:
                    continue
                for k in ("vocals", "src", "inst", "mix"):
                    if k in e:
                        e[k] = str(root / e[k])
                out.append(e)
    return out


def share_alike(e: dict) -> bool:
    """FMA tracks under a ShareAlike licence (CC BY-SA). Their terms cannot be combined with those of the dry vocals (CC BY-NC-SA), so a run that uses dry vocals must not use them"""
    lic = e.get("license", "").lower()
    return not e.get("dry") and ("share" in lic or re.search(r"\bby-sa\b", lic) is not None)


def drop_share_alike(entries: list[dict]) -> list[dict]:
    return [e for e in entries if not share_alike(e)]


def _gain(rng: np.random.Generator, rng_db: tuple[float, float]) -> float:
    return float(10.0 ** (rng.uniform(*rng_db) / 20.0))


class _Stems:
    """Reads aligned vocals / accompaniment clips of a manifest entry."""

    def __init__(self, entries: list[dict], chunk: int):
        self.entries = entries
        self.chunk = chunk

    def pair(self, e: dict, start: int) -> tuple[np.ndarray, np.ndarray]:
        n = self.chunk
        v = self.vocals(e, start)
        start += int(e.get("off", 0))
        if "inst" in e:
            return v, read_crop(e["inst"], start, n)
        if "mix" in e:
            return v, read_crop(e["mix"], start, n) - v
        if e.get("seek"):
            return v, read_crop(e["src"], start, n) - v
        mix = np.zeros((2, n), dtype=np.float32)
        full = load_source(e["src"])      # lossy file without checked seeking: decode all of it (only sensible for short clips)
        seg = full[:, max(0, start):start + n]
        mix[:, : seg.shape[1]] = seg
        return v, mix - v

    def vocals(self, e: dict, start: int) -> np.ndarray:
        return read_crop(e["vocals"], start + int(e.get("voff", 0)), self.chunk)

    def inst(self, e: dict, start: int) -> np.ndarray:
        if "inst" in e:
            return read_crop(e["inst"], start + int(e.get("off", 0)), self.chunk)
        return self.pair(e, start)[1]


class TrainDataset(Dataset):
    """Every index draws its own random training sample (the index is only a seed), so runs are repeatable whatever the number of reader processes."""

    def __init__(self, entries: list[dict], chunk: int, length: int, seed: int = 0, aug: AugConfig = AugConfig()):
        if not entries:
            raise ValueError("the training manifest is empty")
        self.stems = _Stems(entries, chunk)
        self.entries = entries
        self.chunk = chunk
        self.length = length
        self.seed = seed
        self.aug = aug
        # tracks are drawn by duration, which samples all audio evenly
        # an entry may carry a weight: the few tracks with true stems have to be drawn more often to matter
        dry = np.array([bool(e.get("dry")) for e in entries])
        k = np.array([float(e.get("weight", 1.0)) for e in entries]) * ~dry
        w = np.array([max(int(e["frames"]), 1) for e in entries], dtype=np.float64) * k
        self.cum = np.cumsum(w / w.sum())
        self.active = [
            [k for k, d in enumerate(e.get("act") or []) if d >= aug.active_db] for e in entries
        ]
        # when vocals are wanted, tracks are drawn by their number of sung seconds. Most openly licensed music is instrumental;
        # drawn by duration alone, more than half of the samples have no voice and the model learns slowly
        a = np.array([len(x) for x in self.active], dtype=np.float64) * k
        self.cum_active = np.cumsum(a / a.sum()) if a.sum() > 0 else None
        # accompaniment labelled by a teacher = mix - teacher vocals, which still holds the voice the teacher missed. Used as the answer, it teaches the model to leave voice in.
        # instrumental tracks and true stems do not have this problem
        c = w * np.array([bool(e.get("real")) or max(e.get("act") or [0.0]) < aug.clean_db for e in entries])
        self.n_clean = int((c > 0).sum())
        self.cum_clean = np.cumsum(c / c.sum()) if c.sum() > 0 else None
        # draw the track first, then the second, or a few tracks that fail all the way through would take most of the draws
        where, hard = {e["id"]: k for k, e in enumerate(entries)}, {}
        for tid, sec in aug.hard:
            if tid in where:
                hard.setdefault(where[tid], []).append(sec)
        self.hard = sorted(hard.items())
        self.sparse = [k for k, e in enumerate(entries) if e.get("sparse")]
        # dry vocals: drawn by duration, with the total of every singer under a square root, so that singers with long recordings do not dominate
        self.cum_dry = None
        if aug.p_dry:
            hours = {}
            for e in entries:
                if e.get("dry"):
                    hours[e["singer"]] = hours.get(e["singer"], 0) + int(e["frames"])
            d = np.array([int(e["frames"]) / hours[e["singer"]] ** 0.5 if e.get("dry") else 0.0 for e in entries])
            if d.sum() <= 0 or self.cum_clean is None:
                raise ValueError("dry vocals need a manifest with dry vocals and with tracks known to have no vocals")
            self.cum_dry = np.cumsum(d / d.sum())

    def __len__(self) -> int:
        return self.length

    def _pick(self, rng: np.random.Generator, active: bool = False, clean: bool = False) -> int:
        cum = self.cum_active if active and self.cum_active is not None else self.cum
        if clean and self.cum_clean is not None:
            cum = self.cum_clean
        return int(min(np.searchsorted(cum, rng.random()), len(self.entries) - 1))

    def _start(self, idx: int, rng: np.random.Generator, want_active: bool) -> int:
        total = int(self.entries[idx]["frames"])
        hi = total - self.chunk
        if hi <= 0:
            return 0
        act = self.active[idx]
        if want_active and act:
            s = act[int(rng.integers(len(act)))] * SAMPLE_RATE
            lo2, hi2 = max(0, s + SAMPLE_RATE - self.chunk), min(hi, s)
            if hi2 >= lo2:
                return int(rng.integers(lo2, hi2 + 1))
        return int(rng.integers(0, hi + 1))

    def _spot(self, rng: np.random.Generator, spots: list[tuple[int, list[int]]]) -> tuple[int, int]:
        """draw the track, then the second, and put that second at a random place of the window"""
        idx, secs = spots[int(rng.integers(len(spots)))]
        s = secs[int(rng.integers(len(secs)))] * SAMPLE_RATE
        hi = max(0, int(self.entries[idx]["frames"]) - self.chunk)
        lo2, hi2 = min(hi, max(0, s + SAMPLE_RATE - self.chunk)), min(hi, s)
        return idx, int(rng.integers(lo2, max(lo2, hi2) + 1))

    def _dry(self, rng: np.random.Generator) -> dict:
        """dry studio vocals over an accompaniment without vocals"""
        a = self.aug
        take = lambda: int(min(np.searchsorted(self.cum_dry, rng.random()), len(self.entries) - 1))
        idx = take()
        v = produce(self.stems.vocals(self.entries[idx], self._start(idx, rng, True))[0], rng)
        if rng.random() < 0.15:                               # a second, quieter voice
            idx = take()
            b = produce(self.stems.vocals(self.entries[idx], self._start(idx, rng, True))[0], rng)
            v = v + b * (active_rms(v) / max(active_rms(b), 1e-5) * _gain(rng, (-18.0, -5.0)))
        soft = bool(self.sparse) and rng.random() < a.p_dry_sparse
        ib = self.sparse[int(rng.integers(len(self.sparse)))] if soft else self._pick(rng, clean=True)
        i = self.stems.inst(self.entries[ib], self._start(ib, rng, False))
        if rng.random() < 0.5:
            i = i[::-1]
        v = v * (active_rms(i) / max(active_rms(v), 1e-5) * _gain(rng, a.sparse_ratio_db if soft else a.dry_ratio_db))
        if rng.random() < 0.05:
            v = np.zeros_like(v)
        if rng.random() < a.p_glue:
            g = squeeze_gain(v + i, rng.uniform(2, 10), rng.uniform(1.5, 4), rng.uniform(5, 30), rng.uniform(60, 300))
            v, i = v * g, i * g
        top = rng.uniform(0.3, 0.99) / max(float(np.abs(v + i).max()), 1e-4)
        v = np.ascontiguousarray(v * top, dtype=np.float32)
        return {"mix": torch.from_numpy(np.ascontiguousarray(v + i * top, dtype=np.float32)), "vocals": torch.from_numpy(v), "exact": True}

    def __getitem__(self, index: int) -> dict:
        a = self.aug
        rng = np.random.default_rng([self.seed, index])
        want_active = rng.random() < a.p_active
        ia = self._pick(rng, want_active)
        hard = bool(self.hard) and rng.random() < a.p_hard
        pure = hard                                            # the accompaniment is known to have no vocals
        if self.cum_dry is not None and not hard:              # a separate random stream: samples that are not replaced stay identical to a run without dry vocals
            own = np.random.default_rng([self.seed, index, 1])
            if own.random() < a.p_dry / (1 - (a.p_hard if self.hard else 0.0)):
                return self._dry(own)
        if hard or (rng.random() < a.p_remix and len(self.entries) > 1):
            # the accompaniment is drawn by duration from all tracks; instrumental tracks serve well
            if hard:
                ib, start = self._spot(rng, self.hard)
            else:
                pure = a.p_clean_inst > 0 and rng.random() < a.p_clean_inst
                ib = self._pick(rng, clean=pure)
                start = None
            v = self.stems.vocals(self.entries[ia], self._start(ia, rng, want_active))
            i = self.stems.inst(self.entries[ib], self._start(ib, rng, False) if start is None else start)
            if rng.random() < 0.5:
                v = v[::-1]
            if rng.random() < 0.5:
                i = i[::-1]
            v = v * _gain(rng, a.remix_gain_db) * (1.0 if rng.random() < 0.5 else -1.0)
            i = i * _gain(rng, a.remix_gain_db)
            exact = bool(self.entries[ia].get("real"))         # whether the answer is exact depends on the vocals only: what a teacher missed is counted wrongly
        else:
            exact = bool(self.entries[ia].get("real"))
            v, i = self.stems.pair(self.entries[ia], self._start(ia, rng, want_active))
            if rng.random() < 0.5:
                v, i = v[::-1], i[::-1]
            v = v * _gain(rng, a.same_gain_db)
            i = i * _gain(rng, a.same_gain_db)
        r = rng.random()
        if r < (a.p_hard_alone if hard else a.p_no_vocals):
            v = np.zeros_like(v)
            exact = exact or pure
        elif r < a.p_no_vocals + a.p_no_inst:
            i = np.zeros_like(i)
        v = np.ascontiguousarray(v, dtype=np.float32)
        mix = np.ascontiguousarray(v + i, dtype=np.float32)
        return {"mix": torch.from_numpy(mix), "vocals": torch.from_numpy(v), "exact": exact}


class QuietDataset(Dataset):
    """Passages of true stems without vocals, per_track windows spread evenly over each track. Shows whether a model takes instruments for a voice."""

    def __init__(self, entries: list[dict], chunk: int, per_track: int = 10, quiet_db: float = -60.0):
        self.stems = _Stems(entries, chunk)
        self.entries, self.items = entries, []
        need = chunk // SAMPLE_RATE
        for idx, e in enumerate(entries):
            act = [d < quiet_db for d in e.get("act") or []]
            free = [k for k in range(len(act) - need) if sum(act[k:k + need]) >= need - 2]
            if free:
                picks = sorted({free[int(len(free) * (k + 0.5) / per_track)] for k in range(per_track)})
                self.items += [(idx, min(k * SAMPLE_RATE, max(0, int(e["frames"]) - chunk))) for k in picks]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        idx, start = self.items[index]
        v, i = self.stems.pair(self.entries[idx], start)
        return {"mix": torch.from_numpy(np.ascontiguousarray(v + i)), "vocals": torch.from_numpy(np.ascontiguousarray(v))}


class ValDataset(Dataset):
    """Fixed validation clips without augmentation.

    Tracks with vocals: per_track windows spread evenly over the sung places (most scores come from these).
    Tracks without vocals: the window in the middle, at most max_silent of them, to see how much a model lets through on pure accompaniment.
    """

    def __init__(self, entries: list[dict], chunk: int, per_track: int = 3, max_items: int = 480, max_silent: int = 64,
                 active_db: float = -40.0):
        self.stems = _Stems(entries, chunk)
        self.entries = entries
        active_items: list[tuple[int, int]] = []
        silent_items: list[tuple[int, int]] = []
        for idx, e in enumerate(entries):
            hi = max(0, int(e["frames"]) - chunk)
            act = [k for k, d in enumerate(e.get("act") or []) if d >= active_db]
            if len(act) >= 3:
                for k in range(per_track):
                    sec = act[int(len(act) * (k + 0.5) / per_track)]
                    start = sec * SAMPLE_RATE + SAMPLE_RATE // 2 - chunk // 2      # put this second in the middle of the window
                    active_items.append((idx, int(min(max(0, start), hi))))
            else:
                silent_items.append((idx, hi // 2))
        # with many tracks, take fewer windows from each to cover as many tracks as possible
        if len(active_items) > max_items:
            stride = len(active_items) / max_items
            active_items = [active_items[int(i * stride)] for i in range(max_items)]
        self.items = active_items + silent_items[:max_silent]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        idx, start = self.items[index]
        v, i = self.stems.pair(self.entries[idx], start)
        return {"mix": torch.from_numpy(np.ascontiguousarray(v + i)), "vocals": torch.from_numpy(np.ascontiguousarray(v))}
