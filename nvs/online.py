"""Training windows made on the fly: every window is new and nothing is stored. Used by scripts/train/finetune.py --online.

Shares: 40 % loud dry vocals over a soft, thin accompaniment (half of them paired by pitch, nvs/pitch.py), 15 % dry vocals over an ordinary accompaniment, 30 % true
stems (half of them remixed), 15 % without vocals (half of them passages the model once took for a voice). All of these have an exact answer.
With teach, this share of the windows is instead a sung passage of a real FMA track. It has no exact answer; the training loop asks the teachers for one.

Windows without vocals are needed: clips in which somebody always sings pushed the share of instruments taken for a voice from 0.1 % to 3 %.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import Dataset

from . import ROOT
from .data import AugConfig, TrainDataset, drop_share_alike, load_manifest
from .pitch import PitchDataset

N = 767 * 441      # samples of one 768-frame window


def read(*names: str) -> list[dict]:
    """Training entries of these manifests without the ShareAlike tracks"""
    return drop_share_alike(load_manifest([str(ROOT / f"data/manifests/{n}.jsonl") for n in names], str(ROOT / "data"), "train"))


def hard_seconds() -> tuple[tuple[str, int], ...]:
    """Passages the model took for a voice (above -25 dB) and that were checked to have no vocals"""
    mined = json.loads((ROOT / "data/hard/pu_b.json").read_text(encoding="utf-8"))
    ok = {t: set(s) for t, s in json.loads((ROOT / "data/hard/ok.json").read_text(encoding="utf-8")).items()}
    return tuple((t, s) for m in mined.values() for t, rows in m["hot"].items() for s, db in rows if db > -25.0 and int(s) in ok.get(t, ()))


class Online(Dataset):
    def __init__(self, length: int, seed: int, teach: float = 0.0) -> None:
        dry, big = dict(p_clean_inst=1.0, p_dry=1.0, p_no_vocals=0.0), 10 ** 9
        self.kinds = [
            (0.40, PitchDataset(read("v6_clean", "singers"), N, big, seed=seed, aug=AugConfig(p_dry_sparse=1.0, **dry), p_match=0.5)),
            (0.15, TrainDataset(read("v6_clean", "singers"), N, big, seed=seed + 1, aug=AugConfig(p_dry_sparse=0.0, **dry))),
            (0.30, TrainDataset(read("musdb_train"), N, big, seed=seed + 2, aug=AugConfig(p_remix=0.5, p_clean_inst=1.0, p_no_vocals=0.0))),
            (0.15, TrainDataset(read("fma_full", "v6_clean", "musdb_train"), N, big, seed=seed + 3,
                                aug=AugConfig(p_remix=1.0, p_clean_inst=1.0, p_no_vocals=1.0, p_hard=0.5, p_hard_alone=1.0, hard=hard_seconds(), p_active=0.0)))]
        self.length, self.seed, self.edge, self.teach = length, seed, np.cumsum([w for w, _ in self.kinds]), teach
        self.songs = TrainDataset(read("fma_full"), N, big, seed=seed + 5, aug=AugConfig(p_remix=0.0, p_active=1.0, p_no_vocals=0.0, p_no_inst=0.0)) if teach else None

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> dict:
        b = self._one(i)
        b.setdefault("duo", torch.zeros_like(b["mix"]))
        return {**b, "teach": torch.tensor(float(b.pop("teach", 0.0)))}

    def _one(self, i: int) -> dict:
        if self.teach and np.random.default_rng([self.seed, i, 53]).random() < self.teach:
            for k in range(20):                                       # the song as it is, the answer stays empty
                s = self.songs[i * 20 + k]
                m = s["mix"]
                if float(m.pow(2).mean()) > 1e-5:
                    break
            # duo: vocals of the first teacher, already on disk as the label of the track; shows where the two teachers agree
            return {"mix": m, "voc": torch.zeros_like(m), "big": torch.zeros_like(m), "duo": s["vocals"], "teach": 1.0}
        rng = np.random.default_rng([self.seed, i, 46])
        rng.random()                                                  # drawn for an experiment that is not part of the recipe; kept so that the windows stay the same
        ds = self.kinds[int(min(np.searchsorted(self.edge, rng.random()), len(self.kinds) - 1))][1]
        for k in range(20):                                           # draw again when there is almost no sound
            b = ds[i * 20 + k]
            if float(b["mix"].pow(2).mean()) > 1e-5 and float((b["mix"] - b["vocals"]).pow(2).mean()) > 1e-7:
                break
        return {"mix": b["mix"], "voc": b["vocals"], "big": b["vocals"]}
