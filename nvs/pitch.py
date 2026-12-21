"""Pairs dry vocals with an accompaniment in the same key (idea from arXiv:2203.15092).

A random pair is usually in different keys, so notes of voice and instruments rarely meet and the mix is too easy. In real songs both sides use the same notes, and
87 % of the error of the small models sat within 50 Hz of a voice partial. Here every draw looks at 512 random places and takes one of the four with the best
matching pitch classes. Neither voice nor accompaniment is transposed.

The index (one pitch-class vector per second of every track) is written by scripts/data/pitch_index.py.
"""
from __future__ import annotations

import numpy as np
import torch

from . import ROOT
from .data import AugConfig, TrainDataset, _gain
from .dry import active_rms, produce, squeeze_gain

SR, FFT = 44100, 8192
_F = np.fft.rfftfreq(FFT, 1 / SR)
_K = (_F >= 100) & (_F <= 2000)
_PC = np.round(12 * np.log2(_F[_K] / 440.0)).astype(int) % 12
_MAP = (np.arange(12)[:, None] == _PC[None]).astype(np.float32)


def chroma(x: np.ndarray) -> np.ndarray:
    """[N] or [C, N] -> [seconds, 12], square root of the energy of each pitch class. Not normalized, the level serves as a weight"""
    x = x.mean(0) if x.ndim == 2 else x
    n = len(x) // SR
    if n == 0:
        return np.zeros((0, 12), np.float32)
    x = np.pad(x[: n * SR], (0, FFT))
    hop = SR // 8
    w = np.lib.stride_tricks.sliding_window_view(x, FFT)[::hop][: n * 8] * np.hanning(FFT).astype(np.float32)
    p = np.abs(np.fft.rfft(w, axis=1)[:, _K]) ** 2
    p = np.where(p > 8 * np.median(p, axis=1, keepdims=True), p, 0.0)      # only partials, not the noise floor
    return np.sqrt((p @ _MAP.T).reshape(n, 8, 12).mean(1)).astype(np.float32)


class PitchDataset(TrainDataset):
    """A TrainDataset of dry vocals that differs only in how the accompaniment is chosen. p_match: share chosen by pitch, the rest is random"""

    def __init__(self, entries, chunk, length, seed=0, aug=AugConfig(), index="data/pitch/v6.npz", p_match=1.0, tries=512) -> None:
        super().__init__(entries, chunk, length, seed=seed, aug=aug)
        z = np.load(ROOT / index)
        where, at = {e["id"]: k for k, e in enumerate(entries) if not e.get("dry")}, np.r_[0, np.cumsum(z["sizes"])]
        self.need, self.p_match, self.tries = chunk // SR, p_match, tries
        c = z["chroma"]
        self.table = c / np.linalg.norm(c, axis=1, keepdims=True).clip(1e-6)
        loud = np.linalg.norm(c, axis=1)
        spots = []                                         # (entry, second, row of the table); the whole window must have sound
        for k, i in enumerate(z["ids"]):
            if i in where:
                for s in range(0, int(z["sizes"][k]) - self.need):
                    if (loud[at[k] + s: at[k] + s + self.need] > 1e-3).mean() > 0.8:
                        spots.append((where[i], s, at[k] + s))
        self.spots = np.array(spots)
        self.soft_spots = self.spots[[bool(entries[k].get("sparse")) for k in self.spots[:, 0]]]

    def match(self, v: np.ndarray, soft: bool, rng) -> tuple[int, int]:
        spots = self.soft_spots if soft else self.spots
        pick = spots[rng.integers(len(spots), size=self.tries)]
        c = chroma(v)[: self.need]
        want = c / max(float(np.linalg.norm(c)), 1e-6)      # loud seconds count more
        score = np.einsum("sp,nsp->n", want, self.table[pick[:, 2, None] + np.arange(self.need)]) / max(float(np.linalg.norm(want, axis=1).sum()), 1e-6)
        best = np.argsort(-score)[:4]                      # one of the best four, or the same few places would always win
        k = best[int(rng.integers(len(best)))]
        return int(pick[k, 0]), int(pick[k, 1]) * SR

    def _dry(self, rng: np.random.Generator) -> dict:
        a = self.aug
        idx = int(min(np.searchsorted(self.cum_dry, rng.random()), len(self.entries) - 1))
        v = produce(self.stems.vocals(self.entries[idx], self._start(idx, rng, True))[0], rng)
        soft = bool(self.sparse) and rng.random() < a.p_dry_sparse
        if rng.random() < self.p_match:
            ib, start = self.match(v, soft, rng)
        else:
            ib = self.sparse[int(rng.integers(len(self.sparse)))] if soft else self._pick(rng, clean=True)
            start = self._start(ib, rng, False)
        i = self.stems.inst(self.entries[ib], start)
        if rng.random() < 0.5:
            i = i[::-1]
        v = v * (active_rms(i) / max(active_rms(v), 1e-5) * _gain(rng, a.sparse_ratio_db if soft else a.dry_ratio_db))
        if rng.random() < a.p_glue:
            g = squeeze_gain(v + i, rng.uniform(2, 10), rng.uniform(1.5, 4), rng.uniform(5, 30), rng.uniform(60, 300))
            v, i = v * g, i * g
        top = rng.uniform(0.3, 0.99) / max(float(np.abs(v + i).max()), 1e-4)
        v = np.ascontiguousarray(v * top, dtype=np.float32)
        return {"mix": torch.from_numpy(np.ascontiguousarray(v + i * top, dtype=np.float32)), "vocals": torch.from_numpy(v), "exact": True}
