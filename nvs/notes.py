"""How a separator treats sustained instrument notes that overlap with the voice.

Average scores such as SDR are dominated by loud, easy regions. The defect listeners complained about is local: a held piano
or string partial is pushed down, or its level flutters, while someone sings. This module finds those partials in the TRUE
accompaniment, so the selection never depends on a model, and then compares the output of each model with the truth.

Definitions (44.1 kHz, Hann window 2048, hop 441, both channels summed in power):
  cell          one frequency bin over 20 frames (200 ms), bins 5 to 83 (108 to 1787 Hz)
  sustained     the accompaniment in the cell is a spectral peak (at least 6 dB above the median of the 4 bins on either side), its
                level is steady (standard deviation of the 20 frame levels at most 2 dB), and it is no more than 40 dB below the
                loudest cell of the block
  VAR           voice-to-accompaniment ratio inside the cell, in dB
  overlapped    VAR >= -10 dB
  clear         VAR <= -30 dB; the control group, where a separator has nothing to do
  level error   10 log10(power of the estimated accompaniment / power of the true accompaniment); a cell counts as weakened at -3 dB
  flutter       standard deviation over the 20 frames of that ratio in dB. The true accompaniment scores 0

"Excess" and "missing" energy are measured per third-octave band. Excess: positive part of (estimate - truth) in bins where the voice is
at least 10 dB above the accompaniment, divided by the voice energy there. It stands in for leftover voice; it cannot tell voice from
other added sound. Missing: positive part of (truth - estimate) in overlapped bins, divided by the accompaniment energy there.
"""
from __future__ import annotations

import torch

SR, NFFT, HOP, CELL = 44100, 2048, 441, 20
LO, HI, SIDE = 5, 84, 4
OVERLAP_DB, CLEAR_DB, WEAK_DB = -10.0, -30.0, -3.0
BANDS = [(100 * 2 ** (k / 3), 100 * 2 ** ((k + 1) / 3)) for k in range(22)]      # 100 Hz to 16.1 kHz


def _spec(x: torch.Tensor) -> torch.Tensor:
    w = torch.hann_window(NFFT, device=x.device, dtype=x.dtype)
    return torch.stft(x, NFFT, HOP, window=w, center=True, pad_mode="reflect", return_complex=True)


def _db(x: torch.Tensor) -> torch.Tensor:
    return 10 * torch.log10(x + 1e-20)


def _median(x: torch.Tensor) -> torch.Tensor:
    """median over dim 0 of an even number of rows, averaging the middle two (like numpy)"""
    s = x.sort(0).values
    n = len(s)
    return (s[n // 2 - 1] + s[n // 2]) / 2


@torch.no_grad()
def measure(acc: torch.Tensor, voc: torch.Tensor, outs: dict[str, torch.Tensor], block: int = 0) -> dict:
    """acc, voc: true stems [2, N]; outs: {name: estimated accompaniment [2, N]}. block: length in frames of the stretch over which the
    loudest cell is searched, 0 for the whole input. Use 1000 (10 s) for whole songs, or quiet passages are never looked at."""
    acc, voc = acc.double(), voc.double()
    power = lambda x: _spec(x).abs().square().sum(0)
    A, V = power(acc), power(voc)
    T = A.shape[1] // CELL * CELL
    cut = lambda x: x[:, :T].reshape(x.shape[0], -1, CELL)
    a, v = cut(A), cut(V)
    ac, vc, am = a.sum(2), v.sum(2), a.mean(2)
    pad = torch.cat([am[:1].expand(SIDE, -1), am, am[-1:].expand(SIDE, -1)])
    near = torch.stack([pad[SIDE + o: SIDE + o + len(am)] for o in range(-SIDE, SIDE + 1) if o])
    peak = _db(am / _median(near).clamp_min(1e-20))
    loud, step = ac[LO:HI].amax(0), (block // CELL) or ac.shape[1]
    top = torch.cat([x.amax().expand(len(x)) for x in loud.split(step)])
    sustained = (peak >= 6) & (_db(a).std(2, unbiased=False) <= 2) & (ac >= top * 1e-4)
    sustained[:LO] = sustained[HI:] = False
    var = _db(vc) - _db(ac)
    at = sustained.nonzero(as_tuple=True)
    out = {"bin": at[0].to(torch.uint8).cpu(), "time": at[1].to(torch.int32).cpu(), "var": var[at].float().clamp(-99, 99).cpu(), "level": {}, "flutter": {},
           "excess": {}, "missing": {}, "sdr_acc": {}, "sdr_voc": {}}
    hz = torch.arange(A.shape[0], device=A.device) * SR / NFFT
    solo, over = (V >= 10 * A) & (V >= V.max() * 1e-5), (V >= 0.1 * A) & (A >= A.max() * 1e-6)
    rows = [(hz >= lo) & (hz < hi) for lo, hi in BANDS]
    per_band = lambda x, on: [float((x * on)[r].sum()) for r in rows]
    out["voice_energy"], out["overlap_energy"] = per_band(V, solo), per_band(A, over)
    for k, x in outs.items():                                    # one output at a time, or many models do not fit in GPU memory
        x = x.to(acc)
        S = power(x)
        s = cut(S)
        out["level"][k] = (_db(s.sum(2)) - _db(ac))[at].float().cpu()
        out["flutter"][k] = _db((s + 1e-20) / (a + 1e-20)).std(2, unbiased=False)[at].float().cpu()
        out["excess"][k], out["missing"][k] = per_band((S - A).clamp_min(0), solo), per_band((A - S).clamp_min(0), over)
        wrong = (x - acc).square().sum()
        out["sdr_acc"][k], out["sdr_voc"][k] = float(_db(acc.square().sum() / wrong)), float(_db(voc.square().sum() / wrong))
    return out


def summary(m: dict, name: str) -> dict:
    """per-song numbers from measure(): shares in percent, flutter in dB"""
    lap, clear = m["var"] >= OVERLAP_DB, m["var"] <= CLEAR_DB
    lev, flu = m["level"][name], m["flutter"][name]
    pct = lambda on: float((lev[on] <= WEAK_DB).float().mean() * 100) if on.any() else None
    p90 = lambda on: float(torch.quantile(flu[on].double(), 0.9)) if on.any() else None
    share = lambda num, den, lo, hi: (lambda n, d: float(10 * torch.log10(torch.tensor((n + 1e-12) / (d + 1e-12)))))(*(sum(x for x, (p, _) in zip(e, BANDS) if lo <= p < hi) for e in (num, den)))
    return {"cells_overlapped": int(lap.sum()), "cells_clear": int(clear.sum()), "weakened": pct(lap), "flutter": p90(lap), "weakened_clear": pct(clear), "flutter_clear": p90(clear),
            **{f"excess_{n}": share(m["excess"][name], m["voice_energy"], lo, hi) for n, lo, hi in (("low", 99, 2000), ("mid", 2000, 4000), ("high", 4000, 10000))},
            "sdr_acc": m["sdr_acc"][name], "sdr_voc": m["sdr_voc"][name]}
