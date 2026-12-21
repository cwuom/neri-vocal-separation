"""Merge two teachers' vocals into one (experiment E33, docs/experiments.md). a is Duality (fewer false removals), b is BS-RoFormer 1297 (more accurate, clean sibilance, more false removals)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

SR = 44100
RULES = ("mean", "small", "high", "agree", "high+agree", "mean+agree")


def _stft(x):
    return torch.stft(x, 2048, 512, window=torch.hann_window(2048, device=x.device), return_complex=True)


def presence(x: torch.Tensor, mix: torch.Tensor, block: int = SR // 4, lo: float = -50.0, hi: float = -35.0) -> torch.Tensor:
    """Whether this vocal estimate counts in each quarter second: 0 if more than 50 dB below the mix, 1 if within 35 dB, smooth in between.
    Widened by one slot on each side so word onsets and tails are not cut off. Returns a per-sample coefficient [N]"""
    n = x.shape[-1]
    p = lambda w: F.avg_pool1d(F.pad(w, (0, -n % block)).square().mean(0)[None, None], block)[0, 0]
    d = 10 * torch.log10((p(x) + 1e-12) / (p(mix) + 1e-12))
    w = ((d - lo) / (hi - lo)).clamp(0, 1)
    w = F.max_pool1d(w[None, None], 3, 1, 1)
    return F.interpolate(w, size=w.shape[-1] * block, mode="linear", align_corners=False)[0, 0, :n]


def fuse(a: torch.Tensor, b: torch.Tensor, mix: torch.Tensor, rule: str) -> torch.Tensor:
    """a, b, mix: [2, N]"""
    base = rule.split("+")[0]
    if base in ("mean", "agree"):
        y = (a + b) / 2 if base == "mean" else b
    else:
        za, zb = _stft(a), _stft(b)
        if base == "small":                                # take the smaller one bin by bin
            z = torch.where(za.abs() < zb.abs(), za, zb)
        else:                                              # average below 4 kHz, only b above 7 kHz
            hz = torch.arange(1025, device=a.device) * SR / 2048
            w = (0.5 + 0.5 * ((hz - 4000) / 3000).clamp(0, 1))[None, :, None]
            z = zb * w + za * (1 - w)
        y = torch.istft(z, 2048, 512, window=torch.hann_window(2048, device=a.device), length=a.shape[-1])
    if "agree" in rule:                                    # if either says there is no voice here, treat it as none
        y = y * torch.minimum(presence(a, mix), presence(b, mix))
    return y
