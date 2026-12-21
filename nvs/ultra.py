"""Ultra tier: a fine-tuned version of the public pruned Mel-Band RoFormer. Same structure, only the weights change; the checkpoint stores config and weights."""

from __future__ import annotations

import copy
import math
import pathlib
import sys

import torch
import torch.nn as nn

from . import ROOT
from .anyrate import run_pooled
from .infer import chunk_gain
from .musetric import load_musetric

# For 48 kHz songs the app's bins are 0.49 % off (2240 points instead of 2229); some of the training batches get the same offset, so the model is used to it
SHIFTED_FFT = 2058


def _toolkit():
    code = str(ROOT / "third_party" / "musetric")
    if code not in sys.path:
        sys.path.insert(0, code)
    from musetric_toolkit.separate_audio.roformer.pooled_mel_band_roformer import PooledMelBandRoformer

    return PooledMelBandRoformer


def _float_masks(model: nn.Module) -> nn.Module:
    """In bf16 the mask must be converted back to single precision before it can be used as complex"""
    inner = model.net_forward
    model.net_forward = lambda x: inner(x).float()
    return model


def build_ultra(cfg: dict) -> nn.Module:
    """cfg = model arguments. May also carry ff_inner (width of each feed-forward layer) and mask_hidden, which early checkpoints have"""
    cfg = copy.deepcopy(cfg)
    inner, hidden = cfg.pop("ff_inner", None), cfg.pop("mask_hidden", None)
    model = _toolkit()(**cfg)
    if inner:
        for ff, width in zip(feed_forwards(model), inner, strict=True):
            dim = ff.net[1].in_features
            ff.net[1], ff.net[4] = nn.Linear(dim, width), nn.Linear(width, dim)
    if hidden:
        for net in mask_nets(model):
            a, (p, q), z = net[0], net[2], net[4]
            net[0] = nn.Linear(a.in_features, hidden)
            net[2] = nn.Sequential(nn.Linear(hidden, p.out_features), nn.Linear(q.in_features, hidden, bias=False))
            net[4] = nn.Linear(hidden, z.out_features)
    return _float_masks(model)


def feed_forwards(model: nn.Module) -> list[nn.Module]:
    """List all feed-forward layers in a fixed order; band layers replaced by a linear map have none"""
    out = []
    for time_t, band_t in model.layers:
        for t in (time_t, band_t):
            if hasattr(t, "layers"):
                out += [layer[1] for layer in t.layers]
    return out


def mask_nets(model: nn.Module) -> list[nn.Sequential]:
    return [band[0] for est in model.mask_estimators for band in est.to_freqs]


def model_config(folder: str | pathlib.Path) -> dict:
    import yaml

    return yaml.safe_load((pathlib.Path(folder) / "config.yaml").read_text(encoding="utf-8"))["model"]


def load_ultra(path: str | pathlib.Path, device: torch.device, ema: bool = True) -> tuple[nn.Module, dict]:
    """Read a training checkpoint, EMA weights by default. Returns (model, checkpoint)"""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = build_ultra(ck["cfg"])
    model.load_state_dict(ck["ema" if ema and "ema" in ck else "model"])
    return model.to(device).eval(), ck


def load_base(folder: str | pathlib.Path, device: torch.device) -> tuple[nn.Module, dict]:
    return _float_masks(load_musetric(folder, device)[0]), model_config(folder)


def forward(model: nn.Module, mix: torch.Tensor, n_fft: int = 2048) -> tuple[torch.Tensor, torch.Tensor]:
    """Training pass in bf16: (vocals at normalized level, gain). The original model takes the waveform at its own level; here the level is normalized first, as in the app"""
    g = chunk_gain(mix)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = model(mix * g) if n_fft == 2048 else run_pooled(model, mix * g, n_fft, 441)
    return (y[:, 0] if y.ndim == 4 else y).float(), g


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    """Linear warm-up, then a cosine down to 2 %"""
    if step < warmup:
        return base * (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * t)))
