"""Shared evaluation code: metrics, 8-bit simulation, resampling, and loading models by name."""

from __future__ import annotations

import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import ROOT
from .config import SAMPLE_RATE
from .infer import chunk_gain, forward_wave
from .stft import chunk_samples
from .teacher import load_teacher, teacher_fn
from .ultra import load_base, load_ultra

# the official validation split published by the musdb package; only these 14 songs may be used to pick checkpoints and settings
VALID = {
    "Actions - One Minute Smile", "Clara Berry And Wooldog - Waltz For My Victims", "Johnny Lokke - Promises & Lies",
    "Patrick Talbot - A Reason To Leave", "Triviul - Angelsaint", "Alexander Ross - Goodbye Bolero", "Fergessen - Nos Palpitants",
    "Leaf - Summerghost", "Skelpolu - Human Mistakes", "Young Griffo - Pennies", "ANiMAL - Rockshow", "James May - On The Line",
    "Meaxic - Take A Step", "Traffic Experiment - Sirens",
}
PATHS = {"duality": ("data/teacher/duality_v1.ckpt", "data/teacher/config_v1.yaml"),
         "bs1297": ("data/uvr/bs1297.ckpt", "data/uvr/bs1297.yaml"),
         "kim": ("data/uvr/kim.ckpt", "data/uvr/kim.yaml")}


def mel_matrix(bins: int, bands: int, sr: int = 44100, lo: float = 60.0, hi: float = 16000.0) -> torch.Tensor:
    """[bands, bins], triangular filters, each filter's weights sum to 1"""
    mel = lambda f: 2595.0 * math.log10(1.0 + f / 700.0)
    inv = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    edges = [inv(mel(lo) + (mel(hi) - mel(lo)) * i / (bands + 1)) for i in range(bands + 2)]
    f = torch.arange(bins) * sr / (2.0 * bins)
    out = torch.zeros(bands, bins)
    for i in range(bands):
        a, b, c = edges[i:i + 3]
        tri = torch.minimum((f - a) / (b - a), (c - f) / (c - b)).clamp_min(0.0)
        if tri.sum() == 0:
            tri[int(round(b * 2 * bins / sr))] = 1.0
        out[i] = tri / tri.sum()
    return out


def chunk_sdr(est: np.ndarray, ref: np.ndarray, other_est: np.ndarray, other_ref: np.ndarray) -> np.ndarray:
    """Returns the SDR of each second, NaN for seconds that are not counted. Inputs are all [2, N]."""
    n = est.shape[1] // SAMPLE_RATE
    cut = lambda x: x[:, : n * SAMPLE_RATE].reshape(2, n, SAMPLE_RATE).astype(np.float64)
    e, r, oe, orf = cut(est), cut(ref), cut(other_est), cut(other_ref)
    silent = np.zeros(n, dtype=bool)
    for x in (e, r, oe, orf):
        silent |= np.all(x.sum(axis=0) == 0, axis=1)
    num = (r ** 2).sum(axis=(0, 2))
    den = ((e - r) ** 2).sum(axis=(0, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 10.0 * np.log10(num / den)
    out[silent] = np.nan
    return out


def median_or_none(x: np.ndarray):
    x = x[~np.isnan(x)]
    return round(float(np.median(x)), 3) if len(x) else None


def lower_priority() -> None:
    """Yield the CPU to training"""
    if sys.platform == "win32":
        import ctypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x00000040)  # IDLE_PRIORITY_CLASS


class FakeQuantLinear(nn.Module):
    """Same as on the phone: per-row symmetric 8-bit weights, per-frame asymmetric 8-bit activations"""

    def __init__(self, src: nn.Linear):
        super().__init__()
        w = src.weight.detach()
        s = w.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127.0
        self.weight, self.bias = nn.Parameter((w / s).round().clamp(-127, 127) * s, requires_grad=False), src.bias
        self.in_features, self.out_features = src.in_features, src.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        lo, hi = x.amin(-1, keepdim=True).clamp_max(0), x.amax(-1, keepdim=True).clamp_min(0)
        s = ((hi - lo) / 255.0).clamp_min(1e-9)
        z = (-128 - lo / s).round().clamp(-128, 127)
        q = ((x / s + z).round().clamp(-128, 127) - z) * s
        return F.linear(q, self.weight, self.bias)


def quantize(model: nn.Module, skip: tuple[str, ...] = ()) -> nn.Module:
    for name, m in list(model.named_modules()):
        for child, sub in list(m.named_children()):
            full = f"{name}.{child}"
            if isinstance(sub, nn.Linear) and not any(k in full for k in skip):
                setattr(m, child, FakeQuantLinear(sub)) if not isinstance(m, (nn.Sequential, nn.ModuleList)) else m.__setitem__(int(child), FakeQuantLinear(sub))
    return model


def resample(x: torch.Tensor, a: int, b: int, taps: int = 32, beta: float = 10.0) -> torch.Tensor:
    """Polyphase Kaiser-windowed sinc resampling. x: [C, N]"""
    g = math.gcd(a, b)
    a, b = a // g, b // g
    cut = min(a, b) / a * 0.97                                    # relative to the input Nyquist frequency
    half = int(math.ceil(taps / cut))
    pos = torch.arange(-half, half + a, dtype=torch.float64)[None] - torch.arange(b, dtype=torch.float64)[:, None] * a / b
    w = torch.i0(beta * torch.sqrt((1 - (pos / half) ** 2).clamp_min(0))) / torch.i0(torch.tensor(beta, dtype=torch.float64))
    k = (torch.sinc(pos * cut) * cut * w * (pos.abs() <= half)).float().to(x.device)
    n = x.shape[1]
    y = F.conv1d(F.pad(x[:, None], (half, half + a)), k[:, None], stride=a)      # [C, phase, block]
    return y.transpose(1, 2).reshape(len(x), -1)[:, : int(math.ceil(n * b / a))]


class Clean:
    def __init__(self, device):
        self.mel = mel_matrix(2048, 512).to(device)
        self.win = torch.hann_window(4096, device=device)

    def spec_db(self, x):
        z = torch.stft(x, 4096, 1024, window=self.win, return_complex=True).abs()[:, :2048]
        return 20.0 * torch.log10(torch.einsum("mf,cft->cmt", self.mel, z) + 1e-3)

    def __call__(self, est, ref, voc):
        a, b, v = self.spec_db(est), self.spec_db(ref), self.spec_db(voc)
        on = v.amax(1).amax(0) > 0.0                       # frames where the voice is singing
        d = (a - b)[:, :, on]
        # cells that are very quiet in absolute terms, i.e. inaudible, do not count
        audible = torch.maximum(a, b)[:, :, on] > -35.0
        pos, neg = d[audible & (d > 0)], d[audible & (d < 0)]
        return float(pos.mean()), float(-neg.mean())


def local_error(est, voc, acc):
    """Every 0.25 s with vocals: how many dB the error is below the accompaniment (negative, lower is better). Near-silent accompaniment cells don't count"""
    n = SAMPLE_RATE // 4
    p = lambda w: w[:, : w.shape[1] // n * n].square().mean(0).reshape(-1, n).mean(1)
    e, v, a = p(est - voc), p(voc), p(acc)
    ok = (v > a * 1e-2) & (a > a.max() * 1e-5) & (a > 1e-8)
    return (10 * torch.log10((e[ok] + 1e-12) / a[ok])).tolist()


def build(name, dev):
    """The name can be base (the pruned model before fine-tuning), a teacher name, or runs/<run>/x.pt; append @int8 for 8-bit as on a phone CPU.

    Returns (model, inference function, window length in samples, step, batch size), to pass straight to overlap_add"""
    name, int8 = name.removesuffix("@int8"), name.endswith("@int8")
    if name.endswith(".pt") and "dims" in torch.load(ROOT / name, map_location="cpu", weights_only=True, mmap=True)["cfg"]:
        from .checkpoint import load_model                 # Standard tier: the small model trained from scratch

        net, cfg, _ = load_model(ROOT / name)
        net = quantize(net) if int8 else net
        size = chunk_samples(cfg.frames, cfg.hop)

        def small(x):
            y, g = forward_wave(net, x, cfg, not int8)
            return y / g
        return net, small, size, int(size * 0.94), 4
    if name == "base" or name.endswith(".pt"):     # base is the pruned model before fine-tuning
        net = (load_base(ROOT / "data/musetric-student", dev) if name == "base" else load_ultra(ROOT / name, dev))[0].eval()
        if int8:                                           # 8-bit, same as on the phone CPU
            quantize(net)

        def fn(x):
            g = chunk_gain(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=not int8):
                y = net(x * g)
            return (y[:, 0] if y.ndim == 4 else y).float() / g
        size = 767 * 441
        return net, fn, size, int(size * 0.96), 2
    net, size = load_teacher(*(str(ROOT / p) for p in PATHS[name]), torch.device("cpu"))
    return net, teacher_fn(net, True), size, int(size * 0.75), 1


def musdb_dirs(which: str) -> list:
    """valid: the 14 official validation songs; test: the 50 test songs, for reporting only; soft: our own synthesized development check set"""
    if which == "valid":
        return [ROOT / "data/musdb18hq/train" / n for n in sorted(VALID)]
    folder = ROOT / {"test": "data/musdb18hq/test", "soft": "data/softset/dev", "sealed": "data/softset/sealed"}[which]
    return [d for d in sorted(folder.iterdir()) if (d / "vocals.wav").exists()]
