"""Rewrite an Ultra checkpoint into its deployment form (equivalent graph) and check the output matches the training model. First step of export.

  python scripts/export/ultra_graph.py --ckpt runs/my_v1/last.pt --save build/my_v1/deploy_768.pt
    python scripts/export/ultra_graph.py --ckpt data/musetric-student --save build/base/deploy_768.pt      # public pruned model, not fine-tuned
"""
from __future__ import annotations

import argparse
import math
import pathlib

import torch

from nvs.pooled import PooledDeploy, deploy_gmacs
from nvs.ultra import load_base, load_ultra


def reference(src, spec: torch.Tensor) -> torch.Tensor:
    """[1, 4, F, T] (L real, R real, L imag, R imag) -> vocal spectrum in the same layout, computed by the original model."""
    _, _, f, t = spec.shape
    x = torch.stack([spec[0, :2].transpose(0, 1).reshape(2 * f, t), spec[0, 2:].transpose(0, 1).reshape(2 * f, t)], -1)[None]
    masks = src.net_forward(x)[:, 0]
    full = torch.zeros(1, 2 * f, t, 2).index_add_(1, src.freq_indices, masks)
    full = full / src.num_bands_per_freq.repeat_interleave(2)[None, :, None, None]
    y = torch.view_as_real(torch.view_as_complex(x.contiguous()) * torch.view_as_complex(full.contiguous()))[0].reshape(f, 2, t, 2)
    return torch.stack([y[:, 0, :, 0], y[:, 1, :, 0], y[:, 0, :, 1], y[:, 1, :, 1]])[None]

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--frames", type=int, default=768)
ap.add_argument("--save", required=True)
a = ap.parse_args()
src = (load_ultra(a.ckpt, torch.device("cpu")) if a.ckpt.endswith(".pt") else load_base(a.ckpt, torch.device("cpu")))[0]
dep = PooledDeploy(src, a.frames).eval()
spec = torch.randn(1, 4, dep.bins, a.frames, generator=torch.Generator().manual_seed(0))
spec[:, :, -1] = 0
with torch.inference_mode():
    want, got = reference(src, spec)[:, :, :-1], dep(spec[:, :, :-1])
print(f"diff from the training model {10 * math.log10(float(want.pow(2).sum() / (got - want).pow(2).sum())):.1f} dB, params {sum(p.numel() for p in dep.parameters()) / 1e6:.1f} M")
pathlib.Path(a.save).parent.mkdir(parents=True, exist_ok=True)
torch.save(dep, a.save)
print(f"{deploy_gmacs(dep) / ((a.frames - 1) * 441 / 44100):.1f} GMAC per second of audio")
