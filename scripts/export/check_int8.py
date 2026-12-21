"""Check the effect of 8-bit quantization on the pruned model's output on real music, and find layers that must not be quantized. Install the export dependencies first.

  python scripts/export/check_int8.py --model build/pooled/deploy_1024.pt --wav mix.wav
"""

from __future__ import annotations

import argparse
import copy
import pathlib
import wave


import numpy as np
import torch
from torchao.quantization import Int8DynamicActivationIntxWeightConfig, quantize_
from torchao.quantization.granularity import PerAxis

from nvs.stft import istft_ri, stft_ri


def quantize(m: torch.nn.Module, skip: tuple[str, ...]) -> torch.nn.Module:
    cfg = Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int8, weight_granularity=PerAxis(0))
    quantize_(m, cfg, filter_fn=lambda mod, name: isinstance(mod, torch.nn.Linear) and not any(k in name for k in skip))
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--wav", nargs="+", required=True)
    ap.add_argument("--skip", nargs="*", default=["", "in_proj", "mask_net", "detail,coarse,early_map", "early", "mid_", "late_", "attn", "ff"])
    args = ap.parse_args()
    base = torch.load(args.model, map_location="cpu", weights_only=False).eval()
    n = (base.frames - 1) * 441
    specs = []
    for path in args.wav:
        with wave.open(path) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, w.getnchannels()).T.astype(np.float32) / 32768
        s = max(0, (x.shape[1] - n) // 2)
        x = torch.from_numpy(x[:, s:s + n].copy())
        specs.append(stft_ri(torch.nn.functional.pad(x, (0, n - x.shape[1]))[None], 2048, 441, 1024))
    with torch.inference_mode():
        refs = [istft_ri(base(s), n, 2048, 441) for s in specs]
        for skip in args.skip:
            keys = tuple(k for k in skip.split(",") if k)
            m = quantize(copy.deepcopy(base), keys)
            db = []
            for s, r in zip(specs, refs):
                y = istft_ri(m(s), n, 2048, 441)
                db.append(float(10 * torch.log10(r.pow(2).sum() / (y - r).pow(2).sum())))
            kept = sum(p.numel() for name, p in base.named_parameters() if keys and any(k in name for k in keys)) / 1e6
            print(f"not quantized {skip or '(none)':28s} kept float {kept:5.1f} M  vocals vs float model " + " ".join(f"{d:.1f}" for d in db) + " dB", flush=True)


if __name__ == "__main__":
    main()
