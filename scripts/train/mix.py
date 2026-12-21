"""Mix the original Ultra weights with the fine-tuned ones in a given ratio, without retraining. share is the fraction of new weights.

  python scripts/train/mix.py --new runs/pu_a/last.pt --share 0.3 0.5 0.7 --out runs/pu_a/soup
Saved as a file like runs/pu_a/soup30.pt, same format as a training checkpoint.
"""
from __future__ import annotations

import argparse
import pathlib


import torch

from nvs import ROOT
from nvs.ultra import load_base, load_ultra

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="data/musetric-student", help="old weights: the original pruned model, or a .pt checkpoint")
ap.add_argument("--new", required=True)
ap.add_argument("--share", type=float, nargs="+", default=[0.5])
ap.add_argument("--out", required=True)
a = ap.parse_args()
old = (load_ultra(ROOT / a.base, torch.device("cpu"))[0] if a.base.endswith(".pt") else load_base(ROOT / a.base, torch.device("cpu"))[0]).state_dict()
new, ck = load_ultra(ROOT / a.new, torch.device("cpu"))
new = new.state_dict()
assert old.keys() == new.keys() and all(old[k].shape == new[k].shape for k in old), "the two weight sets differ in structure and cannot be mixed"
moved = sum(float((new[k].float() - old[k].float()).square().sum()) for k in old if old[k].is_floating_point())
total = sum(float(old[k].float().square().sum()) for k in old if old[k].is_floating_point())
print(f"relative distance between new and old weights {(moved / total) ** 0.5:.4f}")
for s in a.share:
    mix = {k: (old[k] * (1 - s) + new[k] * s if old[k].is_floating_point() else new[k]) for k in old}
    path = ROOT / f"{a.out}{round(s * 100)}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": ck["cfg"], "model": mix}, path)
    print(path.name)
