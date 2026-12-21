"""Add the changes of several fine-tuning runs to one starting point: start + c1 * (A - start) + c2 * (B - start). No training, same structure.

  python scripts/train/combine.py --base data/musetric-student --add 0.2333 runs/ab6_new/last.pt --add 0.2333 runs/ab6_dry/last.pt --out runs/soup/mean70.pt
  python scripts/train/combine.py --base runs/soup/mean70.pt --add 1 runs/e46c_l0/last.pt --skip-layers 2 3 --out runs/mix/no23c.pt

--skip-layers leaves the given transformer layers at the starting point.
"""
from __future__ import annotations

import argparse
import re

import torch

from nvs import ROOT
from nvs.ultra import load_base, load_ultra


def weights(path: str) -> tuple[dict, dict]:
    if not path.endswith(".pt"):
        model, cfg = load_base(ROOT / path, torch.device("cpu"))
        return model.state_dict(), cfg
    model, ck = load_ultra(ROOT / path, torch.device("cpu"))
    return model.state_dict(), ck["cfg"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="a .pt checkpoint, or the folder of the public pruned model")
    ap.add_argument("--add", nargs=2, action="append", required=True, metavar=("FACTOR", "CHECKPOINT"))
    ap.add_argument("--skip-layers", type=int, nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    start, cfg = weights(a.base)
    out = {k: v.clone() for k, v in start.items()}
    layer = lambda k: int(m[1]) if (m := re.match(r"layers\.(\d+)\.", k)) else -1
    for factor, path in a.add:
        new, _ = weights(path)
        assert new.keys() == out.keys() and all(new[k].shape == v.shape for k, v in out.items()), f"{path} has another structure"
        for k, v in new.items():
            if v.is_floating_point() and layer(k) not in a.skip_layers:
                out[k] += float(factor) * (v - start[k])
    dst = ROOT / a.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "model": out, "made": {"base": a.base, "add": a.add, "skip_layers": a.skip_layers}}, dst)
    print("wrote", dst.name)


if __name__ == "__main__":
    main()
