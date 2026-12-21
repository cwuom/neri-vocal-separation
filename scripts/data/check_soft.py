"""The test-set accompaniment was picked as "no vocals" by the old teacher, which may miss some. Both teachers listen to the instrumentals; if either hears vocals, the clip is dropped (experiment E33, docs/experiments.md).

  python scripts/data/check_soft.py
"""
from __future__ import annotations

import json
import pathlib
import shutil


import torch

from nvs import ROOT
from nvs.audio import load_source
from nvs.evaluation import build
from nvs.infer import overlap_add

SR = 44100


def main() -> None:
    dev = torch.device("cuda")
    rows = json.loads((ROOT / "data/softset/list.json").read_text(encoding="utf-8"))
    loud = {}
    for name in ("duality", "bs1297"):
        net, fn, size, step, batch = build(name, dev)
        net.to(dev)
        for r in rows:
            d = ROOT / "data/softset" / r["id"]
            a = (torch.from_numpy(load_source(d / "mixture.wav")) - torch.from_numpy(load_source(d / "vocals.wav"))).to(dev)
            with torch.inference_mode():
                v = overlap_add(fn, a, size, step, batch)
            p = lambda w: w.square().mean(0)[: w.shape[1] // SR * SR].reshape(-1, SR).mean(1)
            loud.setdefault(r["id"], {})[name] = round(float((10 * torch.log10((p(v) + 1e-12) / (p(a) + 1e-9))).max()), 1)
        del net
        torch.cuda.empty_cache()
    keep = []
    for r in rows:
        r["heard_db"] = loud[r["id"]]
        bad = max(loud[r["id"]].values()) > -20
        if bad:
            shutil.rmtree(ROOT / "data/softset" / r["id"])
        else:
            keep.append(r)
        print(r["id"], r["inst"], loud[r["id"]], "dropped" if bad else "", flush=True)
    (ROOT / "data/softset/list.json").write_text(json.dumps(keep, ensure_ascii=False, indent=1), encoding="utf-8")
    m = ROOT / "data/manifests/soft_dev.jsonl"
    ids = {r["id"].replace("dev/", "soft/") for r in keep}
    m.write_text("".join(l for l in m.open(encoding="utf-8").readlines() if json.loads(l)["id"] in ids), encoding="utf-8")
    print(f"kept {len(keep)}/{len(rows)} clips", {k: sum(r["id"].startswith(k) for r in keep) for k in ("dev/soft", "dev/full", "sealed/soft", "sealed/full")})


if __name__ == "__main__":
    main()
