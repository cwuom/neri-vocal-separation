"""Sustained instrument notes under the voice, on whole songs of MUSDB18-HQ. Definitions are in nvs/notes.py. Needs a CUDA GPU.

  python scripts/eval/sustained_notes.py --set test --models v4=runs/pu_c/soup50.pt v5=runs/e60c/last.pt base=base --out repro/results/notes_test

Writes <out>_songs.json (numbers per song and per third-octave band) and <out>_cells.npz (every cell, for other analyses). Songs already in <out>_songs.json
with the same models are not computed again, so an interrupted run can be continued.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from nvs import ROOT
from nvs.audio import load_source
from nvs.evaluation import build, lower_priority, musdb_dirs
from nvs.infer import overlap_add
from nvs.notes import measure, summary

BLOCK = 1000      # 10 s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint, name=base, or name=duality / bs1297 for a teacher; append @int8 for 8-bit weights")
    ap.add_argument("--set", choices=["valid", "test"], default="valid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="only the first songs, for a quick check")
    a = ap.parse_args()
    lower_priority()
    torch.set_num_threads(4)
    dev, models = torch.device("cuda"), dict(m.split("=", 1) for m in a.models)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = pathlib.Path(f"{out}_parts")
    parts.mkdir(exist_ok=True)
    nets = {}
    for name, path in models.items():
        net, fn, size, step, batch = build(path, dev)
        nets[name] = (net.to("cpu"), fn, size, step, batch)
    songs, t0 = musdb_dirs(a.set)[: a.limit or None], time.time()
    for i, d in enumerate(songs):
        dst = parts / f"{d.name}.pt"
        if dst.exists() and set(torch.load(dst, weights_only=True)["level"]) == set(models):
            continue
        mix, voc = (torch.from_numpy(load_source(d / f"{n}.wav")).to(dev) for n in ("mixture", "vocals"))
        n = min(mix.shape[1], voc.shape[1])
        mix, voc = mix[:, :n], voc[:, :n]
        with torch.inference_mode():
            est = {}
            for k, (net, fn, size, step, batch) in nets.items():             # one model at a time on the GPU
                net.to(dev)
                est[k] = (mix - overlap_add(fn, mix, size, step, batch)).cpu()
                net.to("cpu")
                torch.cuda.empty_cache()
            m = measure(mix - voc, voc, est, BLOCK)
        torch.save(m, dst.with_suffix(".tmp"))
        dst.with_suffix(".tmp").replace(dst)
        torch.cuda.empty_cache()
        print(f"{i + 1}/{len(songs)} {d.name} {time.time() - t0:.0f} s", flush=True)
    done = {d.name: torch.load(parts / f"{d.name}.pt", weights_only=True) for d in songs}
    table = {s: {**{k: summary(m, k) for k in models}, "bands": {k: m[k] for k in ("voice_energy", "overlap_energy", "excess", "missing")}} for s, m in done.items()}
    pathlib.Path(f"{out}_songs.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    keep = lambda m: (m["var"] >= -40).numpy()
    np.savez_compressed(f"{out}_cells.npz", songs=np.array(list(done)), song=np.concatenate([np.full(int(keep(m).sum()), i, np.uint8) for i, m in enumerate(done.values())]),
                        bin=np.concatenate([m["bin"].numpy()[keep(m)] for m in done.values()]), var=np.concatenate([m["var"].numpy()[keep(m)] for m in done.values()]).astype(np.float16),
                        **{f"{q}_{k}": np.concatenate([m[q][k].numpy()[keep(m)] for m in done.values()]).astype(np.float16) for q in ("level", "flutter") for k in models})
    for k in models:
        med = lambda q: float(np.median([r[k][q] for r in table.values() if r[k][q] is not None]))
        print(k, {q: round(med(q), 3) for q in ("weakened", "flutter", "weakened_clear", "excess_low", "excess_mid", "excess_high", "sdr_acc", "sdr_voc")}, flush=True)


if __name__ == "__main__":
    main()
