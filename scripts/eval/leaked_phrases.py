"""Whole phrases of voice that stay in the accompaniment, on the 14 validation songs of MUSDB18-HQ. Needs a CUDA GPU.

  python scripts/eval/leaked_phrases.py --models v4=runs/pu_c/soup50.pt v5=runs/e60c/last.pt --out repro/results/leaked_phrases.json

Whether a phrase leaks depends on where the window starts, so every window is moved by a quarter of its length and each phrase is judged in four positions. A cell
is half a second of one window, about 40,000 cells in all. It counts as audible when the voice that was left lifts the accompaniment by more than 0.9 dB
(phrase_lift in nvs/losses.py). The first model is the reference; intervals come from 500 redraws of whole songs.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from nvs import ROOT
from nvs.audio import load_source
from nvs.evaluation import build, lower_priority, musdb_dirs
from nvs.losses import phrase_lift

N, HEARD = 767 * 441, 0.9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=checkpoint, name=base or name=bs1297; the first one is the reference")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lower_priority()
    dev, songs, lift, song = torch.device("cuda"), musdb_dirs("valid"), {}, []
    for tag, path in (m.split("=", 1) for m in a.models):
        net, fn, size, _, _ = build(path, dev)
        net.to(dev)
        assert size == N, "only models with a window of 767 frames"
        rows, song = [], []
        for k, d in enumerate(songs):
            mix, voc = (torch.from_numpy(load_source(d / f"{s}.wav")).to(dev) for s in ("mixture", "vocals"))
            n = min(mix.shape[1], voc.shape[1])
            with torch.inference_mode():
                for s in range(0, n - N, N // 4):
                    v, m = voc[:, s: s + N], mix[:, s: s + N]
                    if float(v.pow(2).mean()) >= 1e-6:
                        rows.append(phrase_lift(fn(m[None]).float(), v[None], (m - v)[None])[0].cpu().numpy())
                        song.append(k)
        lift[tag] = np.stack(rows) > HEARD
        print("measured", tag, int(lift[tag].sum()), flush=True)
        del net, fn
        torch.cuda.empty_cache()
    song, rng = np.array(song), np.random.default_rng(0)
    draws = [np.concatenate([np.nonzero(song == s)[0] for s in rng.integers(0, len(songs), len(songs))]) for _ in range(500)]
    ref, out = next(iter(lift.values())), {}
    for tag, x in lift.items():
        diff = [int(x[i].sum()) - int(ref[i].sum()) for i in draws]
        out[tag] = {"cells": int(x.size), "heard": int(x.sum()), "heard_pct": round(100 * float(x.mean()), 3), "more_than_reference": int(x.sum()) - int(ref.sum()),
                    "interval_95": [float(np.percentile(diff, q)) for q in (2.5, 97.5)], "per_song": {d.name: int(x[song == k].sum()) for k, d in enumerate(songs)}}
        print(tag, {k: v for k, v in out[tag].items() if k != "per_song"}, flush=True)
    (ROOT / a.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
