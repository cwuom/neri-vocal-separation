"""Run the model on tracks known to have no vocals and find the seconds where it takes instruments for voice (experiment E29, docs/experiments.md).

    Test:  python scripts/data/mine_false.py --split val --models base runs/pu_b/last.pt --out results/e29_inst_val.json
    Mine:  python scripts/data/mine_false.py --split train --models runs/pu_b/last.pt --share 0.12 --whole-if-hit --out data/hard/pu_b.json

"No vocals for sure": the teacher finds vocals below -50 dB in every second of the track. The 84 test tracks are never used in training.
Uses the app's 7.7 s window with 4% overlap. Output vocals above -20 dB relative to accompaniment count as false removal; very quiet seconds (below -45 dB) do not.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


from nvs import ROOT
from nvs.audio import load_source, read_crop
from nvs.data import load_manifest
from nvs.evaluation import quantize
from nvs.infer import chunk_gain, overlap_add
from nvs.ultra import load_base, load_ultra

SR = 44100


class Tracks(Dataset):
    def __init__(self, entries: list[dict], share: float):
        self.entries, self.share = entries, share

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, k: int):
        e = self.entries[k]
        total = int(e["frames"]) // SR
        n = total if self.share >= 1 else min(total, max(31, int(total * self.share)))      # take only one contiguous part of each track
        start = random.Random(e["id"]).randrange(total - n + 1) if n < total else 0
        try:
            x = read_crop(e["src"], start * SR, n * SR) if e.get("seek") else load_source(e["src"])[:, start * SR:(start + n) * SR]
        except Exception as err:
            return e["id"], start, torch.zeros(2, 0), repr(err)
        return e["id"], start, torch.from_numpy(np.ascontiguousarray(x[:, : x.shape[1] // SR * SR])), ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--share", type=float, default=1.0, help="fraction of each track to use")
    ap.add_argument("--keep-db", type=float, default=-30.0, help="list seconds above this level in the output")
    ap.add_argument("--whole-if-hit", action="store_true", help="rerun a whole song if the spot check finds false removal. It clusters in a few songs, so this is far cheaper than full passes over all")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    entries = [e for e in load_manifest([str(ROOT / "data/manifests/fma_full.jsonl")], str(ROOT / "data"), a.split) if e.get("act") and max(e["act"]) < -50 and int(e["frames"]) >= 31 * SR]
    random.Random(0).shuffle(entries)
    size = 767 * 441
    step = int(size * 0.96)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {}
    for name in a.models:
        path, int8 = name.removesuffix("@int8"), name.endswith("@int8")      # @int8: the same 8-bit form as on the phone CPU
        model = (load_base(ROOT / "data/musetric-student", dev)[0] if path == "base" else load_ultra(ROOT / path, dev)[0]).eval()
        if int8:
            quantize(model)

        def run(x):
            g = chunk_gain(x)
            with torch.autocast("cuda", dtype=torch.float16, enabled=not int8):
                y = model(x * g)
            return (y[:, 0] if y.ndim == 4 else y).float() / g

        def scan(tracks: Tracks):
            for (tid,), (start,), x, (err,) in DataLoader(tracks, batch_size=1, num_workers=8, prefetch_factor=2):
                if not err and x.shape[2] >= 31 * SR:
                    yield tid, int(start), *measure(x[0].to(dev), int(start))

        def measure(x, start):
            with torch.inference_mode():
                est = overlap_add(run, x, size, step, 4)
            power = lambda y: y.square().mean(0).reshape(-1, SR).mean(1)
            pm, pe = power(x), power(est)
            loud = pm > 10 ** -4.5
            db = 10 * torch.log10((pe + 1e-12) / (pm + 1e-12))
            return db[loud].tolist(), [[start + int(s), round(float(db[s]), 1)] for s in (loud & (db > a.keep_db)).nonzero()[:, 0].tolist()]

        hot, levels, songs, t0 = {}, [], 0, time.time()
        for tid, _, level, rows in scan(Tracks(entries, a.share)):
            levels += level
            if rows:
                hot[tid] = rows
            songs += 1
            if songs % 200 == 0:
                print(f"{name} {songs}/{len(entries)}  songs, {len(levels) / 3600:.1f} h of audio, {time.time() - t0:.0f} s, {sum(v > -20 for v in levels)} seconds above -20 dB", flush=True)
            if a.max_minutes and time.time() - t0 > a.max_minutes * 60:
                break
        v = np.array(levels)
        s = {"songs": songs, "seconds": len(v), "false_pct": round(float((v > -20).mean()) * 100, 3), "clear_false_pct": round(float((v > -10).mean()) * 100, 3),
             "mean_leak_db": round(float(10 * np.log10((10 ** (v / 10)).mean())), 2), "songs_with_false": sum(any(d > -20 for _, d in r) for r in hot.values())}
        if a.whole_if_hit and a.share < 1:
            again = [e for e in entries if e["id"] in hot]
            for k, (tid, _, _, rows) in enumerate(scan(Tracks(again, 1.0)), 1):
                hot[tid] = rows or hot[tid]
                if k % 100 == 0:
                    print(f"full-song recheck {k}/{len(again)} songs, {time.time() - t0:.0f} s", flush=True)
        s |= {"seconds_listed": sum(map(len, hot.values())), "above_-25db": sum(d > -25 for r in hot.values() for _, d in r), "took_s": round(time.time() - t0)}
        result[name] = {"summary": s, "hot": hot}
        print(name, json.dumps(s, ensure_ascii=False), flush=True)
        out.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
