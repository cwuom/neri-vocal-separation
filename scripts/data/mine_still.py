"""Clips without vocals, in the format of scripts/data/mine_gap.py; the answer is silence. Half of them are passages the model once took for a voice, half are random. CPU only.

  python scripts/data/mine_still.py --want 400 --out data/gap/still
"""
from __future__ import annotations

import argparse
import json

import soundfile as sf
import torch
from torch.utils.data import DataLoader

from nvs import ROOT
from nvs.data import AugConfig, TrainDataset
from nvs.online import N, hard_seconds, read


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=400)
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--out", default="data/gap/still")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=False)
    hard = hard_seconds()
    print(f"{len(hard)} s of hard passages from {len({t for t, _ in hard})} tracks", flush=True)
    aug = AugConfig(p_remix=1.0, p_clean_inst=1.0, p_no_vocals=1.0, p_hard=0.5, p_hard_alone=1.0, hard=hard, p_active=0.0)
    ds = TrainDataset(read("fma_full", "v6_clean", "musdb_train"), N, 10 ** 6, seed=a.seed, aug=aug)
    print(f"hard passages found in {len(ds.hard)} tracks, {ds.n_clean} tracks known to have no vocals", flush=True)
    kept, zero = 0, torch.zeros(2, N)
    with (out / "list.jsonl").open("w", encoding="utf-8") as log:
        for b in DataLoader(ds, batch_size=1, num_workers=4):
            m, v = b["mix"][0], b["vocals"][0]
            if float(v.abs().max()) > 0 or float(m.pow(2).mean()) < 1e-5:
                continue
            for tag, x in (("mix", m * (0.9 / float(m.abs().max().clamp_min(1e-4)))), ("voc", zero), ("big", zero)):
                sf.write(out / f"{kept:05d}.{tag}.flac", x.clamp(-1, 1).T.numpy(), 44100, subtype="PCM_16")
            log.write(json.dumps({"id": f"{kept:05d}", "kind": "no vocals"}) + "\n")
            kept += 1
            if kept == a.want:
                break
    print(f"done, {kept} clips", flush=True)


if __name__ == "__main__":
    main()
