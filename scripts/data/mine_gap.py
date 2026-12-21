"""Finds training clips on which the large teacher is clearly cleaner than the small model, and stores them with the output of the teacher. Needs a CUDA GPU.

  python scripts/data/mine_gap.py --student runs/ab6_soup/mean70.pt --want 2000 --out data/gap/a

On most clips the small model is about as good as the teacher, and training on them adds little but noise. For two bands (100 to 2000 and 2000 to 8000 Hz) this
measures how far the error is below the true accompaniment, and keeps a clip when the teacher is ahead by --gap dB on average. The idea is from RHO-LOSS
(arXiv:2206.07137): train on what is not learnt yet but can be learnt; "can be learnt" here means that the teacher does it.
"""
from __future__ import annotations

import argparse
import json
import time

import soundfile as sf
import torch
from torch.utils.data import DataLoader

from nvs import ROOT
from nvs.data import AugConfig, TrainDataset
from nvs.evaluation import build
from nvs.infer import overlap_add
from nvs.memory import cap_to_free
from nvs.online import N, read
from nvs.ultra import forward, load_ultra

SR, FFT = 44100, 4096
BANDS = ((100, 2000), (2000, 8000))
GUARD = ((8000, 16000), (0, 22051))                                # not part of the gap; only make sure that the teacher is not worse here


def bands_db(err: torch.Tensor, ref: torch.Tensor) -> list[float]:
    w = torch.hann_window(FFT, device=ref.device)
    e, r = (torch.stft(x, FFT, FFT // 4, window=w, return_complex=True).abs().pow(2).sum((0, 2)) for x in (err, ref))
    f = torch.fft.rfftfreq(FFT, 1 / SR).to(ref.device)
    floor = r.sum() * 1e-3                                         # -30 dB of the total level, or a tiny leftover in a silent band would count as a huge error
    return [float(10 * torch.log10((e[s].sum() + 1e-9) / torch.maximum(r[s].sum(), floor).clamp_min(1e-9))) for s in ((f >= lo) & (f < hi) for lo, hi in (*BANDS, *GUARD))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=2000)
    ap.add_argument("--gap", type=float, default=2.0)
    ap.add_argument("--student", default="runs/ab6_soup/mean70.pt")
    ap.add_argument("--seed", type=int, default=44)
    ap.add_argument("--out", default="data/gap/a")
    a = ap.parse_args()
    print("GPU memory", cap_to_free(0.95), flush=True)
    dev, out = torch.device("cuda"), ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    listing = out / "list.jsonl"
    assert not listing.exists(), "this folder already has a list, choose another one"
    dry = dict(p_clean_inst=1.0, p_dry=1.0, p_no_vocals=0.0)
    # half loud vocals over a soft, thin accompaniment, a quarter over an ordinary one, a quarter true stems as they are
    kinds = {"soft accompaniment": (TrainDataset(read("v6_clean", "singers"), N, 10 ** 6, seed=a.seed, aug=AugConfig(p_dry_sparse=1.0, **dry)), 2),
             "ordinary accompaniment": (TrainDataset(read("v6_clean", "singers"), N, 10 ** 6, seed=a.seed + 1, aug=AugConfig(p_dry_sparse=0.0, **dry)), 1),
             "true stems": (TrainDataset(read("musdb_train"), N, 10 ** 6, seed=a.seed + 2, aug=AugConfig(p_remix=0.0, p_no_vocals=0.0)), 1)}
    feeds = {k: iter(DataLoader(ds, batch_size=1, num_workers=2 * n, prefetch_factor=4, persistent_workers=True)) for k, (ds, n) in kinds.items()}
    turn = [k for k, (_, n) in kinds.items() for _ in range(n)]
    student = load_ultra(ROOT / a.student, dev)[0]
    net, fn, size, step, _ = build("bs1297", dev)
    net.to(dev)
    kept, seen, drop, t0 = 0, dict.fromkeys(kinds, 0), {}, time.perf_counter()
    with torch.inference_mode(), listing.open("a", encoding="utf-8") as log:
        while kept < a.want:
            k = turn[sum(seen.values()) % len(turn)]
            b = next(feeds[k])
            seen[k] += 1
            m, v = b["mix"][0].to(dev), b["vocals"][0].to(dev)
            inst = m - v
            if float(v.pow(2).mean()) < 1e-6 or float(inst.pow(2).mean()) < 1e-7:
                continue
            e, g = forward(student, m[None])
            s = bands_db((e / g)[0] - v, inst)
            if max(s[:2]) < -22:                                       # clean already, no need to ask the teacher
                continue
            t = overlap_add(fn, m, size, step, 1).float()
            if not (torch.isfinite(t).all() and torch.isfinite(e).all()):
                drop["not finite"] = drop.get("not finite", 0) + 1
                continue
            d = bands_db(t - v, inst)
            lead = [x - y for x, y in zip(s, d)]
            gap = sum(max(x, -22.0) - max(y, -22.0) for x, y in zip(s[:2], d[:2])) / 2      # below -22 dB even cleaner does not count as a gap
            why = "gap too small" if gap < a.gap else "gap absurd" if gap > 20 else "teacher fails too" if max(d[:2]) > -3 else "teacher worse in one band" if min(lead) < -0.5 else ""
            if why:
                drop[why] = drop.get(why, 0) + 1
                continue
            name = f"{kept:05d}"
            level = 0.9 / max(float(x.abs().max()) for x in (m, v, t))
            for tag, x in (("mix", m), ("voc", v), ("big", t)):
                sf.write(out / f"{name}.{tag}.flac", (x * level).clamp(-1, 1).T.cpu().numpy(), SR, subtype="PCM_16")
            log.write(json.dumps({"id": name, "kind": k, "now": [round(x, 2) for x in s], "big": [round(x, 2) for x in d]}) + "\n")
            log.flush()
            kept += 1
            if kept % 200 == 0:
                print(f"kept {kept} of {sum(seen.values())}, {time.perf_counter() - t0:.0f} s; seen {seen}, dropped {drop}", flush=True)


if __name__ == "__main__":
    main()
