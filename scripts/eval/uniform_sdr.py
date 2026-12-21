"""Whole-song evaluation: full overlap-add inference on each track, then SDR of vocals and accompaniment.

The metric is whole-song SDR (the whole song treated as one signal, matching the SDX / MDX challenges), then median and mean over all tracks.
It is not the same number as museval's chunked median SDR, so do not compare it directly with paper figures reported that way.

Examples:
  python scripts/eval/uniform_sdr.py --ckpt runs/m_v1/best.pt --musdb data/musdb18hq/test --amp --out results/eval_m_v1.json
  python scripts/eval/uniform_sdr.py --teacher --musdb data/musdb18hq/test --amp --limit 10
  python scripts/eval/uniform_sdr.py --ckpt runs/x/best.pt --manifest data/manifests/synth.jsonl --split val
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import time


import torch

from nvs import ROOT
from nvs.audio import load_source
from nvs.checkpoint import load_model
from nvs.config import SAMPLE_RATE
from nvs.data import load_manifest
from nvs.infer import overlap_add, separate_track
from nvs.losses import sdr_db
from nvs.model import set_fast_attention


def musdb_tracks(folder: str):
    for d in sorted(pathlib.Path(folder).iterdir()):
        if (d / "mixture.wav").exists() and (d / "vocals.wav").exists():
            yield d.name, lambda d=d: (load_source(d / "mixture.wav"), load_source(d / "vocals.wav"))


def manifest_tracks(paths: list[str], data_root: str, split: str):
    for e in load_manifest(paths, data_root, split):
        def load(e=e):
            v = load_source(e["vocals"])
            if "inst" in e:
                i = load_source(e["inst"])
                n = min(v.shape[1], i.shape[1])
                return v[:, :n] + i[:, :n], v[:, :n]
            m = load_source(e["src"])
            n = min(v.shape[1], m.shape[1])
            return m[:, :n], v[:, :n]
        yield e["id"], load


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--teacher", action="store_true", help="evaluate the teacher model (to confirm teacher loading and inference are correct)")
    ap.add_argument("--teacher-ckpt", default=str(ROOT / "data" / "teacher" / "duality_v1.ckpt"))
    ap.add_argument("--teacher-config", default=str(ROOT / "data" / "teacher" / "config_v1.yaml"))
    ap.add_argument("--musdb", default="", help="folder with one subfolder per track (mixture.wav / vocals.wav)")
    ap.add_argument("--manifest", nargs="*", default=[])
    ap.add_argument("--split", default="val")
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--overlap", type=float, default=0.5, help="overlap ratio of adjacent windows, 0 to 0.5")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.teacher:
        from nvs.teacher import load_teacher, teacher_fn

        model, chunk = load_teacher(args.teacher_ckpt, args.teacher_config, device)
        fn = teacher_fn(model, args.amp)
        step = int(chunk * (1.0 - args.overlap))

        def separate(w: torch.Tensor) -> torch.Tensor:
            return overlap_add(fn, w, chunk, step, args.batch)

        name = "teacher"
    else:
        model, cfg, info = load_model(args.ckpt, use_ema=not args.no_ema)
        set_fast_attention(model)
        model = model.to(device)

        def separate(w: torch.Tensor) -> torch.Tensor:
            return separate_track(model, w, cfg, args.overlap, args.batch, args.amp)

        name = f"{cfg.name}@{info.get('step')}"

    tracks = musdb_tracks(args.musdb) if args.musdb else manifest_tracks(args.manifest, args.data_root, args.split)
    rows = []
    t_infer, audio_s = 0.0, 0.0
    with torch.inference_mode():
        for k, (tid, load) in enumerate(tracks):
            if args.limit and k >= args.limit:
                break
            mix_np, voc_np = load()
            n = min(mix_np.shape[1], voc_np.shape[1])
            mix = torch.from_numpy(mix_np[:, :n]).to(device)
            voc = torch.from_numpy(voc_np[:, :n]).to(device)
            t0 = time.perf_counter()
            est = separate(mix)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_infer += time.perf_counter() - t0
            audio_s += n / SAMPLE_RATE
            row = {"id": tid, "seconds": round(n / SAMPLE_RATE, 1),
                   "sdr_vocals": round(float(sdr_db(est[None], voc[None])), 3),
                   "sdr_inst": round(float(sdr_db((mix - est)[None], (mix - voc)[None])), 3)}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    if not rows:
        print("no tracks to evaluate were found", flush=True)
        return
    summary = {"model": name, "tracks": len(rows), "overlap": args.overlap, "amp": args.amp,
               "sdr_vocals_median": round(statistics.median(r["sdr_vocals"] for r in rows), 3),
               "sdr_vocals_mean": round(statistics.fmean(r["sdr_vocals"] for r in rows), 3),
               "sdr_inst_median": round(statistics.median(r["sdr_inst"] for r in rows), 3),
               "sdr_inst_mean": round(statistics.fmean(r["sdr_inst"] for r in rows), 3),
               "x_realtime_gpu": round(audio_s / t_infer, 1)}
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
