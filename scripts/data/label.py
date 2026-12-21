"""Generate vocals for a batch of tracks with the teacher model (pseudo-labels for distillation) and write the training manifest. Safe to interrupt; reruns skip finished tracks.

Input manifest (JSONL, paths relative to the data root): {"id": "fma/000002", "src": "fma/audio/000/000002.mp3", "license": "..."}
Output: <pseudo-dir>/<id>.vocals.flac and the training manifest <out>.

Example:
  python scripts/data/label.py --sources data/manifests/fma_sources.jsonl --out data/manifests/fma.jsonl \
      --pseudo-dir pseudo --ckpt data/teacher/duality_v1.ckpt --config data/teacher/config_v1.yaml --amp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor


import torch
from torch.utils.data import DataLoader, Dataset

from nvs import ROOT
from nvs.audio import block_rms_db, load_source_sr, seek_is_exact, write_flac
from nvs.config import SAMPLE_RATE
from nvs.infer import overlap_add
from nvs.teacher import FakeTeacher, load_teacher, teacher_fn


CROP_FRAMES = 261120      # samples per training window; the seek check reads exactly this length


class Sources(Dataset):
    def __init__(self, items: list[dict], data_root: pathlib.Path, check_seek: bool = False):
        self.items = items
        self.root = data_root
        self.check_seek = check_seek

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        """Returns (index, waveform, error message, whether sample-accurate seeking works)"""
        e = self.items[i]
        try:
            path = self.root / e["src"]
            x, sr = load_source_sr(path)
            ok = self.check_seek and sr == SAMPLE_RATE and seek_is_exact(path, x, CROP_FRAMES, seed=i)
            return i, torch.from_numpy(x), "", bool(ok)
        except Exception as ex:   # a few broken files must not abort the whole batch
            return i, torch.zeros(2, 0), f"{type(ex).__name__}: {ex}", False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pseudo-dir", default="pseudo", help="relative to the data root")
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--teacher", default="duality", choices=["duality", "fake"])
    ap.add_argument("--ckpt", default=str(ROOT / "data" / "teacher" / "duality_v1.ckpt"))
    ap.add_argument("--config", default=str(ROOT / "data" / "teacher" / "config_v1.yaml"))
    ap.add_argument("--step-frac", type=float, default=0.5, help="hop between chunks as a fraction of chunk length, 0.5 to 1; smaller is slower with smoother seams")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-permille", type=int, default=20, help="validation tracks per 1000")
    ap.add_argument("--min-seconds", type=float, default=6.0)
    ap.add_argument("--only-existing", action="store_true", help="only process tracks whose source file is already on disk (for labelling while downloading)")
    ap.add_argument("--retry-errors", action="store_true", help="retry tracks that failed before")
    ap.add_argument("--check-seek", action="store_true",
                    help="for long tracks: check each file for sample-accurate seeking. If it works, mark seek in the manifest, else save a lossless mix; training reads only a segment")
    ap.add_argument("--prefetch", type=int, default=4, help="tracks prefetched per loader process (long tracks take memory, lower it)")
    args = ap.parse_args()

    root = pathlib.Path(args.data_root)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    err_path = out_path.with_suffix(".errors.jsonl")
    done = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    with open(args.sources, encoding="utf-8") as f:
        items = [json.loads(l) for l in f if l.strip()]
    if err_path.exists() and not args.retry_errors:
        with err_path.open(encoding="utf-8") as f:
            done |= {json.loads(l)["id"] for l in f if l.strip()}
    items = [e for e in items if e["id"] not in done]
    if args.only_existing:
        items = [e for e in items if (root / e["src"]).exists()]
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} tracks to process, {len(done)} already done", flush=True)
    if not items:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.teacher == "fake":
        model, chunk = FakeTeacher(), FakeTeacher.chunk
    else:
        model, chunk = load_teacher(args.ckpt, args.config, device)
    fn = teacher_fn(model, args.amp)
    step = int(chunk * min(max(args.step_frac, 0.5), 0.95))

    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=4)

    def finish(e: dict, vocals: torch.Tensor, mix: torch.Tensor, seek_ok: bool) -> None:
        v = vocals.numpy()
        rel = pathlib.PurePosixPath(args.pseudo_dir) / (e["id"] + ".vocals.flac")
        write_flac(root / rel, v)
        split = "val" if int(hashlib.sha1(e["id"].encode()).hexdigest(), 16) % 1000 < args.val_permille else "train"
        rec = {"id": e["id"], "frames": int(v.shape[1]), "split": split, "vocals": str(rel), "src": e["src"],
               "act": block_rms_db(v), "mix_db": block_rms_db(mix.numpy())}
        if args.check_seek:
            if seek_ok:
                rec["seek"] = True
            else:
                rel_mix = pathlib.PurePosixPath(args.pseudo_dir) / (e["id"] + ".mix.flac")
                write_flac(root / rel_mix, mix.numpy())
                rec["mix"] = str(rel_mix)
        if e.get("license"):
            rec["license"] = e["license"]
        with lock, out_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    loader = DataLoader(Sources(items, root, args.check_seek), batch_size=None, num_workers=args.workers,
                        prefetch_factor=args.prefetch if args.workers else None)
    t0 = time.perf_counter()
    audio_s, n_ok, n_err, n_noseek, pending = 0.0, 0, 0, 0, []
    max_pending = 8 if args.check_seek else 32      # each long track takes hundreds of MB, so keep the backlog small
    with torch.inference_mode():
        for k, (i, wave, err, seek_ok) in enumerate(loader, 1):
            e = items[i]
            if not err and wave.shape[1] < args.min_seconds * SAMPLE_RATE:
                err = f"too short: {wave.shape[1] / SAMPLE_RATE:.1f} s"
            if err:
                n_err += 1
                with err_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": e["id"], "error": err}, ensure_ascii=False) + "\n")
            else:
                vocals = overlap_add(fn, wave.to(device), chunk, step, args.batch).cpu()
                pending.append(pool.submit(finish, e, vocals, wave, seek_ok))
                n_noseek += args.check_seek and not seek_ok
                audio_s += wave.shape[1] / SAMPLE_RATE
                n_ok += 1
            while pending and (pending[0].done() or len(pending) > max_pending):
                pending.pop(0).result()      # write errors are raised here; wait when the backlog gets too large
            if k % 25 == 0 or k == len(items):
                dt = time.perf_counter() - t0
                eta = dt / k * (len(items) - k)
                print(f"{k}/{len(items)}  ok {n_ok}  failed {n_err}  {audio_s / dt:.1f}x real time  "
                      f"elapsed {dt / 60:.1f} min  ETA {eta / 60:.1f} min", flush=True)
    pool.shutdown(wait=True)
    for p in pending:
        p.result()
    dt = time.perf_counter() - t0
    summary = {"tracks": n_ok, "errors": n_err, "audio_hours": round(audio_s / 3600, 2), "minutes": round(dt / 60, 1),
               "x_realtime": round(audio_s / dt, 1)}
    if args.check_seek:
        summary["saved_lossless_mix"] = int(n_noseek)
    if device.type == "cuda":
        summary["vram_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
