"""Relabel training clips with a second teacher (BS-RoFormer 1297) and fuse it with the first one (experiment E33, docs/experiments.md). Safe to interrupt; reruns resume.

  python scripts/data/relabel.py --hours 15 --clean-hours 12 --rule high+agree

Clip order is fixed: label 15 hours first for a short comparison run, then raise --hours if worthwhile; earlier labels are reused.
Writes three manifests (training part only, none containing "share-alike" tracks):
    data/manifests/v5_new.jsonl    vocals are the new fused labels
    data/manifests/v5_old.jsonl    same clips with the original vocal labels; the comparison differs only in labels
    data/manifests/v5_clean.jsonl  accompaniment both teachers confirm has no vocals; quiet and sparse ones are marked sparse
"""
from __future__ import annotations

import argparse
import json
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor


import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from nvs import ROOT
from nvs.audio import block_rms_db, read_crop, write_flac
from nvs.evaluation import lower_priority
from nvs.data import load_manifest
from nvs.fuse import RULES, fuse
from nvs.infer import overlap_add
from nvs.teacher import load_teacher, teacher_fn

SR, SECONDS, PAD = 44100, 31, 2


def plan(entries: list[dict], hours: float, clean_hours: float, sparse: dict, soft_hours: float = 0.0) -> list[dict]:
    """One clip per track first, then a second round if short. Order depends only on the fixed seed, not on the number of hours"""
    rng = np.random.default_rng(5)
    sung, plain, soft = [], [], []
    for e in entries:
        act, total = np.array(e.get("act") or [0]), int(e["frames"]) // SR
        if total < SECONDS + 2:
            continue
        if act.max() < -50:
            (soft if e["id"] in sparse else plain).append((e, total, np.array(sparse.get(e["id"], []))))
        elif (act >= -40).sum() >= 12:
            sung.append((e, total, np.nonzero(act >= -40)[0]))
    out = {"sung": [], "plain": [], "soft": []}
    for kind, rows, limit in (("sung", sung, hours), ("plain", plain, clean_hours / 2), ("soft", soft, max(clean_hours / 2, soft_hours))):      # half of the instrumentals are quiet and sparse; they go last, so adding hours for them does not change what was drawn before
        seen = set()
        for _ in range(6):
            for k in rng.permutation(len(rows)):
                e, total, spots = rows[k]
                at = int(rng.choice(spots)) if len(spots) else int(rng.integers(total))
                at = min(max(0, at - int(rng.integers(4, SECONDS - 4))), total - SECONDS)
                inside = int(((spots >= at) & (spots < at + SECONDS)).sum())
                if any((e["id"], at + d) in seen for d in range(-SECONDS + 1, SECONDS)) or (kind == "sung" and inside < 8) or (kind == "soft" and inside < SECONDS * 0.6):
                    continue
                seen.add((e["id"], at))
                out[kind].append({"e": e, "at": at, "kind": "sung" if kind == "sung" else "quiet", "sparse": kind == "soft"})
                if len(out[kind]) * SECONDS / 3600 >= limit:
                    break
            else:
                continue
            break
    return out["sung"] + out["soft"] + out["plain"]


class Crops(Dataset):
    def __init__(self, items: list[dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        it = self.items[i]
        e, start, n = it["e"], (it["at"] - PAD) * SR, (SECONDS + 2 * PAD) * SR
        try:
            x = read_crop(e["mix"] if "mix" in e else e["src"], start, n)
            v = read_crop(e["vocals"], start, n) if it["kind"] == "sung" else np.zeros((2, 0), np.float32)
        except Exception:
            return i, torch.zeros(2, 0), torch.zeros(2, 0)
        return i, torch.from_numpy(x), torch.from_numpy(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=15)
    ap.add_argument("--clean-hours", type=float, default=12)
    ap.add_argument("--soft-hours", type=float, default=0, help="raise quiet, sparse instrumentals (piano, guitar and the like) to this many hours on their own (experiment E37)")
    ap.add_argument("--name", default="v5", help="prefix of the written manifest names; a new name keeps earlier training manifests from being overwritten")
    ap.add_argument("--rule", choices=RULES, required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--min-agree", type=float, default=0.0, help="drop the clip (from both new and old manifests) if the teachers' difference is less than this many dB below the vocals")
    a = ap.parse_args()
    lower_priority()
    data = ROOT / "data"
    entries = [e for e in load_manifest([str(data / "manifests/fma_full.jsonl")], str(data), "train") if "share" not in e.get("license", "").lower() and (e.get("seek") or "mix" in e)]
    sparse = json.loads((data / "hard/sparse.json").read_text(encoding="utf-8"))["train"]
    items = plan(entries, a.hours, a.clean_hours, sparse, a.soft_hours)
    log = data / f"manifests/v5_{a.rule.replace('+', '_')}.log.jsonl"
    done = {json.loads(l)["id"] for l in log.open(encoding="utf-8")} if log.exists() else set()
    name = lambda it: f"{it['e']['id']}@{it['at']}"
    todo = [it for it in items if name(it) not in done]
    print(f"{len(items)} clips in total, {len(items) - len(todo)} done, {len(todo)} to label, {len(todo) * SECONDS / 3600:.1f} hours", flush=True)
    dev, lock = torch.device("cuda"), threading.Lock()
    rel = lambda p: pathlib.Path(p).relative_to(data).as_posix()

    def finish(it: dict, y: np.ndarray | None, act: list[int], agree: float) -> None:
        e, rec = it["e"], {"id": name(it), "kind": it["kind"], "sparse": it["sparse"], "act": act, "agree_db": round(agree, 1)}
        if y is not None:
            rec["vocals"] = f"pseudo_v5/{a.rule.replace('+', '_')}/{name(it)}.vocals.flac"
            write_flac(data / rec["vocals"], y)
        rec |= {"split": "train", "frames": SECONDS * SR, "off": it["at"] * SR, "old": rel(e["vocals"]), "license": e.get("license", ""),
                **({"mix": rel(e["mix"])} if "mix" in e else {"src": rel(e["src"]), "seek": True})}
        with lock, log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if todo:
        net, chunk = load_teacher(str(data / "uvr/bs1297.ckpt"), str(data / "uvr/bs1297.yaml"), dev)
        fn, t0, jobs = teacher_fn(net, True), time.time(), []
        with ThreadPoolExecutor(4) as pool, torch.inference_mode():
            for k, (i, x, v) in enumerate(DataLoader(Crops(todo), batch_size=None, num_workers=a.workers, prefetch_factor=4), 1):
                it = todo[i]
                if x.shape[1] == 0:
                    print("cannot read", name(it), flush=True)
                    continue
                x = x.to(dev)
                b = overlap_add(fn, x, chunk, int(chunk * 0.75), a.batch)
                cut = slice(PAD * SR, (PAD + SECONDS) * SR)
                if it["kind"] == "sung":
                    v = v.to(dev)
                    y = fuse(v, b, x, a.rule)[:, cut]
                    agree = float(10 * torch.log10((y.square().sum() + 1e-9) / ((v - b)[:, cut].square().sum() + 1e-9)))
                    y = y.cpu().numpy()
                    jobs.append(pool.submit(finish, it, y, block_rms_db(y), agree))
                else:                                      # only record how loud the vocals heard by 1297 are here
                    jobs.append(pool.submit(finish, it, None, block_rms_db(b[:, cut].cpu().numpy()), 0.0))
                while len(jobs) > 24:
                    jobs.pop(0).result()
                if k % 100 == 0:
                    dt = time.time() - t0
                    print(f"{k}/{len(todo)}  {k * SECONDS / dt:.0f}x real time  {dt / k * (len(todo) - k) / 60:.0f} min left", flush=True)
        for j in jobs:
            j.result()
        print("peak GPU memory GB", round(torch.cuda.max_memory_allocated() / 2**30, 1))
    want = {name(it) for it in items}
    rows = [r for r in map(json.loads, log.open(encoding="utf-8")) if r["id"] in want]
    sung = [r for r in rows if r["kind"] == "sung"]
    keep = [r for r in sung if r["agree_db"] >= a.min_agree]
    clean = [r for r in rows if r["kind"] == "quiet" and max(r["act"]) < -50]
    drop = lambda r, *k: {x: y for x, y in r.items() if x not in ("kind", "old", "agree_db", *k)}
    put = lambda n, rs: (data / f"manifests/{n}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
    put(f"{a.name}_new", [drop(r, "sparse") for r in keep])
    put(f"{a.name}_old", [drop(r, "sparse") | {"vocals": r["old"], "voff": r["off"]} for r in keep])
    # the accompaniment is the original track, without subtracting teacher vocals: there are none there
    put(f"{a.name}_clean", [drop(r, "src", "mix", "seek") | {"inst": r.get("mix") or r["src"], "vocals": r["old"], "voff": r["off"], "act": [-99]} for r in clean])
    g = np.array([r["agree_db"] for r in sung] or [0.0])
    print(json.dumps({"with_vocals": len(sung), "kept": len(keep), "teacher_gap_db_p10_p50_p90": [round(float(np.percentile(g, q)), 1) for q in (10, 50, 90)],
                      "instrumental": sum(r["kind"] == "quiet" for r in rows), "both_confirmed": len(clean), "quiet_and_sparse": sum(r["sparse"] for r in clean)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
