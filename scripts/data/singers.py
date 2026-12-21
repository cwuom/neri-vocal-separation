"""Turn the studio dry vocals of GTSinger and M4Singer into a training manifest (experiment E33, docs/experiments.md). Raw data is only read, never changed.

    python scripts/data/singers.py --src <dir holding gtsinger/ and m4singer.zip> --workers 6

Short phrases of one singer and song (same singing style) are joined in order, with 0.2 to 1.2 s of silence between and 10 ms fades at both ends of each.
Output is mono 44.1 kHz FLAC: data/singers/<id>.flac, manifest data/manifests/singers.jsonl. Singers in HELD go to validation only.
Both datasets are CC BY-NC-SA 4.0, so runs using them no longer use FMA tracks with "share-alike" terms (see --no-sa in scripts/train/ultra.py).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import zipfile
from concurrent.futures import ProcessPoolExecutor


import numpy as np
import soundfile as sf

from nvs import ROOT
from nvs.audio import block_rms_db

SR = 44100
HELD = {"M4-Soprano-1", "M4-Tenor-4", "EN-Alto-1", "JA-Tenor-1"}
LEVEL = 0.1                                               # bring the sung parts to -20 dB


def units(src: pathlib.Path) -> list[dict]:
    """Each unit is one song by one singer: {"id", "singer", "title", "parts": [files...], "zip"}"""
    out: dict[tuple, dict] = {}
    for lang in ("Chinese", "English", "Japanese"):
        for x in json.loads((src / f"gtsinger/processed/{lang}/metadata.json").read_text(encoding="utf-8")):
            singer, tech, song, group = x["item_name"].split("#")[1:5]
            u = out.setdefault((singer, tech, song, group), {"singer": singer, "title": f"{song} / {group}", "parts": [], "zip": ""})
            u["parts"].append(str(src / "gtsinger" / x["wav_fn"]))
    z = src / "m4singer.zip"
    for n in sorted(zipfile.ZipFile(z).namelist()):
        if n.endswith(".wav"):
            singer, song = n.split("/")[1].split("#", 1)
            u = out.setdefault((singer, song), {"singer": f"M4-{singer}", "title": song, "parts": [], "zip": str(z)})
            u["parts"].append(n)
    for key, u in out.items():
        u["id"] = f"singer/{u['singer']}/{hashlib.sha1('#'.join(key).encode()).hexdigest()[:10]}"
        u["parts"].sort()
    return list(out.values())


def build(u: dict) -> dict:
    import soxr

    rng = np.random.default_rng(int(hashlib.sha1(u["id"].encode()).hexdigest()[:12], 16))
    z = zipfile.ZipFile(u["zip"]) if u["zip"] else None
    parts, fade = [], np.linspace(0, 1, SR // 100, dtype=np.float32)
    for p in u["parts"]:
        try:
            x, sr = sf.read(io.BytesIO(z.read(p)) if z else p, dtype="float32", always_2d=True)
        except Exception as e:
            return {"id": u["id"], "error": f"{p}: {e!r}"}
        x = x.mean(1)
        if sr != SR:
            x = soxr.resample(x, sr, SR, quality="HQ").astype(np.float32)
        x = x - x.mean()
        x[: len(fade)] *= fade
        x[-len(fade):] *= fade[::-1]
        parts += [x, np.zeros(int(rng.uniform(0.2, 1.2) * SR), np.float32)]
    x = np.concatenate(parts[:-1])
    n = len(x) // 441
    db = 10 * np.log10(np.square(x[: n * 441].reshape(n, 441)).mean(1) + 1e-12)
    on = db[db > np.percentile(db, 95) - 25]
    x *= LEVEL / 10 ** (np.log10(np.mean(10 ** (on / 10))) / 2)
    peak = float(np.abs(x).max())
    if peak > 0.99:
        x *= 0.99 / peak
    path = ROOT / "data/singers" / (u["id"].removeprefix("singer/") + ".flac")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    sf.write(str(tmp), x, SR, format="FLAC", subtype="PCM_16")
    tmp.replace(path)
    live = db[db > -119]                                  # do not count the silence added between phrases
    return {"id": u["id"], "frames": len(x), "split": "val" if u["singer"] in HELD else "train", "dry": True, "singer": u["singer"], "title": u["title"],
            "vocals": path.relative_to(ROOT / "data").as_posix(), "act": block_rms_db(x[None]), "noise_db": round(float(np.percentile(live, 2) - np.percentile(live, 95)), 1),
            "license": "CC BY-NC-SA 4.0"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    todo = units(pathlib.Path(a.src))
    if a.limit:
        todo = todo[:: max(1, len(todo) // a.limit)]
    rows, bad, hours = [], [], {}
    with ProcessPoolExecutor(a.workers) as pool:
        for k, r in enumerate(pool.map(build, todo, chunksize=4), 1):
            (bad if "error" in r else rows).append(r)
            if k % 400 == 0:
                print(f"{k}/{len(todo)}", flush=True)
    for r in rows:
        hours[r["singer"]] = hours.get(r["singer"], 0) + r["frames"] / SR / 3600
    out = ROOT / ("data/manifests/singers.jsonl" if not a.limit else "data/manifests/singers_try.jsonl")
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    noise = np.array([r["noise_db"] for r in rows])
    print(f"{len(rows)} songs, {sum(hours.values()):.1f} hours, {len(bad)} errors, noise floor below the singing: median {-np.median(noise):.0f} dB, worst 10% {-np.percentile(noise, 90):.0f} dB")
    print("held for validation", {k: round(v, 2) for k, v in hours.items() if k in HELD}, "training", {k: round(v, 2) for k, v in hours.items() if k not in HELD})
    for b in bad[:5]:
        print(b)


if __name__ == "__main__":
    main()
