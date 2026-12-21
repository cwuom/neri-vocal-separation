"""Find "quiet and sparse" passages in vocal-free tracks: piano, guitar, strings etc., with no drums or cymbals to mask leftover vocals (experiment E33). CPU only.

  python scripts/data/sparse.py --out data/hard/sparse.json --workers 6

The criterion follows the song in a user report: energy above 4 kHz at least 30 dB below that of 200 Hz to 4 kHz, and not near silence. Recorded per second;
at least 6 of 8 consecutive seconds must match, so that a training window does not fall mostly on other passages.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
from concurrent.futures import ProcessPoolExecutor


import numpy as np

from nvs import ROOT
from nvs.audio import load_source
from nvs.data import load_manifest

SR = 44100


def scan(e: dict) -> tuple[str, list[int], float]:
    try:
        x = load_source(e["src"])
    except Exception:
        return e["id"], [], 0.0
    n = x.shape[1] // SR
    if n < 33:                                            # too short to fit one labelled clip
        return e["id"], [], 0.0
    w = np.hanning(4410).astype(np.float32)
    p = np.zeros((n, 2206))
    for ch in x:                                          # five 0.1 s pieces per second are enough
        f = ch[: n * SR].reshape(n, SR).reshape(n, 10, 4410)[:, ::2] * w
        p += np.square(np.abs(np.fft.rfft(f, axis=2))).mean(1)
    hz = np.arange(2206) * 10
    body, air = p[:, (hz >= 200) & (hz < 4000)].sum(1) + 1e-9, p[:, hz >= 4000].sum(1) + 1e-9
    loud = 10 * np.log10(np.square(x[:, : n * SR]).mean(0).reshape(n, SR).mean(1) + 1e-12)
    ok = (10 * np.log10(air / body) < -30) & (loud > -42)
    near = np.convolve(ok, np.ones(8), "same")
    return e["id"], [int(k) for k in np.nonzero(ok & (near >= 6))[0]], n / 3600


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = {}
    for split in ("train", "val"):
        rows = [e for e in load_manifest([str(ROOT / "data/manifests/fma_full.jsonl")], str(ROOT / "data"), split) if e.get("act") and max(e["act"]) < -50 and "share" not in e.get("license", "").lower()]
        random.Random(0).shuffle(rows)
        rows = rows[: a.limit or None]
        with ProcessPoolExecutor(a.workers) as pool:
            hit = {i: s for i, s, _ in pool.map(scan, rows, chunksize=4) if len(s) >= 8}
        out[split] = hit
        print(split, f"{len(rows)} tracks: {len(hit)} match, {sum(map(len, hit.values())) / 3600:.1f} hours in total", flush=True)
    path = ROOT / a.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
