"""One pitch-class vector per second of every accompaniment, for nvs/pitch.py. A few minutes, CPU only.

  python scripts/data/pitch_index.py data/manifests/v6_clean.jsonl data/pitch/v6.npz
"""
from __future__ import annotations

import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import soundfile as sf

from nvs import ROOT
from nvs.data import _Stems, load_manifest
from nvs.pitch import chroma


def one(e: dict) -> np.ndarray:
    off, n = int(e.get("off", 0)), int(e["frames"])
    if "inst" in e and pathlib.Path(e["inst"]).suffix == ".flac":
        x = sf.read(e["inst"], start=off, frames=n, dtype="float32", always_2d=True)[0].T
    else:
        x = _Stems([e], n).inst(e, 0)
    return chroma(x)


def main(manifest: str, dst: str) -> None:
    entries = load_manifest([str(ROOT / manifest)], str(ROOT / "data"), "train")
    with ProcessPoolExecutor(6) as ex:
        rows = list(ex.map(one, entries, chunksize=8))
    out = ROOT / dst
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, ids=np.array([e["id"] for e in entries]), sizes=np.array([len(r) for r in rows]), chroma=np.concatenate(rows))
    print(f"{len(rows)} tracks, {sum(len(r) for r in rows) / 3600:.1f} hours", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
