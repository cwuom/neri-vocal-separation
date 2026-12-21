"""Splits a song into vocals and accompaniment.

    python scripts/separate.py song.flac --model nvs-p-v4.pte          # phone model from the release page, on the computer CPU, needs the export extras
    python scripts/separate.py song.flac --model runs/my_v1/last.pt    # your own trained weights, on the GPU if there is one

Writes <song>_vocals.wav and <song>_accompaniment.wav at the source file's sample rate. The two add up to the original.
"""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import soundfile as sf
import soxr
import torch

from nvs.config import SAMPLE_RATE
from nvs.separator import Separator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("song", nargs="+")
    ap.add_argument("--model", required=True, help=".pte (for phones) or .pt (training checkpoint)")
    ap.add_argument("--out", default=".", help="output directory")
    ap.add_argument("--overlap", type=float, default=0.06, help="how much adjacent windows overlap, 0 to 0.5; the app uses 0.06")
    ap.add_argument("--device", default="", help="cuda, mps or cpu; chosen automatically if omitted. .pte uses the CPU only")
    a = ap.parse_args()
    if not 0 <= a.overlap <= 0.5:
        ap.error("--overlap must be between 0 and 0.5")
    sep = Separator(a.model, a.device, a.overlap)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for song in map(pathlib.Path, a.song):
        x, rate = sf.read(song, dtype="float32", always_2d=True)
        x = np.repeat(x, 2, 1) if x.shape[1] == 1 else x[:, :2]
        t = time.perf_counter()
        at_model = x if rate == SAMPLE_RATE else soxr.resample(x, rate, SAMPLE_RATE, quality="VHQ")
        v = sep.vocals(torch.from_numpy(np.ascontiguousarray(at_model.T))).numpy().T
        if rate != SAMPLE_RATE:
            v = soxr.resample(v, SAMPLE_RATE, rate, quality="VHQ")
        voc = np.zeros_like(x)
        n = min(len(v), len(x))
        voc[:n] = v[:n]
        used = time.perf_counter() - t
        for name, y in (("vocals", voc), ("accompaniment", x - voc)):      # 24-bit integers would clip peaks above full scale, so store float
            sf.write(out / f"{song.stem}_{name}.wav", y, rate, subtype="FLOAT")
        print(f"{song.name}: {len(x) / rate:.0f} s song took {used:.1f} s, {len(x) / rate / used:.1f}x real time", flush=True)


if __name__ == "__main__":
    main()
