"""Generate synthetic "songs" (harmonic "vocals" with vibrato + chord, bass and drum "accompaniment"), only to test that the pipeline can learn to separate.

Not real music; weights trained on it have no practical use.

Example:
  python scripts/data/synth.py --out synth --n 96 --val 8
    python scripts/data/synth.py --out synth_mp3 --n 12 --mp3     # also writes MP3 mixtures, to test the "decode -> teacher inference" path
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess


import numpy as np

from nvs import ROOT
from nvs.audio import block_rms_db, write_flac
from nvs.config import SAMPLE_RATE as SR

SCALE = np.array([0, 2, 4, 5, 7, 9, 11])


def _env(n: int, attack: float, release: float) -> np.ndarray:
    e = np.ones(n)
    a, r = max(1, int(attack * SR)), max(1, int(release * SR))
    a, r = min(a, n // 2), min(r, n // 2)
    e[:a] = np.linspace(0, 1, a)
    e[-r:] = np.linspace(1, 0, r)
    return e


def synth_vocals(rng: np.random.Generator, n: int) -> np.ndarray:
    out = np.zeros(n)
    root = rng.uniform(160, 330)
    formants = rng.uniform([500, 1100, 2400], [900, 1900, 3200])
    pos = int(rng.uniform(0, 1.5) * SR)
    while pos < n:
        if rng.random() < 0.3:                        # rest
            pos += int(rng.uniform(0.4, 2.5) * SR)
            continue
        dur = min(int(rng.uniform(0.25, 1.3) * SR), n - pos)
        if dur < SR // 20:
            break
        f0 = root * 2 ** ((SCALE[rng.integers(7)] + 12 * rng.integers(0, 2)) / 12)
        t = np.arange(dur) / SR
        vib = 1 + rng.uniform(0.005, 0.02) * np.sin(2 * np.pi * rng.uniform(4.5, 6.5) * t + rng.uniform(0, 6.28))
        phase = 2 * np.pi * np.cumsum(f0 * vib) / SR
        note = np.zeros(dur)
        for k in range(1, 25):
            fk = f0 * k
            if fk > 9000:
                break
            amp = sum(np.exp(-0.5 * ((fk - fc) / 180) ** 2) for fc in formants) + 0.05
            note += amp / k ** 0.5 * np.sin(k * phase)
        out[pos:pos + dur] += note * _env(dur, 0.03, 0.08) * rng.uniform(0.6, 1.0)
        pos += dur + int(rng.uniform(0, 0.12) * SR)
    out /= max(1e-6, np.abs(out).max())
    pan = rng.uniform(-0.1, 0.1)
    return np.stack([out * (1 - pan), out * (1 + pan)]) * 0.3


def synth_inst(rng: np.random.Generator, n: int) -> np.ndarray:
    out = np.zeros((2, n))
    t = np.arange(n) / SR
    root = rng.uniform(80, 160)
    beat = 60.0 / rng.uniform(80, 150)
    bar = int(4 * beat * SR)
    for start in range(0, n, bar):                   # a new chord every bar
        seg = slice(start, min(n, start + bar))
        m = seg.stop - seg.start
        deg = rng.integers(7)
        e = _env(m, 0.02, 0.1)
        for j in (0, 2, 4):
            f = root * 2 * 2 ** (SCALE[(deg + j) % 7] / 12)
            for ch in range(2):
                out[ch, seg] += rng.uniform(0.3, 1.0) * np.sin(2 * np.pi * f * t[:m] + rng.uniform(0, 6.28)) * e * 0.12
                out[ch, seg] += rng.uniform(0.1, 0.5) * np.sin(2 * np.pi * 2 * f * t[:m] + rng.uniform(0, 6.28)) * e * 0.06
        fb = root / 2 * 2 ** (SCALE[deg] / 12)
        out[:, seg] += (np.sin(2 * np.pi * fb * t[:m]) + 0.4 * np.sin(4 * np.pi * fb * t[:m])) * e * 0.2
    step = int(beat * SR / 2)
    for k, start in enumerate(range(0, n - SR // 4, step)):
        if k % 4 == 0:                                 # kick
            m = min(n - start, int(0.25 * SR))
            tt = np.arange(m) / SR
            out[:, start:start + m] += np.sin(2 * np.pi * (50 * tt + 35 * (1 - np.exp(-tt * 30)) / 30 * 30)) * np.exp(-tt * 18) * 0.5
        m = min(n - start, int(0.08 * SR))             # cymbal
        noise = rng.standard_normal((2, m))
        noise = np.diff(noise, prepend=0, axis=1)      # simple high-pass
        out[:, start:start + m] += noise * np.exp(-np.arange(m) / SR * 60) * 0.08
    return out * (0.6 / max(1e-6, np.abs(out).max()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="synth", help="relative to the data root")
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--val", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mp3", action="store_true", help="only write MP3 mixtures and the to-do manifest (for teacher_infer.py)")
    args = ap.parse_args()

    root = pathlib.Path(args.data_root)
    n = int(args.seconds * SR)
    man_dir = root / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for k in range(args.n):
        rng = np.random.default_rng([args.seed, k])
        v, i = synth_vocals(rng, n).astype(np.float32), synth_inst(rng, n).astype(np.float32)
        tid = f"{args.out}/{k:04d}"
        if args.mp3:
            tmp = root / f"{tid}.mix.flac"
            write_flac(tmp, v + i)
            mp3 = root / f"{tid}.mp3"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-b:a", "192k", str(mp3)], check=True)
            tmp.unlink()
            lines.append({"id": tid, "src": f"{tid}.mp3", "license": "synthetic"})
        else:
            write_flac(root / f"{tid}.vocals.flac", v)
            write_flac(root / f"{tid}.inst.flac", i)
            lines.append({"id": tid, "frames": n, "split": "val" if k < args.val else "train",
                          "vocals": f"{tid}.vocals.flac", "inst": f"{tid}.inst.flac", "act": block_rms_db(v)})
    name = args.out.replace("/", "_") + ("_sources" if args.mp3 else "")
    path = man_dir / f"{name}.jsonl"
    path.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in lines), encoding="utf-8")
    print(f"wrote {len(lines)} songs to {root / args.out}, manifest {path}", flush=True)


if __name__ == "__main__":
    main()
