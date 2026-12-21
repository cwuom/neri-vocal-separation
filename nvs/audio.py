"""Audio I/O. Training and teacher inference share these loaders, so both sides get exactly the same samples."""

from __future__ import annotations

import pathlib

import numpy as np
import soundfile as sf

from .config import SAMPLE_RATE


def _to_stereo(x: np.ndarray) -> np.ndarray:
    """[N, C] -> [2, N] float32"""
    x = x.T
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)
    elif x.shape[0] > 2:
        x = x[:2]
    return np.ascontiguousarray(x, dtype=np.float32)


def load_source_sr(path: str | pathlib.Path) -> tuple[np.ndarray, int]:
    """Decode a whole file into [2, N], 44.1 kHz, float32, and also return the file's original sample rate.

    Teacher inference uses this function. Training either decodes the whole file too (short clips) or reads only a segment (see seek_is_exact);
    both give samples that line up one for one with what is returned here.
    """
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = _to_stereo(data)
    if sr != SAMPLE_RATE:
        import soxr  # only needed for files whose sample rate is not 44.1 kHz

        x = np.ascontiguousarray(soxr.resample(x.T, sr, SAMPLE_RATE, quality="HQ").T, dtype=np.float32)
    return x, sr


def load_source(path: str | pathlib.Path) -> np.ndarray:
    return load_source_sr(path)[0]


def seek_is_exact(path: str | pathlib.Path, full: np.ndarray, frames: int, tries: int = 4, tol: float = 1e-4, seed: int = 0) -> bool:
    """"Does "seek and read one segment" match "decode the whole file, then cut the same segment"? full is the load_source result (file must be 44.1 kHz).

    MP3 seeking is exact on most files, but bad frames or an inaccurate header can shift it, so every file is verified.
    The start and the end are checked once each, plus a few random places in between.
    """
    n = full.shape[1]
    if n <= frames:
        return True
    rng = np.random.default_rng(seed)
    starts = [0, n - frames] + [int(s) for s in rng.integers(0, n - frames, size=tries)]
    try:
        for s in starts:
            if np.abs(read_crop(path, s, frames) - full[:, s:s + frames]).max() > tol:
                return False
    except Exception:
        return False
    return True


def read_crop(path: str | pathlib.Path, start: int, frames: int) -> np.ndarray:
    """Read [2, frames] from a 44.1 kHz file, zero-padding out of range. Fine for lossless files; MP3 must pass seek_is_exact first."""
    out = np.zeros((2, frames), dtype=np.float32)
    with sf.SoundFile(str(path)) as f:
        if f.samplerate != SAMPLE_RATE:
            raise ValueError(f"{path}: sample rate {f.samplerate}, need {SAMPLE_RATE}")
        total = f.frames
        s = max(0, start)
        e = min(total, start + frames)
        if e > s:
            f.seek(s)
            data = f.read(e - s, dtype="float32", always_2d=True)
            out[:, s - start:s - start + data.shape[0]] = _to_stereo(data)
    return out


def num_frames(path: str | pathlib.Path) -> int:
    with sf.SoundFile(str(path)) as f:
        return f.frames


def write_flac(path: str | pathlib.Path, x: np.ndarray, subtype: str = "PCM_16") -> None:
    """Write [2, N] float32 as FLAC. Writes a temp file and renames it, so an interruption never leaves half a file."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    sf.write(str(tmp), np.clip(x.T, -1.0, 1.0), SAMPLE_RATE, format="FLAC", subtype=subtype)
    tmp.replace(path)


def block_rms_db(x: np.ndarray, block: int = SAMPLE_RATE, floor_db: float = -99.0) -> list[int]:
    """Loudness per second (dB, rounded). Training sampling uses it to pick segments with vocals."""
    n = x.shape[-1] // block
    if n == 0:
        return []
    p = np.square(x[..., : n * block].astype(np.float64)).reshape(x.shape[0], n, block).mean(axis=(0, 2))
    db = 10.0 * np.log10(np.maximum(p, 10.0 ** (floor_db / 10.0)))
    return [int(round(v)) for v in db]
