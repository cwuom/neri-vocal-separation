"""Turn studio dry vocals into something close to the vocals in a released song (experiment E33, docs/experiments.md). numpy only, run live in loader workers.

Order: compression -> EQ, reverb, echo (combined into one impulse response, one convolution) -> doubling. Reverb and echo count as part of the vocals,
matching the MUSDB vocal stem. Every step is random and may also be skipped.
"""

from __future__ import annotations

import numpy as np

SR = 44100
FLOOR = 1e-9


def _level_db(x: np.ndarray, hop: int) -> np.ndarray:
    """Loudness every hop samples. x: [C, N]"""
    n = x.shape[-1] // hop
    return 10.0 * np.log10(np.square(x[..., : n * hop].reshape(*x.shape[:-1], n, hop)).mean(axis=(0, -1)) + FLOOR)


def squeeze_gain(x: np.ndarray, over_db: float, ratio: float, attack_ms: float = 8.0, release_ms: float = 120.0) -> np.ndarray:
    """Compressor gain at each sample [N]. Threshold = loudness of the loud parts - over_db.

    Returns the gain, not the compressed audio: master-bus compression applies one curve to vocals and backing, so applying it to each keeps the target exact.
    """
    hop = SR // 200                                        # 5 ms
    level = _level_db(x, hop)
    if len(level) < 4 or level.max() < -70:
        return np.ones(x.shape[-1], np.float32)
    cut = np.maximum(level - (np.percentile(level, 90) - over_db), 0.0) * (1.0 / ratio - 1.0)
    up, down = np.exp(-5.0 / attack_ms), np.exp(-5.0 / release_ms)
    g, out = 0.0, np.empty_like(cut)
    for k, c in enumerate(cut):
        a = up if c < g else down
        g = a * g + (1.0 - a) * c
        out[k] = g
    t = (np.arange(len(out)) + 0.5) * hop
    return (10.0 ** (np.interp(np.arange(x.shape[-1]), t, out) / 20.0)).astype(np.float32)


def _curve(rng: np.random.Generator, f: np.ndarray) -> np.ndarray:
    """Random EQ magnitude curve: low cut, one to three broad peaks, high shelf (mostly a boost: more sibilance, exactly what needs practice)"""
    db = -12.0 * np.log2(np.maximum(rng.uniform(60, 180) / np.maximum(f, 1.0), 1.0)).clip(0, 4)
    for _ in range(int(rng.integers(1, 4))):
        db = db + rng.uniform(-5, 5) * np.exp(-0.5 * ((np.log2(np.maximum(f, 1.0)) - np.log2(rng.uniform(150, 8000))) / rng.uniform(0.3, 1.0)) ** 2)
    return 10.0 ** ((db + rng.uniform(-4, 7) / (1.0 + (rng.uniform(4000, 9000) / np.maximum(f, 1.0)) ** 2)) / 20.0)


def _room(rng: np.random.Generator) -> np.ndarray:
    """Stereo reverb impulse response [2, L], energy normalized to 1. Highs decay faster than lows"""
    rt = float(np.exp(rng.uniform(np.log(0.25), np.log(3.0))))
    n = int(min(rt * 1.1, 2.8) * SR)
    t = np.arange(n) / SR
    z = np.fft.rfft(rng.standard_normal((2, n)), axis=1)
    f = np.fft.rfftfreq(n, 1 / SR)
    low = 1.0 / (1.0 + (f / rng.uniform(2000, 6000)) ** 4)
    z *= 1.0 / (1.0 + (rng.uniform(120, 350) / np.maximum(f, 1.0)) ** 4)
    r = np.fft.irfft(z * low, n, axis=1) * np.exp(-6.9 * t / rt) + np.fft.irfft(z * (1 - low), n, axis=1) * np.exp(-6.9 * t / (rt * rng.uniform(0.3, 0.9)))
    early = int(0.05 * SR)
    for _ in range(int(rng.integers(0, 9))):
        r[int(rng.integers(2)), int(rng.integers(200, early))] += rng.choice((-1, 1)) * rng.uniform(1, 6) * np.abs(r[:, :early]).mean()
    mid = r.mean(0, keepdims=True)
    r = mid + (r - mid) * rng.uniform(0.3, 1.0)              # stereo width
    pre = int(rng.uniform(0, 0.06) * SR)
    r = np.concatenate([np.zeros((2, pre)), r], axis=1)
    return r / np.sqrt(np.square(r).sum() / 2 + FLOOR)


def _drift(rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    """Approximates singing the same line again: 8 to 35 ms late, with pitch and timing drifting slowly"""
    n = len(x)
    knots = np.linspace(0, n, 9)
    late = np.interp(np.arange(n), knots, rng.uniform(0.008, 0.035, 9) * SR)
    return np.interp(np.arange(n) - late, np.arange(n), x, left=0.0)


def produce(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Mono dry vocals [N] -> stereo vocals [2, N], same loudness as the input"""
    n = len(x)
    loud = float(np.sqrt(np.square(x).mean()))
    if loud < 1e-5:
        return np.zeros((2, n), np.float32)
    x = x.astype(np.float64)
    if rng.random() < 0.8:
        x = x * squeeze_gain(x[None], rng.uniform(4, 16), rng.uniform(1.5, 5), rng.uniform(3, 15), rng.uniform(50, 250))
    tail = int(2.9 * SR)
    size = 1 << int(np.ceil(np.log2(n + tail)))
    ir = np.zeros((2, tail))
    ir[:, 0] = 1.0
    if rng.random() < 0.9:
        r = _room(rng)[:, :tail]
        ir[:, : r.shape[1]] += r * 10.0 ** (rng.uniform(-26, -5) / 20.0)
    if rng.random() < 0.25:
        gap, fb, g = rng.uniform(0.11, 0.5), rng.uniform(0.2, 0.55), 10.0 ** (rng.uniform(-26, -10) / 20.0)
        for k in range(1, 6):
            at = int(gap * k * SR)
            if at + 16 < tail:
                w = np.hanning(int(rng.integers(6, 16)))      # echoes are usually darker
                ir[k % 2 if rng.random() < 0.5 else slice(None), at:at + len(w)] += g * fb ** (k - 1) * w / w.sum()
    h = np.fft.rfft(ir, size, axis=1)
    if rng.random() < 0.9:
        h *= _curve(rng, np.fft.rfftfreq(size, 1 / SR))
    y = np.fft.irfft(np.fft.rfft(x, size)[None] * h, size, axis=1)[:, :n]
    if rng.random() < 0.2:
        for side in (0, 1):
            y[side] += _drift(rng, y[side]) * 10.0 ** (rng.uniform(-14, -3) / 20.0)
    if rng.random() < 0.2:
        y *= (10.0 ** (np.array([[1.0], [-1.0]]) * rng.uniform(-3, 3) / 20.0))
    return (y * loud / np.sqrt(np.square(y).mean() + FLOOR)).astype(np.float32)


def active_rms(x: np.ndarray) -> float:
    """RMS of the loud parts (pauses removed), used to set the vocal-to-backing ratio"""
    db = _level_db(x, SR // 10)
    top = db[db > db.max() - 25]
    return float(10.0 ** (np.log10(np.mean(10.0 ** (top / 10.0)) + FLOOR) / 2.0))
