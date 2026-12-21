"""Generate reference data (a C++ header fragment) for the host tests of the Android native STFT/iSTFT.

Signal and spectrum come from the same linear congruential generator; the C++ test rebuilds the inputs with the same formula,
so the repository only keeps a few sampled points and the overall sum of squares.

Usage:
  python android/stft/tests/golden.py > android/stft/tests/neri_vocalsep_golden.inc
"""

from __future__ import annotations

import pathlib


import numpy as np
import torch

from nvs.config import TIERS
from nvs.infer import chunk_gain
from nvs.stft import chunk_samples, istft_ri, stft_ri

SIGNAL_SEED = 12345
SPECTRUM_SEED = 777
SIGNAL_SCALE = np.float32(0.25)
SPECTRUM_SCALE = np.float32(0.05)


def lcg(count: int, seed: int, scale: np.float32) -> np.ndarray:
    out = np.empty(count, dtype=np.float32)
    s = seed
    for i in range(count):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = np.float32(int((s >> 9) % 2001) - 1000) / np.float32(1000.0) * scale
    return out


def main() -> None:
    cfg = TIERS["M"]
    n = chunk_samples(cfg.frames, cfg.hop)
    interleaved = lcg(n * 2, SIGNAL_SEED, SIGNAL_SCALE)
    wave = torch.from_numpy(interleaved.reshape(n, 2).T.copy())[None]          # [1, 2, N]
    gain = chunk_gain(wave)
    spec = stft_ri(wave * gain, cfg.n_fft, cfg.hop, cfg.n_bins)[0].double()     # [4, bins, frames]

    flat = lcg(4 * cfg.n_bins * cfg.frames, SPECTRUM_SEED, SPECTRUM_SCALE)
    given = torch.from_numpy(flat.reshape(1, 4, cfg.n_bins, cfg.frames))
    synth = istft_ri(given, n, cfg.n_fft, cfg.hop)[0].double()                  # [2, N]

    round_trip = istft_ri(stft_ri(wave, cfg.n_fft, cfg.hop, cfg.n_bins), n, cfg.n_fft, cfg.hop)[0].double()

    frames = [0, 1, 2, 3, 128, 252, 253, 254, 255]
    bins = [0, 1, 2, 100, 1023, 2046, 2047]
    samples = [0, 1, 2, 1023, 1024, 2047, 2048, 4095, 4096, 130560, n - 4097, n - 2049, n - 2, n - 1]

    print("// Generated with PyTorch torch.stft / torch.istft (n_fft 4096, hop 1024, periodic Hann window, center=True)")
    print("// For the input signal and spectrum formula see fillLcg in neri_vocalsep_test.cpp")
    print(f"constexpr uint32_t kSignalSeed = {SIGNAL_SEED}u;")
    print(f"constexpr uint32_t kSpectrumSeed = {SPECTRUM_SEED}u;")
    print(f"constexpr float kSignalScale = {float(SIGNAL_SCALE)!r}f;")
    print(f"constexpr float kSpectrumScale = {float(SPECTRUM_SCALE)!r}f;")
    print(f"constexpr float kGoldenGain = {float(gain.reshape(-1)[0])!r}f;")
    print(f"constexpr double kGoldenAnalysisSquares = {float(spec.pow(2).sum())!r};")
    print(f"constexpr double kGoldenSynthesisSquares = {float(synth.pow(2).sum())!r};")
    print(f"constexpr double kGoldenRoundTripSquares = {float(round_trip.pow(2).sum())!r};")
    print("struct GoldenSpectrumPoint { int plane; int bin; int frame; float value; };")
    print("constexpr GoldenSpectrumPoint kGoldenAnalysis[] = {")
    for plane in range(4):
        for b in bins:
            for t in frames:
                print(f"    {{{plane}, {b}, {t}, {float(spec[plane, b, t])!r}f}},")
    print("};")
    print("struct GoldenWavePoint { int channel; int index; float value; };")
    print("constexpr GoldenWavePoint kGoldenSynthesis[] = {")
    for c in range(2):
        for i in samples:
            print(f"    {{{c}, {i}, {float(synth[c, i])!r}f}},")
    print("};")
    print("constexpr GoldenWavePoint kGoldenRoundTrip[] = {")
    for c in range(2):
        for i in samples:
            print(f"    {{{c}, {i}, {float(round_trip[c, i])!r}f}},")
    print("};")


if __name__ == "__main__":
    main()
