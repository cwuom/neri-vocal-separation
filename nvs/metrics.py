"""The community's usual "accompaniment cleanliness" metrics: bleedless / fullness (higher is better, max 100).

Definitions and default parameters follow utils/metrics.py of Music-Source-Separation-Training (MIT), so numbers compare directly with others':
4096-point FFT, hop 1024, 512 Slaney mel bins, magnitude converted to dB keeping an 80 dB dynamic range;
mean excess of p dB -> bleedless = 100 / (p + 1); mean deficit of q dB -> fullness = 100 / (q + 1).
Note that it is computed over the whole song, including parts without vocals, so it is not the same quantity as "bleed" in scripts/eval/songs.py.
"""

from __future__ import annotations

import functools

import torch


def _hz(m: torch.Tensor) -> torch.Tensor:
    f = m * (200.0 / 3)
    return torch.where(m >= 15.0, 1000.0 * torch.exp(0.06875177742094912 * (m - 15.0)), f)


@functools.lru_cache(maxsize=4)
def slaney_mel(sr: int, n_fft: int, n_mels: int) -> torch.Tensor:
    """Same as the defaults of librosa.filters.mel (Slaney scale, area normalized)"""
    top = 15.0 + torch.log(torch.tensor(sr / 2 / 1000.0, dtype=torch.float64)) / 0.06875177742094912
    edges = _hz(torch.linspace(0, float(top), n_mels + 2, dtype=torch.float64))
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1, dtype=torch.float64)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    tri = torch.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)).clamp_min(0)
    return (tri * 2.0 / (hi - lo)).float()


def bleed_full(ref: torch.Tensor, est: torch.Tensor, sr: int = 44100, n_fft: int = 4096, hop: int = 1024, n_mels: int = 512) -> tuple[float, float]:
    """ref / est: [channels, samples]. Returns (bleedless, fullness)"""
    win, mel = torch.hann_window(n_fft, device=ref.device), slaney_mel(sr, n_fft, n_mels).to(ref.device)

    def db(x: torch.Tensor) -> torch.Tensor:
        z = torch.stft(x.float(), n_fft, hop, window=win, return_complex=True, pad_mode="constant").abs()
        y = 20.0 * torch.log10(torch.matmul(mel, z).clamp_min(1e-10))
        return torch.maximum(y, y.amax() - 80.0)

    d = db(est) - db(ref)
    pos, neg = d[d > 0], d[d < 0]
    p = float(pos.mean()) if pos.numel() else 0.0
    q = float(-neg.mean()) if neg.numel() else 0.0
    return 100.0 / (p + 1.0), 100.0 / (q + 1.0)
