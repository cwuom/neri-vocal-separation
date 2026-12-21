"""STFT / iSTFT for training and offline checks. In deployment this is done in native code and is not part of the exported model.

Spectrum channel order follows the model's convention: (real parts of all channels..., imaginary parts of all channels...).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def chunk_samples(frames: int, hop: int) -> int:
    """Number of samples needed to get frames frames from a center=True STFT."""
    return (frames - 1) * hop


def stft_ri(wave: torch.Tensor, n_fft: int = 4096, hop: int = 1024, n_bins: int = 2048) -> torch.Tensor:
    """[B, C, N] -> [B, 2C, n_bins, T]"""
    b, c, n = wave.shape
    win = torch.hann_window(n_fft, device=wave.device, dtype=wave.dtype)
    z = torch.stft(wave.reshape(b * c, n), n_fft, hop, window=win, center=True, return_complex=True)
    z = z[:, :n_bins].reshape(b, c, n_bins, -1)
    return torch.cat([z.real, z.imag], dim=1)


def istft_ri(spec: torch.Tensor, length: int, n_fft: int = 4096, hop: int = 1024) -> torch.Tensor:
    """[B, 2C, n_bins, T] -> [B, C, length]"""
    b, c2, f, t = spec.shape
    c = c2 // 2
    z = torch.complex(spec[:, :c], spec[:, c:]).reshape(b * c, f, t)
    z = F.pad(z, (0, 0, 0, n_fft // 2 + 1 - f))
    win = torch.hann_window(n_fft, device=spec.device, dtype=spec.dtype)
    w = torch.istft(z, n_fft, hop, window=win, center=True, length=length)
    return w.reshape(b, c, length)
