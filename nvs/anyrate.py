"""Run a model trained at 44.1 kHz directly on 48 kHz audio, without resampling (experiment E22, docs/experiments.md).

The model only knows that "bin k is k * 21.53 Hz and adjacent frames are 10 ms apart". For 48 kHz audio, scaling the FFT length and hop
by the same ratio keeps the physical meaning of bins and frames. Above 22.05 kHz, which the model cannot see, we assume there are no vocals.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def scaled(n_fft: int, hop: int, rate: int, n_fft_at: int = 0) -> tuple[int, int]:
    k = rate / 44100
    return n_fft_at or 2 * round(n_fft * k / 2), round(hop * k)


def encode(x: torch.Tensor, n_fft: int, hop: int, bins: int, ref_fft: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x: [B, 2, N] -> complex spectrum [B, 2, bins, T], magnitude rescaled to ref_fft by window length"""
    w = torch.hann_window(n_fft, device=x.device)
    b, c, n = x.shape
    z = torch.stft(x.reshape(b * c, n), n_fft, hop, window=w, return_complex=True)
    return z[:, :bins].reshape(b, c, bins, -1) * (ref_fft / n_fft)


def decode(z: torch.Tensor, n_fft: int, hop: int, ref_fft: int, length: int) -> torch.Tensor:
    w = torch.hann_window(n_fft, device=z.device)
    b, c, f, t = z.shape
    z = F.pad(torch.view_as_real(z.reshape(b * c, f, t)), (0, 0, 0, 0, 0, n_fft // 2 + 1 - f))
    y = torch.istft(torch.view_as_complex(z.contiguous()) * (n_fft / ref_fft), n_fft, hop, window=w, length=length)
    return y.reshape(b, c, length)


def run_pooled(model, x: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    """Pruned version (Ultra tier): x [B, 2, N] -> vocals [B, 2, N]"""
    z = encode(x, n_fft, hop, 1025, 2048)
    b, c, f, t = z.shape
    flat = z.permute(0, 2, 1, 3).reshape(b, f * c, t)                          # (f s)
    m = torch.view_as_complex(model.net_forward(torch.view_as_real(flat)).float().contiguous())[:, 0]
    idx = model.freq_indices.to(x.device)[None, :, None].expand(b, -1, t)
    total = torch.zeros_like(flat).scatter_add_(1, idx, m)
    share = model.num_bands_per_freq.to(x.device).repeat_interleave(c)[None, :, None].clamp(min=1e-8)
    out = (flat * total / share).reshape(b, f, c, t).permute(0, 2, 1, 3)
    return decode(out, n_fft, hop, 2048, x.shape[-1])
