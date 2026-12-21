"""Per-window pre/post-processing and whole-song overlap-add inference.

Deployment follows exactly this: take a block of samples -> normalize by loudness -> STFT -> model -> iSTFT -> restore loudness -> crossfade windows.
Training also goes through `forward_wave`, so training, evaluation and deployment see the same input distribution.
"""

from __future__ import annotations

from typing import Callable

import torch

from .config import ModelConfig
from .stft import chunk_samples, istft_ri, stft_ri

TARGET_RMS = 0.1      # target loudness after normalization (about -20 dBFS)
RMS_FLOOR = 1e-3      # segments below -60 dBFS are not amplified further, so the noise floor is not blown up into "music"


def chunk_gain(wave: torch.Tensor) -> torch.Tensor:
    """[B, C, N] -> [B, 1, 1]. One gain per window, computed outside the model (a sum of squares inside the graph may overflow in FP16)."""
    rms = wave.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
    return TARGET_RMS / rms.clamp_min(RMS_FLOOR)


def forward_wave(model: torch.nn.Module, wave: torch.Tensor, cfg: ModelConfig, amp: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """[B, 2, N] (N = samples in one window) -> (vocal waveform in the normalized domain, gain). Divide by the gain for vocals at the original loudness."""
    n = wave.shape[-1]
    g = chunk_gain(wave)
    spec = stft_ri(wave * g, cfg.n_fft, cfg.hop, cfg.n_bins)
    with torch.autocast(wave.device.type, dtype=torch.float16, enabled=amp and wave.device.type == "cuda"):
        est = model(spec)
    return istft_ri(est.float(), n, cfg.n_fft, cfg.hop), g


def overlap_add(fn: Callable[[torch.Tensor], torch.Tensor], wave: torch.Tensor, chunk: int, step: int, batch: int = 4) -> torch.Tensor:
    """Chunked inference with crossfades over a whole [C, N] signal. fn: [B, C, chunk] -> [B, C, chunk].

    Adjacent chunks are linearly crossfaded in the overlap; the start of the first chunk and the end of the last are not faded.
    """
    c, n = wave.shape
    if n <= chunk:
        x = torch.nn.functional.pad(wave, (0, chunk - n))
        return fn(x[None])[0, :, :n]
    fade = chunk - step
    if not 0 <= fade <= chunk // 2:
        raise ValueError("step must be within [chunk/2, chunk]")
    starts = list(range(0, n - chunk, step)) + [n - chunk]
    ramp = torch.linspace(0.0, 1.0, fade + 2, device=wave.device)[1:-1]
    out = torch.zeros_like(wave)
    weight = torch.zeros(n, device=wave.device)
    for i in range(0, len(starts), batch):
        group = starts[i:i + batch]
        y = fn(torch.stack([wave[:, s:s + chunk] for s in group]))
        for j, s in enumerate(group):
            w = torch.ones(chunk, device=wave.device)
            if fade > 0 and s > 0:
                w[:fade] = ramp
            if fade > 0 and s + chunk < n:
                w[-fade:] = ramp.flip(0)
            out[:, s:s + chunk] += y[j] * w
            weight[s:s + chunk] += w
    return out / weight.clamp_min(1e-8)


@torch.inference_mode()
def separate_track(model: torch.nn.Module, wave: torch.Tensor, cfg: ModelConfig, overlap: float = 0.5, batch: int = 4, amp: bool = False) -> torch.Tensor:
    """Whole-song vocal separation. wave: [2, N], returns vocals [2, N]; accompaniment = wave - vocals."""
    chunk = chunk_samples(cfg.frames, cfg.hop)
    step = int(round(chunk * (1.0 - overlap)))

    def fn(x: torch.Tensor) -> torch.Tensor:
        y, g = forward_wave(model, x, cfg, amp)
        return y / g

    return overlap_add(fn, wave, chunk, step, batch)
