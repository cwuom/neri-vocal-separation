"""Model configuration and tiers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Tuple

SAMPLE_RATE = 44100


@dataclass(frozen=True)
class ModelConfig:
    name: str
    # --- Front end (the STFT runs outside the model; only shapes are described here) ---
    n_fft: int = 4096
    hop: int = 1024
    n_bins: int = 2048            # the Nyquist bin is dropped
    audio_channels: int = 2
    frames: int = 256             # frames per window: 256 frames = 5.94 s
    # (end bin, band width). With n_fft=4096 each bin is 10.77 Hz
    band_spec: Tuple[Tuple[int, int], ...] = (
        (96, 4), (224, 8), (480, 16), (992, 32), (1504, 64), (2048, 136),
    )
    # --- Backbone ---
    dims: Tuple[int, int, int] = (64, 128, 192)      # channels of stage 1, stage 2 and the bottleneck
    enc_blocks: Tuple[int, int] = (2, 2)
    dec_blocks: Tuple[int, int] = (2, 2)
    conv_expand: int = 3
    conv_kernel: Tuple[int, int] = (3, 3)            # (band direction, time direction)
    # strides of the two downsamplings (band, time)
    down: Tuple[Tuple[int, int], Tuple[int, int]] = ((2, 2), (1, 1))
    n_dual: int = 5               # number of "time attention + band attention" layers in the bottleneck
    heads: int = 4
    ffn_mult: int = 3
    # --- Output head ---
    mask_hidden_mult: int = 4     # hidden width = clamp(mult * band width, min, max)
    mask_hidden_min: int = 64
    mask_hidden_max: int = 192
    # --- Switches that affect deployment ---
    conv_norm: str = "bn"         # bn | gn
    attn_norm: str = "ln"         # ln | ln_manual | rms
    # Normalize before the attention layers. Conv feature amplitude grows during training; on tier L, without it they
    # drown out the attention layer's output (experiment E17, docs/experiments.md)
    bottleneck_norm: bool = False
    act: str = "gelu"             # gelu | hardswish | relu
    apply_mask: bool = True       # True: the complex mask multiply is done in the graph, which outputs the vocal spectrum directly

    @property
    def in_channels(self) -> int:
        return self.audio_channels * 2    # real and imaginary parts

    @property
    def window_seconds(self) -> float:
        return self.frames * self.hop / SAMPLE_RATE

    def with_(self, **kw) -> "ModelConfig":
        return replace(self, **kw)


# Three tiers. For compute cost see E1 in docs/experiments.md.
TIERS: Dict[str, ModelConfig] = {
    # Battery-saver tier: attention at 1/2 band x 1/4 time resolution
    "S": ModelConfig(
        name="S", dims=(48, 96, 128), enc_blocks=(2, 2), dec_blocks=(1, 1), conv_expand=2,
        down=((2, 2), (1, 2)), n_dual=4, heads=4, ffn_mult=2,
    ),
    # Standard tier: attention at 1/2 band x 1/2 time resolution
    "M": ModelConfig(name="M"),
    # High-quality tier: for flagship phones and desktops
    "L": ModelConfig(
        name="L", dims=(96, 192, 256), enc_blocks=(2, 3), dec_blocks=(2, 2), conv_expand=3,
        down=((2, 2), (1, 1)), n_dual=8, heads=8, ffn_mult=4,
    ),
}


def get_config(name: str) -> ModelConfig:
    if name not in TIERS:
        raise KeyError(f"unknown tier {name}, choose from: {', '.join(TIERS)}")
    return TIERS[name]
