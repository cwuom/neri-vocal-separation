"""Vocal separation model: band-split U-Net with a RoPE Transformer bottleneck.

Input:  [B, 4, F, T]  stereo complex spectrum, channel order (left real, right real, left imag, right imag), loudness-normalized outside the graph
Output: [B, 4, F, T]  complex spectrum of the vocals (apply_mask=True) or a complex mask (apply_mask=False)

For easy deployment the whole graph uses only tensors of up to 4 dimensions, plus convolution, linear, matmul, Softmax and elementwise ops.
STFT / iSTFT are not in the graph.
"""

from __future__ import annotations

import math
from typing import List, Sequence

import torch
import torch.nn as nn

from .bands import BandGroup, make_band_groups, num_bands
from .config import ModelConfig


def make_act(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "hardswish":
        return nn.Hardswish()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(name)


def make_norm2d(name: str, dim: int) -> nn.Module:
    if name == "bn":
        return nn.BatchNorm2d(dim)
    if name == "gn":
        return nn.GroupNorm(1, dim)
    raise ValueError(name)


class _MeanLast(nn.Module):
    """Mean over the last dimension, written as a linear layer that multiplies by a constant row vector.

    The XNNPACK backend only takes mean over spatial dimensions; x.mean(-1) would be left outside the backend and split the graph.
    As a fully connected layer it is taken over whole, and is mathematically identical.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("w", torch.full((1, dim), 1.0 / dim), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.w)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
        self.mean = _MeanLast(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(self.mean(x * x) + self.eps) * self.weight


class ManualLayerNorm(nn.Module):
    """Mathematically equal to nn.LayerNorm, same parameter names, but split into basic ops so backends that only know basic ops can take all of it."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps
        self.mean = _MeanLast(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d = x - self.mean(x)
        return d * torch.rsqrt(self.mean(d * d) + self.eps) * self.weight + self.bias


def make_norm_last(name: str, dim: int) -> nn.Module:
    if name == "ln":
        return nn.LayerNorm(dim)
    if name == "ln_manual":
        return ManualLayerNorm(dim)
    if name == "rms":
        return RMSNorm(dim)
    raise ValueError(name)


class BandSplit(nn.Module):
    """[B, Cin, F, T] -> [B, C, K, T]. Each band has its own linear map."""

    def __init__(self, groups: Sequence[BandGroup], in_ch: int, dim: int):
        super().__init__()
        self.groups = list(groups)
        self.in_ch = in_ch
        self.dim = dim
        self.proj = nn.ModuleList(
            nn.Conv2d(g.count * in_ch * g.width, g.count * dim, 1, groups=g.count) for g in self.groups
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, t = x.shape
        outs: List[torch.Tensor] = []
        for g, proj in zip(self.groups, self.proj):
            y = x[:, :, g.start:g.end, :]
            # [B, Cin, n*w, T] -> [B, n, Cin, w*T] -> [B, n*Cin*w, 1, T]
            y = y.reshape(b, c, g.count, g.width * t).permute(0, 2, 1, 3)
            y = y.reshape(b, g.count * c * g.width, 1, t)
            y = proj(y).reshape(b, g.count, self.dim, t)
            outs.append(y)
        return torch.cat(outs, dim=1).permute(0, 2, 1, 3)


class MaskHead(nn.Module):
    """[B, C, K, T] -> [B, Cout, F, T]. Each band uses its own two-layer perceptron to map back to bins."""

    def __init__(self, groups: Sequence[BandGroup], dim: int, out_ch: int, cfg: ModelConfig):
        super().__init__()
        self.groups = list(groups)
        self.dim = dim
        self.out_ch = out_ch
        self.fc1 = nn.ModuleList()
        self.fc2 = nn.ModuleList()
        for g in self.groups:
            hidden = max(cfg.mask_hidden_min, min(cfg.mask_hidden_max, cfg.mask_hidden_mult * g.width))
            self.fc1.append(nn.Conv2d(g.count * dim, g.count * hidden, 1, groups=g.count))
            self.fc2.append(nn.Conv2d(g.count * hidden, g.count * out_ch * g.width, 1, groups=g.count))
        self.act = make_act(cfg.act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, t = x.shape
        x = x.permute(0, 2, 1, 3)   # [B, K, C, T]
        outs: List[torch.Tensor] = []
        k0 = 0
        for g, fc1, fc2 in zip(self.groups, self.fc1, self.fc2):
            y = x[:, k0:k0 + g.count].reshape(b, g.count * c, 1, t)
            y = fc2(self.act(fc1(y)))
            # [B, n*Cout*w, 1, T] -> [B, n, Cout, w*T] -> [B, Cout, n*w, T]
            y = y.reshape(b, g.count, self.out_ch, g.width * t).permute(0, 2, 1, 3)
            outs.append(y.reshape(b, self.out_ch, g.count * g.width, t))
            k0 += g.count
        return torch.cat(outs, dim=2)


class ConvBlock(nn.Module):
    """Residual block: depthwise convolution + normalization + two 1x1 convolutions."""

    def __init__(self, dim: int, cfg: ModelConfig):
        super().__init__()
        kh, kw = cfg.conv_kernel
        self.dw = nn.Conv2d(dim, dim, (kh, kw), padding=(kh // 2, kw // 2), groups=dim, bias=cfg.conv_norm != "bn")
        self.norm = make_norm2d(cfg.conv_norm, dim)
        self.pw1 = nn.Conv2d(dim, dim * cfg.conv_expand, 1)
        self.act = make_act(cfg.act)
        self.pw2 = nn.Conv2d(dim * cfg.conv_expand, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw2(self.act(self.pw1(self.norm(self.dw(x)))))


def rope_tables(length: int, dim_head: int) -> tuple[torch.Tensor, torch.Tensor]:
    half = dim_head // 2
    freq = 1.0 / (10000 ** (torch.arange(half, dtype=torch.float32) / half))
    ang = torch.arange(length, dtype=torch.float32)[:, None] * freq[None, :]
    return ang.cos(), ang.sin()


class Attention(nn.Module):
    """Multi-head self-attention with rotary position embedding, input [N, L, C]."""

    fast = False   # turned on by set_fast_attention during training; kept off for export so the graph has only basic ops

    def __init__(self, dim: int, heads: int, max_len: int):
        super().__init__()
        if dim % heads != 0 or (dim // heads) % 2 != 0:
            raise ValueError(f"dim={dim} heads={heads} does not give an even dimension per head")
        self.heads = heads
        self.dim_head = dim // heads
        self.scale = 1.0 / math.sqrt(self.dim_head)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.out = nn.Linear(dim, dim)
        cos, sin = rope_tables(max_len, self.dim_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _split(self, x: torch.Tensor, n: int, length: int) -> torch.Tensor:
        # [N, L, C] -> [N*h, L, dh]. Stays 3-D so bmm can be used below and export adds no broadcast nodes
        x = x.reshape(n, length, self.heads, self.dim_head).permute(0, 2, 1, 3)
        return x.reshape(n * self.heads, length, self.dim_head)

    def _rotate(self, x: torch.Tensor, length: int) -> torch.Tensor:
        half = self.dim_head // 2
        x1, x2 = x[..., :half], x[..., half:]
        cos, sin = self.cos[:length], self.sin[:length]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def _forward_fast(self, x: torch.Tensor) -> torch.Tensor:
        # for training: mathematically the same as the code below, using PyTorch's built-in attention; less GPU memory and faster
        n, length, c = x.shape
        shape = (n, length, self.heads, self.dim_head)
        q = self._rotate(self.q(x).reshape(shape).transpose(1, 2), length)
        k = self._rotate(self.k(x).reshape(shape).transpose(1, 2), length)
        v = self.v(x).reshape(shape).transpose(1, 2)
        y = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(n, length, c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fast:
            return self._forward_fast(x)
        n, length, c = x.shape
        q = self._rotate(self._split(self.q(x), n, length), length)
        k = self._rotate(self._split(self.k(x), n, length), length)
        v = self._split(self.v(x), n, length)
        attn = torch.softmax(torch.bmm(q, k.transpose(1, 2)) * self.scale, dim=-1)
        y = torch.bmm(attn, v).reshape(n, self.heads, length, self.dim_head)
        return self.out(y.permute(0, 2, 1, 3).reshape(n, length, c))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, max_len: int, cfg: ModelConfig):
        super().__init__()
        self.norm1 = make_norm_last(cfg.attn_norm, dim)
        self.attn = Attention(dim, cfg.heads, max_len)
        self.norm2 = make_norm_last(cfg.attn_norm, dim)
        self.fc1 = nn.Linear(dim, dim * cfg.ffn_mult)
        self.act = make_act(cfg.act)
        self.fc2 = nn.Linear(dim * cfg.ffn_mult, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class DualPathLayer(nn.Module):
    """Attention along time first, then along bands. Input and output are [B, K, T, C]."""

    def __init__(self, dim: int, bands: int, frames: int, cfg: ModelConfig):
        super().__init__()
        self.time = TransformerBlock(dim, frames, cfg)
        self.band = TransformerBlock(dim, bands, cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, k, t, c = x.shape
        x = self.time(x.reshape(b * k, t, c)).reshape(b, k, t, c)
        x = x.permute(0, 2, 1, 3)
        x = self.band(x.reshape(b * t, k, c)).reshape(b, t, k, c)
        return x.permute(0, 2, 1, 3)


class BandSplitUNet(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        groups = make_band_groups(cfg.band_spec, cfg.n_bins)
        k = num_bands(groups)
        c1, c2, c3 = cfg.dims
        (sk1, st1), (sk2, st2) = cfg.down
        if k % (sk1 * sk2) != 0 or cfg.frames % (st1 * st2) != 0:
            raise ValueError(f"band count {k} or frame count {cfg.frames} is not divisible by the downsampling stride")
        self.bands = k
        self.bottleneck_bands = k // (sk1 * sk2)
        self.bottleneck_frames = cfg.frames // (st1 * st2)

        self.split = BandSplit(groups, cfg.in_channels, c1)
        self.enc1 = nn.Sequential(*[ConvBlock(c1, cfg) for _ in range(cfg.enc_blocks[0])])
        self.down1 = nn.Conv2d(c1, c2, (sk1, st1), stride=(sk1, st1))
        self.enc2 = nn.Sequential(*[ConvBlock(c2, cfg) for _ in range(cfg.enc_blocks[1])])
        self.down2 = nn.Conv2d(c2, c3, (sk2, st2), stride=(sk2, st2))
        self.norm_in = make_norm_last(cfg.attn_norm, c3) if cfg.bottleneck_norm else nn.Identity()
        self.dual = nn.ModuleList(
            DualPathLayer(c3, self.bottleneck_bands, self.bottleneck_frames, cfg) for _ in range(cfg.n_dual)
        )
        self.up2 = nn.ConvTranspose2d(c3, c2, (sk2, st2), stride=(sk2, st2))
        self.fuse2 = nn.Conv2d(c2 * 2, c2, 1)
        self.dec2 = nn.Sequential(*[ConvBlock(c2, cfg) for _ in range(cfg.dec_blocks[1])])
        self.up1 = nn.ConvTranspose2d(c2, c1, (sk1, st1), stride=(sk1, st1))
        self.fuse1 = nn.Conv2d(c1 * 2, c1, 1)
        self.dec1 = nn.Sequential(*[ConvBlock(c1, cfg) for _ in range(cfg.dec_blocks[0])])
        self.mask = MaskHead(groups, c1, cfg.in_channels, cfg)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(self.split(spec))
        e2 = self.enc2(self.down1(e1))
        z = self.norm_in(self.down2(e2).permute(0, 2, 3, 1))      # [B, K', T', C]
        for layer in self.dual:
            z = layer(z)
        z = z.permute(0, 3, 1, 2)
        d2 = self.dec2(self.fuse2(torch.cat([self.up2(z), e2], dim=1)))
        d1 = self.dec1(self.fuse1(torch.cat([self.up1(d2), e1], dim=1)))
        m = self.mask(d1)
        if not self.cfg.apply_mask:
            return m
        ch = self.cfg.audio_channels
        xr, xi = spec[:, :ch], spec[:, ch:]
        mr, mi = m[:, :ch], m[:, ch:]
        return torch.cat([mr * xr - mi * xi, mr * xi + mi * xr], dim=1)


def build_model(cfg: ModelConfig) -> BandSplitUNet:
    return BandSplitUNet(cfg)


def set_fast_attention(model: nn.Module, on: bool = True) -> None:
    """Switch the attention implementation (affects only speed, not weights or results). Turn it off before export."""
    for m in model.modules():
        if isinstance(m, Attention):
            m.fast = on


def example_input(cfg: ModelConfig, batch: int = 1, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, cfg.in_channels, cfg.n_bins, cfg.frames, generator=g)
