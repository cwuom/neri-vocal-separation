"""Further tidying of the deployment form: mathematically equivalent, only removes repeated work.

Profiling on the phone (experiment E21, docs/experiments.md) showed that 8-bit multiplication itself takes only about 20% of the time; more goes into
"quantizing and repacking the input" before each linear layer and into memory copies. The corresponding changes:

- q, k and v in attention share one input, so they become one linear layer and the input is packed only once;
- the final scale factor of a normalization is folded into the next linear layer's weights, saving one elementwise multiply.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pooled import Attn, Block, FeedForward, Norm, PooledDeploy, _linear, join


class UnitNorm(nn.Module):
    """x / rms(x); the factor is already folded into the following linear layer"""

    def __init__(self, src: Norm):
        super().__init__()
        self.register_buffer("w", src.w.clone())
        self.eps = src.eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(F.linear(x * x, self.w) + self.eps)


def scaled(linear: nn.Linear, g: torch.Tensor) -> nn.Linear:
    return _linear(linear.weight.detach() * g[None], None if linear.bias is None else linear.bias.detach())


class FastAttn(nn.Module):
    def __init__(self, src: Attn, fold_gain: bool = True):
        super().__init__()
        self.h, self.dh, self.local, self.slab = src.h, src.dh, src.local, src.slab
        w = torch.cat([p.weight.detach() for p in (src.q, src.k, src.v)])
        self.norm, self.gate = src.norm, src.gate
        if fold_gain and src.norm.pre == 1.0:
            self.norm, w, self.gate = UnitNorm(src.norm), w * src.norm.g[None], scaled(src.gate, src.norm.g)
        self.qkv, self.out = _linear(w, None), src.out
        self.register_buffer("cos", src.cos)
        self.register_buffer("sin", src.sin)
        if src.local:
            self.register_buffer("mask", src.mask)

    _rot, _wide, _attend = Attn._rot, Attn._wide, Attn._attend

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, t, _ = x.shape
        h, d = self.h, self.h * self.dh
        x = self.norm(x)
        # reshape the whole thing to [n, 3h, t, dh] first, then slice: each piece is contiguous, one copy fewer than splitting the last dim and transposing each
        z = self.qkv(x).reshape(n, t, 3 * h, self.dh).permute(0, 2, 1, 3)
        qk = self._rot(z[:, : 2 * h])
        q, k, v = qk[:, :h], qk[:, h:], z[:, 2 * h:]
        if self.slab and self.slab < n:
            s = self.slab
            y = join([self._attend(q[i:i + s], k[i:i + s], v[i:i + s], min(s, n - i), t) for i in range(0, n, s)], 0)
        else:
            y = self._attend(q, k, v, n, t)
        g = torch.sigmoid(self.gate(x)).reshape(n, t, h, 1)
        return self.out((y.permute(0, 2, 1, 3) * g).reshape(n, t, d))


def speed_up(m: PooledDeploy, fuse: bool = True, fold_gain: bool = True) -> PooledDeploy:
    """Rewrite all attention and feed-forward layers in place"""
    for block in (*m.early, *m.mid_t, *m.mid_b, *m.late_t, *m.late_b):
        assert isinstance(block, Block)
        if fuse:
            block.attn = FastAttn(block.attn, fold_gain)
        ff: FeedForward = block.ff
        if fold_gain and ff.norm.pre == 1.0:
            ff.a, ff.norm = scaled(ff.a, ff.norm.g), UnitNorm(ff.norm)
    return m
