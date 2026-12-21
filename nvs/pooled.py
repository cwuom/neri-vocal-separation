"""The pruned Mel-Band RoFormer, written for deployment.

Structure and weights come from musetric's PooledMelBandRoformer (code MIT, weights Apache-2.0); mathematically equivalent, but rewritten for phones:

- Input and output match our own model: [1, 4, 1024, T], channel order (left real, right real, left imag, right imag), the mask already applied to the output.
- In the original every layer adds the pooled change back to the full rate. Pooling averages and unpooling repeats, and the two commute, so here the
    "pooled part" and the "remaining detail" are kept separately: after the first two layers only half rate is needed, and the detail path's two linear maps merge into one.
- The ±32-frame local attention of the first two layers is computed in blocks of 64 frames, without building a T x T score matrix.
- Global attention is computed in batches of bands to limit peak memory.
- Rotary position embedding rearranges each head's dimensions into a front and a back half; the weights are permuted to match.
- Only tensors of up to 4 dimensions and ops that XNNPACK can take.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Norm(nn.Module):
    """x / rms(x) * gamma. Scaled down before squaring, so it does not overflow in half precision."""

    def __init__(self, gamma: torch.Tensor, eps: float = 1e-12, pre: float = 1.0):
        super().__init__()
        d = gamma.numel()
        self.register_buffer("g", gamma.detach().clone() * pre)
        self.register_buffer("w", torch.full((1, d), 1.0 / d))
        self.pre, self.eps = pre, eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x * self.pre if self.pre != 1.0 else x
        return x * torch.rsqrt(F.linear(y * y, self.w) + self.eps) * self.g


def join(xs: list[torch.Tensor], dim: int) -> torch.Tensor:
    """XNNPACK concatenates at most 5 tensors at once; more are concatenated in levels."""
    while len(xs) > 1:
        xs = [torch.cat(xs[i:i + 4], dim) if len(xs[i:i + 4]) > 1 else xs[i] for i in range(0, len(xs), 4)]
    return xs[0]


def twice(y: torch.Tensor) -> torch.Tensor:
    """Concatenate a tensor with itself along dim 1. XNNPACK rejects one tensor used as two inputs, so one copy is multiplied by 1."""
    return torch.cat([y, y * 1.0], 1)


def _linear(weight: torch.Tensor, bias: torch.Tensor | None) -> nn.Linear:
    m = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None)
    m.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
    if bias is not None:
        m.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
    return m


class Attn(nn.Module):
    """[N, L, D]. local > 0: only look local frames back and ahead; slab > 0: compute slab sequences at a time to bound the score matrix size."""

    def __init__(self, src, positions: torch.Tensor, local: int = 0, slab: int = 0, opt: dict | None = None):
        super().__init__()
        o = opt or {}
        h, dh = src.heads, src.to_qkv.weight.shape[0] // 3 // src.heads
        self.h, self.dh, self.local, self.slab = h, dh, local, slab
        self.norm = Norm(src.norm.gamma, **o)
        q, k, v = src.to_qkv.weight.detach().chunk(3)
        order = torch.cat([torch.arange(0, dh, 2), torch.arange(1, dh, 2)])
        order = (torch.arange(h)[:, None] * dh + order[None]).reshape(-1)
        self.q, self.k, self.v = _linear(q[order] * dh ** -0.5, None), _linear(k[order], None), _linear(v, None)
        self.gate = _linear(src.to_gates.weight, src.to_gates.bias)
        self.out = _linear(src.to_out[0].weight, src.to_out[0].bias)
        ang = positions.float()[:, None] * src.rotary_embed.freqs.detach().float().cpu()[None]
        self.register_buffer("cos", ang.cos())
        self.register_buffer("sin", ang.sin())
        if local:
            n = len(positions)
            b = 2 * local
            if n % b:
                raise ValueError(f"frame count {n} must be divisible by {b}")
            i = torch.arange(n).reshape(-1, b, 1)
            j = torch.arange(n // b)[:, None, None] * b - local + torch.arange(2 * b)[None, None]
            ok = ((i - j).abs() <= local) & (j >= 0) & (j < n)
            self.register_buffer("mask", torch.where(ok, 0.0, -1e4))

    def _rot(self, x: torch.Tensor) -> torch.Tensor:
        a, b = x[..., : self.dh // 2], x[..., self.dh // 2:]
        return torch.cat([a * self.cos - b * self.sin, a * self.sin + b * self.cos], -1)

    def _heads(self, x: torch.Tensor, n: int, t: int) -> torch.Tensor:
        return x.reshape(n, t, self.h, self.dh).permute(0, 2, 1, 3)

    def _wide(self, x: torch.Tensor, m: int, t: int) -> torch.Tensor:
        # [m, t, dh] -> [m * blocks, 4 * local, dh]; each block's keys cover local frames before and after the query block
        b = 2 * self.local
        p = F.pad(x, (0, 0, self.local, self.local))
        left = p[:, :t].reshape(m * (t // b), b, self.dh)
        right = p[:, b:].reshape(m * (t // b), b, self.dh)
        return torch.cat([left, right], 1)

    def _attend(self, q, k, v, n: int, t: int) -> torch.Tensor:
        m = n * self.h
        q, k, v = q.reshape(m, t, self.dh), k.reshape(m, t, self.dh), v.reshape(m, t, self.dh)
        if not self.local:
            y = torch.bmm(torch.softmax(torch.bmm(q, k.transpose(1, 2)), -1), v)
        else:
            b = 2 * self.local
            blocks = t // b
            s = torch.bmm(q.reshape(m * blocks, b, self.dh), self._wide(k, m, t).transpose(1, 2))
            s = (s.reshape(m, blocks, b, 2 * b) + self.mask).reshape(m * blocks, b, 2 * b)
            y = torch.bmm(torch.softmax(s, -1), self._wide(v, m, t))
        return y.reshape(n, self.h, t, self.dh)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, t, _ = x.shape
        x = self.norm(x)
        q, k = self._rot(self._heads(self.q(x), n, t)), self._rot(self._heads(self.k(x), n, t))
        v = self._heads(self.v(x), n, t)
        if self.slab and self.slab < n:
            s = self.slab
            y = join([self._attend(q[i:i + s], k[i:i + s], v[i:i + s], min(s, n - i), t) for i in range(0, n, s)], 0)
        else:
            y = self._attend(q, k, v, n, t)
        g = torch.sigmoid(self.gate(x)).reshape(n, t, self.h, 1)
        return self.out((y.permute(0, 2, 1, 3) * g).reshape(n, t, self.h * self.dh))


class FeedForward(nn.Module):
    def __init__(self, src, opt: dict | None = None):
        super().__init__()
        self.norm = Norm(src.net[0].gamma, **(opt or {}))
        self.a = _linear(src.net[1].weight, src.net[1].bias)
        self.b = _linear(src.net[4].weight, src.net[4].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(F.gelu(self.a(self.norm(x))))


class Block(nn.Module):
    def __init__(self, src, positions: torch.Tensor, local: int = 0, slab: int = 0, opt: dict | None = None):
        super().__init__()
        (attn, ff), = src.layers
        self.attn, self.ff, self.norm = Attn(attn, positions, local, slab, opt), FeedForward(ff, opt), Norm(src.norm.gamma, **(opt or {}))

    rows = 0   # if > 0, compute rows sequences at a time along dim 0 to lower the peak memory of intermediates

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        return self.norm(x + self.ff(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, r = x.shape[0], self.rows
        if not r or r >= n:
            return self._run(x)
        return join([self._run(x[i:i + r]) for i in range(0, n, r)], 0)


def halve_mid(x: torch.Tensor) -> torch.Tensor:
    """[K, T, D] -> [K, T/2, D]"""
    k, t, d = x.shape
    x = x.reshape(k * t // 2, 2, d)
    return ((x[:, 0:1] + x[:, 1:2]) * 0.5).reshape(k, t // 2, d)


def halve(x: torch.Tensor) -> torch.Tensor:
    """[T, K, D] -> [T/2, K, D], averaging adjacent frame pairs."""
    t, k, d = x.shape
    x = x.reshape(t // 2, 2, k * d)
    return ((x[:, 0:1] + x[:, 1:2]) * 0.5).reshape(t // 2, k, d)


def double(x: torch.Tensor) -> torch.Tensor:
    t = x.shape[0]
    y = x.reshape(t, 1, -1)
    return twice(y).reshape(2 * t, *x.shape[1:])


class PooledDeploy(nn.Module):
    early_bands = 13   # how many bands per batch in the first two layers

    """src: PooledMelBandRoformer (only the released configuration). frames must be divisible by 64."""

    def __init__(self, src, frames: int, slab_half: int = 4, slab_quarter: int = 13, eps: float = 1e-12, pre: float = 1.0):
        super().__init__()
        if src.pool != [1, 1, 4, 4, 2, 2] or src.mask_pool != 2 or src.detail_kinds != [None, None, ["d", "c"], ["d", "c"], None, None]:
            raise ValueError("this configuration is not supported")
        if len(set(src.merged_bands_from)) != 1 or frames % 64:
            raise ValueError("unsupported band merging or frame count")
        opt = {"eps": eps, "pre": pre}
        self._init_ends(src, frames, eps)
        self.first = src.merged_bands_from[0]
        self.merged = self.first + (self.bands - self.first) // 2

        bandpos = torch.tensor(src._band_positions(self.first, self.bands), dtype=torch.float32)
        tpos = lambda p: torch.arange(frames // p, dtype=torch.float32) * p
        L = src.layers
        self.early = nn.ModuleList([Block(L[i][0], tpos(1), src.layers[i][0].layers[0][0].attend.window, 0, opt) for i in (0, 1)])
        self.early_map = nn.ModuleList([_linear(L[i][1].linear.weight, L[i][1].linear.bias) for i in (0, 1)])
        self.mid_t = nn.ModuleList([Block(L[i][0], tpos(4), 0, slab_quarter, opt) for i in (2, 3)])
        self.mid_b = nn.ModuleList([Block(L[i][1], bandpos, 0, 0, opt) for i in (2, 3)])
        self.late_t = nn.ModuleList([Block(L[i][0], tpos(2), 0, slab_half, opt) for i in (4, 5)])
        self.late_b = nn.ModuleList([Block(L[i][1], bandpos, 0, 0, opt) for i in (4, 5)])
        eye, wd, coarse = torch.eye(self.dim), torch.eye(self.dim), []
        for i in (2, 3):
            w, b = src.detail_paths[f"w{i}"].detach().cpu(), src.detail_paths[f"b{i}"].detach().cpu()
            wd = wd @ (eye + w[: self.dim])
            coarse.append(_linear(w[self.dim:].T, b))
        self.detail = _linear(wd.T, None)
        self.coarse = nn.ModuleList(coarse)

    def _init_ends(self, src, frames: int, eps: float) -> None:
        """Band ranges, input projections and mask heads"""
        self.frames = frames
        per = src.freqs_per_band.cpu()
        self.bands, self.bins = per.shape
        self.register_buffer("inv", 1.0 / per.sum(0).float())
        self.ranges = []
        for row in per:
            idx = row.nonzero()[:, 0]
            if len(idx) != int(idx[-1] - idx[0]) + 1:
                raise ValueError("band is not contiguous")
            self.ranges.append((int(idx[0]), int(idx[-1]) + 1))
        self.dim = src.band_split.to_features[0][1].out_features

        self.in_norm, self.in_proj = nn.ModuleList(), nn.ModuleList()
        self.mask_net = nn.ModuleList()
        for (a, b), feat, est in zip(self.ranges, src.band_split.to_features, src.mask_estimators[0].to_freqs):
            n = b - a
            # old order (bin, channel, re/im); new order (re/im, channel, bin)
            f, s, c = torch.meshgrid(torch.arange(n), torch.arange(2), torch.arange(2), indexing="ij")
            place = (c * 2 * n + s * n + f).reshape(-1)         # old index -> new index
            back = torch.argsort(place)                         # new index -> old index
            self.in_norm.append(Norm(feat[0].gamma[back], eps, 1.0))
            self.in_proj.append(_linear(feat[1].weight[:, back], feat[1].bias))
            first_layer, _, (mid_a, mid_b), _, last = est[0]
            w, g = last.weight.detach().chunk(2)
            wb, gb = last.bias.detach().chunk(2)
            order = torch.cat([back, back + 4 * n])
            self.mask_net.append(nn.ModuleList([
                _linear(first_layer.weight, first_layer.bias), _linear(mid_a.weight, mid_a.bias), _linear(mid_b.weight, None),
                _linear(torch.cat([w, g])[order], torch.cat([wb, gb])[order])]))

    def _pair(self, t_block: Block, b_block: Block, m: torch.Tensor) -> torch.Tensor:
        m = t_block(m.permute(1, 0, 2))
        return b_block(m.permute(1, 0, 2))

    def _token(self, x: torch.Tensor, i: int) -> torch.Tensor:
        a, b = self.ranges[i]
        y = x[:, :, a:b].reshape(self.frames, 4 * (b - a))
        return self.in_proj[i](self.in_norm[i](y)).reshape(1, self.frames, self.dim)

    def _spread(self, parts: list[torch.Tensor], which: int, t: int) -> torch.Tensor:
        """Every other band does not overlap: concatenate them, zero-fill the gaps, get [T/2, 4, F]"""
        out, at = [], 0
        for i in range(which, self.bands, 2):
            a, b = self.ranges[i]
            p = parts[i].reshape(t, 4, b - a)
            end = self.ranges[i + 2][0] if i + 2 < self.bands else self.bins
            out.append(F.pad(p, (a - at if not out else 0, end - b)))
            at = end
        return join(out, 2)

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        t = self.frames
        # the app's spectrum lacks the top bin (22.05 kHz); pad it with zeros here and drop it again at the output
        x = F.pad(spec.reshape(4, self.bins - 1, t).permute(2, 0, 1), (0, 1))        # [T, 4, F]
        # the first two layers only look at neighboring frames in time and bands do not interact, so run bands in batches, then halve the rate; full-rate tensors never coexist
        early, fine = [], []
        for start in range(0, self.merged, self.early_bands):
            toks = []
            for k in range(start, min(start + self.early_bands, self.merged)):
                if k < self.first:
                    y = self._token(x, k)
                else:
                    i = self.first + 2 * (k - self.first)
                    u, w = self._token(x, i), self._token(x, i + 1)
                    y = (u + w) * 0.5
                    fine.append(halve_mid(u - y))                                    # the other half is its negation
                toks.append(y)
            m = join(toks, 0)                                                        # [batch of bands, T, D]
            for block, band_map in zip(self.early, self.early_map):
                m = block(m)
                m = m + band_map(m)
            early.append(halve_mid(m))
        m2 = join(early, 0).permute(1, 0, 2)                                         # [T/2, 52, D]
        fine = join(fine, 0).permute(1, 0, 2)                                        # [T/2, 8, D]
        m4 = halve(m2)
        rest = m2 - double(m4)
        for t_block, b_block, c in zip(self.mid_t, self.mid_b, self.coarse):
            m4 = self._pair(t_block, b_block, m4) + c(m4)
        h = double(m4) + self.detail(rest)
        for t_block, b_block in zip(self.late_t, self.late_b):
            h = self._pair(t_block, b_block, h)
        return self._masks(x, h, self.detail(fine))

    def _masks(self, x: torch.Tensor, h: torch.Tensor, fine: torch.Tensor) -> torch.Tensor:
        """h: half-rate band features; fine: half differences of the merged bands; x: spectrum with the top bin [T, 4, F]. Returns the vocal spectrum"""
        t, top, parts = self.frames, h[:, self.first:], []
        for i, (a1, a2, a3, a4) in enumerate(self.mask_net):
            if i < self.first:
                y = h[:, i:i + 1]
            else:
                j = (i - self.first) // 2
                y = top[:, j:j + 1] + fine[:, j:j + 1] if (i - self.first) % 2 == 0 else top[:, j:j + 1] - fine[:, j:j + 1]
            y = y.reshape(t // 2, self.dim)
            y = a4(torch.tanh(a3(a2(torch.tanh(a1(y))))))
            n = y.shape[1] // 2
            parts.append(y[:, :n] * torch.sigmoid(y[:, n:]))
        mask = (self._spread(parts, 0, t // 2) + self._spread(parts, 1, t // 2)) * self.inv
        mask = double(mask)                                                          # [T, 4, F]
        mr, mi, xr, xi = mask[:, :2], mask[:, 2:], x[:, :2], x[:, 2:]
        y = torch.cat([mr * xr - mi * xi, mr * xi + mi * xr], 1)
        return y[:, :, : self.bins - 1].permute(1, 2, 0).reshape(1, 4, self.bins - 1, t)


def deploy_gmacs(m: PooledDeploy) -> float:
    """Rough count of multiply-adds for one window (in billions)."""
    t, d, k = m.frames, m.dim, m.merged
    total = 0.0
    def block(b: Block, tokens: int, keys: int):
        a = b.attn
        w = sum(x.weight.numel() for x in (a.q, a.k, a.v, a.gate, a.out, b.ff.a, b.ff.b))
        return tokens * (w + 2 * keys * a.h * a.dh)
    for b in m.early:
        total += block(b, t * k, 4 * b.attn.local) + t * k * d * d
    for tb, bb in zip(m.mid_t, m.mid_b):
        total += block(tb, t // 4 * k, t // 4) + block(bb, t // 4 * k, k) + t // 4 * k * d * d
    for tb, bb in zip(m.late_t, m.late_b):
        total += block(tb, t // 2 * k, t // 2) + block(bb, t // 2 * k, k)
    total += (t // 2) * (k + m.bands - m.first) * d * d
    total += (t // 2) * sum(x.weight.numel() for net in m.mask_net for x in net) + t * sum(x.weight.numel() for x in m.in_proj)
    return total / 1e9
