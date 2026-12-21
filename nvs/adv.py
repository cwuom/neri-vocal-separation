"""A discriminator and its losses. Used during training only, so the size and speed of the model do not change.

Where the voice covers an instrument, the mix alone does not say how loud the instrument should be. Ordinary losses make the model guess the middle, and the guessed
partials get louder and softer at random: held notes shimmer like a low-bitrate recording. The discriminator learns what the partials of real accompaniment look
like, and shimmer is what it spots most easily.

It looks at the accompaniment (mix minus estimated vocals) as complex spectra with four window lengths, magnitude to the power 0.3 so that quiet partials are visible.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm

WINDOWS = (4096, 2048, 1024, 512)


class SpecDisc(nn.Module):
    """One window length. Input [B, 2, N], returns (score, features of every layer). Frequency is halved layer by layer, time never, or the shimmer would be lost"""

    def __init__(self, win: int, width: int = 32) -> None:
        super().__init__()
        self.win = win
        self.register_buffer("w", torch.hann_window(win), persistent=False)
        conv = lambda i, o, k, s=(1, 1), d=(1, 1): weight_norm(nn.Conv2d(i, o, k, s, tuple((a - 1) // 2 * b for a, b in zip(k, d)), d))
        self.net = nn.ModuleList([conv(4, width, (7, 5)), conv(width, width * 2, (5, 5), (2, 1)), conv(width * 2, width * 2, (5, 5), (2, 1), (1, 2)),
                                  conv(width * 2, width * 4, (5, 5), (2, 1), (1, 4)), conv(width * 4, width * 4, (3, 3), (2, 1))])
        self.out = conv(width * 4, 1, (3, 3))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        b, c, n = x.shape
        s = torch.stft(x.reshape(b * c, n), self.win, self.win // 4, window=self.w, return_complex=True) / self.win ** 0.5
        s = torch.view_as_real(s)
        s = s * (s.pow(2).sum(-1, keepdim=True) + 1e-8).pow(-0.35)                    # magnitude to the power 0.3, phase unchanged
        h, feats = s.permute(0, 3, 1, 2).reshape(b, c * 2, s.shape[1], s.shape[2]), []
        for f in self.net:
            h = F.leaky_relu(f(h), 0.2)
            feats.append(h)
        return self.out(h), feats


class Disc(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.parts = nn.ModuleList(SpecDisc(w) for w in WINDOWS)

    def forward(self, x: torch.Tensor):
        return [d(x) for d in self.parts]


def disc_loss(real, fake) -> torch.Tensor:
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for (r, _), (f, _) in zip(real, fake, strict=True)) / len(real)


def gen_losses(real, fake) -> tuple[torch.Tensor, torch.Tensor]:
    """(fooling the discriminator, distance of the layer features from the true accompaniment). The second one has the truth to compare with and keeps the model from inventing notes"""
    adv = sum(-f.mean() for f, _ in fake) / len(fake)
    match = [(a.detach() - b).abs().mean() / a.detach().abs().mean().clamp_min(1e-4) for (_, x), (_, y) in zip(real, fake, strict=True) for a, b in zip(x, y, strict=True)]
    return adv, sum(match) / len(match)


def busy(voc: torch.Tensor, inst: torch.Tensor, size: int, rng) -> int | None:
    """Start of a stretch where voice and accompaniment both sound. Without a voice the output is the mix itself and the discriminator learns nothing. voc / inst: [2, N]"""
    best, at = 0.0, None
    for _ in range(6):
        i = rng.randrange(0, max(1, voc.shape[-1] - size))
        v, a = voc[:, i: i + size].pow(2).mean().item(), inst[:, i: i + size].pow(2).mean().item()
        if a > 1e-6 and v > a * 0.1 and min(v, a * 10) > best:
            best, at = min(v, a * 10), i
    return at
