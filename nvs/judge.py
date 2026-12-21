"""Listening-quality metrics for the accompaniment (experiments E35, E36, docs/experiments.md): ripple, holes and bumps, attacks, instrument body per band. All need the true accompaniment."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import SAMPLE_RATE
from .evaluation import mel_matrix

EDGES = (30, 120, 250, 500, 1000, 2000, 4000, 8000, 16000)      # body is measured in these bands, in Hz


def stft(x: torch.Tensor, n: int, hop: int) -> torch.Tensor:
    return torch.stft(x, n, hop, window=torch.hann_window(n, device=x.device), return_complex=True)


def smooth(p: torch.Tensor, time: int, freq: int) -> torch.Tensor:
    """Moving average along time and frequency; p: [..., F, T], edges averaged over the actual count"""
    f, t = p.shape[-2:]
    u = p.reshape(-1, 1, f, t)
    u = F.avg_pool2d(u, (2 * freq + 1, 2 * time + 1), 1, (freq, time), count_include_pad=False)
    return u.reshape(p.shape)


def power(z: torch.Tensor) -> torch.Tensor:
    return z.abs().pow(2).mean(0)                                     # both channels share one gain, so the stereo image does not wobble


def attack(a: torch.Tensor, up: float) -> torch.Tensor:
    """Attacks in the accompaniment: 1 when several bands get louder together, and no smoothing then. a is accompaniment power [F, T]"""
    bands = F.adaptive_avg_pool1d(a.T[None], 40)[0].T
    level = 10 * torch.log10(bands + 1e-7)
    rise = (level - F.pad(level, (2, 0), mode="replicate")[:, :-2]).clamp_min(0).mean(0)
    hit = (rise / up).clamp(0, 1)
    return F.max_pool1d(hit[None, None], 3, 1, 1)[0, 0]


class Judge:
    """Compares the accompaniment with the true one. Each item is computed separately for "loud vocals, quiet backing" and for the rest of the sung time"""

    def __init__(self, sr: int):
        self.sr, self.mel = sr, mel_matrix(2048, 128)

    def level(self, x):
        z = stft(x, 4096, 1024).abs()[:, :2048].pow(2).mean(0)
        return 10 * torch.log10(self.mel.pow(2) @ z + 1e-4)

    def holes(self, est, ref, on):
        """How much it sounds like a low-bitrate MP3: of the cells with sound in the true accompaniment, how many (energy weighted, %) are 3 dB or more low or high; mid 1 to 6 kHz, air 6 to 16 kHz"""
        e, r = (power(stft(x, 4096, 1024)) for x in (est, ref))
        hz, out = torch.arange(2049) * self.sr / 4096, {}
        d = 10 * torch.log10((e + 1e-9) / (r + 1e-9))
        for name, p, q in (("mid", 1000, 6000), ("air", 6000, 16000)):
            b = (hz >= p) & (hz < q)
            w = r[b][:, on]
            w = w * (w > w.amax(0) * 1e-3) / w.sum(0).clamp_min(1e-9)      # every frame matters equally; the few loudest frames do not get to decide
            x = d[b][:, on]
            out |= {f"hole_{name}": float((w * (x < -3)).sum() / w.sum() * 100), f"bump_{name}": float((w * (x > 3)).sum() / w.sum() * 100)}
        return out

    def shake(self, est, ref, voc):
        """M: 6 to 30 Hz fluctuation in the error (dB, RMS), i.e. the "ripple"; J: frame-to-frame phase jitter of sustained notes. Only where vocals are loud, backing quiet and there is no attack"""
        n, hop = 2048, 256
        Y, A, V = (stft(x, n, hop) for x in (est, ref, voc))
        lo, hi = (int(f * n / self.sr) for f in (300, 4000))
        p = power(A)[lo:hi]
        ratio = 10 * torch.log10(smooth(power(V)[lo:hi].sum(0)[None], 20, 0)[0] / (smooth(p.sum(0)[None], 20, 0)[0] + 1e-9) + 1e-9)
        total = 10 * torch.log10(p.sum(0) + 1e-9)
        calm = F.max_pool1d(attack(power(A), 3.0)[None, None], 21, 1, 10)[0, 0] < 0.5
        on = (ratio > 6) & (total > total.quantile(0.95) - 40) & calm
        if int(on.sum()) < 60:
            return {}
        seen = (p > p.amax(0) * 1e-4) & on
        d = (10 * torch.log10((power(Y)[lo:hi] + 1e-6 * p.amax(0)) / (p + 1e-6 * p.amax(0)))).clamp(-20, 20)
        wave = smooth(d, 2, 0) - smooth(d, 14, 0)
        w = p.sqrt() * seen
        u = (Y * A.conj())[:, lo:hi]
        u = u / (u.abs() + 1e-12)
        top = (p > torch.roll(p, 1, 0)) & (p > torch.roll(p, -1, 0))
        k = (p * (top & seen))[:, 1:] * top[:, :-1]
        jump = 2 * (1 - (u[..., 1:] * u[..., :-1].conj()).real).mean(0)
        return {"M": float(((w * wave.pow(2)).sum() / w.sum()).sqrt()), "J": float(((k * jump).sum() / k.sum().clamp_min(1e-9)).sqrt())}

    def __call__(self, est, ref, voc):
        E, R, V = (self.level(x) for x in (est, ref, voc))
        total = lambda L: 10 * torch.log10((10 ** (L / 10)).sum(0))
        v, r = total(V), total(R)
        sung = v > v.quantile(0.95) - 30
        light = sung & (v > r + 10)
        heard = torch.maximum(E, R) > torch.maximum(E, R).amax(0) - 45   # inaudible: more than 45 dB below the loudest band at that moment
        d = (E - R) * heard
        move = F.pad(d[:, 1:] - d[:, :-1], (1, 0)).abs() * heard         # whether the error itself moves, so plain muffling is not rewarded as smoothness
        hit = attack(10 ** (R / 10), 3.0) > 0.5
        out = {}
        err, sig = stft(est - ref, 4096, 1024).abs().pow(2).mean(0), stft(ref, 4096, 1024).abs().pow(2).mean(0)
        hz = torch.arange(2049) * self.sr / 4096
        mid = (hz >= 300) & (hz < 4000)
        for name, on in (("light", light), ("rest", sung & ~light), ("quiet", ~sung)):
            if int(on.sum()) < 15:
                continue
            n = heard[:, on].sum().clamp_min(1)
            row = {"frames": int(on.sum()),
                   "sdr": float(10 * torch.log10(sig[:, on].sum() / err[:, on].sum().clamp_min(1e-9))),
                   "sdr_mid": float(10 * torch.log10(sig[mid][:, on].sum() / err[mid][:, on].sum().clamp_min(1e-9))),
                   "flutter": float(move[:, on].sum() / n),              # frame-to-frame jitter of the error, dB, lower is smoother
                   "extra": float(d.clamp_min(0)[:, on].sum() / n),      # what was added
                   "missing": float((-d).clamp_min(0)[:, on].sum() / n)}  # what was lost
            row |= self.holes(est, ref, on)
            both = on & hit
            if int(both.sum()) >= 5:
                row["attack_loss"] = float((-d[:, both]).clamp_min(0).sum() / heard[:, both].sum().clamp_min(1))
            out[name] = row
        wave = self.shake(est, ref, voc)
        if wave and "light" in out:
            out["light"] |= wave
        return out


def db(x) -> float:
    return float(10 * torch.log10(torch.as_tensor(x) + 1e-12))


def _spec(x: torch.Tensor) -> torch.Tensor:
    return torch.stft(x, 4096, 1024, window=torch.hann_window(4096), return_complex=True)


def thickness(acc: torch.Tensor, true: torch.Tensor, voc: torch.Tensor) -> dict:
    """acc: estimated accompaniment, true: true accompaniment, voc: true vocals, all [2, samples]"""
    ms = lambda x: torch.stack([(x[0] + x[1]) / 2, (x[0] - x[1]) / 2])
    E, A, V = (_spec(ms(x)) for x in (acc, true, voc))
    v = V.abs().pow(2).sum(0)[28:743].sum(0)
    sung = 10 * torch.log10(v + 1e-9) > 10 * torch.log10(v.quantile(0.95) + 1e-9) - 25
    hz = torch.arange(4096 // 2 + 1) * SAMPLE_RATE / 4096
    out = {}
    for part, pick in (("all", (0, 1)), ("mid", (0,)), ("side", (1,))):
        e, a, w = (torch.cat([x[c] for c in pick])[:, sung] for x in (E, A, V))
        f = hz.repeat(len(pick))
        rows = []
        for lo, hi in zip(EDGES, EDGES[1:]):
            k = (f >= lo) & (f < hi)
            x, y = e[k], a[k]
            full = y.abs().pow(2).sum()
            g = (x * y.conj()).sum().real / (full + 1e-12)            # amplitude factor of the matching part
            rest = (x - g * y).abs().pow(2).sum()
            rows.append({"keep": 2 * db(g.clamp_min(1e-3)), "level": db(x.abs().pow(2).sum() / (full + 1e-12)), "rest": db(rest / (full + 1e-12)),
                         "share": float(full), "voice": db(w[k].abs().pow(2).sum() / (full + 1e-12))})
        total = sum(r["share"] for r in rows) + 1e-12
        for r in rows:
            r["share"] = round(r["share"] / total, 4)
        out[part] = rows
    loud = lambda x: db(x[:, : x.shape[1] // 1024 * 1024].reshape(2, -1, 1024).pow(2).mean((0, 2))[sung[: x.shape[1] // 1024]].mean())
    out["drop"] = loud(true) - loud(true + voc)                       # how much quieter the whole gets once the vocals are removed
    return out
