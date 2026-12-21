"""Loss functions and metrics. Unless noted, waveforms are [B, C, N], already normalized by the loudness of the window."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

MRSTFT_WINDOWS = (4096, 2048, 1024, 512, 256)


def _stft_ri(x: torch.Tensor, win: int) -> torch.Tensor:
    w = torch.hann_window(win, device=x.device, dtype=x.dtype)
    return torch.view_as_real(torch.stft(x, win, win // 4, window=w, normalized=True, return_complex=True))


def mrstft_l1(est: torch.Tensor, ref: torch.Tensor, windows: tuple[int, ...] = MRSTFT_WINDOWS) -> torch.Tensor:
    """L1 between complex spectra at several resolutions. est / ref: [B, C, N].

    Every STFT is divided by sqrt(window length), so the resolutions have a similar scale, then they are averaged.
    The spectrum of the reference needs no gradient and is computed under no_grad; backpropagation only walks the estimate.
    """
    b, c, n = est.shape
    e = est.reshape(b * c, n)
    r = ref.detach().reshape(b * c, n)
    total = est.new_zeros(())
    for win in windows:
        with torch.no_grad():
            zr = _stft_ri(r, win)
        total = total + F.l1_loss(_stft_ri(e, win), zr)
    return total / len(windows)


def separation_loss(est: torch.Tensor, ref: torch.Tensor, stft_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Waveform L1 plus multi-resolution spectral L1. The input should already be normalized by window loudness."""
    l_wave = F.l1_loss(est, ref)
    l_spec = mrstft_l1(est, ref)
    return l_wave + stft_weight * l_spec, {"l_wave": float(l_wave.detach()), "l_spec": float(l_spec.detach())}


def bright(x: torch.Tensor, k: float = 0.95) -> torch.Tensor:
    """Pre-emphasis: y[n] = x[n] - k x[n-1]. Lifts the treble by about 30 dB relative to the bass, then divides so that the level around 5 kHz stays the same.

    The energy of music sits in the bass, so plain L1 hardly sees short treble sounds such as s, t and sh, and sibilants left in the accompaniment are the most annoying.
    """
    return (x[..., 1:] - k * x[..., :-1]) / 0.68


def _power(x: torch.Tensor, win: int, c: float, eps: float) -> torch.Tensor:
    return (_stft_ri(x, win).pow(2).sum(-1) + eps).pow(c / 2)


def quiet_loss(est: torch.Tensor, ref: torch.Tensor, windows: tuple[int, ...] = (4096, 2048, 1024), c: float = 0.3, eps: float = 1e-7, over: float = 1.0) -> torch.Tensor:
    """L1 between compressed magnitude spectra. Plain L1 only cares about loud places; with the magnitude raised to the power 0.3, leftovers in quiet
    places count too, which is closer to how loudness is heard. Applied to the accompaniment it directly punishes audible leftovers and noise.
    over: how much harder "too much" is punished than "too little". With 1, a model that is unsure leaves the voice in the accompaniment.
    """
    b, ch, n = est.shape
    e, r = est.reshape(b * ch, n), ref.detach().reshape(b * ch, n)
    total = est.new_zeros(())
    for win in windows:
        with torch.no_grad():
            pr = _power(r, win, c, eps)
        d = _power(e, win, c, eps) - pr
        total = total + (F.relu(d) * over + F.relu(-d)).mean()
    return total / len(windows)


def hole_loss(est: torch.Tensor, ref: torch.Tensor, inst: torch.Tensor, windows: tuple[int, ...] = (4096, 2048), range_db: float = 30.0, keep: float = 0.85) -> torch.Tensor:
    """How much of the loud partials of the accompaniment is gone. est: estimated vocals, ref: true vocals, inst: true accompaniment.

    Only bins within range_db of the loudest bin of the frame count; those are audible. For each of them, look at how much of the true accompaniment is left
    in the estimated one, in the same phase direction, and punish what is below keep. Counting only the same direction means that filling the hole with
    remains of the voice does not help. The punishment is relative, not absolute: a piano partial is far quieter than the voice, so losing one weighs almost
    nothing in plain L1, yet it can be heard.
    """
    b, ch, n = est.shape
    err, true = (est - ref).reshape(b * ch, n), inst.detach().reshape(b * ch, n)      # the error of the accompaniment is exactly minus the error of the vocals
    total = est.new_zeros(())
    for win in windows:
        with torch.no_grad():
            a = _stft_ri(true, win)
            p = a.pow(2).sum(-1)
            top = p.amax(1, keepdim=True)
            hit = (p > top * 10.0 ** (-range_db / 10.0)) & (top > 1e-5) & (top > top.amax(2, keepdim=True) * 1e-4)      # moments more than 40 dB below the loudest one are ignored
        lost = (_stft_ri(err, win) * a).sum(-1)[hit] / p[hit]                         # 0: all there, 1: all gone
        total = total + F.relu(lost - (1.0 - keep)).clamp(max=1.5).sum() / hit.sum().clamp_min(1)
    return total / len(windows)


def spill_loss(est: torch.Tensor, ref: torch.Tensor, inst: torch.Tensor, windows: tuple[int, ...] = (4096, 2048), range_db: float = 30.0, free_db: float = 3.0) -> torch.Tensor:
    """How much the accompaniment gained. The counterpart of hole_loss: if only holes are punished, the model escapes by removing a little less voice and leaves more of it.

    Again only what is audible counts: bins more than range_db below the loudest bin of the frame are ignored. For each bin, how many dB the estimated accompaniment
    is louder than the true one; free_db is free. Divided by the number of loud bins of the true accompaniment, so both losses have a similar unit.
    """
    b, ch, n = est.shape
    err, true = (ref - est).reshape(b * ch, n), inst.detach().reshape(b * ch, n)
    total = est.new_zeros(())
    for win in windows:
        with torch.no_grad():
            a = _stft_ri(true, win)
            p = a.pow(2).sum(-1)
            top = p.amax(1, keepdim=True)
            on = (top > 1e-5) & (top > top.amax(2, keepdim=True) * 1e-4)
            floor = top * 10.0 ** (-range_db / 10.0)
            loud = ((p > floor) & on).sum().clamp_min(1)
            floor = floor.clamp_min(1e-8)
        more = 10.0 * torch.log10(((_stft_ri(err, win) + a).pow(2).sum(-1) + floor) / (p + floor))
        total = total + (F.relu(more - free_db) * on).sum() / loud / 20.0
    return total / len(windows)


def silence_loss(est: torch.Tensor, ref: torch.Tensor, inst: torch.Tensor, frame: int = 11025, floor_db: float = -45.0) -> torch.Tensor:
    """How loud the output is where nobody sings. Slots of 0.25 s; only slots where the true voice is 60 dB below the accompaniment, punished in dB down to floor_db.

    An instrument mistaken for a voice often lasts only a few seconds and is small in amplitude, so in L1 it vanishes in the average. In dB, a mistake at -20 dB
    counts as well as one at 0 dB. The result is averaged over all slots, so it weighs less the fewer silent slots there are, and is 0 without any.
    """
    n = est.shape[-1] // frame * frame
    power = lambda x: x[..., :n].pow(2).mean(1).reshape(x.shape[0], -1, frame).mean(-1)
    with torch.no_grad():
        pi = power(inst)
        quiet = (pi > 1e-6) & (power(ref) < pi * 1e-6)
    floor = 10.0 ** (floor_db / 10.0)
    db = 10.0 * torch.log10(power(est)[quiet] / pi[quiet] + floor) - floor_db
    return db.sum() / quiet.numel() / -floor_db


def sdr_db(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Signal-to-distortion ratio in dB, summed over every dimension except the first. Higher is better."""
    dims = tuple(range(1, ref.ndim))
    num = ref.pow(2).sum(dim=dims)
    den = (ref - est).pow(2).sum(dim=dims)
    return 10.0 * torch.log10((num + eps) / (den + eps))


_BANDS: dict = {}


def local_loss(est: torch.Tensor, ref: torch.Tensor, inst: torch.Tensor, good_db: float = -25.0, win: int = 2048, bands: int = 24) -> torch.Tensor:
    """How loud the error is compared with the accompaniment at the same time and pitch.

    Plain L1 counts absolute size: with a loud voice over a soft piano, an error in the decay of the piano weighs almost nothing, but nothing masks it and it is
    heard best. Here error and accompaniment are split into cells of about 0.28 s x 24 bands. An error good_db below the accompaniment is free, the rest is
    punished in dB. Where the accompaniment has almost no energy in a band, one thousandth of its total energy is used, so inaudible cells are not chased.
    """
    key = (win, bands, est.device)
    if key not in _BANDS:
        hz = torch.arange(win // 2 + 1, device=est.device) * 44100 / win
        mel = 2595 * torch.log10(1 + hz / 700)
        edge = torch.linspace(float(2595 * math.log10(1 + 80 / 700)), float(2595 * math.log10(1 + 16000 / 700)), bands + 1, device=est.device)
        which = torch.bucketize(mel, edge) - 1
        m = torch.stack([(which == k).float() for k in range(bands)])
        _BANDS[key] = m[m.sum(1) > 0]
    m = _BANDS[key]
    b, c, n = est.shape

    def cells(x):
        p = _stft_ri(x.reshape(b * c, n), win).pow(2).sum(-1)                       # [B*C, F, T]
        p = torch.einsum("kf,bft->bkt", m, p).reshape(b, c, len(m), -1).sum(1)       # both channels added
        return F.avg_pool1d(p, 24, 12)

    with torch.no_grad():
        a = cells(inst)
        whole = a.sum(1, keepdim=True)
        floor = whole * 1e-3 + 1e-6
        heard = (whole > whole.amax(-1, keepdim=True) * 1e-5) & (whole > 1e-5)
    over = F.relu(10.0 * torch.log10((cells(est - ref) + floor * 1e-4) / (a + floor)) - good_db) / -good_db
    w = heard.expand_as(over).float()
    return (over * w).sum() / w.sum().clamp_min(1.0)


THIRDS_FFT, THIRDS_HOP = 4096, 1024
_HZ = torch.fft.rfftfreq(THIRDS_FFT, 1 / 44100)
_EDGES = [100 * 2 ** (i / 3) for i in range(23)]
THIRDS = torch.stack([((_HZ >= a) & (_HZ < b)).float() for a, b in zip(_EDGES, _EDGES[1:])])      # 22 third-octave bands from 100 Hz


def dip_loss(est: torch.Tensor, ref: torch.Tensor, share: float = 0.05) -> torch.Tensor:
    """The worst level errors of the accompaniment. est, ref: accompaniment [B, 2, N]. Returns dB, 0 for a perfect copy.

    Listening scores agreed best with the worst 5 % of the cells (a third octave by 23 ms), which an average does not show. Each window takes its own worst
    share and averages the error there.
    """
    b, n = len(est), est.shape[-1]
    w, m = torch.hann_window(THIRDS_FFT, device=est.device), THIRDS.to(est.device)
    z, y = (torch.stft(x.reshape(-1, n).float(), THIRDS_FFT, THIRDS_HOP, window=w, return_complex=True) for x in (est, ref))
    cells = lambda p: torch.einsum("gf,bft->bgt", m, p.reshape(b, 2, *p.shape[1:]).sum(1))
    e, r = cells(z.real ** 2 + z.imag ** 2), cells(y.real ** 2 + y.imag ** 2)
    floor = (r.sum(1).amax(1) * 1e-6 + 1e-9)[:, None, None]          # 60 dB below the loudest moment of the window is inaudible and does not count
    d = (10 * torch.log10((e + floor) / (r + floor))).abs().flatten(1)
    return d.topk(max(1, round(d.shape[1] * share)), dim=1).values.mean()


def phrase_lift(est: torch.Tensor, voc: torch.Tensor, inst: torch.Tensor, beats: int = 22) -> torch.Tensor:
    """Whole phrases of voice left in the accompaniment. est, voc: vocals [B, 2, N]. Returns [B, half seconds]: how many dB the voice that was left lifts the accompaniment"""
    b, n = len(est), est.shape[-1]
    m = THIRDS[7:20].to(est.device)                                    # 500 to 10000 Hz
    w = torch.hann_window(THIRDS_FFT, device=est.device)
    spec = lambda x: torch.stft(x.reshape(-1, n).float(), THIRDS_FFT, THIRDS_HOP, window=w, return_complex=True)
    e, v, r = spec(voc - est), spec(voc), spec(inst)
    cells = lambda p: F.avg_pool1d(torch.einsum("gf,bft->bgt", m, p.reshape(b, 2, *p.shape[1:]).sum(1)), beats, beats // 2)
    vv, rr = cells(v.real ** 2 + v.imag ** 2), cells(r.real ** 2 + r.imag ** 2)
    left = (cells(e.real * v.real + e.imag * v.imag) / (vv + 1e-6)).clamp_min(0)      # which share of the voice is still there, same phase direction only
    floor = (rr.sum(1).amax(1) * 1e-4 + 1e-8)[:, None, None]
    return (10 * torch.log10(1 + left ** 2 * vv / (rr + floor))).mean(1)


def agree_target(t: torch.Tensor, d: torch.Tensor, c: torch.Tensor, lo: float = 100.0, hi: float = 700.0) -> tuple[torch.Tensor, float]:
    """The answer for real songs without true stems. t, d: vocals from the two teachers (1297 and Duality), c: vocals from the model at the start of the run.

    Between lo and hi Hz, the more the teachers agree in a cell, the more t is trusted; where they disagree, and at all other frequencies, the answer is c, that is
    "do not change". Agreement w = max(0, 1 - 10 sum|t-d|^2 / sum(|t|^2 + |d|^2)) over 3 bins x 5 frames. Returns the waveform and the mean trust in the band.
    """
    shape, n = t.shape, t.shape[-1]
    w = torch.hann_window(2048, device=t.device)
    spec = lambda x: torch.stft(x.reshape(-1, n).float(), 2048, 512, window=w, return_complex=True)
    T, D, C = spec(t), spec(d), spec(c)
    box = lambda x: F.avg_pool2d(x[:, None], (3, 5), 1, (1, 2), count_include_pad=False)[:, 0]
    agree = (1 - 10 * box((T - D).abs() ** 2) / (box(T.abs() ** 2 + D.abs() ** 2) + 1e-10)).clamp(0, 1)
    f = torch.fft.rfftfreq(2048, 1 / 44100, device=t.device)[None, :, None]
    band = ((f >= lo) & (f < hi)).float()
    k = band * agree
    out = torch.istft(k * T + (1 - k) * C, 2048, 512, window=w, length=n)
    return out.reshape(shape), float((k.sum() / band.expand_as(k).sum().clamp_min(1)).detach())
