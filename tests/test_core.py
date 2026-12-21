"""Checks that need no data or GPU, about a minute.  python -m pytest"""
import math

import pytest
import torch

from nvs.config import TIERS
from nvs.infer import overlap_add
from nvs.judge import EDGES, Judge, thickness
from nvs.losses import quiet_loss, sdr_db, separation_loss
from nvs.model import build_model, example_input
from nvs.separator import LAYOUTS
from nvs.stft import chunk_samples, istft_ri, stft_ri


def noise(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * 0.1


@pytest.mark.parametrize("bins,frames", [(2048, 256), (1024, 768)])
def test_transform_round_trip(bins, frames):
    """The transforms of both tiers reconstruct the signal. The top bin is dropped, so filter it out first"""
    n_fft, hop = LAYOUTS[bins]
    n = chunk_samples(frames, hop)
    t = torch.arange(n) / 44100
    x = (torch.sin(2 * math.pi * 440 * t) * 0.3 + torch.sin(2 * math.pi * 9000 * t) * 0.05).expand(1, 2, -1)
    y = istft_ri(stft_ri(x, n_fft, hop, bins), n, n_fft, hop)
    assert float((x - y).abs().max()) < 1e-4


@pytest.mark.parametrize("length", [1000, 50_000, 200_001])
def test_overlap_add_keeps_length_and_signal(length):
    """When the model does nothing, windowing and stitching must give back the input, also when the length is not a multiple"""
    x = noise(2, length)
    y = overlap_add(lambda w: w, x, 44_100, 41_000, 2)
    assert y.shape == x.shape and float((x - y).abs().max()) < 1e-5


def test_standard_tier_shape_and_size():
    cfg = TIERS["M"]
    net = build_model(cfg).eval()
    x = example_input(cfg)
    with torch.inference_mode():
        assert net(x).shape == x.shape
    assert 6.5e6 < sum(p.numel() for p in net.parameters()) < 6.7e6


def test_losses_prefer_the_right_answer():
    voc = noise(1, 2, 44_100, seed=1)
    for f in (lambda v: separation_loss(v, voc)[0], lambda v: quiet_loss(v, voc)):
        assert float(f(voc)) < 1e-6 < float(f(voc * 0.5))
    assert float(sdr_db(voc, voc).mean()) > 60


def test_judge_sees_what_was_done_to_the_accompaniment():
    """Cut 1 to 2 kHz out of the accompaniment: the body table should thin in exactly that band and leave the others alone"""
    n = 44_100 * 8
    acc, voc = noise(2, n, seed=3), noise(2, n, seed=4) * 4
    f = torch.fft.rfft(acc)
    hz = torch.fft.rfftfreq(n, 1 / 44100)
    f[:, (hz >= 1000) & (hz < 2000)] *= 0.5
    thin = torch.fft.irfft(f, n)
    keep = {lo: r["keep"] for lo, r in zip(EDGES, thickness(thin, acc, voc)["all"])}
    assert keep[1000] < -5 and abs(keep[250]) < 0.5 and abs(keep[4000]) < 0.5
    same = Judge(44100)(acc, acc, voc)["light"]
    assert same["missing"] < 1e-3 and same["extra"] < 1e-3


def test_signed_rank_is_exact_with_zeros_and_ties():
    """n songs that all move the same way have p = 2 / 2^n; a song without a difference must not change that, and tied sizes are counted by enumeration"""
    import itertools
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "repro"))
    from stats import signed_rank

    assert signed_rank([0.0, *range(1, 50)]) == 2 / 2 ** 49
    d = [1.0, -1.0, 2.0, 2.0, 3.0]                             # ranks 1.5, 1.5, 3.5, 3.5, 5; the negative ones add up to 1.5
    ranks = (1.5, 1.5, 3.5, 3.5, 5)
    low = sum(sum(r for r, on in zip(ranks, pick) if on) <= 1.5 for pick in itertools.product((0, 1), repeat=5))
    assert signed_rank(d) == 2 * low / 2 ** 5
