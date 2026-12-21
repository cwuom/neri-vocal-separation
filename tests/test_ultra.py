"""Needs the public pruned weights (step 1 of docs/training.md) and the train extras; skipped without them."""
import pytest
import torch

from nvs import ROOT

BASE = ROOT / "data/musetric-student"
pytestmark = pytest.mark.skipif(not (BASE / "model.safetensors").exists(), reason="data/musetric-student has not been downloaded")


def test_phone_graph_matches_training_model():
    """The equivalent graph run on the phone must match the output of the training-time model"""
    from nvs.pooled import PooledDeploy
    from nvs.stft import istft_ri, stft_ri
    from nvs.ultra import load_base

    net = load_base(BASE, torch.device("cpu"))[0].float()
    deploy = PooledDeploy(net, 128).eval()
    f = torch.fft.rfft(torch.randn(1, 2, 127 * 441, generator=torch.Generator().manual_seed(0)) * 0.1)
    f[..., torch.fft.rfftfreq(127 * 441, 1 / 44100) > 20_000] = 0      # the phone version lacks the top bin, so leave it out of the test signal too
    x = torch.fft.irfft(f, 127 * 441)
    with torch.inference_mode():
        want = net(x)
        want = want[:, 0] if want.ndim == 4 else want
        got = istft_ri(deploy(stft_ri(x, 2048, 441, 1024)), x.shape[-1], 2048, 441)
    err = float((want - got).pow(2).sum() / want.pow(2).sum())
    assert err < 1e-5, err
