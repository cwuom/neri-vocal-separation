"""Separator: whether a phone .pte or a trained .pt, it becomes "44.1 kHz stereo in, vocals out"."""

from __future__ import annotations

import pathlib

import torch

from .infer import chunk_gain, overlap_add
from .stft import istft_ri, stft_ri

# the bin count picks the transform: Standard tier 4096 points, Ultra tier 2048 points
LAYOUTS = {2048: (4096, 1024), 1024: (2048, 441)}


class Separator:
    """Same inference flow as on the phone: per-window loudness normalization -> STFT -> model -> inverse transform -> crossfade adjacent windows"""

    def __init__(self, path: str | pathlib.Path, device: str = "", overlap: float = 0.06):
        path = pathlib.Path(path)
        self.overlap, self.batch = overlap, 1
        if path.suffix == ".pte":
            self.device = torch.device("cpu")
            self._open_pte(path)
        else:
            best = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            self.device = torch.device(device or best)
            self._open_pt(path)

    def _open_pte(self, path: pathlib.Path) -> None:
        from executorch.runtime import Runtime

        self._program = Runtime.get().load_program(str(path))
        method = self._program.load_method("forward")
        _, _, bins, frames = method.metadata.input_tensor_meta(0).sizes()
        n_fft, hop = LAYOUTS[bins]
        self.size = (frames - 1) * hop

        def fn(x: torch.Tensor) -> torch.Tensor:
            g = chunk_gain(x)
            y = method.execute([stft_ri(x * g, n_fft, hop, bins).contiguous()])[0].clone()
            return istft_ri(y, self.size, n_fft, hop) / g

        self._fn = fn

    def _open_pt(self, path: pathlib.Path) -> None:
        cfg = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["cfg"]
        if "dims" in cfg:                                  # Standard tier
            from .checkpoint import load_model
            from .infer import forward_wave
            from .stft import chunk_samples

            net, conf, _ = load_model(path)
            net.to(self.device)
            self.size = chunk_samples(conf.frames, conf.hop)

            def fn(x: torch.Tensor) -> torch.Tensor:
                y, g = forward_wave(net, x, conf)
                return y / g
        else:
            from .ultra import load_ultra

            net = load_ultra(path, self.device)[0].float()
            self.size = 767 * 441

            def fn(x: torch.Tensor) -> torch.Tensor:
                g = chunk_gain(x)
                y = net(x * g)
                return (y[:, 0] if y.ndim == 4 else y).float() / g
        self._fn = fn

    @torch.inference_mode()
    def vocals(self, wave: torch.Tensor) -> torch.Tensor:
        """wave: [2, samples], 44.1 kHz. Returns vocals of the same length; the accompaniment is wave minus this"""
        step = int(self.size * (1 - self.overlap))
        return overlap_add(self._fn, wave.to(self.device), self.size, step, self.batch).cpu()
