"""Loading and inference wrapper for the teacher model (Mel-Band RoFormer). Only used on the training machine.

The model code is the implementation in ZFTurbo/Music-Source-Separation-Training (MIT), placed under third_party/msst/; not distributed with this project.
"""

from __future__ import annotations

import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


class FakeTeacher(torch.nn.Module):
    """Only for testing the pipeline: treats the mix times 0.3 as the "vocals"."""

    chunk = 661500

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 0.3


def _load_yaml(path: str | pathlib.Path) -> dict:
    import yaml

    class Loader(yaml.SafeLoader):   # only tuple is additionally allowed; no arbitrary Python objects
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))
    with open(path, encoding="utf-8") as f:
        return yaml.load(f, Loader=Loader)


def load_teacher(ckpt: str, config: str, device: torch.device, code_dir: str | pathlib.Path | None = None) -> tuple[torch.nn.Module, int]:
    """Returns (model, inference block length). Model input [B, 2, N], output vocals [B, 2, N]."""
    code_dir = pathlib.Path(code_dir) if code_dir else ROOT / "third_party" / "msst"
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    cfg = _load_yaml(config)
    if "freqs_per_bands" in cfg["model"]:             # BS-RoFormer: bands are cut at fixed widths; Mel-Band cuts them on the mel scale
        from models.bs_roformer.bs_roformer import BSRoformer as Net
    else:
        from models.bs_roformer.mel_band_roformer import MelBandRoformer as Net
    model = Net(**cfg["model"])
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)   # read weights only, never execute code from the checkpoint
    for key in ("state_dict", "state", "model"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval(), int(cfg["audio"]["chunk_size"])


def teacher_fn(model: torch.nn.Module, amp: bool):
    """Wrap into the form overlap_add needs: [B, 2, N] -> [B, 2, N]"""

    def fn(x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp and x.device.type == "cuda"):
            y = model(x)
        if y.ndim == 4:      # [B, stems, 2, N], stem 0 is vocals
            y = y[:, 0]
        return y.float()

    return fn
