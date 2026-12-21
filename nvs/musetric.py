"""Loading the public pruned model (musetric/mel-band-roformer-duality-student).

Weights are Apache-2.0; the model code comes from musetric/lab (MIT) and sits unmodified under third_party/musetric/.
Only the pinned file version is accepted: SHA-256 is checked before loading. safetensors is a simple format (length, JSON header, raw data), parsed here directly without an extra package.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import struct
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
WEIGHTS_SHA256 = "1cf7f6892980477363d34ffd1319cd209a009c2e4f352705af2122ce977536c3"
DTYPES = {"F32": torch.float32, "F16": torch.float16, "I64": torch.int64, "BOOL": torch.bool}


def read_safetensors(path: str | pathlib.Path) -> dict[str, torch.Tensor]:
    data = bytearray(pathlib.Path(path).read_bytes())
    size = struct.unpack("<Q", data[:8])[0]
    if size > 100_000_000 or 8 + size > len(data):
        raise ValueError("bad safetensors header length")
    header = json.loads(bytes(data[8:8 + size]))
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        if not 0 <= a <= b <= len(data) - 8 - size:
            raise ValueError(f"data of {name} is out of bounds")
        dt = DTYPES[t["dtype"]]
        n = (b - a) // dt.itemsize
        out[name] = torch.frombuffer(data, dtype=dt, count=n, offset=8 + size + a).reshape(t["shape"]).clone()
    return out


def load_musetric(folder: str | pathlib.Path, device: torch.device, check: bool = True) -> tuple[torch.nn.Module, int]:
    """Returns (model, inference block length). Model input and output are both waveforms [B, 2, N]."""
    import yaml

    folder = pathlib.Path(folder)
    code = str(ROOT / "third_party" / "musetric")
    if code not in sys.path:
        sys.path.insert(0, code)
    from musetric_toolkit.separate_audio.roformer.pooled_mel_band_roformer import PooledMelBandRoformer

    cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
    model = PooledMelBandRoformer(**cfg["model"])
    weights = folder / "model.safetensors"
    if check:
        got = hashlib.sha256(weights.read_bytes()).hexdigest()
        if got != WEIGHTS_SHA256:
            raise ValueError(f"weight checksum mismatch: {got}")
    model.load_state_dict(read_safetensors(weights), strict=True)
    return model.to(device).eval(), int(cfg["audio"]["chunk_size"])
