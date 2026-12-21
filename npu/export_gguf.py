"""Save the Ultra tier's deployment form (nvs/pooled.py) as GGUF for npu/runner.cpp.

  python npu/export_gguf.py --model build/pooled/deploy_768.pt --out build/npu/ultra-768-f32.gguf --ref build/npu/ref
--ref also writes one window of input and the PyTorch reference output, to check the port.
"""

from __future__ import annotations

import argparse
import pathlib
import struct


import numpy as np
import torch

ALIGN = 32


def write_gguf(path: pathlib.Path, kv: dict[str, int], tensors: dict[str, np.ndarray]) -> None:
    def text(s: str) -> bytes:
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    types = {np.dtype("float32"): 0, np.dtype("float16"): 1, np.dtype("int32"): 26}
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + 1)
    head += text("general.architecture") + struct.pack("<I", 8) + text("nvs")
    for k, v in kv.items():
        head += text(k) + struct.pack("<Ii", 5, v)
    at = 0
    for name, a in tensors.items():
        shape = a.shape[::-1]
        head += text(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", types[a.dtype], at)
        at += (a.nbytes + ALIGN - 1) // ALIGN * ALIGN
    with path.open("wb") as f:
        f.write(head + b"\0" * (-len(head) % ALIGN))
        for a in tensors.values():
            f.write(a.tobytes() + b"\0" * (-a.nbytes % ALIGN))


def rope_factors(cos: torch.Tensor, sin: torch.Tensor, pos: torch.Tensor, unit: int) -> np.ndarray:
    """Recover each dimension's frequency from the stored cos, sin; return standard / actual frequency. Positions are integer multiples of 1 / unit."""
    d, first = cos.shape[1], int((pos > 0).nonzero()[0])
    base = 10000.0 ** (-torch.arange(d).double() / d)
    wrap = lambda x, p: (x + p / 2) % p - p / 2
    step = float(pos[first])
    ang = torch.atan2(sin.double(), cos.double())
    f = base + wrap(ang[first] / step - base, 2 * torch.pi / step)
    for far in (2, 4, 8, 16, 32, 64, 128, 256, len(pos) - 1):      # refine with ever farther positions
        if first < far < len(pos):
            f = f + wrap(ang[far] - f * pos[far], 2 * torch.pi) / pos[far]
    f = base + wrap(f - base, 2 * torch.pi / min(step, 1 / unit if step < 1 else step))
    err = max(((pos[:, None] * f).cos() - cos).abs().max().item(), ((pos[:, None] * f).sin() - sin).abs().max().item())
    if err > 1e-3:
        raise ValueError(f"position embedding does not match, max error {err:.2e}")
    return np.ascontiguousarray((base / f).float().numpy())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--half", action="store_true", help="store matrices in 16 bits, halving the file; the NPU uses 16 bits anyway")
    ap.add_argument("--ref", default="")
    ap.add_argument("--spec", default="", help=".npy of a real spectrum [1, 4, 1024, T]; random data if omitted")
    a = ap.parse_args()
    m = torch.load(a.model, map_location="cpu", weights_only=False).eval()
    np32 = lambda t: np.ascontiguousarray(t.detach().float().numpy())
    out: dict[str, np.ndarray] = {}
    bands = torch.tensor([float(i) for i in range(m.first)] + [m.first + 2 * j + 0.5 for j in range((m.bands - m.first) // 2)]).double()

    def lin(name: str, layer) -> None:
        out[name + ".w"] = np32(layer.weight)
        if layer.bias is not None:
            out[name + ".b"] = np32(layer.bias)

    def block(name: str, b) -> None:
        for k in ("q", "k", "v", "gate", "out"):
            lin(f"{name}.{k}", getattr(b.attn, k))
        lin(f"{name}.ffa", b.ff.a)
        lin(f"{name}.ffb", b.ff.b)
        for k, n in (("n1", b.attn.norm), ("n2", b.ff.norm), ("n3", b.norm)):
            if n.pre != 1.0:
                raise ValueError("normalization with prescale is not supported")
            out[f"{name}.{k}"] = np32(n.g)
        # leave the position embedding to the backend: integer positions plus each dimension's actual-to-standard frequency ratio
        t = b.attn.cos.shape[0]
        pos, unit = (bands, 2) if t == len(bands) else (torch.arange(t).double() * (m.frames / t), 1)
        out[f"pos.{t}"] = (pos * unit).round().int().numpy()
        out[f"{name}.rope"] = rope_factors(b.attn.cos, b.attn.sin, pos, unit)

    for i in (0, 1):
        block(f"early.{i}", m.early[i])
        lin(f"early_map.{i}", m.early_map[i])
        block(f"mid_t.{i}", m.mid_t[i])
        block(f"mid_b.{i}", m.mid_b[i])
        block(f"late_t.{i}", m.late_t[i])
        block(f"late_b.{i}", m.late_b[i])
        lin(f"coarse.{i}", m.coarse[i])
    lin("detail", m.detail)
    for i in range(m.bands):
        out[f"in.{i}.g"] = np32(m.in_norm[i].g)
        lin(f"in.{i}", m.in_proj[i])
        for j, layer in enumerate(m.mask_net[i]):
            lin(f"mask.{i}.{j}", layer)
    out["inv"] = np32(m.inv)
    out["ranges"] = np.array(m.ranges, dtype=np.int32)
    kv = {"nvs.frames": m.frames, "nvs.bands": m.bands, "nvs.bins": m.bins, "nvs.dim": m.dim, "nvs.first": m.first,
          "nvs.heads": m.early[0].attn.h, "nvs.head_dim": m.early[0].attn.dh, "nvs.local": m.early[0].attn.local}
    if a.half:
        out = {k: v.astype(np.float16) if k.endswith(".w") else v for k, v in out.items()}
    path = pathlib.Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_gguf(path, kv, out)
    print(path, round(path.stat().st_size / 1e6, 1), "MB", kv)
    if a.ref:
        if a.spec:
            x = torch.from_numpy(np.load(a.spec)).float()
        else:
            x = torch.randn(1, 4, m.bins - 1, m.frames, generator=torch.Generator().manual_seed(0))
        with torch.inference_mode():
            y = m(x)
        np32(x).tofile(a.ref + ".in.f32")
        np32(y).tofile(a.ref + ".out.f32")
        print("reference input/output", tuple(x.shape), float(y.abs().mean()))


if __name__ == "__main__":
    main()
