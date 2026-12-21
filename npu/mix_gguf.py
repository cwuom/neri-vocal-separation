"""Turn selected matrices of an NPU weight file into 8 bits (ggml's Q8_0: one 16-bit scale per 32 values), leave the rest as is.

  python3 -I npu/mix_gguf.py in.gguf out.gguf 'mask\\.\\d+\\.[01]\\.w'
The pattern above picks mask head layers 0 and 1 and saves about 44 MB. The NPU's 8-bit arithmetic is coarser than a simulation on a computer, so measure on the phone.
Needs a runner and libnvsnpu.so whose loader keeps matrices that are already 8-bit (npu/net.h in this repository does).
"""
import re
import struct
import sys

import numpy as np

ALIGN, Q8_0, F16, F32 = 32, 8, 1, 0


def text(b: bytes, at: int):
    n = struct.unpack_from("<Q", b, at)[0]
    return b[at + 8: at + 8 + n].decode(), at + 8 + n


def read(path):
    b = open(path, "rb").read()
    assert b[:4] == b"GGUF"
    ver, nt, nkv = struct.unpack_from("<IQQ", b, 4)
    at, kv = 24, []
    for _ in range(nkv):
        k, at = text(b, at)
        t = struct.unpack_from("<I", b, at)[0]; at += 4
        if t == 8:
            v, at = text(b, at)
        elif t == 5:
            v = struct.unpack_from("<i", b, at)[0]; at += 4
        else:
            raise SystemExit(f"unknown key type {t} ({k})")
        kv.append((k, t, v))
    infos = []
    for _ in range(nt):
        name, at = text(b, at)
        nd = struct.unpack_from("<I", b, at)[0]; at += 4
        shape = struct.unpack_from(f"<{nd}Q", b, at); at += 8 * nd
        t, off = struct.unpack_from("<IQ", b, at); at += 12
        infos.append((name, shape, t, off))
    base = at + (-at % ALIGN)
    out = []
    for i, (name, shape, t, off) in enumerate(infos):
        end = infos[i + 1][3] if i + 1 < len(infos) else len(b) - base
        out.append([name, shape, t, b[base + off: base + end]])
    return kv, out


def q8_0(x: np.ndarray) -> bytes:
    """ggml's quantize_row_q8_0_ref: d = largest absolute value / 127, q = rounded half away from zero"""
    blk = x.astype(np.float32).reshape(-1, 32)
    d = np.abs(blk).max(1) / 127
    inv = np.where(d > 0, 1 / np.where(d > 0, d, 1), 0)
    q = np.trunc(blk * inv[:, None] + np.copysign(0.5, blk)).astype(np.int8)
    rec = np.zeros(blk.shape[0], dtype=[("d", "<f2"), ("q", "i1", 32)])
    rec["d"], rec["q"] = d.astype(np.float16), q
    return rec.tobytes()


def write(path, kv, tensors):
    t = lambda s: struct.pack("<Q", len(s.encode())) + s.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for k, ty, v in kv:
        head += t(k) + struct.pack("<I", ty) + (t(v) if ty == 8 else struct.pack("<i", v))
    at = 0
    for name, shape, ty, data in tensors:
        head += t(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", ty, at)
        at += len(data) + (-len(data) % ALIGN)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % ALIGN))
        for *_, data in tensors:
            f.write(data + b"\0" * (-len(data) % ALIGN))


def main():
    src, dst, pat = sys.argv[1:4]
    kv, tensors = read(src)
    n, saved = 0, 0
    for r in tensors:
        name, shape, ty, data = r
        if not re.fullmatch(pat, name):
            continue
        assert ty in (F16, F32) and shape[0] % 32 == 0, (name, shape, ty)
        count = int(np.prod(shape))
        x = np.frombuffer(data[: count * (2 if ty == F16 else 4)], np.float16 if ty == F16 else np.float32)
        r[2], r[3] = Q8_0, q8_0(x)
        n, saved = n + count, saved + len(data) - len(r[3])
    if not n:
        raise SystemExit(f"no tensor matches {pat}")
    write(dst, kv, tensors)
    print(f"{n / 1e6:.1f} M parameters now 8-bit, {saved / 1e6:.1f} MB smaller")


if __name__ == "__main__":
    main()
