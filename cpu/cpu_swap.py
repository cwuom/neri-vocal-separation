"""Swap the SME2 packing function (cpu/fast_pack.h) into ExecuTorch on a Mac, run the whole model alternating old and new, check the output and compare single-thread time.

  python cpu/cpu_swap.py nvs-p-v4.pte [rounds]

Changes only function pointers in this process's memory, not the installed library. The M5 and the OnePlus 15 chip both have SME, but absolute speed does not carry over.
Written for executorch 1.6.0 on macOS arm64: main() lists the data ranges of that one library where the function tables sit.
"""
import ctypes as C
import pathlib
import re
import struct
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
import torch
from executorch.extension.pybindings import portable_lib as P

LIB = pathlib.Path(P.__file__).parents[2] / "lib/libexecutorch_backend_xnnpack.dylib"
KAI = "kai_run_lhs_quant_pack_qai8dxp_f32"


def wrapper_offset() -> int:
    """The small XNNPACK wrapper that jumps straight to KleidiAI's packing function; the tables hold its address"""
    t = subprocess.run(["xcrun", "llvm-objdump", "-d", "--no-show-raw-insn", str(LIB)], capture_output=True, text=True, check=True).stdout.splitlines()
    at = [i for i, l in enumerate(t) if re.search(rf"\tb\t0x[0-9a-f]+ <_{KAI}>", l)]
    assert len(at) == 1, at
    addr = lambda l: int(l.split(":")[0], 16)
    assert "ldr\tx8, [sp]" in t[at[0] - 2] and "str\tx8, [sp]" in t[at[0] - 1], t[at[0] - 3:at[0] + 1]
    return addr(t[at[0] - 2])


def main() -> None:
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    P._unsafe_reset_threadpool(1)
    x = torch.randn(1, 4, 1024, 768, generator=torch.Generator().manual_seed(0)) * 5
    models = {"old": P._load_for_executorch(sys.argv[1])}
    models["old"].run_method("forward", (x,))                   # XNNPACK fills its function tables on the first run
    lib = C.CDLL(str(LIB))
    nm = subprocess.run(["nm", str(LIB)], capture_output=True, text=True, check=True).stdout
    base = C.cast(getattr(lib, KAI), C.c_void_p).value - int(re.search(rf"^([0-9a-f]+) . _{KAI}$", nm, re.M)[1], 16)
    ours = C.CDLL(str(ROOT / "build/cpu/libfastpack.dylib"))
    C.c_void_p.in_dll(ours, "nvs_old").value = C.cast(getattr(lib, KAI), C.c_void_p).value
    new, old = C.cast(ours.nvs_pack_swap, C.c_void_p).value, base + wrapper_offset()
    places = []
    for start, size in ((0x1c0000, 0x4de8), (0x1c4de8, 0x2bc88), (0x1f0a70, 0x38)):
        raw = C.string_at(base + start, size)
        places += [base + start + i for i in range(0, size - 7, 8) if struct.unpack_from("<Q", raw, i)[0] == old]
    print("found", len(places), "places in the function tables", flush=True)
    assert places
    # the function is read from the table on every run, so switch before each round and check which one was really called
    calls, m = (C.c_long * 2).in_dll(ours, "nvs_calls"), models["old"]

    def run(kind: str):
        for p in places:
            C.c_uint64.from_address(p).value = new if kind == "new" else old
        before, a = calls[1], time.process_time()
        y = m.run_method("forward", (x,))[0]
        dt, used = (time.process_time() - a) * 1000, calls[1] - before
        assert (used > 0) == (kind == "new") and calls[0] == 0, (kind, used, calls[0])
        return y, dt, used

    kinds = ("old", "new")
    out = {k: run(k) for k in kinds}
    ya, yb = out["old"][0].clone(), run("new")[0].clone()
    print("new function called", out["new"][2], "times per window; output identical:", torch.equal(ya, yb) and torch.equal(ya, run("old")[0]), flush=True)
    t = {k: [] for k in kinds}
    for r in range(rounds):
        for k in kinds[:: 1 if r % 2 else -1]:
            t[k].append(run(k)[1])
    med = {k: sorted(v)[len(v) // 2] for k, v in t.items()}
    for k, v in t.items():
        print(f"{k}: median {med[k]:.0f} ms, fastest {min(v):.0f}, slowest {max(v):.0f}")
    print(f"{100 * (1 - med['new'] / med['old']):.1f}% less time; faster in {sum(b < a for a, b in zip(t['old'], t['new']))} / {rounds} rounds")


if __name__ == "__main__":
    main()
