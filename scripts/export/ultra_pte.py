"""Export the pruned model's deployment form (nvs/pooled.py) to an ExecuTorch .pte. Install the export dependencies first.

The input file comes from scripts/export/ultra_graph.py (we made it ourselves, so unpickling a whole module is allowed).
  python scripts/export/ultra_pte.py --model build/pooled/deploy_1024.pt --out export/pooled_1024_fp32.pte
"""

from __future__ import annotations

import argparse
import pathlib
import time


import numpy as np
import torch
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.devtools.backend_debug import get_delegation_info
from executorch.exir import to_edge_transform_and_lower


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--slab-half", type=int, default=4)
    ap.add_argument("--slab-quarter", type=int, default=13)
    ap.add_argument("--int8", action="store_true", help="8-bit weights in linear layers, per-frame dynamic 8-bit activations")
    ap.add_argument("--early-bands", type=int, default=13)
    ap.add_argument("--rows-time", type=int, default=13)
    ap.add_argument("--rows-band", type=int, default=128)
    ap.add_argument("--no-run", action="store_true")
    ap.add_argument("--fuse", action="store_true", help="merge q, k, v and gate so the input is packed once (nvs/pooled_fast.py)")
    ap.add_argument("--float-gate", action="store_true", help="the gate has only a few outputs, not worth quantizing and packing the input again for it; keep float")
    ap.add_argument("--fold-gain", action="store_true", help="fold normalization coefficients into the linear layers")
    args = ap.parse_args()
    m = torch.load(args.model, map_location="cpu", weights_only=False).eval()
    for b in m.mid_t:
        b.attn.slab = args.slab_quarter
    for b in m.late_t:
        b.attn.slab = args.slab_half
    m.early_bands = args.early_bands
    for b in (*m.late_t, *m.mid_t):
        b.rows = args.rows_time
    for b in (*m.late_b, *m.mid_b):
        b.rows = args.rows_band
    x = torch.randn(1, 4, m.bins - 1, m.frames, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        ref = m(x)
    if args.fuse or args.fold_gain:
        from nvs.pooled_fast import speed_up

        speed_up(m, args.fuse, args.fold_gain)
        with torch.inference_mode():
            y = m(x)
        print(f"diff from the original after rewriting {float(10 * torch.log10(ref.pow(2).sum() / (y - ref).pow(2).sum())):.1f} dB", flush=True)
    if args.int8:
        from torchao.quantization import Int8DynamicActivationIntxWeightConfig, quantize_
        from torchao.quantization.granularity import PerAxis

        quantize_(m, Int8DynamicActivationIntxWeightConfig(weight_dtype=torch.int8, weight_granularity=PerAxis(0)),
                  filter_fn=lambda mod, name: isinstance(mod, torch.nn.Linear) and not (args.float_gate and name.endswith("gate")))
        with torch.inference_mode():
            y = m(x)
        print(f"diff from the original after quantization, in PyTorch {float(10 * torch.log10(ref.pow(2).sum() / (y - ref).pow(2).sum())):.1f} dB (random input)", flush=True)
    if args.half:
        m, x = m.half(), x.half()
    t0 = time.perf_counter()
    ep = torch.export.export(m, (x,))
    print(f"export {time.perf_counter() - t0:.0f}s", flush=True)
    edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    info = get_delegation_info(edge.exported_program().graph_module)
    df = info.get_operator_delegation_dataframe()
    left = df[(df["occurrences_in_non_delegated_graphs"] > 0) & (df["op_type"] != "Total")]
    print(f"subgraphs {info.num_delegated_subgraphs}, delegated {info.num_delegated_nodes}, not delegated {info.num_non_delegated_nodes}")
    print("not delegated:", ", ".join(f"{r.op_type} x{r.occurrences_in_non_delegated_graphs}" for r in left.itertuples()), flush=True)
    prog = edge.to_executorch()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        prog.write_to_file(f)
    print(f"{out.name}: {out.stat().st_size / 1e6:.1f} MB, shared memory pools {[b / 1e6 for b in prog.executorch_program.execution_plan[0].non_const_buffer_sizes]} MB", flush=True)
    if args.no_run:
        return
    from executorch.runtime import Runtime

    method = Runtime.get().load_program(str(out)).load_method("forward")
    for i in range(3):
        t0 = time.perf_counter()
        y = method.execute([x])[0]
        dt = time.perf_counter() - t0
    y = torch.as_tensor(np.asarray(y)).float() if not isinstance(y, torch.Tensor) else y.float()
    snr = 10 * torch.log10(ref.pow(2).sum() / (y - ref).pow(2).sum())
    print(f"local {dt:.2f} s per window, diff from PyTorch {float(snr):.1f} dB")


if __name__ == "__main__":
    main()
