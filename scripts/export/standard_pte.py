"""Export the model to an ExecuTorch .pte (XNNPACK backend) and report the ops XNNPACK did not take.

Install the export dependencies first:
    python scripts/export/standard_pte.py --tiers S M            # random weights, for speed tests only
  python scripts/export/standard_pte.py --ckpt best.pt --out export/nvs-m-v1.pte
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

from nvs import ROOT
from nvs.checkpoint import load_model
from nvs.config import TIERS
from nvs.model import build_model, example_input


def load_for_export(ckpt: str) -> torch.nn.Module:
    """Load trained weights (EMA) and swap in the hand-written deployment LayerNorm: same values, but XNNPACK can take it."""
    trained, cfg, info = load_model(ckpt)
    cfg = cfg.with_(attn_norm="ln_manual")
    model = build_model(cfg)
    model.load_state_dict(trained.state_dict(), strict=True)
    model.eval()
    x = example_input(cfg)
    with torch.inference_mode():
        diff = (model(x) - trained(x)).abs().max().item()
    if diff > 1e-3:
        raise SystemExit(f"output changed by {diff:.2e} after swapping LayerNorm, cannot export")
    print(f"[{cfg.name}] weights from {ckpt}, training step {info.get('step')}, LayerNorm swap error {diff:.2e}")
    return model


def export(tier: str, variant: dict, suffix: str, ckpt: str = "", out_path: str = "") -> pathlib.Path:
    if ckpt:
        model = load_for_export(ckpt)
        cfg = model.cfg
        tier = cfg.name
    else:
        cfg = TIERS[tier].with_(**variant)
        torch.manual_seed(0)
        model = build_model(cfg).eval()
    x = example_input(cfg)
    ep = torch.export.export(model, (x,))
    edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    info = get_delegation_info(edge.exported_program().graph_module)
    df = info.get_operator_delegation_dataframe()
    not_delegated = df[(df["occurrences_in_non_delegated_graphs"] > 0) & (df["op_type"] != "Total")]
    prog = edge.to_executorch()
    out = pathlib.Path(out_path) if out_path else ROOT / "export" / f"nvs_{tier}{suffix}_fp32.pte"
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(prog.buffer)
    print(f"[{tier}{suffix}] {out.name}: {out.stat().st_size / 1e6:.1f} MB, "
          f"XNNPACK subgraphs {info.num_delegated_subgraphs}, delegated nodes {info.num_delegated_nodes}, non-delegated nodes {info.num_non_delegated_nodes}")
    if len(not_delegated):
        left = ", ".join(f"{r.op_type} x{r.occurrences_in_non_delegated_graphs}" for r in not_delegated.itertuples())
        print(f"[{tier}{suffix}] non-delegated ops: {left}")

    # run once with the ExecuTorch runtime on this machine to check the output
    from executorch.runtime import Runtime

    method = Runtime.get().load_program(str(out)).load_method("forward")
    with torch.inference_mode():
        ref = model(x).numpy()
    got = np.asarray(method.execute([x])[0])
    print(f"[{tier}{suffix}] max abs error vs PyTorch {np.abs(got - ref).max():.2e}")
    times = []
    for i in range(8):
        t0 = time.perf_counter()
        method.execute([x])
        if i >= 2:
            times.append(time.perf_counter() - t0)
    med = sorted(times)[len(times) // 2]
    print(f"[{tier}{suffix}] local ExecuTorch (XNNPACK, default threads): {med * 1000:.0f} ms per window, {cfg.window_seconds / med:.1f}x real time")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="*", default=list(TIERS))
    ap.add_argument("--act", default="")
    ap.add_argument("--attn-norm", default="")
    ap.add_argument("--conv-norm", default="")
    ap.add_argument("--ckpt", default="", help="trained checkpoint; if given, --tiers and the structure switches are ignored")
    ap.add_argument("--out", default="", help="output file, used only with --ckpt")
    args = ap.parse_args()
    if args.ckpt:
        export("", {}, "", args.ckpt, args.out)
        return
    variant, suffix = {}, ""
    if args.act:
        variant["act"] = args.act
        suffix += f"_{args.act}"
    if args.attn_norm:
        variant["attn_norm"] = args.attn_norm
        suffix += f"_{args.attn_norm}"
    if args.conv_norm:
        variant["conv_norm"] = args.conv_norm
        suffix += f"_{args.conv_norm}"
    for t in args.tiers:
        export(t, variant, suffix)


if __name__ == "__main__":
    main()
