"""Measure speed on the phone; can mimic chips lacking some instructions (android/bench/hwcap_mask.c) or use only the middle cores.

  python3 android/bench/phone_speed.py nvs-p-v5.pte --device <serial> --out results/speed.json

The phone needs, in /data/local/tmp/nvs-bench/: the models, phone_check.jar (build-phone-check.sh), libhwcap_mask.so (build-tools.sh) and the three libraries of the CPU package.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess

from phone_energy import R, command, window

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--device", required=True, help="serial number from adb devices")
ap.add_argument("--runs", type=int, default=7)
ap.add_argument("--settings", nargs="*", default=["none::1", "sme::1", "sme::2", "sme:3f:2", "i8mm:3f:2"], help="masked instructions:pinned cores:threads")
ap.add_argument("--out", default="")
a = ap.parse_args()
rows = []
for s in a.settings:
    mask, pin, threads = s.split(":")
    for m in a.models:
        c = command(m, int(threads), a.runs)
        if mask != "none":
            c = f"NVS_HWCAP_MASK={mask} LD_PRELOAD={R}/libhwcap_mask.so {c}"
        if pin:
            c = f"taskset {pin} sh -c '{c}'"
        out = subprocess.run(["adb", "-s", a.device, "shell", f"cd {R} && {c} 2>&1"], capture_output=True, text=True).stdout
        j = json.loads([l for l in out.splitlines() if l.startswith("{")][0])
        row = {"model": m, "mask": mask, "pin": pin, "threads": int(threads), **{k: j[k] for k in ("median_ms", "min_ms") if k in j}, "ms_per_s": round(j["median_ms"] / window(m), 1),
               "x_realtime": round(window(m) * 1000 / j["median_ms"], 2), "peak_mb": j.get("peak_mb") or j.get("peak")}
        rows.append(row); print(json.dumps(row, ensure_ascii=False), flush=True)
if a.out:
    pathlib.Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
