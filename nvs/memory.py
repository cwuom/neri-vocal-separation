"""GPU memory cap.

On Windows the driver does not report an error when GPU memory runs out; it moves data to system memory ("shared GPU memory") and speed drops by 10x.
So we cap the process: going over fails at once with out of memory. The cap must be based on what other programs are using right now.

Note: on Windows torch.cuda.mem_get_info() does not see other processes' usage (with another process holding 6 GB it still reported 14.7 GB free),
so the whole-card usage from nvidia-smi is used here.
"""

from __future__ import annotations

import subprocess

import torch

GB = 2**30


def _used_by_all() -> int | None:
    """GPU memory currently in use on the whole card (bytes). None if it cannot be read."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits",
                              f"--id={torch.cuda.current_device()}"], capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().splitlines()[0]) * 2**20
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def cap_to_free(max_fraction: float = 0.95, headroom_gb: float = 0.5) -> dict:
    """Cap this process's GPU memory at min(total x max_fraction, total - used by others - headroom). Returns the values (GB)."""
    free, total = torch.cuda.mem_get_info()
    mine = torch.cuda.memory_reserved()
    used = _used_by_all()
    others = max(0, used - mine) if used is not None else max(0, total - free - mine)
    cap = max(min(total * max_fraction, total - others - headroom_gb * GB), 1 * GB)
    torch.cuda.set_per_process_memory_fraction(cap / total)
    return {"vram_total_gb": round(total / GB, 2), "vram_others_gb": round(others / GB, 2), "vram_cap_gb": round(cap / GB, 2)}
