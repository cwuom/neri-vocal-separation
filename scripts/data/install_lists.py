"""Puts the track lists of the released model from repro/lists into data/, where the training scripts look for them. Existing files are kept.

  python scripts/data/install_lists.py

The lists only hold track ids, relative paths, loudness per second and licences. The audio has to be fetched as described in docs/training.md.
"""
from __future__ import annotations

import gzip

from nvs import ROOT

SRC = ROOT / "repro/lists"
MANIFESTS = "fma_full fma_full_sources musdb_train v5_new v5_clean v6_clean singers soft_dev".split()


def main() -> None:
    jobs = [(SRC / f"{n}.jsonl.gz", ROOT / f"data/manifests/{n}.jsonl") for n in MANIFESTS] + [(SRC / f"{n}.json", ROOT / f"data/hard/{n}.json") for n in ("pu_b", "ok")]
    for src, dst in jobs:
        if dst.exists():
            print("kept", dst.relative_to(ROOT))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(gzip.decompress(src.read_bytes()) if src.suffix == ".gz" else src.read_bytes())
        print("wrote", dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
