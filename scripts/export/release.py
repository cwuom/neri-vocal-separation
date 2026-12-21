"""Build the files to upload to the GitHub release: manifest, models and one runtime archive per ABI.

  python scripts/export/release.py --model m=export/nvs-m-v1.pte --model p=export/nvs-p-v5.pte --version p=5 --notice NOTICE.txt --out release/mine

Upload the output directory as is. The runtime comes from third_party/et-android (ExecuTorch 1.5.1 and its dependency AARs from Maven Central, unpacked there).
Hashes must match the ones hard-coded in the app, otherwise packaging is refused. npu/package.sh adds the NPU files to the manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import zipfile


from nvs import ROOT
from nvs.config import SAMPLE_RATE, TIERS

SCHEMA = 1
RUNTIME_ID = "executorch-1.5.1"

# same as the built-in hashes of KaraokeRuntimeCatalog in NeriPlayer; change one, change the other
RUNTIME_LIBRARIES = {
    "arm64-v8a": {
        "libc++_shared.so": "3e852764502d06e0cf1080d532ae7c608b7649d946a3a9d7e84e3d4b7d683214",
        "libfbjni.so": "a9e35ba55d3f956920281f519385f8a72475ee24819799cb08375fdd4cce2b22",
        "libexecutorch.so": "fdc7a5f29c8d9e62789dfa6a988585e43149d1682c7d04d230f77c7d7ee46f6a",
    },
    "x86_64": {
        "libc++_shared.so": "0a2c7afa35b183fdd5a3cb20e2080ad54cbea06c2a4f0bc8f122cb7d1e9e0b9f",
        "libfbjni.so": "a51410366a0394e05bc04052cfb237c70dcf7d4d53a56e1d00a041436cb0b653",
        "libexecutorch.so": "017c46b98ac9e52acc6ced3f0a4e52146e22e81cc5fb15b1f81320ffee460b6c",
    },
}

# tier name in the manifest, compute (GMAC per second of audio) and extra memory after loading, see docs/experiments.md
# the app uses these to check for enough memory and shows them to the user; all are rounded OnePlus 15 measurements
MODELS = {
    "m": {"config": "M", "tier": "standard", "memoryMb": 115},
    # Ultra tier: fine-tuned from musetric/mel-band-roformer-duality-student (Apache-2.0); releases must carry attribution and a data statement
    "p": {
        "tier": "ultra", "memoryMb": 315, "notice": True,
        "fftSize": 2048, "hop": 441, "bins": 1024, "frames": 768, "gmacsPerSecond": 50.7,
    },
}

def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def describe(path: pathlib.Path) -> dict:
    return {"file": path.name, "size": path.stat().st_size, "sha256": sha256(path)}


def find_library(abi: str, name: str, expected: str) -> pathlib.Path:
    """A file of the same name may be in both AARs; pick the one the app accepts by hash."""
    candidates = [p for p in (ROOT / "third_party" / "et-android").rglob(name) if p.parent.name == abi]
    for path in candidates:
        if sha256(path) == expected:
            return path
    raise SystemExit(f"no {abi}/{name} with a matching hash (checked {len(candidates)} files)")


def pack_runtime(abi: str, out_dir: pathlib.Path) -> dict:
    out = out_dir / f"nvs-runtime-{RUNTIME_ID}-{abi}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, expected in RUNTIME_LIBRARIES[abi].items():
            # fixed timestamp, so repackaging gives byte-identical files
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, find_library(abi, name, expected).read_bytes())
    return describe(out)


def gmacs_per_second(config: str) -> float:
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    from nvs.model import build_model, example_input

    cfg = TIERS[config]
    model = build_model(cfg).eval()
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        model(example_input(cfg))
    return round(counter.get_total_flops() / 2 / 1e9 / cfg.window_seconds, 2)


def add_model(key: str, source: pathlib.Path, version: int, out_dir: pathlib.Path, notice: str) -> dict:
    meta = MODELS[key]
    target = out_dir / f"nvs-{key}-v{version}.pte"
    shutil.copyfile(source, target)
    if meta.get("notice"):
        (out_dir / f"nvs-{key}-v{version}-NOTICE.txt").write_text(pathlib.Path(notice).read_text(encoding="utf-8"), encoding="utf-8")
        shutil.copyfile(ROOT / "third_party" / "Apache-2.0.txt", out_dir / "LICENSE-Apache-2.0.txt")
    entry = {
        "id": f"nvs-{key}-v{version}", "tier": meta["tier"], **describe(target),
        "memoryMb": meta["memoryMb"], "sampleRate": SAMPLE_RATE,
    }
    if "config" not in meta:
        return entry | {k: meta[k] for k in ("fftSize", "hop", "bins", "frames", "gmacsPerSecond")}
    cfg = TIERS[meta["config"]]
    return entry | {
        "fftSize": cfg.n_fft, "hop": cfg.hop, "bins": cfg.n_bins, "frames": cfg.frames,
        "gmacsPerSecond": gmacs_per_second(meta["config"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, metavar="m=file.pte", help="m (Standard) or p (Ultra), may be repeated")
    ap.add_argument("--version", action="append", default=[], metavar="p=5", help="model version, goes into file name and model id; add one when weights change, default 1")
    ap.add_argument("--notice", default="", help="attribution and training-data statement released with the Ultra tier")
    ap.add_argument("--abis", nargs="*", default=["arm64-v8a", "x86_64"])
    ap.add_argument("--out", default=str(ROOT / "release"))
    args = ap.parse_args()

    models = {}
    for item in args.model:
        key, _, path = item.partition("=")
        if key not in MODELS or not pathlib.Path(path).is_file():
            ap.error(f"bad --model syntax or missing file: {item}")
        models[key] = pathlib.Path(path)
    if "p" in models and not args.notice:
        ap.error("Ultra base weights are Apache-2.0 and use-restricted data such as MUSDB18-HQ was used; attach a statement with --notice")
    versions = {k: int(v) for k, _, v in (item.partition("=") for item in args.version)}
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": SCHEMA,
        "runtime": {"id": RUNTIME_ID, "packages": {abi: pack_runtime(abi, out_dir) for abi in args.abis}},
        "models": [add_model(key, models[key], versions.get(key, 1), out_dir, args.notice) for key in MODELS if key in models],
    }
    (out_dir / "nvs-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print(f"output directory: {out_dir}")
    for path in sorted(out_dir.iterdir()):
        print(f"  {path.name:48s} {path.stat().st_size / 1e6:8.2f} MB")


if __name__ == "__main__":
    main()
