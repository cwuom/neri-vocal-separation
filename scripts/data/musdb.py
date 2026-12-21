"""Download mixtures and vocals of the MUSDB18-HQ training part and write the training manifest. Run it on the machine with the CUDA GPU.

Source: musdb18hq.zip in Zenodo record 3338373; only mixture.wav and vocals.wav under train/ are taken.
License: educational and non-commercial use only. Weights trained on it must be released marked non-commercial.
The 14 official validation tracks are marked val and not trained on; the 50 test tracks are not in this manifest.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys

from nvs import ROOT
from nvs.evaluation import VALID
URL = "https://zenodo.org/records/3338373/files/musdb18hq.zip"
OUT = ROOT / "data/musdb18hq"


def main() -> None:
    import numpy as np
    import soundfile as sf

    members = OUT / "members_train.txt"
    listing = subprocess.run([sys.executable, "scripts/data/fetch.py", "zip-list", URL, "--match", "train/", "--ends", "/mixture.wav", "/vocals.wav", "--show", "0", "--save", str(members)],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    count = sum(1 for l in members.read_text(encoding="utf-8").splitlines() if l.strip()) if members.exists() else 0
    print(listing.stdout[-300:], listing.stderr[-300:], f"{count} files listed", flush=True)
    if count != 200:
        sys.exit("wrong file count, stopping")
    rc = subprocess.run([sys.executable, "-u", "scripts/data/fetch.py", "zip-get", URL, "--members", str(members), "--out", str(OUT), "--conns", "8"], cwd=ROOT).returncode
    if rc:
        sys.exit(rc)
    rows = []
    for d in sorted((OUT / "train").iterdir()):
        v, sr = sf.read(d / "vocals.wav", dtype="float32", always_2d=True)
        assert sr == 44100 and sf.info(d / "mixture.wav").frames == len(v), d.name
        secs = len(v) // sr
        rms = np.sqrt((v[: secs * sr].reshape(secs, -1) ** 2).mean(1))
        rows.append({"id": f"musdb/{d.name}", "split": "val" if d.name in VALID else "train", "frames": len(v),
                     "vocals": f"musdb18hq/train/{d.name}/vocals.wav", "mix": f"musdb18hq/train/{d.name}/mixture.wav",
                     "act": [round(float(x), 1) for x in 20 * np.log10(rms + 1e-6)], "license": "MUSDB18-HQ, non-commercial"})
    out = ROOT / "data/manifests/musdb_train.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"done: {sum(r['split'] == 'train' for r in rows)} training tracks, {sum(r['split'] == 'val' for r in rows)} validation tracks", flush=True)


if __name__ == "__main__":
    main()
