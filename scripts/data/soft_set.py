"""New test set: singers unseen in training x vocal-free accompaniment unseen in training (experiment E33, docs/experiments.md). The truth is synthetic, so exact.

    python scripts/data/soft_set.py        # writes data/softset/<dev or sealed>/<number>/{mixture,vocals}.wav and data/softset/list.json

Half use quiet, sparse accompaniment (vocals 0 to 15 dB louder), half normal accompaniment (-6 to 10 dB). Clips are 24 s, fixed random seed.
Two parts with disjoint singers and accompaniment: dev is for choosing designs, sealed is run once at final acceptance. Neither is trained on.
"""
from __future__ import annotations

import json
import pathlib


import numpy as np
import soundfile as sf

from nvs import ROOT
from nvs.audio import block_rms_db, read_crop
from nvs.data import load_manifest
from nvs.dry import active_rms, produce, squeeze_gain

SR, SECONDS, EACH = 44100, 24, 20
SINGERS = {"dev": {"M4-Soprano-1", "JA-Tenor-1"}, "sealed": {"M4-Tenor-4", "EN-Alto-1"}}


def main() -> None:
    rng = np.random.default_rng(20261219)
    data = str(ROOT / "data")
    songs = [e for e in load_manifest([str(ROOT / "data/manifests/singers.jsonl")], data, "val") if e["frames"] > SECONDS * SR]
    by: dict[str, list[dict]] = {}
    for e in songs:
        by.setdefault(e["singer"], []).append(e)
    quiet = {e["id"]: e for e in load_manifest([str(ROOT / "data/manifests/fma_full.jsonl")], data, "val") if e.get("act") and max(e["act"]) < -50 and e.get("seek") and "share" not in e.get("license", "").lower() and e["frames"] > (SECONDS + 2) * SR}
    sparse = {k: v for k, v in json.loads((ROOT / "data/hard/sparse.json").read_text(encoding="utf-8"))["val"].items() if k in quiet}
    print(f"held-out songs {len(songs)}, singers {sorted(by)}, {len(quiet)} accompaniment tracks, {len(sparse)} of them quiet and sparse")
    rows = []
    for kind, part in ((k, p) for k in ("soft", "full") for p in ("dev", "sealed")):
        names = sorted(SINGERS[part])
        pool = sorted(sparse) if kind == "soft" else sorted(quiet.keys() - sparse.keys())
        order = pool[("dev", "sealed").index(part)::2]
        order = [order[k] for k in rng.permutation(len(order))]
        order = (order * EACH)[:EACH]
        for k, tid in enumerate(order):
            e, s = quiet[tid], by[names[k % len(names)]]
            s = s[int(rng.integers(len(s)))]
            n, total = SECONDS * SR, int(e["frames"])
            at = int(sparse[tid][int(rng.integers(len(sparse[tid])))]) * SR - n // 2 if kind == "soft" else int(rng.integers(0, total - n))
            i = read_crop(e["src"], min(max(0, at), total - n), n)
            v = produce(read_crop(s["vocals"], int(rng.integers(0, s["frames"] - n)), n)[0], rng)
            ratio = float(rng.uniform(0, 15) if kind == "soft" else rng.uniform(-6, 10))
            v = v * (active_rms(i) / max(active_rms(v), 1e-5) * 10 ** (ratio / 20))
            if k % 3 == 0:
                g = squeeze_gain(v + i, 6, 2.5, 15, 150)
                v, i = v * g, i * g
            top = 0.9 / max(float(np.abs(v + i).max()), 1e-4)
            d = ROOT / f"data/softset/{part}/{kind}{k:02d}"
            d.mkdir(parents=True, exist_ok=True)
            sf.write(str(d / "mixture.wav"), ((v + i) * top).T, SR, subtype="FLOAT")
            sf.write(str(d / "vocals.wav"), (v * top).T, SR, subtype="FLOAT")
            rows.append({"id": f"{part}/{d.name}", "singer": s["singer"], "song": s["title"], "inst": tid, "ratio_db": round(ratio, 1)})
    (ROOT / "data/softset/list.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    man = [{"id": f"soft/{d.name}", "frames": SECONDS * SR, "split": "val", "vocals": f"softset/dev/{d.name}/vocals.wav", "mix": f"softset/dev/{d.name}/mixture.wav",
            "act": block_rms_db(read_crop(d / "vocals.wav", 0, SECONDS * SR))} for d in sorted((ROOT / "data/softset/dev").iterdir())]
    (ROOT / "data/manifests/soft_dev.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man), encoding="utf-8")
    print(f"wrote {len(rows)} clips")


if __name__ == "__main__":
    main()
