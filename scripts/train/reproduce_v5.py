"""The whole recipe of nvs-p-v5, from the public pruned model to the released weights. Every stage leaves a marker, so an interrupted run continues where it stopped.

  python scripts/train/reproduce_v5.py --check        only check that the lists and audio files are there
  python scripts/train/reproduce_v5.py                everything, about 8 hours on one RTX 5070 Ti
  python scripts/train/reproduce_v5.py --dry-run      only print the commands

What has to exist before is in docs/training.md. The stage names are the ones used in the report and in repro/results.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys

from nvs import ROOT

COMMON = """--manifest data/manifests/fma_full.jsonl data/manifests/musdb_train.jsonl --no-sa --clean-inst 1 --p-real 0.5 --hard data/hard/pu_b.json --hard-ok data/hard/ok.json --p-hard 0.15
 --silence 0.1 --no-vocals 0.1 --remix 0.6 --shifted 0.3 --chunk 768 --batch 1 --accum 4 --soft data/manifests/soft_dev.jsonl --score musdb,soft --labels data/manifests/v5_new.jsonl
 --muon 1e-4 --lr 1e-5 --ema 0.998 --steps 1500 --warmup 100 --val-every 750 --log-every 100""".split()
SHORT = [*COMMON, *"--clean data/manifests/v5_clean.jsonl --save-every 750 --seed 5".split()]
DRY = "--dry data/manifests/singers.jsonl --p-dry".split()
THIRD = str(0.7 / 3)
ULTRA, TUNE, COMBINE = "scripts/train/ultra.py", "scripts/train/finetune.py", "scripts/train/combine.py"
MEAN70 = "runs/ab6_soup/mean70.pt"

STAGES = [
    # three short runs that differ in one thing each, then 70 % of the mean of their changes
    ("ab6_new", [ULTRA, "--run", "ab6_new", *SHORT]),
    ("ab6_dry", [ULTRA, "--run", "ab6_dry", *SHORT, *DRY, "0.25"]),
    ("ab6_local", [ULTRA, "--run", "ab6_local", *SHORT, *DRY, "0.25", "--local", "0.05"]),
    ("mean70", [COMBINE, "--base", "data/musetric-student", *(x for r in ("new", "dry", "local") for x in ("--add", THIRD, f"runs/ab6_{r}/last.pt")), "--out", MEAN70]),
    # a: penalties for collapsed partials and for spill, plus a discriminator
    ("e38_adv", [ULTRA, "--run", "e38_adv", *COMMON, *DRY, "0.5", *f"--clean data/manifests/v6_clean.jsonl --init {MEAN70} --quiet 0.3 --hole 0.3 --spill 0.8 --adv 0.5 --save-every 500 --workers 6 --seed 8".split()]),
    # b: 2000 clips on which the large teacher is clearly better, with its output as the answer
    ("mine_gap", ["scripts/data/mine_gap.py", *f"--student {MEAN70} --want 2000 --gap 2 --seed 44 --out data/gap/a".split()]),
    ("e43_gap", [TUNE, *f"--run e43_gap --data data/gap/a --init {MEAN70} --epochs 3 --batch 1 --accum 8 --seed 8".split()]),
    ("mhh", [COMBINE, "--base", MEAN70, "--add", "0.5", "runs/e38_adv/last.pt", "--add", "0.5", "runs/e43_gap/last.pt", "--out", "runs/mix/mhh.pt"]),
    # the same clips plus 400 without vocals, true vocals as the answer, and a loss on the worst level errors
    ("mine_still", ["scripts/data/mine_still.py", *"--want 400 --seed 45 --out data/gap/still".split()]),
    ("plan", None),
    ("e45c_dip", [TUNE, *"--run e45c_dip --data runs/e45c_dip/plan.json --init runs/mix/mhh.pt --truth --dip 1 --still 0.3 --seed 8".split()]),
    ("d80c", [COMBINE, "--base", MEAN70, "--add", "0.8", "runs/e45c_dip/last.pt", "--out", "runs/mix/d80c.pt"]),
    # 4800 windows made on the fly; the change of layers 2 and 3 only added leaked phrases, so it is left out
    ("e46c_l0", [TUNE, *"--run e46c_l0 --online 4800 --init runs/mix/d80c.pt --dip 1 --still 0.3 --seed 46".split()]),
    ("no23c", [COMBINE, "--base", MEAN70, "--add", "1", "runs/e46c_l0/last.pt", "--skip-layers", "2", "3", "--out", "runs/mix/no23c.pt"]),
    # only the output heads below 2 kHz, 40 % real songs answered by the teachers where they agree
    ("e60c", [TUNE, *"--run e60c --online 9600 --teach 0.4 --agree --agree-hi 2000 --low-heads 2000 --muon 2e-4 --lr 2e-5 --init runs/mix/no23c.pt --dip 1 --still 0.3 --seed 60".split()]),
]


def plan() -> None:
    """Two passes over the clips of data/gap/a and data/gap/still, in the order of the original run"""
    ids = [f"data/gap/{d}/{json.loads(line)['id']}" for d in ("a", "still") for line in (ROOT / f"data/gap/{d}/list.jsonl").open(encoding="utf-8")]
    order = []
    for e in range(2):
        random.Random(f"e45_dip{e}").shuffle(ids)
        order += ids
    out = ROOT / "runs/e45c_dip/plan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(order[: len(order) // 8 * 8]), encoding="utf-8")


def check() -> None:
    need = [f"data/manifests/{n}.jsonl" for n in ("fma_full", "musdb_train", "v5_new", "v5_clean", "v6_clean", "singers", "soft_dev")]
    need += ["data/hard/pu_b.json", "data/hard/ok.json", "data/pitch/v6.npz", "data/musetric-student/model.safetensors", "data/uvr/bs1297.ckpt", "data/uvr/bs1297.yaml",
             "third_party/msst/models/bs_roformer/bs_roformer.py"]
    missing = [f for f in need if not (ROOT / f).exists()]
    for f in need[:7]:
        if f in missing:
            continue
        entries = [json.loads(line) for line in (ROOT / f).open(encoding="utf-8") if line.strip()]
        files = [e[k] for e in entries for k in ("vocals", "src", "inst", "mix") if k in e]
        gone = [x for x in files if not (ROOT / "data" / x).exists()]
        print(f"{f}: {len(entries)} entries, {len(gone)} of {len(files)} audio files missing" + (f", first {gone[0]}" if gone else ""), flush=True)
        missing += gone[:1]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing) + "\nsee docs/training.md")
    print("everything is there", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--until", default="", choices=["", *(n for n, _ in STAGES)], help="stop after this stage")
    a = ap.parse_args()
    if not a.dry_run:
        check()
    if a.check:
        return
    marks = ROOT / "runs/reproduce_v5"
    if not a.dry_run:
        marks.mkdir(parents=True, exist_ok=True)
    for name, cmd in STAGES:
        if a.dry_run:
            print(f"# {name}\n" + ("python " + " ".join(cmd) if cmd else "(writes runs/e45c_dip/plan.json)"))
        elif not (marks / name).exists():
            print(f"== {name}", flush=True)
            if cmd is None:
                plan()
            else:
                resume = ["--resume"] if cmd[0] == ULTRA and (ROOT / "runs" / name / "last.pt").exists() else []
                subprocess.run([sys.executable, "-u", *cmd, *resume], cwd=ROOT, check=True)
            (marks / name).touch()
        if name == a.until:
            break
    if not a.dry_run:
        print("done: runs/e60c/last.pt. Next: scripts/eval/songs.py, then the export in docs/training.md", flush=True)


if __name__ == "__main__":
    main()
