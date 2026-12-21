"""Figures on how the model was made: lineage, training curves, data. Reads repro/results and repro/lists, writes docs/figures.

  python repro/figures/method.py [lineage training data]
"""
from __future__ import annotations

import gzip
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from style import INK, MODEL, RULE, SOFT, TWO, panel, plt, rules, save

RES, LISTS = HERE.parents[1] / "results", HERE.parents[1] / "lists"
RUN = {"ab6_new": ("#7d7d7d", "-", "o"), "ab6_dry": ("#257de0", "--", "s"), "ab6_local": ("#0d265a", ":", "^"), "e38_adv": ("#f47230", "-", "D"),
       "e43_gap": ("#7d7d7d", "-", "o"), "e45c_dip": ("#7d7d7d", "--", "o"), "e46c_l0": ("#257de0", "-", "s"), "e60c": ("#f47230", "-", "D")}


def lineage() -> None:
    """every stage of nvs-p-v5: gradient training, weight arithmetic, or data mining"""
    fig, ax = plt.subplots(figsize=(TWO, 3.15))
    ax.set(xlim=(0, 100), ylim=(0, 46.5))
    ax.axis("off")
    look = {"start": dict(fc="white", ec=INK, lw=1.0), "train": dict(fc="#d5e6fb", ec="#257de0", lw=0.8), "mix": dict(fc="white", ec=SOFT, lw=0.8, ls=(0, (3, 2))), "data": dict(fc="#f1f1f1", ec="#a8a8a8", lw=0.6), "end": dict(fc="#257de0", ec="#1b5fae", lw=1.0)}
    at = {}

    def box(name, x, y, w, kind, title, text="", h=6.6):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.8", **look[kind]))
        c = "white" if kind == "end" else INK
        ax.text(x, y + (1.25 if text else 0), title, ha="center", va="center", fontsize=6.8, color=c, weight="bold" if kind in ("start", "end") else "normal")
        if text:
            ax.text(x, y - 1.6, text, ha="center", va="center", fontsize=5.6, color=c if kind == "end" else SOFT)
        at[name] = (x, y, w, h)

    def link(a, b, side="h", **kw):
        (xa, ya, wa, ha), (xb, yb, wb, hb) = at[a], at[b]
        if side == "h":
            p, q = (xa + wa / 2, ya), (xb - wb / 2, yb)
        else:
            s = 1 if yb > ya else -1
            p, q = (xa, ya + s * ha / 2), (xb, yb - s * hb / 2)
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", lw=0.7, color=INK, shrinkA=0, shrinkB=0.5, **kw))

    box("base", 7, 34, 13, "start", "public model", "pruned, 105 M")
    for y, n, t in ((42, "ab6_new", "two-teacher labels"), (34, "ab6_dry", "+ dry vocals 25 %"), (26, "ab6_local", "+ local loss")):
        box(n, 26, y, 15, "train", n, t)
        link("base", n)
    box("mean70", 45, 34, 15, "mix", "mean70", "+ 0.7 of the mean")
    for n in ("ab6_new", "ab6_dry", "ab6_local"):
        link(n, "mean70")
    box("e38_adv", 65, 38.5, 16, "train", "e38_adv", "spill, hole, discriminator")
    box("e43_gap", 65, 29.5, 16, "train", "e43_gap", "teacher's best 2000 clips")
    link("mean70", "e38_adv")
    link("mean70", "e43_gap")
    box("mhh", 87, 34, 15, "mix", "mhh", "half of each change")
    link("e38_adv", "mhh")
    link("e43_gap", "mhh")
    box("mine_gap", 65, 20.5, 16, "data", "mine_gap", "9577 clips searched", 5.6)
    link("mine_gap", "e43_gap", "v")
    box("e45c", 87, 9, 15, "train", "e45c_dip", "worst level errors")
    link("mhh", "e45c", "v")
    box("d80c", 67, 9, 14, "mix", "d80c", "0.8 of the change")
    box("e46c", 48.5, 9, 15, "train", "e46c_l0", "4800 fresh windows")
    box("no23c", 30, 9, 14, "mix", "no23c", "without layers 2, 3")
    box("e60c", 9.5, 9, 17, "end", "e60c = nvs-p-v5", "heads below 2 kHz")
    for a, b in (("e45c", "d80c"), ("d80c", "e46c"), ("e46c", "no23c"), ("no23c", "e60c")):
        (xa, ya, wa, _), (xb, _, wb, _) = at[a], at[b]
        ax.annotate("", (xb + wb / 2, ya), (xa - wa / 2, ya), arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", lw=0.7, color=INK, shrinkA=0, shrinkB=0.5))
    for x, kind, t in ((3, "train", "gradient training"), (24, "mix", "weight arithmetic, no training"), (54, "data", "data mining")):
        ax.add_patch(FancyBboxPatch((x, 0.2), 3, 1.9, boxstyle="round,pad=0,rounding_size=0.4", **look[kind]))
        ax.text(x + 4, 1.1, t, va="center", fontsize=6.3, color=SOFT)
    save(fig, "lineage")


def training() -> None:
    """validation during the first four runs, and the training losses of the last ones"""
    runs = json.loads((RES / "training_logs.json").read_text(encoding="utf-8"))["runs"]
    fig, axes = plt.subplots(1, 4, figsize=(TWO, 2.15))
    for ax, letter, (part, key, title, unit) in zip(axes, "abc", (("musdb", "val_sdr_mean", "Validation, SDR", "vocal SDR, mean (dB)"), ("musdb", "inst_loss_db", "Validation, missing", "missing accompaniment (dB)"), ("no_vocals", "false_pct", "Validation, no vocals", "false removal (% of seconds)"))):
        for n in ("ab6_new", "ab6_dry", "ab6_local", "e38_adv"):
            c, ls, mk = RUN[n]
            pts = [(r["step"], r[part][key]) for r in runs[n] if "score" in r]
            ax.plot(*zip(*pts), color=c, ls=ls, marker=mk, ms=3, mfc="white", mew=0.9, label=n)
        panel(ax, letter, title)
        ax.set_xlabel("step")
        ax.set_ylabel(unit)
        ax.set_xticks([0, 750, 1500])
        rules(ax)
    ax = axes[3]
    for n in ("e45c_dip", "e46c_l0", "e60c"):
        c, ls, mk = RUN[n]
        ax.plot([r["step"] for r in runs[n]], [r["dip"] for r in runs[n]], color=c, ls=ls, marker=mk, ms=2.2, mfc="white", mew=0.7, label=n)
    panel(ax, "d", "Training, level errors")
    ax.set_xlabel("step")
    ax.set_ylabel("worst 5 % of level errors (dB)")
    ax.set_xticks([0, 600, 1200])
    rules(ax)
    fig.tight_layout(w_pad=0.7, rect=(0, 0.09, 1, 1))
    h, l = axes[0].get_legend_handles_labels()
    h2, l2 = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower left", ncol=4, bbox_to_anchor=(0.06, -0.03))
    fig.legend(h2, l2, loc="lower right", ncol=3, bbox_to_anchor=(1.0, -0.03), columnspacing=0.8)
    save(fig, "training")


def data() -> None:
    """hours by source and licence, and how loud the vocals are per second"""
    rows = lambda n: [json.loads(x) for x in gzip.open(LISTS / f"{n}.jsonl.gz", "rt", encoding="utf-8")]
    lic = {r["id"]: r["license"] for r in rows("fma_full_sources")}
    hours, tracks = defaultdict(float), defaultdict(int)
    act = defaultdict(list)

    def add(name, r):
        hours[name] += r["frames"] / 44100 / 3600
        tracks[name] += 1

    for r in rows("fma_full"):
        s = (r.get("license") or lic[r["id"]]).lower()
        if r["split"] == "train" and "share" not in s:
            add("FMA, CC BY" if "attribution" in s else "FMA, CC0 / public domain", r)
            act["FMA"] += r["act"]
    for r in rows("singers"):
        if r["split"] == "train":
            add("M4Singer, dry" if r["singer"].startswith("M4") else "GTSinger, dry", r)
            act["dry vocals"] += r["act"]
    for r in rows("musdb_train"):
        if r["split"] == "train":
            add("MUSDB18-HQ, stems", r)
            act["MUSDB18-HQ"] += r["act"]
    order = sorted(hours, key=hours.get)
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.0), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    ax.barh(range(len(order)), [hours[k] for k in order], height=0.6, color=["#257de0" if k.startswith("FMA") else "#9cc4f2" for k in order])
    ax.set_yticks(range(len(order)), order)
    ax.set_xlim(0, 560)
    for i, k in enumerate(order):
        ax.text(hours[k] + 7, i, f"{hours[k]:.1f} h, n = {tracks[k]:,}", va="center", fontsize=6.5, color=SOFT)
    ax.set_xlabel("hours; n = recordings")
    panel(ax, "a", "Training audio")
    rules(ax, "x")
    ax = axes[1]
    for k, c, ls in (("FMA", "#257de0", "-"), ("dry vocals", "#f47230", "--"), ("MUSDB18-HQ", "#7d7d7d", ":")):
        v = np.sort(np.maximum(np.array(act[k], float), -100))
        ax.plot(v, np.linspace(0, 100, len(v)), color=c, ls=ls, label=k)
    ax.set_xlim(-100, -8)
    ax.set_ylim(0, 100)
    ax.set_xlabel("vocal level of one second (dBFS)")
    ax.set_ylabel("seconds at or below (%)")
    panel(ax, "b", "Vocal activity")
    rules(ax)
    for x, y, t, c in ((-97, 76, "FMA", "#257de0"), (-66, 40, "MUSDB18-HQ", "#5c5c5c"), (-60, 8, "dry vocals", "#c4501a")):
        ax.text(x, y, t, fontsize=7, color=c)
    fig.tight_layout(w_pad=1.2)
    save(fig, "data")
    print({k: (tracks[k], round(hours[k], 1)) for k in order})


if __name__ == "__main__":
    for name in sys.argv[1:] or ("lineage", "training", "data"):
        globals()[name]()
