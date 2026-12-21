"""Measurements after every stage, on the 14 validation songs. Reads repro/results/stages.json, writes docs/figures/stages.{png,pdf}.

  python repro/figures/stages.py
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from style import INK, MODEL, SOFT, TWO, panel, plt, rules, save

PATH = ["base", "mean70", "mhh", "e45c_dip", "d80c", "e46c_l0", "no23c", "e60c"]            # the line that leads to the release
SIDE = ["ab6_new", "ab6_dry", "ab6_local", "e38_adv", "e43_gap"]                            # runs that only enter through an average
MIXED = {"mean70", "mhh", "d80c", "no23c"}


def main() -> None:
    d = json.loads((HERE.parents[1] / "results/stages.json").read_text(encoding="utf-8"))["stages"]
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.75))
    spec = (("a", "missing_db", "added_db", "missing accompaniment (dB)", "added energy (dB)", "Mean level errors"),
            ("b", "weakened_pct", "excess_low_db", "weakened cells (%)", "excess, 100 to 2000 Hz (dB)", "Held notes and excess"),
            ("c", "leaked_half_seconds", "sdr_vocals", "leaked half seconds", "vocal SDR (dB)", "Leaked phrases and SDR"))
    names = {"base": "public base", "e60c": "e60c = nvs-p-v5", "v4": "nvs-p-v4"}
    for ax, (letter, kx, ky, xl, yl, title) in zip(axes, spec):
        xy = lambda n: (d[n][kx], d[n][ky])
        have = [n for n in PATH if d[n].get(kx) is not None and d[n].get(ky) is not None]
        for a, b in zip(have, have[1:]):
            ax.annotate("", xy(b), xy(a), arrowprops=dict(arrowstyle="-|>,head_width=0.12,head_length=0.25", lw=0.7, color="#8fbcf0", shrinkA=2.5, shrinkB=2.5), zorder=1)
        for n in have:
            ax.scatter(*xy(n), s=20, marker="s" if n in MIXED else "o", facecolor=MODEL["v5"]["color"] if n == "e60c" else "white", edgecolor=MODEL["v5"]["color"] if n != "base" else INK, lw=0.9, zorder=3)
        for n in SIDE:
            if d[n].get(kx) is not None and d[n].get(ky) is not None:
                ax.scatter(*xy(n), s=9, marker="o", color="#b5b5b5", lw=0, zorder=2)
        if d["v4"].get(kx) is not None:
            ax.scatter(*xy("v4"), s=22, marker="X", color=INK, lw=0, zorder=3)
        put = LABELS.get(letter, {})
        for n in [*have, "v4", "e38_adv", "e43_gap"]:
            if d[n].get(kx) is None or d[n].get(ky) is None:
                continue
            dx, dy, ha = put.get(n, (4, 3, "left"))
            ax.annotate(names.get(n, n), xy(n), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=5.8, color=INK if n in ("e60c", "v4", "base") else SOFT)
        panel(ax, letter, title)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.margins(x=0.32 if letter == "b" else 0.22, y=0.13)
        rules(ax, "both")
    fig.tight_layout(w_pad=0.9)
    save(fig, "stages")


LABELS = {                                                                                     # offset in points and alignment, set by eye
    "a": {"base": (0, 6, "center"), "v4": (5, -7, "left"), "mean70": (5, -3, "left"), "mhh": (5, 1, "left"), "e45c_dip": (6, 1, "left"), "e46c_l0": (6, 1, "left"),
          "d80c": (6, -1, "left"), "no23c": (-5, -3, "right"), "e60c": (0, -9, "center"), "e38_adv": (5, 2, "left"), "e43_gap": (-2, 4, "center")},
    "b": {"base": (0, 6, "center"), "v4": (0, -9, "center"), "mean70": (3, 5, "left"), "mhh": (6, 2, "left"), "e45c_dip": (6, -1, "left"), "e46c_l0": (-4, 4, "right"),
          "d80c": (6, -6, "left"), "no23c": (-5, -6, "right"), "e60c": (0, -9, "center"), "e38_adv": (5, 1, "left"), "e43_gap": (5, 1, "left")},
    "c": {"mhh": (-4, -8, "right"), "v4": (6, 3, "left"), "e45c_dip": (0, 6, "center")},
}

if __name__ == "__main__":
    main()
