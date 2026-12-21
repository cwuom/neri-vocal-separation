"""Figures on the phone and on the listening test. Reads repro/results, writes docs/figures.

  python repro/figures/system.py [phone runtime listening]
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
from matplotlib.patches import Patch
from scipy.stats import binomtest

HERE = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
from style import INK, MODEL, SOFT, TWO, panel, plt, rules, save

RES = HERE.parents[1] / "results"
read = lambda name: json.loads((RES / name).read_text(encoding="utf-8"))
NPU, CPU = "#257de0", "#9d9d9d"


def dots(ax, rows, get, fmt) -> None:
    """a bar for the median and every single run on top of it"""
    block = np.cumsum([i > 0 and rows[i - 1]["phone"] != r["phone"] for i, r in enumerate(rows)])
    y = -(np.arange(len(rows)) + 0.9 * block)
    for yy, r in zip(y, rows):
        v = np.array(get(r), float)
        ax.barh(yy, np.median(v), height=0.58, color=NPU if "NPU" in r["runtime"] else CPU)
        ax.scatter(v, yy + np.linspace(-0.14, 0.14, len(v)), s=5, color=INK, lw=0, zorder=3)
        ax.text(max(v) + ax.get_xlim()[1] * 0.02, yy, fmt(float(np.median(v))), va="center", fontsize=6.5, color=SOFT)
    ax.set_yticks(y, [r["runtime"] for r in rows])
    for i, r in enumerate(rows):
        if i == 0 or rows[i - 1]["phone"] != r["phone"]:
            ax.text(-0.02, y[i] + 0.62, r["phone"], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7, weight="bold")
    ax.set_ylim(y[-1] - 0.6, 0.9)
    rules(ax, "x")


def phone() -> None:
    """speed and energy, every run"""
    d = read("phone.json")
    w = d["window_seconds"]
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.7))
    axes[0].set_xlim(0, 16)
    dots(axes[0], d["speed_ms_per_window"], lambda r: [w * 1000 / x for x in r["ms"]], lambda v: f"{v:.1f}")
    axes[0].axvline(1, color="#b9191e", lw=0.8, ls="--")
    axes[0].set_xlabel("speed ($\\times$ real time); dashed line: real time")
    panel(axes[0], "a", "Speed")
    axes[1].set_xlim(0, 2.6)
    dots(axes[1], d["energy_j_per_audio_second"], lambda r: r["j"], lambda v: f"{v:.2f}")
    axes[1].set_xlabel("energy over idle (J per second of audio)")
    panel(axes[1], "b", "Energy")
    fig.tight_layout(w_pad=1.0)
    save(fig, "phone")


def runtime() -> None:
    """what the runtime changes save, and what the small number formats cost"""
    d = read("phone.json")
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.3), gridspec_kw={"width_ratios": [1.35, 0.8, 1.15]})
    ax, ops = axes[0], d["npu_operator_ms"]
    left = np.zeros(2)
    for name, c, a, b in zip(ops["groups"], ("#f47230", "#257de0", "#9cc4f2", "#dcdcdc"), ops["before"], ops["after"]):
        ax.barh([1, 0], [a, b], left=left, height=0.55, color=c, edgecolor="white", lw=0.8, label=name)
        for y, v, x in ((1, a, left[0]), (0, b, left[1])):
            ax.text(x + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=6.3, color="white" if c in ("#f47230", "#257de0") else INK)
        left += (a, b)
    ax.set_yticks([1, 0], ["old kernels", "new kernel"])
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("NPU operator time per window (ms)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.32), ncol=2, fontsize=6.2, columnspacing=0.8, handlelength=1.0)
    panel(ax, "a", "NPU attention")
    ax, k = axes[1], d["npu_new_kernel_ms_per_window"]
    for a, b in zip(k["before"], k["after"]):
        ax.plot([0, 1], [a, b], color=SOFT, lw=0.8, marker="o", ms=4, mfc="white")
    ax.set_xticks([0, 1], ["old", "new"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(400, 560)
    ax.set_ylabel("time per window (ms)")
    panel(ax, "b", "Three rounds")
    rules(ax)
    ax, q = axes[2], d["quantization_db_below_output"]
    for i, name in enumerate(q["clips"]):
        ax.plot([q["cpu_8bit"][i], q["npu_16bit"][i]], [2 - i] * 2, color="#c9c9c9", lw=1, zorder=1)
        ax.scatter(q["cpu_8bit"][i], 2 - i, s=22, marker="s", color=CPU, zorder=2)
        ax.scatter(q["npu_16bit"][i], 2 - i, s=22, color=NPU, zorder=2)
    ax.set_yticks([2, 1, 0], ["piano", "guitar", "synth"])
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlim(30, 70)
    ax.set_xlabel("error below the 32-bit output (dB)")
    ax.legend(handles=[Patch(color=CPU, label="CPU, 8 bit"), Patch(color=NPU, label="NPU, 16 bit")], loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=2, handlelength=1.0)
    panel(ax, "c", "Number formats")
    rules(ax, "x")
    fig.tight_layout(w_pad=0.9)
    save(fig, "runtime")


def listening() -> None:
    """the blind test: votes with an exact interval, and how little the score of each excerpt says about the vote"""
    d = read("blind_test.json")["excerpts"]
    won, tie = sum(r["choice"] == "e60" for r in d), sum(r["choice"] == "tie" for r in d)
    lost = len(d) - won - tie
    t = binomtest(won, won + lost, 0.5)
    lo, hi = t.proportion_ci(0.95, method="exact")
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 1.75), gridspec_kw={"width_ratios": [1, 1.25]})
    ax, x = axes[0], 0
    for n, c, name in ((won, MODEL["v5"]["color"], "e60 preferred"), (tie, "#dcdcdc", "no difference"), (lost, "#7d7d7d", "nvs-p-v4 preferred")):
        ax.barh(0, n, left=x, color=c, height=0.5, edgecolor="white")
        if n:
            ax.text(x + n / 2, 0, str(n), ha="center", va="center", color="white" if name.startswith("e60") else INK)
        ax.text(x + n / 2 if n else 0, 0.36 if n else -0.42, f"{name}{'' if n else ': 0'}", ha="center" if n else "left", va="center", fontsize=6.5, color=SOFT)
        x += n
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.6, 0.5)
    ax.set_yticks([])
    ax.set_xticks(range(0, 13, 2))
    ax.set_xlabel("excerpts, one per song")
    ax.spines["left"].set_visible(False)
    panel(ax, "a", "Votes of one listener")
    ax = axes[1]
    diff = [r["vocal_sdr_e60"] - r["vocal_sdr_v4"] for r in d]
    for want, y, c, mk, name in (("e60", 1, MODEL["v5"]["color"], "o", "e60 preferred"), ("tie", 0, "#8a8a8a", "D", "no difference")):
        v = sorted(x for x, r in zip(diff, d) if r["choice"] == want)
        ax.scatter(v, y + np.linspace(-0.16, 0.16, len(v)), s=16, marker=mk, color=c, lw=0, zorder=3)
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks([1, 0], ["e60 preferred", "no difference"])
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlabel("SDR of the excerpt, e60 $-$ v4 (dB)")
    panel(ax, "b", "Votes and SDR")
    rules(ax, "x")
    fig.tight_layout(w_pad=1.2)
    save(fig, "listening")
    print(f"{won} / {lost} / {tie}; share of decided votes {won / (won + lost):.2f}, exact 95 % interval [{lo:.3f}, {hi:.3f}], two-sided p {t.pvalue:.4f}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("phone", "runtime", "listening"):
        globals()[name]()
