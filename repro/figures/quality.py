"""Figures on separation quality. Reads repro/results, writes docs/figures.

  python repro/figures/quality.py [test notes notes_test ratio bands]
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve()
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from stats import holm, interval, paired
from style import INK, MODEL, RULE, SOFT, TWO, p_text, panel, plt, rules, save

RES = HERE.parents[1] / "results"
read = lambda name: json.loads((RES / name).read_text(encoding="utf-8"))
BANDS = [100 * 2 ** (k / 3) for k in range(22)]


def test() -> None:
    """50 songs of the MUSDB18-HQ test part: paired difference of every song, sorted"""
    T = read("test50.json")
    rows = {m: T[m]["songs"] for m in ("v4", "v5")}
    ids = sorted(rows["v4"])
    spec = (("missing_db", "Missing energy", "dB", -1), ("dull_db", "Treble loss", "dB", -1), ("sdr_vocals", "Vocal SDR", "dB", 1), ("leftover_db", "Added energy", "dB", -1))
    st = {k: paired([rows["v4"][s][k] if rows["v4"][s][k] is not None else np.nan for s in ids], [rows["v5"][s][k] if rows["v5"][s][k] is not None else np.nan for s in ids]) for k, *_ in spec}
    adj = holm({k: v["p"] for k, v in st.items()})
    fig, axes = plt.subplots(1, 4, figsize=(TWO, 2.35))
    for ax, letter, (k, text, unit, good) in zip(axes, "abcd", spec):
        d = np.sort([rows["v5"][s][k] - rows["v4"][s][k] for s in ids if rows["v4"][s][k] is not None and rows["v5"][s][k] is not None])
        y = np.arange(1, len(d) + 1)
        ax.axvline(0, color=INK, lw=0.6)
        ax.axvspan(*st[k]["ci"], color=MODEL["v5"]["color"], alpha=0.18, lw=0)
        ax.axvline(st[k]["median"], color=MODEL["v5"]["color"], lw=1.0)
        for on, style in ((d * good > 0, dict(s=7, color=MODEL["v5"]["color"], lw=0)), (d * good < 0, dict(s=9, marker="x", color="#b9191e", lw=0.8)), (d == 0, dict(s=7, color=SOFT, lw=0))):
            ax.scatter(d[on], y[on], zorder=3, **style)
        ax.text(0, 1.025, f"better in {int((d * good > 0).sum())} of {len(d)}, {p_text(adj[k])}", transform=ax.transAxes, fontsize=6.5, color=SOFT)
        ax.set_title(rf"$\mathbf{{({letter})}}$ {text}", loc="left", pad=13)
        ax.set_xlabel(f"v5 $-$ v4 ({unit})")
        ax.set_ylim(0, 51)
        ax.set_yticks([1, 25, 50])
        rules(ax, "x")
    axes[0].set_ylabel("song, sorted")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.tight_layout(w_pad=0.8)
    save(fig, "test_songs")
    print(json.dumps({k: {**{a: b for a, b in v.items()}, "p_holm": adj[k]} for k, v in st.items()}))


def notes() -> None:
    """sustained notes on the 61 listening clips, one row per accompaniment"""
    D = read("clips61_songs.json")
    use = sorted((s for s in D if D[s]["v4"]["cells_overlapped"] >= 20), key=lambda s: D[s]["v4"]["weakened"])
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 3.1), sharey=True, gridspec_kw={"width_ratios": [1.25, 0.8, 1.1]})
    for ax, letter, (k, text, xl) in zip(axes, "abc", (("weakened", "Overlapped by the voice", "cells weakened by $\\geq$ 3 dB (%)"), ("weakened_clear", "No voice in the cell", "cells weakened by $\\geq$ 3 dB (%)"), ("flutter", "Flutter, overlapped", "90th percentile of gain wobble (dB)"))):
        for i, s in enumerate(use):
            if D[s]["v4"][k] is None:
                continue
            ax.plot([D[s][m][k] for m in ("v5", "v4")], [i, i], color=RULE, lw=1.0, zorder=1)
        for m in ("teacher", "v4", "v5"):
            c = MODEL[m]
            pts = [(D[s][m][k], i) for i, s in enumerate(use) if D[s][m][k] is not None]
            ax.scatter(*zip(*pts), s=13 if m != "teacher" else 11, marker=c["marker"], facecolor=c["face"], edgecolor=c["color"], lw=0.8, label=c["label"], zorder={"teacher": 2, "v4": 3, "v5": 4}[m])
        for m in ("teacher", "v4", "v5"):
            ax.plot([np.median([D[s][m][k] for s in D if D[s][m][k] is not None])] * 2, [-2.0, -1.2], color=MODEL[m]["color"], lw=1.6, clip_on=False)
        panel(ax, letter, text)
        ax.set_xlabel(xl)
        rules(ax, "x")
        ax.set_ylim(-2, len(use))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    axes[0].set_xlim(-1, 60)
    axes[1].set_xlim(-1, 60)
    axes[2].set_xlim(0, None)
    axes[0].set_ylabel(f"accompaniment ($n$ = {len(use)})")
    h, l = axes[0].get_legend_handles_labels()
    axes[1].legend(h, l, loc="center right", bbox_to_anchor=(1.02, 0.55))
    fig.tight_layout(w_pad=0.8)
    save(fig, "sustained_notes")


def notes_test() -> None:
    """sustained notes on the 50 whole test songs: v4 against v5 per song, and all models side by side"""
    D = read("notes_test_songs.json")
    use = sorted((s for s in D if D[s]["v4"]["cells_overlapped"] >= 20), key=lambda s: D[s]["v4"]["weakened"])
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 3.4), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]})
    for ax, letter, k, text, xl in ((axes[0], "a", "weakened", "Weakened notes", "cells weakened by $\\geq$ 3 dB (%)"), (axes[1], "b", "flutter", "Flutter", "90th percentile of gain wobble (dB)")):
        for i, s in enumerate(use):
            ax.plot([D[s][m][k] for m in ("v5", "v4")], [i, i], color=RULE, lw=0.9, zorder=1)
        for m in ("teacher", "v4", "v5"):
            c = MODEL[m]
            ax.scatter([D[s][m][k] for s in use], range(len(use)), s=8, marker=c["marker"], facecolor=c["face"], edgecolor=c["color"], lw=0.7, label=c["label"], zorder={"teacher": 2, "v4": 3, "v5": 4}[m])
        panel(ax, letter, text)
        ax.set_xlabel(xl)
        ax.set_xlim(0, None)
        ax.set_ylim(-1, len(use))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        rules(ax, "x")
    axes[0].set_ylabel(f"test song ($n$ = {len(use)})")
    axes[0].legend(loc="lower right", handletextpad=0.2)
    ax, order = axes[2], ["base", "v4", "v5", "duality", "teacher"]
    for i, m in enumerate(order[::-1]):
        x, c = np.array([D[s][m]["weakened"] for s in use], float), MODEL[m]
        lo, hi = interval(x)
        ax.scatter(x, i + np.random.default_rng(i).uniform(-0.2, 0.2, len(x)), s=4, color=c["color"], alpha=0.35, lw=0, zorder=2)
        ax.plot([lo, hi], [i, i], color=INK, lw=1.2, zorder=3)
        ax.scatter(np.median(x), i, s=24, marker=c["marker"], facecolor=c["face"], edgecolor=INK, lw=0.8, zorder=4)
    ax.set_yticks(range(len(order)), [MODEL[m]["label"].replace(" (", "\n(") for m in order[::-1]])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, None)
    ax.set_xlabel("cells weakened by $\\geq$ 3 dB (%)")
    panel(ax, "c", "All models")
    rules(ax, "x")
    fig.tight_layout(w_pad=0.9)
    save(fig, "sustained_notes_test")
    for k in ("weakened", "flutter", "weakened_clear", "excess_low", "excess_mid", "excess_high"):
        r = paired([D[s]["v4"][k] if D[s]["v4"][k] is not None else np.nan for s in use], [D[s]["v5"][k] if D[s]["v5"][k] is not None else np.nan for s in use])
        print(k, {m: round(float(np.median([D[s][m][k] for s in use if D[s][m][k] is not None])), 3) for m in order}, json.dumps(r))


def ratio(source: str = "clips61") -> None:
    """how the damage depends on the local voice-to-accompaniment ratio, and the distribution of the level error"""
    Z = np.load(RES / f"{source}_cells.npz")
    song, var = Z["song"], Z["var"].astype(float)
    edges = np.arange(-40, 25.1, 5.0)
    mid = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(1, 3, figsize=(TWO, 2.2))
    names = [m for m in ("v4", "v5", "teacher") if f"level_{m}" in Z]
    for m in names:
        lev, flu, c = Z[f"level_{m}"].astype(float), Z[f"flutter_{m}"].astype(float), MODEL[m]
        for ax, x in ((axes[0], (lev <= -3) * 100.0), (axes[1], flu)):
            med, lo, hi = [], [], []
            for a, b in zip(edges[:-1], edges[1:]):
                on = (var >= a) & (var < b)
                per = [x[on & (song == s)].mean() for s in np.unique(song) if (on & (song == s)).sum() >= 5]
                q = interval(per, np.mean) if len(per) >= 5 else (np.nan, np.nan)
                med.append(np.mean(per) if len(per) >= 5 else np.nan), lo.append(q[0]), hi.append(q[1])
            ax.fill_between(mid, lo, hi, color=c["color"], alpha=0.15, lw=0)
            ax.plot(mid, med, color=c["color"], marker=c["marker"], mfc=c["face"], mec=c["color"], mew=0.8, label=c["label"])
        on = var >= -10
        x = np.sort(lev[on])
        axes[2].plot(x, np.linspace(0, 100, len(x)), color=c["color"], ls={"v4": "--", "v5": "-", "teacher": ":"}[m], label=c["label"])
    for ax, letter, t, yl in ((axes[0], "a", "Weakened sustained notes", "cells weakened by $\\geq$ 3 dB (%)"), (axes[1], "b", "Flutter", "mean gain wobble (dB)")):
        panel(ax, letter, t)
        ax.axvline(0, color=SOFT, lw=0.5, ls=":")
        ax.set_xlabel("voice-to-accompaniment ratio in the cell (dB)")
        ax.set_ylabel(yl)
        ax.set_ylim(0, None)
        rules(ax)
    panel(axes[2], "c", "Level error, ratio $\\geq$ $-$10 dB")
    axes[2].axvline(0, color=SOFT, lw=0.5, ls=":")
    axes[2].set_xlim(-12, 6)
    axes[2].set_ylim(0, 100)
    axes[2].set_xlabel("level error of the cell (dB)")
    axes[2].set_ylabel("cumulative share (%)")
    rules(axes[2])
    axes[0].legend(loc="upper left")
    fig.tight_layout(w_pad=0.9)
    save(fig, "ratio_response" if source == "clips61" else f"ratio_response_{source}")


def bands(source: str = "clips61") -> None:
    """missing and excess energy per third-octave band"""
    D = read(f"{source}_songs.json")
    hz = np.array(BANDS) * 2 ** (1 / 6)
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.2))
    names = [m for m in ("v4", "v5", "teacher") if m in next(iter(D.values()))]
    for ax, letter, num, den, t in ((axes[0], "a", "missing", "overlap_energy", "Missing accompaniment, overlapped bins"), (axes[1], "b", "excess", "voice_energy", "Excess energy, voice-dominated bins")):
        for m in names:
            c = MODEL[m]
            x = np.array([[10 * np.log10((n + 1e-9) / (d + 1e-9)) if d > 1e-6 else np.nan for n, d in zip(D[s]["bands"][num][m], D[s]["bands"][den])] for s in D])
            med = np.nanmedian(x, 0)
            ci = np.array([interval(x[:, k]) for k in range(x.shape[1])])
            ax.fill_between(hz, ci[:, 0], ci[:, 1], color=c["color"], alpha=0.15, lw=0)
            ax.plot(hz, med, color=c["color"], marker=c["marker"], ms=2.8, mfc=c["face"], mec=c["color"], mew=0.8, label=c["label"])
        panel(ax, letter, t)
        ax.set_xscale("log")
        ax.set_xticks([100, 200, 500, 1000, 2000, 5000, 10000], ["100", "200", "500", "1k", "2k", "5k", "10k"])
        ax.minorticks_off()
        ax.set_xlabel("frequency (Hz)")
        ax.set_ylabel("relative to the accompaniment (dB)" if num == "missing" else "relative to the voice (dB)")
        rules(ax)
    axes[0].legend(loc="best")
    fig.tight_layout(w_pad=1.2)
    save(fig, "bands" if source == "clips61" else f"bands_{source}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ("test", "notes", "notes_test", "ratio", "bands"):
        globals()[name]()
