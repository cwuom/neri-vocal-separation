"""Shared look of all figures: journal column widths, serif text, vector output next to a 300 dpi PNG."""
from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ONE, TWO = 3.4, 7.0                                    # single and double column width in inches
INK, SOFT, RULE = "#191919", "#5c5c5c", "#d9d9d9"
MODEL = {                                              # colour, marker, face: identity never rests on colour alone
    "v4": dict(color="#7d7d7d", marker="o", face="white", label="nvs-p-v4"),
    "v5": dict(color="#257de0", marker="o", face="#257de0", label="nvs-p-v5"),
    "teacher": dict(color="#f47230", marker="^", face="#f47230", label="teacher (1297)"),
    "duality": dict(color="#b8860b", marker="D", face="white", label="teacher (Duality)"),
    "base": dict(color="#191919", marker="s", face="white", label="public base"),
}
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cde2fb", "#6da6ec", "#2a62be", "#0d265a"])
DIV = LinearSegmentedColormap.from_list("div", ["#1446aa", "#6ea5eb", "#f0f0f0", "#f08c78", "#b9191e"])
OUT = pathlib.Path(__file__).resolve().parents[2] / "docs/figures"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False, "legend.handlelength": 1.4,
    "lines.linewidth": 1.1, "lines.markersize": 3.6, "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def panel(ax, letter: str, text: str = "", dx: float = 0.0) -> None:
    """bold panel letter and a short description of what is plotted; the finding belongs in the caption"""
    ax.set_title(rf"$\mathbf{{({letter})}}$ {text}", loc="left", pad=5, x=dx)


def rules(ax, axis: str = "y") -> None:
    ax.grid(axis=axis, color=RULE, lw=0.4)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03, **({"metadata": {"CreationDate": None}} if ext == "pdf" else {}))
    plt.close(fig)
    print("wrote", name)


def p_text(p: float) -> str:
    if p >= 0.001:
        return f"$p$ = {p:.3f}"
    e = 0
    while p < 1:
        p, e = p * 10, e + 1
    return rf"$p$ = {p:.1f} $\times\ 10^{{-{e}}}$"
