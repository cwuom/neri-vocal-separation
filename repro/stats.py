"""Paired per-song statistics used in every table and figure of the report. The song is the unit of analysis: cells, seconds and clips of one song are
not independent, so they are first reduced to one number per song."""
from __future__ import annotations

import numpy as np

BOOT, SEED = 20000, 0


def interval(x, stat=np.median, level: float = 95.0) -> tuple[float, float]:
    """percentile bootstrap over songs"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    draw = np.random.default_rng(SEED).integers(0, len(x), (BOOT, len(x)))
    return tuple(float(v) for v in np.percentile(stat(x[draw], axis=1), [(100 - level) / 2, (100 + level) / 2]))


def paired(old, new) -> dict:
    """median of the paired differences new - old, its 95 % interval, the two-sided Wilcoxon signed-rank p and how many songs moved each way"""
    from scipy.stats import wilcoxon

    d = np.asarray(new, float) - np.asarray(old, float)
    d = d[np.isfinite(d)]
    p = float(wilcoxon(d, zero_method="wilcox", method="auto").pvalue) if (d != 0).any() else 1.0
    return {"n": len(d), "median": float(np.median(d)), "ci": interval(d), "mean": float(d.mean()), "mean_ci": interval(d, np.mean), "p": p,
            "down": int((d < 0).sum()), "same": int((d == 0).sum()), "up": int((d > 0).sum())}


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p values, for a family of tests read together"""
    out, worst = {}, 0.0
    for k, (name, x) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, x * (len(p) - k)))
        out[name] = worst
    return out


def binomial_interval(wins: int, n: int, level: float = 95.0) -> tuple[float, float]:
    """exact (Clopper-Pearson) interval of a proportion"""
    from scipy.stats import beta

    a = (100 - level) / 200
    return (float(beta.ppf(a, wins, n - wins + 1)) if wins else 0.0, float(beta.ppf(1 - a, wins + 1, n - wins)) if wins < n else 1.0)
