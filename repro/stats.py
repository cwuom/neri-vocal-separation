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


def signed_rank(d) -> float:
    """Exact two-sided Wilcoxon signed-rank p. Zeros are left out and tied sizes share their mean rank. scipy switches to a normal approximation when there
    are zeros or ties, which is far off for one-sided data: 49 songs in the same direction give 1.1e-9 instead of 3.6e-15."""
    from scipy.stats import rankdata

    d = np.asarray(d, float)
    d = d[d != 0]
    ranks = np.rint(2 * rankdata(np.abs(d))).astype(int)        # doubled, so that mean ranks stay integers
    total = int(ranks.sum())
    ways = [1] + [0] * total                                    # ways[s]: how many of the 2^n sign patterns give the rank sum s
    for r in ranks.tolist():
        for s in range(total, r - 1, -1):
            ways[s] += ways[s - r]
    up = int(ranks[d > 0].sum())
    return min(1.0, 2 * sum(ways[: min(up, total - up) + 1]) / 2 ** len(d))


def paired(old, new) -> dict:
    """median of the paired differences new - old, its 95 % interval, the exact signed-rank p and how many songs moved each way"""
    d = np.asarray(new, float) - np.asarray(old, float)
    d = d[np.isfinite(d)]
    p = signed_rank(d)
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
