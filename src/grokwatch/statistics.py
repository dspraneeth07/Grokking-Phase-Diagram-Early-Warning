"""Small-sample statistics used by the analysis. Each run is one observation; evaluations within a run never are."""
from __future__ import annotations

import numpy as np
from scipy import stats


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (None, None)
    z = stats.norm.ppf(1 - alpha / 2)
    ph = k / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return (float(max(0.0, c - h)), float(min(1.0, c + h)))


def wilcoxon_greater(d) -> dict:
    """One-sided Wilcoxon signed-rank test of median(d) > 0 (zero differences dropped; exact when possible)."""
    d = np.asarray([x for x in d if x is not None], float)
    nz = d[d != 0]
    if len(nz) == 0:
        return {"n": int(len(d)), "n_nonzero": 0, "statistic": None, "p": 1.0, "median": float(np.median(d)) if len(d) else None}
    r = stats.wilcoxon(nz, alternative="greater")
    return {"n": int(len(d)), "n_nonzero": int(len(nz)), "statistic": float(r.statistic), "p": float(r.pvalue),
            "median": float(np.median(d))}


def binom_greater(k: int, n: int) -> float:
    return float(stats.binomtest(k, n, 0.5, alternative="greater").pvalue) if n else 1.0


def spearman(x, y) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return {"rho": None, "p": None, "n": int(len(x))}
    r = stats.spearmanr(x, y)
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(len(x))}


def holm(pvals: dict) -> dict:
    """Holm step-down adjusted p-values for a dict name -> p (None skipped)."""
    items = sorted([(p, k) for k, p in pvals.items() if p is not None])
    m, out, run = len(items), {}, 0.0
    for i, (p, k) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return {k: out.get(k) for k in pvals}


def bootstrap_median(x, n: int = 10000, seed: int = 0, alpha: float = 0.05) -> tuple:
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return (None, None)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return (float(np.quantile(meds, alpha / 2)), float(np.quantile(meds, 1 - alpha / 2)))
