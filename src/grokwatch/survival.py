"""Time-to-event methods for right-censored grokking times.

The event is sustained grokking; a run that has not grokked when its budget ends is censored at its last evaluated
step. A median computed only over runs that grokked is conditional on success and biased toward short times; the
Kaplan-Meier median uses every run.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def kaplan_meier(times, events) -> dict:
    """Product-limit estimate (Kaplan and Meier, 1958) with Greenwood standard errors.

    Returns event times, survival S(t) just after each, its standard error, the median (first time with S <= 0.5;
    None if S never drops to 0.5) and the probability of the event by the largest observed time."""
    t = np.asarray(times, float)
    e = np.asarray(events, int)
    order = np.argsort(t, kind="stable")
    t, e = t[order], e[order]
    uniq = np.unique(t[e == 1])
    s, var_sum, out_t, out_s, out_se = 1.0, 0.0, [], [], []
    for u in uniq:
        n_risk = (t >= u).sum()
        d = ((t == u) & (e == 1)).sum()
        s *= 1 - d / n_risk
        if n_risk > d:
            var_sum += d / (n_risk * (n_risk - d))
        out_t.append(float(u)); out_s.append(float(s)); out_se.append(float(s * np.sqrt(var_sum)))
    med = next((tt for tt, ss in zip(out_t, out_s) if ss <= 0.5), None)
    return {"times": out_t, "survival": out_s, "se": out_se, "median": med,
            "p_event": 1 - (out_s[-1] if out_s else 1.0), "n": int(len(t)), "events": int(e.sum())}


def logrank(groups: list[tuple]) -> dict:
    """k-sample log-rank test (Mantel, 1966). groups: list of (times, events). Returns chi2, df, p."""
    data = [(np.asarray(t, float), np.asarray(e, int)) for t, e in groups]
    k = len(data)
    allt = np.unique(np.concatenate([t[e == 1] for t, e in data])) if any(e.sum() for _, e in data) else np.array([])
    if k < 2 or len(allt) == 0:
        return {"chi2": None, "df": k - 1, "p": None}
    O, E = np.zeros(k), np.zeros(k)
    V = np.zeros((k, k))
    for u in allt:
        n = np.array([(t >= u).sum() for t, _ in data], float)
        d = np.array([((t == u) & (e == 1)).sum() for t, e in data], float)
        N, D = n.sum(), d.sum()
        if N <= 1:
            continue
        O += d
        E += D * n / N
        c = D * (N - D) / (N - 1)
        V += c * (np.diag(n / N) - np.outer(n, n) / N ** 2)
    diff = (O - E)[:-1]
    Vr = V[:-1, :-1]
    try:
        chi2 = float(diff @ np.linalg.solve(Vr, diff))
    except np.linalg.LinAlgError:
        chi2 = float(diff @ np.linalg.pinv(Vr) @ diff)
    return {"chi2": chi2, "df": k - 1, "p": float(stats.chi2.sf(chi2, k - 1)), "observed": O.tolist(),
            "expected": E.tolist()}
