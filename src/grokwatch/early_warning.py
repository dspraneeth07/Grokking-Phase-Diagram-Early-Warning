"""Early-warning indicators of grokking, evaluated without temporal leakage.

Every indicator is a function of the trajectory up to the current evaluation only: train accuracy, train-time
quantities (norms, Fourier statistics of the weights). None reads test accuracy. `fire(log_prefix)` must return the
same answer for every prefix that ends at or after the firing step; tests/test_temporal_leakage.py checks this by
truncating trajectories.

Indicators (preregistered; all are armed at t_train99, the first evaluation with train accuracy >= 0.99):
  saturation  fires at t_train99 (reference alarm: "the model has memorised; grokking may follow")
  norm        fires at the 3rd consecutive evaluation (t >= t_train99) whose trailing 500-step slope of the total
              parameter norm is negative
  fourier     fires at the 3rd consecutive evaluation (t >= t_train99) at which the top-5 Fourier concentration of the
              embedding exceeds its value at t_train99 by at least 0.10
  combined    fires when both norm and fourier have fired (at the later of the two)

Scoring against the sustained-grokking step t_grok (grokking.py):
  grokking run:  true positive if the indicator fires at a step < t_grok; lead = t_grok - t_fire,
                 normalised lead = lead / (t_grok - t_train99); otherwise a false negative (late or never)
  censored run:  false positive if the indicator fires at any evaluated step; otherwise a true negative
Practical usefulness (preregistered): median normalised lead >= 0.10 among true positives and false-positive rate
<= 0.20 over the evaluation set. A false-positive rate that cannot be estimated (no censored runs) means usefulness
is not demonstrated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .norm_diagnostics import PERSIST, trailing_slope

FOURIER_RISE = 0.10
INDICATORS = ("saturation", "norm", "fourier", "combined")


def _armed_at(log: pd.DataFrame):
    hit = np.flatnonzero(log["train_accuracy"].to_numpy() >= 0.99)
    return None if not len(hit) else int(hit[0])


def _persist(cond: np.ndarray, start: int, persist: int = PERSIST):
    run = 0
    for i in range(start, len(cond)):
        run = run + 1 if cond[i] else 0
        if run == persist:
            return i                     # fires when the persistence has been observed
    return None


def fire(log: pd.DataFrame, indicator: str):
    """Step at which the indicator fires, using only rows up to that step; None if it never fires."""
    a = _armed_at(log)
    if a is None:
        return None
    steps = log["step"].to_numpy()
    if indicator == "saturation":
        return int(steps[a])
    if indicator == "norm":
        slope = trailing_slope(steps, log["parameter_l2_norm"].to_numpy())
        i = _persist(slope < 0, a)
        return None if i is None else int(steps[i])
    if indicator == "fourier":
        s5 = log["fourier_embedding_top5"].to_numpy()
        i = _persist(s5 - s5[a] >= FOURIER_RISE, a)
        return None if i is None else int(steps[i])
    if indicator == "combined":
        n, f = fire(log, "norm"), fire(log, "fourier")
        return None if (n is None or f is None) else max(n, f)
    raise ValueError(indicator)


def score(t_fire, t_grok, t_train99) -> dict:
    fired = t_fire is not None
    if t_grok is None:   # censored run
        return {"outcome": "FP" if fired else "TN", "lead": None, "normalised_lead": None, "fired": fired}
    if fired and t_fire < t_grok:
        lead = t_grok - t_fire
        span = t_grok - t_train99 if t_train99 is not None else None
        return {"outcome": "TP", "lead": lead, "normalised_lead": (lead / span) if span else None, "fired": True}
    return {"outcome": "FN", "lead": None, "normalised_lead": None, "fired": fired}


def metrics(rows: list[dict]) -> dict:
    """Aggregate scored rows (one per run) for one indicator."""
    o = [r["outcome"] for r in rows]
    tp, fp, tn, fn = (o.count(k) for k in ("TP", "FP", "TN", "FN"))
    leads = [r["lead"] for r in rows if r["outcome"] == "TP"]
    nleads = [r["normalised_lead"] for r in rows if r["outcome"] == "TP" and r["normalised_lead"] is not None]
    fpr = fp / (fp + tn) if (fp + tn) else None
    out = {"n_runs": len(rows), "n_grokking": tp + fn, "n_censored": fp + tn, "TP": tp, "FP": fp, "TN": tn, "FN": fn,
           "recall": tp / (tp + fn) if (tp + fn) else None, "precision": tp / (tp + fp) if (tp + fp) else None,
           "false_positive_rate": fpr, "false_negative_rate": fn / (tp + fn) if (tp + fn) else None,
           "firing_rate": sum(1 for r in rows if r["fired"]) / len(rows) if rows else None,
           "median_lead": float(np.median(leads)) if leads else None,
           "median_normalised_lead": float(np.median(nleads)) if nleads else None}
    out["useful"] = bool(out["median_normalised_lead"] is not None and fpr is not None
                         and out["median_normalised_lead"] >= 0.10 and fpr <= 0.20)
    return out
