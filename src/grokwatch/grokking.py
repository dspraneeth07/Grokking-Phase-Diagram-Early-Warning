"""Grokking events and censoring, computed from a run's logged trajectory (one row per evaluation).

Definitions (preregistered; steps are optimizer updates, evaluated every 100 steps):
  t_train99     first evaluated step with train accuracy >= 0.99
  t_test50      first evaluated step with test accuracy >= 0.50
  t_test50_um   first evaluated step with unmirrored test accuracy >= 0.50 (see training.py)
  t_test99      first evaluated step with test accuracy >= 0.99 (a single crossing; may be transient)
  t_grok        sustained crossing: first evaluated step t with test accuracy >= 0.99 at t and at the next 9
                evaluations (10 consecutive evaluations, 900 steps)
  delay         t_grok - t_train99
A run without a sustained crossing is right-censored at its last evaluated step: it has no t_grok and no delay; its
censoring time and final accuracies are reported. A crossing whose persistence window is cut off by the end of the
budget is not counted (the run is censored). Runs stopped by the post-grokking window always have t_grok.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

THRESHOLD = 0.99
SUSTAIN = 10


def first_at_least(steps: np.ndarray, values: np.ndarray, level: float):
    hit = np.flatnonzero(values >= level)
    return int(steps[hit[0]]) if len(hit) else None


def first_sustained(steps: np.ndarray, values: np.ndarray, level: float = THRESHOLD, sustain: int = SUSTAIN):
    ok = values >= level
    run = 0
    for i, v in enumerate(ok):
        run = run + 1 if v else 0
        if run == sustain:
            return int(steps[i - sustain + 1])
    return None


def events(log: pd.DataFrame, threshold: float = THRESHOLD, sustain: int = SUSTAIN) -> dict:
    s = log["step"].to_numpy()
    tr, te = log["train_accuracy"].to_numpy(), log["test_accuracy"].to_numpy()
    um = log["test_accuracy_unmirrored"].to_numpy() if "test_accuracy_unmirrored" in log else te
    t_train = first_at_least(s, tr, threshold)
    t_grok = first_sustained(s, te, threshold, sustain)
    last = int(s[-1])
    ev = {"t_train99": t_train, "t_test50": first_at_least(s, te, 0.5), "t_test50_um": first_at_least(s, um, 0.5),
          "t_test99": first_at_least(s, te, threshold), "t_grok": t_grok, "grokked": t_grok is not None,
          "censored": t_grok is None, "last_step": last,
          "final_train_accuracy": float(tr[-1]), "final_test_accuracy": float(te[-1]),
          "max_test_accuracy": float(te.max()), "transient_crossing": None}
    ev["delay"] = (t_grok - t_train) if (t_grok is not None and t_train is not None) else None
    # a 99% crossing that did not persist (before the sustained one, or without one)
    if ev["t_test99"] is not None:
        ev["transient_crossing"] = t_grok is None or ev["t_test99"] < t_grok
    # time-to-event for survival analysis: event = sustained grokking; censored at the last evaluation
    ev["time"] = t_grok if t_grok is not None else last
    ev["event"] = int(t_grok is not None)
    # delay-scale time (from train saturation); undefined if training never saturated
    if t_train is not None:
        ev["delay_time"] = (t_grok if t_grok is not None else last) - t_train
    else:
        ev["delay_time"] = None
    return ev


def nan_to_none(v):
    return None if (isinstance(v, float) and math.isnan(v)) else v
