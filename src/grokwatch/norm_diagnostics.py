"""Weight-norm diagnostics from a logged trajectory.

Scope. `parameter_l2_norm` is ||theta||_2 over every parameter of the model (embeddings, attention, MLP weights and
biases, unembedding); `weight_l2_norm` excludes biases. The models have no normalisation layers, so there are no
normalisation parameters. Group norms (embedding, positional, attention, feedforward, head) are logged as well.

Trailing slope. At evaluation i, the slope is the least-squares slope of the norm against the step over the window of
evaluations whose steps lie in [t_i - 500, t_i] (6 evaluations at the 100-step interval). It uses only past and
present values. No smoothing beyond this window is applied.

Norm-decline onset (H2). The first evaluation t >= t_train99 at which the trailing slope is negative and remains
negative at the next 2 evaluations (3 consecutive); the onset is the first of the three. Because it looks 200 steps
ahead to confirm persistence, the onset is a retrospective event used for H2; the early-warning version
(early_warning.py) fires only when the persistence has been observed.
"""
from __future__ import annotations

import numpy as np

WINDOW = 500
PERSIST = 3


def trailing_slope(steps: np.ndarray, values: np.ndarray, window: int = WINDOW) -> np.ndarray:
    out = np.full(len(steps), np.nan)
    for i in range(len(steps)):
        m = (steps >= steps[i] - window) & (steps <= steps[i])
        if m.sum() >= 3:
            x, y = steps[m].astype(float), values[m].astype(float)
            xc = x - x.mean()
            out[i] = (xc * (y - y.mean())).sum() / (xc ** 2).sum()
    return out


def persistent_negative(steps: np.ndarray, slope: np.ndarray, start: int, persist: int = PERSIST):
    """Index of the first of `persist` consecutive negative slopes at steps >= start, or None."""
    run = 0
    for i in range(len(steps)):
        if steps[i] < start:
            continue
        run = run + 1 if slope[i] < 0 else 0
        if run == persist:
            return i - persist + 1
    return None


def decline_onset(steps: np.ndarray, norm: np.ndarray, t_train99):
    if t_train99 is None:
        return None
    i = persistent_negative(steps, trailing_slope(steps, norm), t_train99)
    return None if i is None else int(steps[i])


def summary(steps: np.ndarray, norm: np.ndarray, t_train99) -> dict:
    """Peak, relative change and onset of the norm trajectory."""
    k = int(np.argmax(norm))
    out = {"norm_initial": float(norm[0]), "norm_peak": float(norm[k]), "norm_peak_step": int(steps[k]),
           "norm_final": float(norm[-1]), "norm_relative_change": float(norm[-1] / norm[0] - 1),
           "norm_onset": decline_onset(steps, norm, t_train99)}
    if t_train99 is not None:
        j = int(np.searchsorted(steps, t_train99))
        out["norm_at_train99"] = float(norm[min(j, len(norm) - 1)])
    return out
