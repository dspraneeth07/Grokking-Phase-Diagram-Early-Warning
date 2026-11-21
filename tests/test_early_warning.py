"""Early-warning indicators: firing rules, scoring, and temporal leakage (a warning never depends on the future)."""
import numpy as np
import pandas as pd
import pytest

from grokwatch import early_warning as ew


def traj(n=60, sat=5, peak=15, s5_rise_at=20, grok=40):
    steps = np.arange(n) * 100
    train = np.where(np.arange(n) >= sat, 1.0, 0.5)
    norm = np.concatenate([np.linspace(10, 20, peak), np.linspace(20, 8, n - peak)])
    s5 = np.where(np.arange(n) >= s5_rise_at, 0.5, 0.15)
    test = np.where(np.arange(n) >= grok, 1.0, 0.1)
    return pd.DataFrame({"step": steps, "train_accuracy": train, "test_accuracy": test,
                         "parameter_l2_norm": norm, "fourier_embedding_top5": s5})


def test_firing_steps():
    d = traj()
    assert ew.fire(d, "saturation") == 500
    assert 1500 < ew.fire(d, "norm") <= 2100          # peak at 1500, then 3 negative trailing slopes
    assert ew.fire(d, "fourier") == 2200                          # third consecutive evaluation after the rise
    assert ew.fire(d, "combined") == max(ew.fire(d, "norm"), ew.fire(d, "fourier"))


def test_no_fire_before_train_saturation():
    d = traj()
    d["train_accuracy"] = 0.5
    assert all(ew.fire(d, k) is None for k in ew.INDICATORS)


@pytest.mark.parametrize("indicator", ew.INDICATORS)
def test_temporal_leakage(indicator):
    """Truncating the trajectory at any step after the firing step does not change it, and before it never fires;
    test accuracy is never read."""
    d = traj()
    t = ew.fire(d, indicator)
    for cut in range(len(d)):
        prefix = d.iloc[: cut + 1]
        f = ew.fire(prefix, indicator)
        if prefix["step"].iloc[-1] >= t:
            assert f == t
        else:
            assert f is None
    scrambled = d.copy()
    scrambled["test_accuracy"] = np.random.default_rng(0).uniform(size=len(d))
    assert ew.fire(scrambled, indicator) == t


def test_scoring():
    assert ew.score(1000, 3000, 500) == {"outcome": "TP", "lead": 2000, "normalised_lead": 0.8, "fired": True}
    assert ew.score(3000, 3000, 500)["outcome"] == "FN"            # firing at grokking is not a warning
    assert ew.score(None, 3000, 500)["outcome"] == "FN"
    assert ew.score(1000, None, 500)["outcome"] == "FP"
    assert ew.score(None, None, 500)["outcome"] == "TN"


def test_metrics():
    rows = [ew.score(1000, 3000, 500), ew.score(2900, 3000, 500), ew.score(1000, None, 500), ew.score(None, None, 500),
            ew.score(None, None, 500), ew.score(None, None, 500), ew.score(None, None, 500), ew.score(None, None, 500)]
    m = ew.metrics(rows)
    assert m["TP"] == 2 and m["FP"] == 1 and m["TN"] == 5 and m["recall"] == 1.0
    assert np.isclose(m["false_positive_rate"], 1 / 6) and m["useful"] is True
    m2 = ew.metrics([ew.score(1000, 3000, 500)])
    assert m2["false_positive_rate"] is None and m2["useful"] is False      # no censored runs: not demonstrated
