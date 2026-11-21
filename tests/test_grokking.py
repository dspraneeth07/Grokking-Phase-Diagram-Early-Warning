"""Grokking events, censoring, norm onset."""
import numpy as np
import pandas as pd

from grokwatch import grokking, norm_diagnostics as nd


def log(train, test, norm=None):
    n = len(train)
    return pd.DataFrame({"step": np.arange(n) * 100, "train_accuracy": train, "test_accuracy": test,
                         "test_accuracy_unmirrored": test,
                         "parameter_l2_norm": norm if norm is not None else np.ones(n)})


def test_sustained_grokking_and_delay():
    train = [0.1, 0.995, 1, 1] + [1] * 20
    test = [0, 0.1, 0.3, 0.6] + [0.995] * 20
    ev = grokking.events(log(train, test))
    assert ev["t_train99"] == 100 and ev["t_test50"] == 300 and ev["t_grok"] == 400 and ev["delay"] == 300
    assert ev["grokked"] and ev["event"] == 1 and ev["time"] == 400


def test_transient_crossing_is_not_grokking():
    train = [1.0] * 30
    test = [0.2] * 5 + [0.995] * 3 + [0.5] * 10 + [0.995] * 12
    ev = grokking.events(log(train, test))
    assert ev["t_test99"] == 500 and ev["t_grok"] == 1800 and ev["transient_crossing"]


def test_censored_run():
    train = [1.0] * 20
    test = [0.4] * 15 + [0.995] * 5          # crosses, but the persistence window is cut by the budget
    ev = grokking.events(log(train, test))
    assert ev["t_grok"] is None and ev["censored"] and ev["delay"] is None
    assert ev["time"] == 1900 and ev["event"] == 0 and ev["t_test99"] == 1500


def test_never_saturates():
    ev = grokking.events(log([0.5] * 10, [0.01] * 10))
    assert ev["t_train99"] is None and ev["delay_time"] is None


def test_trailing_slope_uses_past_only():
    steps = np.arange(20) * 100
    v = np.arange(20, dtype=float) * 2.0
    s = nd.trailing_slope(steps, v)
    assert np.isnan(s[0]) and np.isnan(s[1]) and np.allclose(s[2:], 0.02)
    v2 = v.copy()
    v2[15:] = -100                      # changing the future does not change earlier slopes
    assert np.allclose(nd.trailing_slope(steps, v2)[:15], s[:15], equal_nan=True)


def test_norm_onset():
    steps = np.arange(40) * 100
    norm = np.concatenate([np.linspace(10, 20, 15), np.linspace(20, 5, 25)])
    onset = nd.decline_onset(steps, norm, t_train99=500)
    assert onset is not None and 1500 <= onset <= 1900
    assert nd.decline_onset(steps, np.linspace(1, 2, 40), 500) is None
    assert nd.decline_onset(steps, norm, None) is None
