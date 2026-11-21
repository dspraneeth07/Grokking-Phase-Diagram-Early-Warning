"""Modular arithmetic tables and splits."""
import numpy as np
import pytest

from grokwatch import data, splits

P = 97


def test_pairs_complete_and_unique():
    ab = data.pairs(P)
    assert ab.shape == (P * P, 2) == (9409, 2)
    assert len({(int(a), int(b)) for a, b in ab}) == 9409
    assert (ab[:, 0] * P + ab[:, 1] == np.arange(P * P)).all()          # row-major index


@pytest.mark.parametrize("op,fn", [("add", lambda a, b: (a + b) % P), ("sub", lambda a, b: (a - b) % P),
                                   ("mul", lambda a, b: (a * b) % P)])
def test_targets_correct(op, fn):
    ab, c = data.pairs(P), data.targets(op, P)
    for i in np.random.default_rng(0).integers(0, P * P, 500):
        a, b = int(ab[i, 0]), int(ab[i, 1])
        assert c[i] == fn(a, b)
    assert c.min() >= 0 and c.max() <= P - 1


def test_tokens_shape_and_ids():
    t = data.tokens(P)
    assert t.shape == (9409, 3) and t.dtype == np.int64
    assert (t[:, 2] == P).all() and t[:, :2].max() == P - 1


def test_generation_deterministic():
    assert data.table_sha256("add", P) == data.table_sha256("add", P)
    assert data.table_sha256("add", P) != data.table_sha256("mul", P)


def test_unknown_operation():
    with pytest.raises(ValueError):
        data.targets("div", P)


def test_discrete_log_order_is_a_permutation_of_units():
    o = data.discrete_log_order(P)
    assert data.primitive_root(P) == 5
    assert sorted(o.tolist()) == list(range(1, P))
    # multiplication becomes addition of logarithms
    log = {int(x): k for k, x in enumerate(o)}
    for a, b in [(3, 7), (50, 96), (2, 2)]:
        assert log[(a * b) % P] == (log[a] + log[b]) % (P - 1)


def test_audit():
    rep = data.audit(P)
    assert rep["examples"] == rep["unique_pairs"] == 9409
    for op in data.OPS:
        assert rep["operations"][op]["target_min"] == 0 and rep["operations"][op]["target_max"] == 96
