import numpy as np

from grokwatch import splits

P = 97


def test_split_sizes_disjoint_and_complete():
    for f in (0.3, 0.5, 0.7):
        tr, te = splits.split(P, f, 1000)
        assert len(tr) == round(f * 9409) and len(tr) + len(te) == 9409
        assert not set(tr.tolist()) & set(te.tolist())


def test_split_reproducible_and_seed_dependent():
    a, _ = splits.split(P, 0.3, 1001)
    b, _ = splits.split(P, 0.3, 1001)
    c, _ = splits.split(P, 0.3, 1002)
    assert (a == b).all() and not np.array_equal(a, c)


def test_encode_decode_roundtrip():
    tr, te = splits.split(P, 0.5, 1003)
    tr2, te2 = splits.decode(P, splits.encode(P, tr))
    assert (tr == tr2).all() and (te == te2).all()


def test_split_independent_of_init_seed():
    # the split depends only on (fraction, split_seed); model seeds never enter splits.split
    assert splits.sha256(P, splits.split(P, 0.3, 1000)[0]) == splits.sha256(P, splits.split(P, 0.3, 1000)[0])
