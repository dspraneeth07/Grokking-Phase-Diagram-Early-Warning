"""Fourier statistics: normalisation, folding, entropy, zero energy, torch/NumPy agreement."""
import numpy as np
import torch

from grokwatch import fourier as fo
from grokwatch.diagnostics import fourier as model_fourier
from grokwatch.transformer import EnsembleTransformer, TransformerSpec

P = 97


def test_dft_normalisation_single_frequency():
    x = np.arange(P)
    h = np.stack([np.cos(2 * np.pi * 7 * x / P), np.sin(2 * np.pi * 7 * x / P)], 1)    # (p, 2)
    hh = np.fft.fft(h, axis=0) / P
    assert np.isclose(np.abs(hh[7, 0]), 0.5) and np.isclose(np.abs(hh[0]).max(), 0, atol=1e-12)
    pw = fo.fold_power_np(h)
    assert pw.shape == (48,) and np.argmax(pw) == 6                 # pair {7, 90}
    st = fo.spectral_stats_np(pw, 5)
    assert np.isclose(st["top_k"], 1.0) and np.isclose(st["entropy"], 0.0, atol=1e-9)


def test_uniform_spectrum_has_maximal_entropy():
    st = fo.spectral_stats_np(np.ones(48), 5)
    assert np.isclose(st["entropy"], 1.0) and np.isclose(st["top_k"], 5 / 48)


def test_zero_energy_is_uniform():
    st = fo.spectral_stats_np(np.zeros(48), 5)
    assert np.isclose(st["top_k"], 5 / 48) and np.isclose(st["entropy"], 1.0)
    t = fo.spectral_stats_torch(torch.zeros(2, 48, dtype=torch.float64), 5)
    assert torch.allclose(t["top_k"], torch.full((2,), 5 / 48))


def test_constant_component_excluded():
    h = np.ones((P, 4)) * 3.0 + 0.01 * np.cos(2 * np.pi * 3 * np.arange(P) / P)[:, None]
    assert np.isclose(fo.spectral_stats_np(fo.fold_power_np(h), 1)["top_k"], 1.0)


def test_even_order_self_paired_frequency():
    n = 96
    h = np.cos(np.pi * np.arange(n))[:, None]                     # frequency n/2
    pw = fo.fold_power_np(h)
    assert pw.shape == (48,) and np.argmax(pw) == 47 and np.isclose(pw[47], 1.0)


def test_torch_matches_numpy():
    rng = np.random.default_rng(0)
    for n in (97, 96):
        h = rng.normal(size=(n, 16))
        a = fo.spectral_stats_np(fo.fold_power_np(h), 5)
        b = fo.spectral_stats_torch(fo.fold_power_torch(torch.tensor(h)[None]), 5)
        assert np.isclose(a["top_k"], b["top_k"].item(), atol=1e-5) and np.isclose(a["entropy"], b["entropy"].item(), atol=1e-5)


def test_model_fourier_shapes_and_random_init_level():
    m = EnsembleTransformer(TransformerSpec(), [0, 1], [1.0, 1.0])
    order = torch.arange(P).expand(2, -1)
    out = model_fourier(m, order, 5)
    assert out["fourier_embedding_top5"].shape == (2,)
    assert (out["fourier_embedding_top5"] < 0.2).all()            # random embeddings are not concentrated
