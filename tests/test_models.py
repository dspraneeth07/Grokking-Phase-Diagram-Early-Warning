"""Transformer and MLP: shapes, parameter counts, finite outputs, gradients, initialisation, independence."""
import math

import torch

from grokwatch import data
from grokwatch.mlp import EnsembleMLP, MLPSpec
from grokwatch.transformer import EnsembleTransformer, TransformerSpec

P = 97
X = torch.tensor(data.tokens(P))


def test_transformer_shapes_and_params():
    spec = TransformerSpec()
    m = EnsembleTransformer(spec, [0, 1], [1.0, 1.0])
    assert spec.n_params() == 222592 and spec.n_params() <= 500_000
    assert sum(p.numel() for p in m.parameters()) == 2 * spec.n_params()
    out = m(X[:50])
    assert out.shape == (2, 50, P) and torch.isfinite(out).all()
    d = m.describe()
    assert d["vocabulary"] == 98 and d["layer_norm"] is False


def test_mlp_shapes_and_params():
    spec = MLPSpec()
    m = EnsembleMLP(spec, [0], [1.0])
    assert spec.n_params() == 2 * 97 * 256 + 256 + 256 * 256 + 256 + 256 * 97 + 97
    out = m(X[:50])
    assert out.shape == (1, 50, P) and torch.isfinite(out).all()


def test_mlp_first_layer_equals_onehot_matmul():
    m = EnsembleMLP(MLPSpec(), [3], [1.0])
    x = X[:20]
    onehot = torch.cat([torch.nn.functional.one_hot(x[:, 0], P), torch.nn.functional.one_hot(x[:, 1], P)], 1).float()
    W1 = torch.cat([m.W_a[0], m.W_b[0]], 0)
    h = torch.relu(onehot @ W1 + m.b_1[0])
    h = torch.relu(h @ m.W_2[0] + m.b_2[0])
    ref = h @ m.W_3[0] + m.b_3[0]
    assert torch.allclose(ref, m(x)[0], atol=1e-5)


def test_backward_reaches_every_parameter():
    for m in (EnsembleTransformer(TransformerSpec(), [0], [1.0]), EnsembleMLP(MLPSpec(), [0], [1.0])):
        m(X[:64]).sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_init_depends_on_seed_and_scale_only():
    a = EnsembleTransformer(TransformerSpec(), [5, 6], [1.0, 1.0])
    b = EnsembleTransformer(TransformerSpec(), [9, 5], [1.0, 2.0])
    # the model with seed 5 has the same direction regardless of its position in the ensemble; scale multiplies it
    assert torch.equal(a.W_E[0] * 2.0, b.W_E[1])
    assert torch.equal(a.W_E[0], EnsembleTransformer(TransformerSpec(), [5], [1.0]).W_E[0])


def test_init_std_matches_spec():
    m = EnsembleTransformer(TransformerSpec(), [0], [1.0])
    assert abs(m.W_in.std().item() - 1 / math.sqrt(128)) < 0.005
    assert m.b_in.abs().max().item() == 0


def test_models_in_ensemble_are_independent():
    m = EnsembleTransformer(TransformerSpec(), [0, 1], [1.0, 1.0])
    out = m(X[:30])
    out[0].sum().backward()
    assert all(p.grad[1].abs().max() == 0 for p in m.parameters())


def test_last_position_readout_matches_full_causal_attention():
    """Computing only the last query equals full causal attention read at the last position."""
    m = EnsembleTransformer(TransformerSpec(), [2], [1.0])
    x = X[:16]
    W = {n: p[0] for n, p in m.named_parameters()}
    h = W["W_E"][x] + W["W_pos"]
    q = torch.einsum("bsd,hde->bhse", h, W["W_Q"])
    k = torch.einsum("bsd,hde->bhse", h, W["W_K"])
    v = torch.einsum("bsd,hde->bhse", h, W["W_V"])
    sc = torch.einsum("bhse,bhte->bhst", q, k) / math.sqrt(32)
    sc = sc.masked_fill(torch.triu(torch.ones(3, 3, dtype=torch.bool), 1), float("-inf"))
    z = torch.einsum("bhst,bhte->bhse", sc.softmax(-1), v)
    r = h + torch.einsum("bhse,hed->bsd", z, W["W_O"])
    r = r + torch.relu(r @ W["W_in"] + W["b_in"]) @ W["W_out"] + W["b_out"]
    ref = (r @ W["W_U"])[:, -1]
    assert torch.allclose(ref, m(x)[0], atol=1e-5)
