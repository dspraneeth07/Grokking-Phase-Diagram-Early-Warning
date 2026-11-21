"""Ensemble AdamW equals torch.optim.AdamW run on each model alone; decay policies; decoupled versus L2."""
import torch
import torch.nn.functional as F

from grokwatch import data
from grokwatch.optimizer import EnsembleAdamW
from grokwatch.transformer import BIASES, EMBEDDINGS, EnsembleTransformer, TransformerSpec

P = 97
X = torch.tensor(data.tokens(P))[:300]
Y = torch.tensor(data.targets("add", P))[:300]


def loss(m):
    lo = m(X)
    return F.cross_entropy(lo.reshape(-1, P), Y.repeat(m.M), reduction="none").view(m.M, -1).mean(1).sum()


def test_ensemble_adamw_matches_torch_adamw_per_model():
    wds = [0.0, 0.3, 1.0]
    ens = EnsembleTransformer(TransformerSpec(), [0, 1, 2], [1.0] * 3)
    opt = EnsembleAdamW(ens, 1e-3, (0.9, 0.98), 1e-8, wds, "all", 10, BIASES, EMBEDDINGS)
    singles = []
    for i, wd in enumerate(wds):
        m = EnsembleTransformer(TransformerSpec(), [i], [1.0])
        o = torch.optim.AdamW(m.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=wd, foreach=False)
        sch = torch.optim.lr_scheduler.LambdaLR(o, lambda s: min((s + 1) / 10, 1.0))
        singles.append((m, o, sch))
    for _ in range(15):
        opt.zero_grad(); loss(ens).backward(); opt.step()
        for m, o, sch in singles:
            o.zero_grad(); loss(m).backward(); o.step(); sch.step()
    for i, (m, _, _) in enumerate(singles):
        for n, p in m.named_parameters():
            assert torch.allclose(getattr(ens, n)[i], p[0], atol=1e-6, rtol=1e-5), n


def test_policy_excludes_embeddings_and_biases():
    m = EnsembleTransformer(TransformerSpec(), [0], [1.0])
    o = EnsembleAdamW(m, 1e-3, (0.9, 0.98), 1e-8, [1.0], "no_embed_no_bias", 10, BIASES, EMBEDDINGS)
    assert set(o.decay_names) == {"W_Q", "W_K", "W_V", "W_O", "W_in", "W_out", "W_U"}
    o2 = EnsembleAdamW(m, 1e-3, (0.9, 0.98), 1e-8, [1.0], "all", 10, BIASES, EMBEDDINGS)
    assert set(o2.decay_names) == set(dict(m.named_parameters()))


def test_decay_shrinks_without_gradient_and_differs_from_l2():
    """With a zero gradient, decoupled decay shrinks weights by exactly (1 - lr * wd) per step; L2 through Adam does not."""
    m = EnsembleTransformer(TransformerSpec(), [0], [1.0])
    w0 = m.W_in.detach().clone()
    o = EnsembleAdamW(m, 1e-2, (0.9, 0.98), 1e-8, [0.5], "all", 0, BIASES, EMBEDDINGS)
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    o.step()
    assert torch.allclose(m.W_in.detach(), w0 * (1 - 1e-2 * 0.5), atol=1e-7)
    # L2 regularisation: gradient wd * w normalised by Adam gives ~ lr * sign(w) on the first step, not lr * wd * w
    m2 = EnsembleTransformer(TransformerSpec(), [0], [1.0])
    o2 = torch.optim.Adam(m2.parameters(), lr=1e-2, betas=(0.9, 0.98), eps=1e-8)
    (0.5 / 2 * sum((p ** 2).sum() for p in m2.parameters())).backward()
    o2.step()
    assert not torch.allclose(m2.W_in.detach(), w0 * (1 - 1e-2 * 0.5), atol=1e-5)


def test_warmup_schedule():
    m = EnsembleTransformer(TransformerSpec(), [0], [1.0])
    o = EnsembleAdamW(m, 1e-3, (0.9, 0.98), 1e-8, [1.0], "all", 10, BIASES, EMBEDDINGS)
    assert o.lr_at(1) == 1e-4 and o.lr_at(10) == 1e-3 and o.lr_at(1000) == 1e-3
