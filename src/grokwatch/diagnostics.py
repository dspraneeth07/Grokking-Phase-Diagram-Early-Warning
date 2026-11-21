"""Quantities logged every evaluation interval: norms (norm_diagnostics) and Fourier statistics (fourier).

Kept in one module so the training loop computes them on the device for all models of an ensemble at once. The
definitions are documented in norm_diagnostics.py and fourier.py, which also hold the NumPy reference versions used
by the tests.
"""
from __future__ import annotations

import torch

from .fourier import fold_power_torch, spectral_stats_torch


@torch.no_grad()
def norms(model, groups: dict[str, str], biases: set[str]) -> dict[str, torch.Tensor]:
    """Per-model L2 norms: total, weights only (biases excluded), and per parameter group. Each value has shape (M,)."""
    sq = {n: (p.detach() ** 2).flatten(1).sum(1) for n, p in model.named_parameters()}
    out = {"parameter_l2_norm": torch.sqrt(sum(sq.values())),
           "weight_l2_norm": torch.sqrt(sum(v for n, v in sq.items() if n not in biases))}
    for g in ("embedding", "positional", "attention", "feedforward", "head"):
        members = [v for n, v in sq.items() if groups.get(n) == g]
        out[f"{g}_norm"] = torch.sqrt(sum(members)) if members else torch.full_like(out["parameter_l2_norm"], float("nan"))
    return out


@torch.no_grad()
def grad_norm(model) -> torch.Tensor:
    sq = [(p.grad.detach() ** 2).flatten(1).sum(1) for p in model.parameters() if p.grad is not None]
    return torch.sqrt(sum(sq))


@torch.no_grad()
def fourier(model, orders: torch.Tensor, top_k: int) -> dict[str, torch.Tensor]:
    """Fourier statistics of the operand embedding and of the unembedding, per model.

    orders: (M, n) token order of each model's cyclic group (identity order 0..p-1 for + and -, discrete-log order of
    1..p-1 for x). The embedding signal is h(x) = embedding row of operand token x (for the MLP, the concatenation of
    the rows of W_a and W_b); the unembedding signal is u(c) = the column of the output layer for class c.
    """
    if model.kind == "transformer":
        emb = model.W_E[:, : model.spec.p, :]                      # operand tokens only, not '='
        une = model.W_U.transpose(1, 2)                            # (M, p, d): one row per output class
    else:
        emb = torch.cat([model.W_a, model.W_b], dim=2)
        une = model.W_3.transpose(1, 2)
    idx = orders[:, :, None]
    e = torch.gather(emb, 1, idx.expand(-1, -1, emb.shape[2]))
    u = torch.gather(une, 1, idx.expand(-1, -1, une.shape[2]))
    out = {}
    for name, sig in (("embedding", e), ("unembedding", u)):
        s = spectral_stats_torch(fold_power_torch(sig), top_k)
        out[f"fourier_{name}_top{top_k}"] = s["top_k"]
        out[f"fourier_{name}_entropy"] = s["entropy"]
    return out
