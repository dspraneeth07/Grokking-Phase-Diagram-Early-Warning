"""Fourier statistics of learned representations over the cyclic group of the task.

Representation. For addition and subtraction mod p the operands live in the cyclic group Z_p, indexed x = 0..p-1.
For multiplication the non-zero operands form the cyclic group (Z_p)^*, of order p-1, which we index by discrete
logarithm: position k holds the token g^k mod p for the primitive root g (multiplication becomes addition of
logarithms). Token 0 is excluded from the multiplicative analysis.

Primary signal: the operand embedding, h(x) in R^d, the embedding row of operand token x (Nanda et al., 2023, analyse
the same matrix). Secondary signal: the unembedding, u(c) in R^d, the output-layer column of class c.

Transform. For a vector-valued signal h over a cyclic group of order n,
    h_hat(k) = (1/n) * sum_x h(x) exp(-2 pi i k x / n),   k = 0..n-1,   h_hat(k) in C^d,
and the power at frequency k is E(k) = ||h_hat(k)||^2 (summed over the d coordinates). Because h is real,
E(k) = E(n-k), so frequencies are folded into pairs {k, n-k}, k = 1..floor(n/2) (k = n/2, when n is even, is its own
pair). The constant component k = 0 (the mean embedding) carries no information about which operand is which and is
excluded. P(k) = E(k) / sum_j E(j) over the folded non-constant frequencies; if the total energy is 0, P is uniform.

Statistics. Top-K concentration S_K = sum of the K largest P(k) (primary: K = 5); spectral entropy
H = -sum_k P(k) log P(k) / log(number of folded frequencies), normalised to [0, 1] (0 log 0 = 0).
For a random Gaussian embedding every folded frequency has the same expected energy, so S_5 is near 5/48 plus the
upward bias of taking a maximum (about 0.12 for d = 128, p = 97, measured at initialisation); a representation built on a few frequencies has
S_5 near 1. A concentrated spectrum is not, by itself, evidence that the model implements a particular algorithm.
"""
from __future__ import annotations

import numpy as np
import torch


def folded_pairs(n: int) -> list[tuple[int, int]]:
    return [(k, n - k) for k in range(1, n // 2 + 1)]


def fold_power_np(h: np.ndarray) -> np.ndarray:
    """h: (n, d) real signal over Z_n. Returns folded power E over k = 1..floor(n/2), shape (floor(n/2),)."""
    n = h.shape[0]
    hh = np.fft.fft(h, axis=0) / n
    e = (np.abs(hh) ** 2).sum(axis=1)
    return np.array([e[k] + (e[j] if j != k else 0.0) for k, j in folded_pairs(n)])


def spectral_stats_np(power: np.ndarray, top_k: int) -> dict[str, float]:
    tot = power.sum()
    pk = power / tot if tot > 0 else np.full_like(power, 1.0 / len(power))
    nz = pk[pk > 0]
    ent = float(-(nz * np.log(nz)).sum() / np.log(len(pk)))
    return {"top_k": float(np.sort(pk)[::-1][:top_k].sum()), "entropy": ent}


def fold_power_torch(h: torch.Tensor) -> torch.Tensor:
    """h: (M, n, d). Returns (M, floor(n/2)) folded power, computed as in fold_power_np."""
    n = h.shape[1]
    hh = torch.fft.fft(h.double(), dim=1) / n
    e = (hh.abs() ** 2).sum(dim=2)                                 # (M, n)
    k = torch.arange(1, n // 2 + 1, device=h.device)
    j = n - k
    pair = torch.where(j != k, e[:, j], torch.zeros_like(e[:, j]))
    return e[:, k] + pair


def spectral_stats_torch(power: torch.Tensor, top_k: int) -> dict[str, torch.Tensor]:
    tot = power.sum(dim=1, keepdim=True)
    uniform = torch.full_like(power, 1.0 / power.shape[1])
    pk = torch.where(tot > 0, power / tot.clamp_min(1e-300), uniform)
    logp = torch.where(pk > 0, torch.log(pk.clamp_min(1e-300)), torch.zeros_like(pk))
    ent = -(pk * logp).sum(dim=1) / np.log(power.shape[1])
    top = torch.topk(pk, top_k, dim=1).values.sum(dim=1)
    return {"top_k": top.float(), "entropy": ent.float()}
