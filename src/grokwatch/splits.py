"""Train/test splits of the p^2 operand pairs.

A split is a seeded random permutation of all pairs; the first round(f * p^2) indices are training pairs and the rest
are test pairs. Split seeds are drawn from their own stream (`split_seed`), separate from model-initialisation seeds,
so the same split can be paired with different initialisations and vice versa. The same split is used for every
operation, weight decay and initialisation scale that shares (f, split_seed), which makes those comparisons paired.
"""
from __future__ import annotations

import hashlib

import numpy as np


def split(p: int, fraction: float, split_seed: int) -> tuple[np.ndarray, np.ndarray]:
    n = p * p
    n_train = int(round(fraction * n))
    perm = np.random.default_rng(split_seed).permutation(n)
    return np.sort(perm[:n_train]), np.sort(perm[n_train:])


def mask(p: int, train_idx: np.ndarray) -> np.ndarray:
    m = np.zeros(p * p, dtype=bool)
    m[train_idx] = True
    return m


def encode(p: int, train_idx: np.ndarray) -> str:
    """Compact text form of a split: the training mask as hex (p^2 bits), for split manifests."""
    return np.packbits(mask(p, train_idx).astype(np.uint8)).tobytes().hex()


def decode(p: int, hexmask: str) -> tuple[np.ndarray, np.ndarray]:
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(hexmask), dtype=np.uint8))[: p * p].astype(bool)
    return np.flatnonzero(bits), np.flatnonzero(~bits)


def sha256(p: int, train_idx: np.ndarray) -> str:
    return hashlib.sha256(mask(p, train_idx).tobytes()).hexdigest()
