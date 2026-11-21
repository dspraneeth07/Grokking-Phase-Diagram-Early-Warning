"""Modular arithmetic tables, generated in code.

Every example is an operand pair (a, b) with a, b in {0, ..., p-1}; the full table has p^2 rows in row-major order
(index i = a * p + b). The input sequence is the three tokens [a, b, =], with operand tokens 0..p-1 and the
equality token p, so the vocabulary has p + 1 tokens. The model predicts c = (a o b) mod p at the position of '='.
One operation is used per run; operations are never mixed within a run.
"""
from __future__ import annotations

import hashlib

import numpy as np

OPS = ("add", "sub", "mul")


def pairs(p: int) -> np.ndarray:
    """All p^2 operand pairs, shape (p^2, 2), row-major: index = a * p + b."""
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    return np.stack([a.ravel(), b.ravel()], axis=1).astype(np.int64)


def targets(op: str, p: int) -> np.ndarray:
    """c = (a o b) mod p for every pair, shape (p^2,)."""
    ab = pairs(p)
    a, b = ab[:, 0], ab[:, 1]
    if op == "add":
        c = (a + b) % p
    elif op == "sub":
        c = (a - b) % p
    elif op == "mul":
        c = (a * b) % p
    else:
        raise ValueError(f"unknown operation {op!r}; expected one of {OPS}")
    return c.astype(np.int64)


def tokens(p: int) -> np.ndarray:
    """Input token sequences [a, b, =], shape (p^2, 3); the '=' token has id p."""
    ab = pairs(p)
    return np.concatenate([ab, np.full((p * p, 1), p, dtype=np.int64)], axis=1)


def primitive_root(p: int) -> int:
    """Smallest generator of the multiplicative group (Z/pZ)^*, for prime p."""
    for g in range(2, p):
        if len({pow(g, k, p) for k in range(p - 1)}) == p - 1:
            return g
    raise ValueError(f"{p} has no primitive root (is it prime?)")


def discrete_log_order(p: int) -> np.ndarray:
    """Tokens 1..p-1 ordered by discrete logarithm: element k of the result is g^k mod p.

    Multiplication mod p is addition of discrete logarithms, so Fourier analysis of the multiplication task is done
    over this ordering (a cyclic group of order p - 1); token 0 is excluded because it has no logarithm.
    """
    g = primitive_root(p)
    return np.array([pow(g, k, p) for k in range(p - 1)], dtype=np.int64)


def table_sha256(op: str, p: int) -> str:
    """Hash of the token table and targets, recorded in every manifest."""
    h = hashlib.sha256()
    h.update(tokens(p).tobytes())
    h.update(targets(op, p).tobytes())
    return h.hexdigest()


def audit(p: int) -> dict:
    """Integrity checks of the generated tables (also covered by tests)."""
    ab = pairs(p)
    rep = {"modulus": p, "examples": int(len(ab)), "unique_pairs": int(len({(int(a), int(b)) for a, b in ab})),
           "vocabulary": p + 1, "equality_token": p, "sequence": "[a, b, =]", "prediction_position": 2,
           "primitive_root": primitive_root(p), "operations": {}}
    for op in OPS:
        c = targets(op, p)
        rep["operations"][op] = {"sha256": table_sha256(op, p), "target_min": int(c.min()), "target_max": int(c.max()),
                                 "class_counts_min": int(np.bincount(c, minlength=p).min()),
                                 "class_counts_max": int(np.bincount(c, minlength=p).max())}
    return rep
