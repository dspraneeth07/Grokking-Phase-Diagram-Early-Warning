"""One-layer decoder transformer for [a, b, =] -> c, written as an ensemble of M independent models.

Every parameter has a leading model axis of size M, so M runs with different seeds, splits, weight decays, operations
or initialisation scales train in lockstep on one device. The models share no parameter and no gradient: the loss is
a sum of per-model losses, and AdamW is elementwise, so training M models together is the same computation as
training each alone (tested in tests/test_optimizer.py).

Architecture (following Nanda et al., 2023): learned token and positional embeddings, one attention layer with H heads
and no layer norm, one ReLU MLP, untied unembedding without bias. The output is read at the last position (the '='
token), which attends to all three positions; with one layer the other positions' outputs are never used, so only the
last position's query is computed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

GROUPS = {  # parameter -> diagnostic group
    "W_E": "embedding", "W_pos": "positional", "W_Q": "attention", "W_K": "attention", "W_V": "attention",
    "W_O": "attention", "W_in": "feedforward", "b_in": "feedforward", "W_out": "feedforward", "b_out": "feedforward",
    "W_U": "head",
}
BIASES = {"b_in", "b_out"}
EMBEDDINGS = {"W_E", "W_pos"}


@dataclass(frozen=True)
class TransformerSpec:
    p: int = 97
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    seq: int = 3

    @property
    def vocab(self) -> int:
        return self.p + 1

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    def shapes(self) -> dict[str, tuple[int, ...]]:
        d, h, e, m = self.d_model, self.n_heads, self.d_head, self.d_mlp
        return {"W_E": (self.vocab, d), "W_pos": (self.seq, d), "W_Q": (h, d, e), "W_K": (h, d, e), "W_V": (h, d, e),
                "W_O": (h, e, d), "W_in": (d, m), "b_in": (m,), "W_out": (m, d), "b_out": (d,), "W_U": (d, self.p)}

    def init_std(self) -> dict[str, float]:
        """Standard deviation of the Gaussian initialisation of each parameter before the scale factor."""
        s = 1 / math.sqrt(self.d_model)
        return {"W_E": s, "W_pos": s, "W_Q": s, "W_K": s, "W_V": s, "W_O": s, "W_in": s, "b_in": 0.0,
                "W_out": s, "b_out": 0.0, "W_U": 1 / math.sqrt(self.p)}

    def n_params(self) -> int:
        return sum(math.prod(s) for s in self.shapes().values())


class EnsembleTransformer(torch.nn.Module):
    kind = "transformer"

    def __init__(self, spec: TransformerSpec, init_seeds: list[int], init_scales: list[float], device="cpu"):
        super().__init__()
        self.spec, self.M = spec, len(init_seeds)
        shapes, std = spec.shapes(), spec.init_std()
        tensors = {k: [] for k in shapes}
        for seed, scale in zip(init_seeds, init_scales):
            g = torch.Generator().manual_seed(int(seed))
            for k, s in shapes.items():   # fixed order, so a model's init depends only on its seed and scale
                tensors[k].append(torch.randn(s, generator=g) * std[k] * scale)
        for k in shapes:
            self.register_parameter(k, torch.nn.Parameter(torch.stack(tensors[k]).to(device)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3) shared by all models, or (M, B, 3) per model. Returns logits (M, B, p)."""
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.M, -1, -1)
        m_idx = torch.arange(self.M, device=x.device)[:, None, None]
        h = self.W_E[m_idx, x] + self.W_pos[:, None, :, :]                          # (M, B, 3, d)
        last = h[:, :, -1, :]                                                     # (M, B, d)
        q = torch.einsum("mbd,mhde->mbhe", last, self.W_Q)
        k = torch.einsum("mbsd,mhde->mbhse", h, self.W_K)
        v = torch.einsum("mbsd,mhde->mbhse", h, self.W_V)
        att = torch.softmax(torch.einsum("mbhe,mbhse->mbhs", q, k) / math.sqrt(self.spec.d_head), dim=-1)
        z = torch.einsum("mbhs,mbhse->mbhe", att, v)
        r = last + torch.einsum("mbhe,mhed->mbd", z, self.W_O)
        hidden = torch.relu(torch.einsum("mbd,mdf->mbf", r, self.W_in) + self.b_in[:, None, :])
        r = r + torch.einsum("mbf,mfd->mbd", hidden, self.W_out) + self.b_out[:, None, :]
        return torch.einsum("mbd,mdc->mbc", r, self.W_U)

    def describe(self) -> dict:
        s = self.spec
        return {"family": "transformer", "layers": 1, "d_model": s.d_model, "heads": s.n_heads, "d_head": s.d_head,
                "d_mlp": s.d_mlp, "activation": "ReLU", "layer_norm": False, "tied_embeddings": False,
                "vocabulary": s.vocab, "sequence": "[a, b, =]", "readout": "residual stream at the '=' position",
                "input_shape": ["batch", s.seq], "output_shape": ["batch", s.p],
                "parameters": s.n_params(), "trainable_parameters": s.n_params(),
                "init": "Gaussian, std 1/sqrt(d_model) for all weights except W_U (1/sqrt(p)); biases zero; "
                        "every initial tensor multiplied by the initialisation scale"}
