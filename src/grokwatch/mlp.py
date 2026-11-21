"""MLP control on one-hot operands, written as an ensemble of M independent models.

Input: the concatenation of one-hot(a) and one-hot(b), a 2p-dimensional vector. The first linear layer applied to that
vector equals the sum of two learned rows, W_a[a] + W_b[b], which is how it is computed. Two hidden ReLU layers of
width 256, then a linear layer to p classes. It receives the same operand information as the transformer and predicts
the same classes; it is an architecture control, not a transformer-equivalent model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

GROUPS = {"W_a": "embedding", "W_b": "embedding", "b_1": "feedforward", "W_2": "feedforward", "b_2": "feedforward",
          "W_3": "head", "b_3": "head"}
BIASES = {"b_1", "b_2", "b_3"}
EMBEDDINGS = {"W_a", "W_b"}


@dataclass(frozen=True)
class MLPSpec:
    p: int = 97
    width: int = 256

    def shapes(self) -> dict[str, tuple[int, ...]]:
        p, w = self.p, self.width
        return {"W_a": (p, w), "W_b": (p, w), "b_1": (w,), "W_2": (w, w), "b_2": (w,), "W_3": (w, p), "b_3": (p,)}

    def fan_in(self) -> dict[str, int]:
        p, w = self.p, self.width
        return {"W_a": 2 * p, "W_b": 2 * p, "b_1": 2 * p, "W_2": w, "b_2": w, "W_3": w, "b_3": w}

    def n_params(self) -> int:
        return sum(math.prod(s) for s in self.shapes().values())


class EnsembleMLP(torch.nn.Module):
    kind = "mlp"

    def __init__(self, spec: MLPSpec, init_seeds: list[int], init_scales: list[float], device="cpu"):
        super().__init__()
        self.spec, self.M = spec, len(init_seeds)
        shapes, fan = spec.shapes(), spec.fan_in()
        tensors = {k: [] for k in shapes}
        for seed, scale in zip(init_seeds, init_scales):
            g = torch.Generator().manual_seed(int(seed))
            for k, s in shapes.items():   # PyTorch nn.Linear default: U(-1/sqrt(fan_in), 1/sqrt(fan_in))
                bound = 1 / math.sqrt(fan[k])
                tensors[k].append((torch.rand(s, generator=g) * 2 - 1) * bound * scale)
        for k in shapes:
            self.register_parameter(k, torch.nn.Parameter(torch.stack(tensors[k]).to(device)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0).expand(self.M, -1, -1)
        m_idx = torch.arange(self.M, device=x.device)[:, None]
        h = torch.relu(self.W_a[m_idx, x[..., 0]] + self.W_b[m_idx, x[..., 1]] + self.b_1[:, None, :])
        h = torch.relu(torch.einsum("mbw,mwv->mbv", h, self.W_2) + self.b_2[:, None, :])
        return torch.einsum("mbw,mwc->mbc", h, self.W_3) + self.b_3[:, None, :]

    def describe(self) -> dict:
        s = self.spec
        return {"family": "mlp", "layers": 3, "input": "one-hot(a) concatenated with one-hot(b), 2p = 194 dimensions",
                "hidden": [s.width, s.width], "activation": "ReLU", "input_shape": ["batch", 2 * s.p],
                "output_shape": ["batch", s.p], "parameters": s.n_params(), "trainable_parameters": s.n_params(),
                "init": "PyTorch nn.Linear default, U(-1/sqrt(fan_in), 1/sqrt(fan_in)), times the initialisation scale"}
