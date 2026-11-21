"""AdamW with decoupled weight decay, per model of an ensemble.

`torch.optim.AdamW` performs, for every parameter, first the decoupled decay theta <- theta * (1 - lr * wd) and then
the Adam update computed from the gradient of the loss alone (the decay never enters the gradient or the moment
estimates). This is different from L2 regularisation, where lambda/2 * ||theta||^2 is added to the loss: its gradient
then passes through Adam's per-coordinate normalisation, so coordinates are shrunk by different effective amounts.
The two are not interchangeable (Loshchilov and Hutter, 2019).

Models in an ensemble may have different weight decays. We therefore construct `torch.optim.AdamW` with
weight_decay=0 and apply the decoupled decay ourselves, immediately before `step()`, with each model's own value. The
order of operations and the arithmetic are those of torch.optim.AdamW, so a model trained in an ensemble receives the
same updates as when trained alone with AdamW(weight_decay=wd); tests/test_optimizer.py checks this.

Decay policy (which parameters decay):
  "all"                - every parameter (as in the reference implementations; primary)
  "no_embed_no_bias"   - token and positional embeddings and biases are excluded (sensitivity)
"""
from __future__ import annotations

import torch

POLICIES = ("all", "no_embed_no_bias")


def decayed(name: str, policy: str, biases: set[str], embeddings: set[str]) -> bool:
    if policy == "all":
        return True
    if policy == "no_embed_no_bias":
        return name not in biases and name not in embeddings
    raise ValueError(f"unknown decay policy {policy!r}")


class EnsembleAdamW:
    def __init__(self, model: torch.nn.Module, lr: float, betas: tuple[float, float], eps: float,
                 weight_decays: list[float], policy: str, warmup_steps: int, biases: set[str], embeddings: set[str]):
        self.model, self.base_lr, self.warmup = model, lr, warmup_steps
        self.params = dict(model.named_parameters())
        self.decay_names = [n for n in self.params if decayed(n, policy, biases, embeddings)]
        self.wd = torch.tensor(weight_decays, dtype=torch.float32, device=next(model.parameters()).device)
        self.opt = torch.optim.AdamW(list(self.params.values()), lr=lr, betas=betas, eps=eps, weight_decay=0.0,
                                     foreach=False)
        self.steps = 0

    def lr_at(self, step: int) -> float:
        """Linear warm-up over the first `warmup` updates (step counted from 1), then constant."""
        return self.base_lr * min(1.0, step / self.warmup) if self.warmup > 0 else self.base_lr

    @torch.no_grad()
    def step(self):
        self.steps += 1
        lr = self.lr_at(self.steps)
        for g in self.opt.param_groups:
            g["lr"] = lr
        for n in self.decay_names:
            p = self.params[n]
            factor = (1 - lr * self.wd).view(-1, *([1] * (p.dim() - 1)))
            p.mul_(factor)
        self.opt.step()

    def zero_grad(self):
        self.opt.zero_grad(set_to_none=True)

    def state_dict(self):
        return {"opt": self.opt.state_dict(), "steps": self.steps}

    def load_state_dict(self, s):
        self.opt.load_state_dict(s["opt"])
        self.steps = s["steps"]

    def describe(self, policy: str) -> dict:
        g = self.opt.param_groups[0]
        return {"optimizer": "torch.optim.AdamW (decoupled weight decay applied per model, see optimizer.py)",
                "lr": self.base_lr, "betas": list(g["betas"]), "eps": g["eps"], "amsgrad": False,
                "warmup_steps": self.warmup, "schedule": "linear warm-up, then constant", "gradient_clipping": None,
                "decay_policy": policy, "decayed_parameters": self.decay_names,
                "excluded_parameters": [n for n in self.params if n not in self.decay_names]}
