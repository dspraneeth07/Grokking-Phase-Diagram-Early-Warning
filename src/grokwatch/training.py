"""Training engine: trains a group of runs as one ensemble, logs every run, checkpoints and resumes.

A group is a set of runs that share the model family, training fraction, learning rate, batch regime, decay policy and
step budget; they may differ in operation, split seed, initialisation seed, initialisation scale and weight decay.

Protocol (per run):
  * step t counts optimizer updates. Metrics at step t describe the parameters after t updates (t = 0 is the
    initialisation). They are recorded every `log_every` steps on the full p^2 table: train metrics over the run's
    training pairs, test metrics over its test pairs. The gradient norm at step t is that of the training loss at
    those parameters.
  * Test metrics are observational only. The training loss, the optimizer and every stopping decision before
    grokking use training data alone. The one use of test accuracy is the preregistered post-grokking termination:
    a run that has held test accuracy >= 99% for `sustain` consecutive evaluations stops `post_grok_steps` updates
    after its sustained-grokking step. Every quantity analysed before that point is unaffected; runs that do not grok
    train to the full budget.
  * Full batch: every update uses all training pairs. Minibatch: each run draws its own without-replacement epoch
    permutations from its own generator (seeded by the run's initialisation seed).
"""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import data, splits
from .diagnostics import fourier, grad_norm, norms
from .mlp import BIASES as MLP_BIASES, EMBEDDINGS as MLP_EMB, GROUPS as MLP_GROUPS, EnsembleMLP, MLPSpec
from .optimizer import EnsembleAdamW
from .transformer import BIASES as TF_BIASES, EMBEDDINGS as TF_EMB, GROUPS as TF_GROUPS, EnsembleTransformer, TransformerSpec

LOG_COLUMNS = [
    "experiment_id", "run_id", "stage", "family", "operation", "modulus", "seed", "split_seed", "initialization_seed",
    "training_fraction", "weight_decay", "initialization_scale", "learning_rate", "batch_size", "decay_policy",
    "step", "train_loss", "train_accuracy", "test_loss", "test_accuracy", "test_accuracy_unmirrored",
    "parameter_l2_norm", "weight_l2_norm", "embedding_norm", "positional_norm", "attention_weight_norm",
    "feedforward_weight_norm", "head_norm", "gradient_norm",
    "fourier_embedding_top5", "fourier_embedding_entropy", "fourier_unembedding_top5", "fourier_unembedding_entropy",
    "learning_rate_current", "optimizer_step", "examples_seen", "elapsed_seconds", "peak_memory_mb", "checkpoint_id",
]
STATIC = LOG_COLUMNS[:15]


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    stage: str
    family: str            # transformer | mlp
    operation: str         # add | sub | mul
    seed: int              # seed index s; split_seed and init_seed are derived from it in config
    split_seed: int
    init_seed: int
    fraction: float
    weight_decay: float
    init_scale: float
    lr: float
    batch_size: int        # 0 = full batch
    decay_policy: str
    max_steps: int

    def group_key(self) -> tuple:
        return (self.family, self.fraction, self.lr, self.batch_size, self.decay_policy, self.max_steps)

    def static_row(self, experiment_id: str, p: int) -> dict:
        return {"experiment_id": experiment_id, "run_id": self.run_id, "stage": self.stage, "family": self.family,
                "operation": self.operation, "modulus": p, "seed": self.seed, "split_seed": self.split_seed,
                "initialization_seed": self.init_seed, "training_fraction": self.fraction,
                "weight_decay": self.weight_decay, "initialization_scale": self.init_scale, "learning_rate": self.lr,
                "batch_size": self.batch_size, "decay_policy": self.decay_policy}


@dataclass
class EngineConfig:
    experiment_id: str = "ADV-003"
    p: int = 97
    log_every: int = 100
    checkpoint_every: int = 5000
    sustain: int = 10              # consecutive evaluations >= threshold that make grokking sustained
    threshold: float = 0.99
    post_grok_steps: int = 10000   # preregistered termination after sustained grokking
    warmup_steps: int = 10
    betas: tuple = (0.9, 0.98)
    eps: float = 1e-8
    top_k: int = 5
    transformer: dict = field(default_factory=dict)
    mlp: dict = field(default_factory=dict)


def fmt(v) -> str:
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        return f"{v:.6g}"
    return str(v)


def build_model(family: str, specs: list[RunSpec], ec: EngineConfig, device):
    seeds, scales = [s.init_seed for s in specs], [s.init_scale for s in specs]
    if family == "transformer":
        m = EnsembleTransformer(TransformerSpec(p=ec.p, **ec.transformer), seeds, scales, device)
        return m, TF_GROUPS, TF_BIASES, TF_EMB
    m = EnsembleMLP(MLPSpec(p=ec.p, **ec.mlp), seeds, scales, device)
    return m, MLP_GROUPS, MLP_BIASES, MLP_EMB


def fourier_orders(op: str, p: int) -> np.ndarray:
    return data.discrete_log_order(p) if op == "mul" else np.arange(p)


class Group:
    """One ensemble of runs, with its data, optimizer, logs and checkpoint."""

    def __init__(self, specs: list[RunSpec], ec: EngineConfig, out: Path, device):
        keys = {s.group_key() for s in specs}
        assert len(keys) == 1, f"runs in a group must share {keys}"
        self.specs, self.ec, self.out, self.dev = list(specs), ec, out, device
        self.family, self.fraction, self.lr, self.batch, self.policy, self.max_steps = specs[0].group_key()
        p = ec.p
        self.X = torch.tensor(data.tokens(p), device=device)                             # (p^2, 3)
        self.tables = {op: torch.tensor(data.targets(op, p), device=device) for op in data.OPS}
        self.model, self.groups, self.biases, self.embeddings = build_model(self.family, self.specs, ec, device)
        self.opt = EnsembleAdamW(self.model, self.lr, tuple(ec.betas), ec.eps, [s.weight_decay for s in specs],
                                 self.policy, ec.warmup_steps, self.biases, self.embeddings)
        self._data()
        self.logs = {s.run_id: [] for s in specs}
        self.done: dict[str, dict] = {}
        self.step = 0
        self.elapsed = 0.0
        self.rng = {s.run_id: np.random.default_rng(s.init_seed + 7919) for s in specs}   # minibatch order only
        self.perm_pos = {s.run_id: (None, 0) for s in specs}

    # ------------------------------------------------------------------ data
    def _data(self):
        p, specs = self.ec.p, self.specs
        tr = [splits.split(p, s.fraction, s.split_seed)[0] for s in specs]
        self.train_idx = torch.tensor(np.stack(tr), device=self.dev)                    # (M, N)
        self.Y = torch.stack([self.tables[s.operation] for s in specs])                 # (M, p^2)
        self.train_mask = torch.zeros(len(specs), p * p, dtype=torch.bool, device=self.dev)
        self.train_mask.scatter_(1, self.train_idx, True)
        # test pairs (a, b) whose mirror (b, a) is not a training pair: for commutative operations a model can answer
        # a mirrored test pair from memory, so accuracy on the unmirrored pairs isolates generalisation
        ab = torch.tensor(data.pairs(p), device=self.dev)
        mirror = ab[:, 1] * p + ab[:, 0]
        self.unmirrored = (~self.train_mask) & (~self.train_mask[:, mirror])
        self.ops = {}
        for op in data.OPS:
            members = [i for i, s in enumerate(specs) if s.operation == op]
            if members:
                order = torch.tensor(fourier_orders(op, p), device=self.dev)
                self.ops[op] = (torch.tensor(members, device=self.dev), order)

    def _batch(self):
        """Indices (M, B) into the p^2 table for this update."""
        if self.batch == 0:
            return self.train_idx
        rows = []
        n = self.train_idx.shape[1]
        for i, s in enumerate(self.specs):
            perm, pos = self.perm_pos[s.run_id]
            if perm is None or pos + self.batch > n:
                perm, pos = self.rng[s.run_id].permutation(n), 0
            rows.append(perm[pos: pos + self.batch])
            self.perm_pos[s.run_id] = (perm, pos + self.batch)
        cols = torch.tensor(np.stack(rows), device=self.dev)
        return torch.gather(self.train_idx, 1, cols)

    # ------------------------------------------------------------------ training
    def loss_on(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.X[idx]                                                                # (M, B, 3)
        y = torch.gather(self.Y, 1, idx)
        logits = self.model(x)
        per = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        return per.view(len(self.specs), -1).mean(dim=1).sum()

    @torch.no_grad()
    def evaluate(self) -> dict[str, torch.Tensor]:
        logits = self.model(self.X)                                                    # (M, p^2, p)
        per = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), self.Y.reshape(-1), reduction="none").view(self.Y.shape)
        correct = (logits.argmax(-1) == self.Y).float()
        tm, te = self.train_mask.float(), (~self.train_mask).float()
        out = {"train_loss": (per * tm).sum(1) / tm.sum(1), "train_accuracy": (correct * tm).sum(1) / tm.sum(1),
               "test_loss": (per * te).sum(1) / te.sum(1), "test_accuracy": (correct * te).sum(1) / te.sum(1)}
        um = self.unmirrored.float()
        out["test_accuracy_unmirrored"] = (correct * um).sum(1) / um.sum(1).clamp_min(1)
        out.update(norms(self.model, self.groups, self.biases))
        fo = {}
        for op, (members, order) in self.ops.items():
            sub = _SubView(self.model, members)
            res = fourier(sub, order.unsqueeze(0).expand(len(members), -1), self.ec.top_k)
            for k, v in res.items():
                fo.setdefault(k, torch.full((len(self.specs),), float("nan"), device=self.dev, dtype=v.dtype))[members] = v
        out.update({k.replace(f"top{self.ec.top_k}", "top5"): v for k, v in fo.items()})
        return out

    def record(self, metrics: dict, gnorm: torch.Tensor, ckpt_id: str):
        host = {k: v.detach().double().cpu().numpy() for k, v in metrics.items()}
        g = gnorm.detach().double().cpu().numpy()
        lr_now = self.opt.lr_at(self.step) if self.step > 0 else 0.0
        peak = torch.cuda.max_memory_allocated() / 2 ** 20 if self.dev.type == "cuda" else float("nan")
        n_per_step = self.train_idx.shape[1] if self.batch == 0 else self.batch
        for i, s in enumerate(self.specs):
            row = {"step": self.step, "gradient_norm": float(g[i]), "learning_rate_current": lr_now,
                   "optimizer_step": self.opt.steps, "examples_seen": self.step * n_per_step,
                   "elapsed_seconds": self.elapsed, "peak_memory_mb": peak, "checkpoint_id": ckpt_id}
            for k in ("train_loss", "train_accuracy", "test_loss", "test_accuracy", "test_accuracy_unmirrored",
                      "parameter_l2_norm",
                      "weight_l2_norm", "embedding_norm", "positional_norm", "feedforward_norm", "head_norm",
                      "attention_norm", "fourier_embedding_top5", "fourier_embedding_entropy",
                      "fourier_unembedding_top5", "fourier_unembedding_entropy"):
                row[k] = float(host[k][i])
            row["attention_weight_norm"] = row.pop("attention_norm")
            row["feedforward_weight_norm"] = row.pop("feedforward_norm")
            self.logs[s.run_id].append(row)

    def sustained_step(self, run_id: str):
        acc = [r["test_accuracy"] for r in self.logs[run_id]]
        ok = np.array(acc) >= self.ec.threshold
        need = self.ec.sustain
        for i in range(len(ok) - need + 1):
            if ok[i: i + need].all():
                return self.logs[run_id][i]["step"]
        return None

    def run(self):
        ec = self.ec
        if self.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        self._resume()
        t0 = time.perf_counter() - self.elapsed
        while self.specs:
            idx = self._batch()
            loss = self.loss_on(idx)
            self.opt.zero_grad()
            loss.backward()
            if self.step % ec.log_every == 0:
                self.elapsed = time.perf_counter() - t0
                self.record(self.evaluate(), grad_norm(self.model), self._ckpt_name())
                if self.step >= self.max_steps:
                    self._finish(list(range(len(self.specs))), "budget")
                    break
                keep = self._terminate()
                if not self.specs:
                    break
                if keep is not None:
                    # the remaining runs keep the batch they drew; their gradients are recomputed without the
                    # stopped runs, so no run's trajectory depends on when another run stopped
                    idx = idx[torch.tensor(keep, device=self.dev)]
                    loss = self.loss_on(idx)
                    self.opt.zero_grad()
                    loss.backward()
            self.opt.step()
            self.step += 1
            if self.step % ec.checkpoint_every == 0:
                self.elapsed = time.perf_counter() - t0
                self._checkpoint()
        self._write_manifest()

    def _terminate(self):
        """Stop runs `post_grok_steps` after their sustained-grokking step (preregistered). Returns kept indices."""
        stop = []
        for i, s in enumerate(self.specs):
            g = self.sustained_step(s.run_id)
            if g is not None and self.step >= g + self.ec.post_grok_steps:
                stop.append(i)
        if not stop:
            return None
        return self._finish(stop, "post_grokking_window")

    def _finish(self, idxs: list[int], reason: str):
        for i in idxs:
            s = self.specs[i]
            self._write_log(s)
            self.done[s.run_id] = {"spec": asdict(s), "stopped_at": self.step, "reason": reason,
                                   "sustained_grok_step": self.sustained_step(s.run_id), "rows": len(self.logs[s.run_id])}
            torch.save({k: v.detach()[i].cpu() for k, v in self.model.named_parameters()},
                       self.out / "weights" / f"{s.run_id}.pt")
        keep = [i for i in range(len(self.specs)) if i not in set(idxs)]
        if keep:
            self._subset(keep)
        else:
            self.specs = []
        return keep

    def _subset(self, keep: list[int]):
        old_params = dict(self.model.named_parameters())
        old_state = {n: self.opt.opt.state[p] for n, p in old_params.items()}
        k = torch.tensor(keep, device=self.dev)
        for n, p in old_params.items():
            setattr(self.model, n, torch.nn.Parameter(p.detach()[k].clone()))
        self.model.M = len(keep)
        specs = [self.specs[i] for i in keep]
        steps = self.opt.steps
        self.opt = EnsembleAdamW(self.model, self.lr, tuple(self.ec.betas), self.ec.eps, [s.weight_decay for s in specs],
                                 self.policy, self.ec.warmup_steps, self.biases, self.embeddings)
        self.opt.steps = steps
        for n, p in self.model.named_parameters():
            st = old_state[n]
            if st:
                self.opt.opt.state[p] = {"step": st["step"].clone(), "exp_avg": st["exp_avg"][k].clone(),
                                         "exp_avg_sq": st["exp_avg_sq"][k].clone()}
        self.specs = specs
        self._data()

    # ------------------------------------------------------------------ persistence
    def _ckpt_name(self) -> str:
        return f"step{(self.step // self.ec.checkpoint_every) * self.ec.checkpoint_every}"

    def _ckpt_path(self) -> Path:
        return self.out / "checkpoints" / f"{self.name}.pt"

    @property
    def name(self) -> str:
        return self._name

    def _checkpoint(self):
        state = {"step": self.step, "elapsed": self.elapsed, "specs": [asdict(s) for s in self.specs],
                 "model": {n: p.detach().cpu() for n, p in self.model.named_parameters()},
                 "opt": self.opt.state_dict(), "logs": self.logs, "done": self.done,
                 "rng": {k: v.bit_generator.state for k, v in self.rng.items()},
                 "perm_pos": {k: (None if v[0] is None else v[0].tolist(), v[1]) for k, v in self.perm_pos.items()}}
        tmp = self._ckpt_path().with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(self._ckpt_path())
        for s in self.specs:
            self._write_log(s)

    def _resume(self):
        """Continue exactly from the group checkpoint, if there is one (the group was built from its run list)."""
        path = self._ckpt_path()
        if not path.exists():
            return
        st = torch.load(path, weights_only=False)
        assert [s.run_id for s in self.specs] == [d["run_id"] for d in st["specs"]], "checkpoint does not match group"
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                p.copy_(st["model"][n].to(self.dev))
        self.opt.load_state_dict(st["opt"])
        self.step, self.elapsed, self.done = st["step"], st["elapsed"], st["done"]
        self.logs = {k: [r for r in v if r["step"] < self.step] for k, v in st["logs"].items()}
        for k, v in st["rng"].items():
            self.rng.setdefault(k, np.random.default_rng()).bit_generator.state = v
        self.perm_pos = {k: (None if v[0] is None else np.array(v[0]), v[1]) for k, v in st["perm_pos"].items()}

    def _write_log(self, s: RunSpec):
        path = self.out / "logs" / f"{s.run_id}.csv"
        static = s.static_row(self.ec.experiment_id, self.ec.p)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
            w.writeheader()
            for r in self.logs[s.run_id]:
                w.writerow({k: fmt(v) for k, v in {**static, **r}.items()})

    def _write_manifest(self):
        (self.out / "groups").mkdir(exist_ok=True)
        (self.out / "groups" / f"{self.name}.json").write_text(json.dumps(
            {"group": self.name, "runs": self.done, "elapsed_seconds": self.elapsed,
             "peak_memory_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if self.dev.type == "cuda" else None,
             "model": self.model.describe(), "optimizer": self.opt.describe(self.policy)}, indent=1), encoding="utf-8")


class _SubView:
    """Read-only view of some models of an ensemble, for the Fourier statistics."""

    def __init__(self, model, members: torch.Tensor):
        self.kind = model.kind
        self.spec = getattr(model, "spec", None)
        for n, p in model.named_parameters():
            setattr(self, n, p.detach()[members])


def train_group(name: str, specs: list[RunSpec], ec: EngineConfig, out: Path, device) -> dict:
    """Train a group, resuming from its checkpoint if one exists. A finished group (manifest written) is skipped."""
    for d in ("logs", "weights", "checkpoints", "groups"):
        (out / d).mkdir(parents=True, exist_ok=True)
    if (out / "groups" / f"{name}.json").exists():
        return {"group": name, "skipped": True}
    ckpt = out / "checkpoints" / f"{name}.pt"
    if ckpt.exists():   # resume with the runs that were still training at the checkpoint, in the same order
        alive = [d["run_id"] for d in torch.load(ckpt, weights_only=False)["specs"]]
        by_id = {s.run_id: s for s in specs}
        specs = [by_id[r] for r in alive]
    g = Group(specs, ec, out, device)
    g._name = name
    g.run()
    ckpt.unlink(missing_ok=True)
    return {"group": name, "runs": len(g.done), "elapsed_seconds": g.elapsed}
