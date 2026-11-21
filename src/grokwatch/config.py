"""Expand config.yaml into the run plan: a list of RunSpec grouped into ensembles, in execution order."""
from __future__ import annotations

from collections import OrderedDict

from .training import EngineConfig, RunSpec


def run_id(stage: str, family: str, op: str, f: float, wd: float, scale: float, lr: float, bs: int, policy: str,
           s: int) -> str:
    rid = f"{family[:2]}-{op}-f{int(round(f * 100)):02d}-wd{wd:g}-s{s}"
    extra = []
    if scale != 1.0:
        extra.append(f"init{scale:g}")
    if bs:
        extra.append(f"bs{bs}")
    if lr != 0.001:
        extra.append(f"lr{lr:g}")
    if policy != "all":
        extra.append(policy)
    return rid + ("-" + "-".join(extra) if extra else "")


def plan(cfg: dict) -> list[RunSpec]:
    o = cfg["optimizer"]
    specs, seen = [], set()
    for b in cfg["blocks"]:
        for op in b["operations"]:
            for f in b["fractions"]:
                for wd in b["weight_decays"]:
                    for scale in b["init_scales"]:
                        for s in cfg["seeds"]:
                            lr, bs = b.get("lr", o["lr"]), b.get("batch_size", 0)
                            policy = b.get("decay_policy", o["decay_policy"])
                            rid = run_id(b["stage"], b["family"], op, f, wd, scale, lr, bs, policy, s)
                            assert rid not in seen, rid
                            seen.add(rid)
                            specs.append(RunSpec(rid, b["stage"], b["family"], op, s, cfg["split_seed_offset"] + s,
                                                 s, f, wd, scale, lr, bs, policy, cfg["max_steps"]))
    return specs


def groups(cfg: dict) -> "OrderedDict[str, list[RunSpec]]":
    """Ensembles in execution order: block order, then fraction; runs sharing a group key train together."""
    out: OrderedDict[str, list[RunSpec]] = OrderedDict()
    for s in plan(cfg):
        name = f"{s.stage}__{s.family}__f{int(round(s.fraction * 100)):02d}"
        out.setdefault(name, []).append(s)
    for name, specs in out.items():
        assert len({s.group_key() for s in specs}) == 1, name
    return out


def engine_config(cfg: dict) -> EngineConfig:
    o, g = cfg["optimizer"], cfg["grokking"]
    return EngineConfig(experiment_id=cfg["experiment"], p=cfg["modulus"], log_every=cfg["log_every"],
                        checkpoint_every=cfg["checkpoint_every"], sustain=g["sustain"], threshold=g["threshold"],
                        post_grok_steps=g["post_grok_steps"], warmup_steps=o["warmup_steps"], betas=tuple(o["betas"]),
                        eps=o["eps"], top_k=cfg["fourier"]["top_k"], transformer=dict(cfg["transformer"]),
                        mlp=dict(cfg["mlp"]))
