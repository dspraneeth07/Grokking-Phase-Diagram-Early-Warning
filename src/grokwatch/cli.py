"""Command line.

    python -m grokwatch.cli audit                                   # generate the tables, check them, write splits
    python -m grokwatch.cli hash                                    # preregistration hash
    python -m grokwatch.cli plan                                    # list the run groups
    python -m grokwatch.cli run      --config ../config.yaml --out ../results/gpu-session-1
    python -m grokwatch.cli analyse  --config ../config.yaml --out ../results/gpu-session-1
    python -m grokwatch.cli figures  --config ../config.yaml --out ../results/gpu-session-1

`run` trains every group in order, resuming any group from its checkpoint and skipping finished groups, so an
interrupted session continues with the same run identities. A full-mode run refuses to start unless the
preregistration hash in metadata.yaml matches PREREGISTRATION.md and config.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import yaml

from ._paths import EXPERIMENT, RESULTS


def lf(p: Path) -> str:
    return p.read_text(encoding="utf-8").replace("\r\n", "\n")


def prereg_hash(config: Path = EXPERIMENT / "config.yaml") -> str:
    block = lf(EXPERIMENT / "PREREGISTRATION.md").split("<!-- FROZEN:BEGIN -->")[1].split("<!-- FROZEN:END -->")[0]
    return hashlib.sha256((block + "\n---\n" + lf(config)).encode("utf-8")).hexdigest()


def write_splits(cfg: dict, out: Path):
    from . import splits

    p, rows = cfg["modulus"], {}
    for f in sorted({f for b in cfg["blocks"] for f in b["fractions"]}):
        for s in cfg["seeds"]:
            ss = cfg["split_seed_offset"] + s
            tr, te = splits.split(p, f, ss)
            rows[f"f{int(round(f * 100)):02d}-split{ss}"] = {"fraction": f, "split_seed": ss, "n_train": len(tr),
                                                             "n_test": len(te), "sha256": splits.sha256(p, tr),
                                                             "train_mask_hex": splits.encode(p, tr)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "splits.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="grokwatch")
    ap.add_argument("command", choices=["audit", "hash", "plan", "run", "analyse", "figures"])
    ap.add_argument("--config", default=str(EXPERIMENT / "config.yaml"))
    ap.add_argument("--out", default=str(RESULTS / "gpu-session-1"))
    ap.add_argument("--only", default=None, help="run only groups whose name contains this text")
    ap.add_argument("--groups", default=None, help="comma-separated exact group names to train, in this order")
    a = ap.parse_args(argv)
    cfg_path, out = Path(a.config), Path(a.out)
    if a.command == "hash":
        print(prereg_hash(cfg_path))
        return 0
    cfg = yaml.safe_load(lf(cfg_path))
    if a.command == "audit":
        from . import data

        rep = data.audit(cfg["modulus"])
        (RESULTS / "data_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        write_splits(cfg, RESULTS)
        print(json.dumps(rep, indent=1))
        return 0
    if a.command == "plan":
        from .config import groups

        g = groups(cfg)
        for name, specs in g.items():
            print(f"{name:40s} {len(specs):3d} runs")
        print("total", sum(len(v) for v in g.values()))
        return 0
    if a.command == "run":
        if cfg["mode"] == "full":
            meta = yaml.safe_load(lf(EXPERIMENT / "metadata.yaml"))
            if meta["preregistration"]["sha256"] != prereg_hash(cfg_path):
                sys.exit("refusing to run: the preregistration hash in metadata.yaml does not match PREREGISTRATION.md + config.yaml")
        from . import provenance
        from .config import engine_config, groups
        from .training import train_group

        provenance.configure_torch(deterministic=True)
        unthrottled = provenance.no_power_throttling()
        dev = provenance.device(cfg["device"])
        out.mkdir(parents=True, exist_ok=True)
        plan = groups(cfg)
        chosen = [g for g in a.groups.split(",") if g] if a.groups else [n for n in plan if not a.only or a.only in n]
        unknown = [g for g in chosen if g not in plan]
        if unknown:
            sys.exit(f"unknown groups: {unknown}")
        # Several worker processes may train disjoint groups at once (each group is independent and deterministic);
        # each worker records its own segment, and session.json keeps the shared settings.
        session = out / "session.json"
        if not session.exists():
            session.write_text(json.dumps({"segments": []}, indent=2), encoding="utf-8")
        info = json.loads(session.read_text(encoding="utf-8"))
        info.update({"config": cfg_path.name, "config_sha256": hashlib.sha256(lf(cfg_path).encode()).hexdigest(),
                     "preregistration_sha256": prereg_hash(cfg_path) if cfg["mode"] == "full" else None,
                     "environment": provenance.environment(dev), "git_commit": provenance.git_commit(EXPERIMENT)})
        session.write_text(json.dumps(info, indent=2), encoding="utf-8")
        seg_dir = out / "segments"
        seg_dir.mkdir(exist_ok=True)
        seg = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "groups": chosen,
               "power_throttling_disabled": unthrottled, "pid": __import__("os").getpid()}
        seg_path = seg_dir / f"{seg['started_utc'].replace(':', '')}-{seg['pid']}.json"
        seg_path.write_text(json.dumps(seg, indent=2), encoding="utf-8")
        write_splits(cfg, out)
        ec = engine_config(cfg)
        for name in chosen:
            t = time.perf_counter()
            res = train_group(name, plan[name], ec, out, dev)
            print(f"{name}: {res} ({time.perf_counter() - t:.0f} s)", flush=True)
        seg["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        seg_path.write_text(json.dumps(seg, indent=2), encoding="utf-8")
        return 0
    if a.command == "analyse":
        from .analysis import analyse

        res = analyse(out, cfg)
        (out / "analysis.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
        print(json.dumps({h: res["hypotheses"][h]["verdict"] for h in res["hypotheses"]}, indent=1))
        return 0
    if a.command == "figures":
        from .plots import make_all

        make_all(out, cfg)
        return 0


if __name__ == "__main__":
    sys.exit(main())
