"""Confirmatory and exploratory analysis of a session (definitions in PREREGISTRATION.md).

Reads results/<session>/logs/*.csv (one file per run), computes per-run events, norm and Fourier summaries, indicator
outcomes and the train-loss early-stopping baseline, then the preregistered tests H1-H3, the phase diagram, the
ablation comparisons, the MLP control and the runtime report. Writes CSV tables to results/<session>/tables/ and
returns a JSON-serialisable dict (saved as analysis.json by the CLI).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import early_warning as ew
from . import grokking, norm_diagnostics as nd
from .statistics import binom_greater, bootstrap_median, holm, spearman, wilcoxon_greater, wilson
from .survival import kaplan_meier, logrank

CELL = ["stage", "family", "operation", "training_fraction", "weight_decay", "initialization_scale", "learning_rate",
        "batch_size", "decay_policy"]


# ---------------------------------------------------------------------------------------------- per run
def early_stop_step(log: pd.DataFrame, patience: int, min_rel: float):
    steps, loss = log["step"].to_numpy(), log["train_loss"].to_numpy()
    best, last = loss[0], steps[0]
    for s, l in zip(steps[1:], loss[1:]):
        if l < best * (1 - min_rel):
            best, last = l, s
        elif s - last >= patience:
            return int(s)
    return None


def value_at(log: pd.DataFrame, col: str, step):
    if step is None:
        return None
    row = log.loc[log["step"] == step, col]
    return float(row.iloc[0]) if len(row) else None


def per_run(log: pd.DataFrame, cfg: dict) -> dict:
    r = {c: log[c].iloc[0] for c in ["run_id"] + CELL + ["seed", "split_seed", "initialization_seed"]}
    ev = grokking.events(log, cfg["grokking"]["threshold"], cfg["grokking"]["sustain"])
    r.update(ev)
    steps = log["step"].to_numpy()
    r.update(nd.summary(steps, log["parameter_l2_norm"].to_numpy(), ev["t_train99"]))
    r["weight_norm_onset"] = nd.decline_onset(steps, log["weight_l2_norm"].to_numpy(), ev["t_train99"])
    for col, short in (("fourier_embedding_top5", "s5"), ("fourier_unembedding_top5", "s5_unembed"),
                       ("fourier_embedding_entropy", "entropy")):
        r[f"{short}_initial"] = float(log[col].iloc[0])
        r[f"{short}_at_train99"] = value_at(log, col, ev["t_train99"])
        r[f"{short}_at_grok"] = value_at(log, col, ev["t_grok"])
        r[f"{short}_final"] = float(log[col].iloc[-1])
    # H2 per run
    on = r["norm_onset"]
    r["onset_before_test50_um"] = bool(on is not None and ev["t_test50_um"] is not None and on < ev["t_test50_um"])
    r["onset_before_test50"] = bool(on is not None and ev["t_test50"] is not None and on < ev["t_test50"])
    # indicators
    for k in ew.INDICATORS:
        t = ew.fire(log, k)
        s = ew.score(t, ev["t_grok"], ev["t_train99"])
        r[f"warn_{k}_step"], r[f"warn_{k}_outcome"] = t, s["outcome"]
        r[f"warn_{k}_lead"], r[f"warn_{k}_nlead"] = s["lead"], s["normalised_lead"]
    # train-loss early stopping baseline
    es = cfg["early_stopping_baseline"]
    st = early_stop_step(log, es["patience_steps"], es["min_relative_improvement"])
    r["es_stop_step"] = st
    r["es_test_accuracy"] = value_at(log, "test_accuracy", st)
    r["es_before_grok"] = bool(st is not None and (ev["t_grok"] is None or st < ev["t_grok"]))
    r["rows"] = int(len(log))
    r["elapsed_seconds_group"] = float(log["elapsed_seconds"].iloc[-1])
    # time scale used by H1: delay-scale time, a lower bound for censored runs
    r["h1_time"] = ev["delay_time"] if ev["delay_time"] is not None else ev["time"]
    return r


def load_runs(session: Path, cfg: dict) -> tuple[pd.DataFrame, dict]:
    rows, logs = [], {}
    for f in sorted((session / "logs").glob("*.csv")):
        log = pd.read_csv(f)
        logs[log["run_id"].iloc[0]] = log
        rows.append(per_run(log, cfg))
    return pd.DataFrame(rows), logs


# ---------------------------------------------------------------------------------------------- summaries
def none(v):
    if v is None:
        return None
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def cell_summary(g: pd.DataFrame, cfg: dict) -> dict:
    n, k = len(g), int(g["grokked"].sum())
    lo, hi = wilson(k, n)
    km = kaplan_meier(g["time"], g["event"])
    dt = g.dropna(subset=["delay_time"])
    kmd = kaplan_meier(dt["delay_time"], dt["event"]) if len(dt) else {"median": None}
    delays = g.loc[g["grokked"], "delay"].dropna()
    return {"n": n, "n_grokked": k, "p_grok": k / n if n else None, "p_grok_ci": [lo, hi],
            "censored_fraction": 1 - k / n if n else None,
            "km_median_time": km["median"], "km_median_delay": kmd["median"],
            "median_delay_grokked": float(delays.median()) if len(delays) else None,
            "delay_grokked_ci": list(bootstrap_median(delays.tolist(), cfg["stats"]["bootstrap"], cfg["stats"]["bootstrap_seed"])) if len(delays) else [None, None],
            "median_t_train99": none(g["t_train99"].median()), "median_t_test50_um": none(g["t_test50_um"].median()),
            "median_t_test99": none(g["t_test99"].median()),
            "median_final_test_accuracy": float(g["final_test_accuracy"].median()),
            "min_final_test_accuracy": float(g["final_test_accuracy"].min()),
            "n_transient": int((g["transient_crossing"] == True).sum()),  # noqa: E712
            "median_norm_peak": float(g["norm_peak"].median()), "median_norm_final": float(g["norm_final"].median()),
            "median_s5_final": float(g["s5_final"].median())}


def phase_diagram(runs: pd.DataFrame, cfg: dict) -> list[dict]:
    out = []
    for key, g in runs.groupby(CELL, sort=True):
        row = dict(zip(CELL, [none(k) for k in key]))
        row.update(cell_summary(g, cfg))
        out.append(row)
    return out


# ---------------------------------------------------------------------------------------------- hypotheses
def h1(runs: pd.DataFrame, cfg: dict) -> dict:
    b = runs[(runs.stage == "B_primary")]
    hi, lo = b[b.weight_decay == 1.0], b[b.weight_decay == 0.1]
    pairs = []
    for (f, s), r1 in hi.groupby(["training_fraction", "seed"]):
        r0 = lo[(lo.training_fraction == f) & (lo.seed == s)]
        if not len(r0):
            continue
        a, c = r1.iloc[0], r0.iloc[0]
        if (not a.grokked) and (not c.grokked):
            pairs.append({"f": f, "seed": int(s), "both_censored": True})
            continue
        pairs.append({"f": f, "seed": int(s), "both_censored": False, "time_wd1": float(a.h1_time),
                      "time_wd01": float(c.h1_time), "d": float(c.h1_time - a.h1_time),
                      "grok_wd1": bool(a.grokked), "grok_wd01": bool(c.grokked)})
    used = [p for p in pairs if not p["both_censored"]]
    w = wilcoxon_greater([p["d"] for p in used])
    g1, g0 = int(hi.grokked.sum()), int(lo.grokked.sum())
    med = w["median"]
    if med is not None and (med <= 0 or g1 < g0):
        verdict = "refuted"
    elif w["p"] is not None and w["p"] < cfg["stats"]["alpha"] and g1 >= g0:
        verdict = "supported"
    else:
        verdict = "inconclusive"
    return {"statement": "Increasing AdamW weight decay from 0.1 to 1.0 shortens the grokking delay (addition)",
            "refutation": "median paired difference <= 0, or fewer runs grok at 1.0 than at 0.1",
            "pairs": pairs, "n_pairs_used": len(used), "wilcoxon": w, "grokked_wd1": g1, "grokked_wd01": g0,
            "n_wd1": int(len(hi)), "n_wd01": int(len(lo)), "verdict": verdict}


def h2(runs: pd.DataFrame, cfg: dict) -> dict:
    b = runs[(runs.stage == "B_primary") & (runs.weight_decay > 0) & (runs.grokked)]
    res = {}
    for name, col in (("unmirrored", "onset_before_test50_um"), ("raw", "onset_before_test50")):
        k, n = int(b[col].sum()), int(len(b))
        p = binom_greater(k, n)
        if n and k / n > 0.5 and p < cfg["stats"]["alpha"]:
            v = "supported"
        elif n == 0:
            v = "inconclusive"
        elif k / n <= 0.5:
            v = "refuted"
        else:
            v = "inconclusive"
        lead = (b["t_test50_um" if name == "unmirrored" else "t_test50"] - b["norm_onset"]).dropna()
        res[name] = {"precedes": k, "eligible": n, "share": k / n if n else None, "binomial_p": p, "verdict": v,
                     "no_onset": int(b["norm_onset"].isna().sum()),
                     "median_onset_minus_train99": none((b["norm_onset"] - b["t_train99"]).median()),
                     "median_test50_minus_onset": none(lead.median()) if len(lead) else None}
    return {"statement": "Total parameter norm begins to fall before test accuracy (unmirrored pairs) exceeds 50%",
            "refutation": "the onset precedes in half or fewer of the eligible runs",
            **res, "verdict": res["unmirrored"]["verdict"]}


def indicator_eval(runs: pd.DataFrame) -> dict:
    out = {}
    for k in ew.INDICATORS:
        rows = [{"outcome": r[f"warn_{k}_outcome"], "lead": none(r[f"warn_{k}_lead"]),
                 "normalised_lead": none(r[f"warn_{k}_nlead"]), "fired": r[f"warn_{k}_step"] is not None
                 and not (isinstance(r[f"warn_{k}_step"], float) and np.isnan(r[f"warn_{k}_step"]))}
                for _, r in runs.iterrows()]
        out[k] = ew.metrics(rows)
        out[k]["mean_normalised_lead"] = none(pd.Series([x["normalised_lead"] for x in rows if x["outcome"] == "TP"],
                                                        dtype=float).mean())
    return out


def h3(runs: pd.DataFrame, cfg: dict) -> dict:
    ev = runs[runs.stage.isin(["B_primary", "C_operations"])]
    ind = indicator_eval(ev)
    cands = ["norm", "fourier", "combined"]
    useful = [k for k in cands if ind[k]["useful"]]
    bad = all((ind[k]["median_normalised_lead"] is None or ind[k]["median_normalised_lead"] <= 0)
              or (ind[k]["false_positive_rate"] is not None and ind[k]["false_positive_rate"] > 0.30) for k in cands)
    verdict = "supported" if useful else ("refuted" if bad else "inconclusive")
    by_op = {op: indicator_eval(ev[ev.operation == op]) for op in sorted(ev.operation.unique())}
    by_wd = {str(w): indicator_eval(ev[ev.weight_decay == w]) for w in sorted(ev.weight_decay.unique())}
    return {"statement": "A norm, Fourier or combined alarm gives median normalised lead >= 0.10 with false-positive "
                         "rate <= 0.20", "refutation": "none useful, and each has median normalised lead <= 0 or "
                         "false-positive rate > 0.30", "n_runs": int(len(ev)), "indicators": ind, "useful": useful,
            "by_operation": by_op, "by_weight_decay": by_wd, "verdict": verdict}


# ---------------------------------------------------------------------------------------------- exploratory
def logrank_family(runs: pd.DataFrame) -> dict:
    tests, ps = {}, {}
    prim = runs[runs.stage.isin(["B_primary", "C_operations"])]
    for (op, f), g in prim.groupby(["operation", "training_fraction"]):
        levels = sorted(g.weight_decay.unique())
        r = logrank([(g[g.weight_decay == w]["time"], g[g.weight_decay == w]["event"]) for w in levels])
        name = f"{op}_f{f:g}"
        tests[name] = {**r, "levels": [float(x) for x in levels]}
        ps[name] = r["p"]
    adj = holm(ps)
    for k in tests:
        tests[k]["p_holm"] = adj[k]
    return tests


def spearman_family(runs: pd.DataFrame) -> dict:
    out = {}
    prim = runs[runs.stage.isin(["B_primary", "C_operations"])]
    for op, g in prim.groupby("operation"):
        out[op] = {"all_levels": spearman(g.weight_decay, g.h1_time),
                   "decay_only": spearman(g[g.weight_decay > 0].weight_decay, g[g.weight_decay > 0].h1_time)}
        out[op]["fraction_vs_time"] = spearman(g[g.weight_decay > 0].training_fraction, g[g.weight_decay > 0].time)
    return out


def ablation(runs: pd.DataFrame, stage: str, cfg: dict) -> dict:
    ref = runs[(runs.stage == "B_primary") & (runs.training_fraction == 0.3) & (runs.weight_decay > 0)]
    ab = runs[runs.stage == stage]
    out, ps = {}, {}
    for keyvals, g in ab.groupby(["weight_decay", "initialization_scale"]):
        wd, sc = keyvals
        r = ref[ref.weight_decay == wd]
        pairs = []
        for _, x in g.iterrows():
            y = r[r.seed == x.seed]
            if len(y) and (x.grokked or y.iloc[0].grokked):
                pairs.append(float(x.h1_time - y.iloc[0].h1_time))
        name = f"wd{wd:g}" + (f"_init{sc:g}" if stage == "D_init" else "")
        from scipy import stats as st
        p = float(st.wilcoxon(pairs).pvalue) if len([d for d in pairs if d != 0]) >= 1 and len(pairs) >= 2 else None
        out[name] = {"ablation": cell_summary(g, cfg), "reference": cell_summary(r, cfg),
                     "paired_time_differences": pairs, "median_difference": float(np.median(pairs)) if pairs else None,
                     "wilcoxon_two_sided_p": p}
        ps[name] = p
    adj = holm(ps)
    for k in out:
        out[k]["p_holm"] = adj[k]
    return out


def runtime(session: Path) -> dict:
    out = {}
    for f in sorted((session / "groups").glob("*.json")):
        g = json.loads(f.read_text(encoding="utf-8"))
        out[g["group"]] = {"elapsed_seconds": g["elapsed_seconds"], "peak_memory_mb": g["peak_memory_mb"],
                           "runs": len(g["runs"]), "parameters_per_model": g["model"]["parameters"],
                           "reasons": pd.Series([v["reason"] for v in g["runs"].values()]).value_counts().to_dict(),
                           "updates": int(sum(v["stopped_at"] for v in g["runs"].values()))}
    return out


def sanity(runs: pd.DataFrame) -> dict:
    ref = runs[(runs.stage == "B_primary") & (runs.operation == "add") & (runs.training_fraction == 0.3)
               & (runs.weight_decay == 1.0)]
    wd0 = runs[(runs.stage == "B_primary") & (runs.weight_decay == 0.0)]
    ok_ref = int(ref.grokked.sum()) >= 3
    ok_mem = bool(wd0["t_train99"].notna().all()) if len(wd0) else False
    return {"reference_grokked": int(ref.grokked.sum()), "reference_n": int(len(ref)),
            "wd0_all_memorise": ok_mem, "pipeline_valid": bool(ok_ref and ok_mem)}


def analyse(session: Path, cfg: dict) -> dict:
    runs, logs = load_runs(session, cfg)
    tables = session / "tables"
    tables.mkdir(exist_ok=True)
    runs.to_csv(tables / "results_per_run.csv", index=False)
    ev_cols = ["run_id"] + CELL + ["seed", "t_train99", "t_test50", "t_test50_um", "t_test99", "t_grok", "delay",
                                   "transient_crossing", "grokked", "censored", "last_step", "time", "event",
                                   "final_train_accuracy", "final_test_accuracy", "max_test_accuracy"]
    runs[ev_cols].to_csv(tables / "grokking_events.csv", index=False)
    runs.loc[runs.censored, ev_cols].to_csv(tables / "censored_runs.csv", index=False)
    runs[["run_id"] + CELL + ["seed", "norm_initial", "norm_peak", "norm_peak_step", "norm_at_train99", "norm_final",
                              "norm_relative_change", "norm_onset", "weight_norm_onset", "t_train99", "t_test50_um",
                              "onset_before_test50_um", "onset_before_test50"]].to_csv(tables / "norm_diagnostics.csv", index=False)
    runs[["run_id"] + CELL + ["seed"] + [c for c in runs.columns if c.startswith(("s5", "entropy"))]].to_csv(
        tables / "fourier_diagnostics.csv", index=False)
    runs[["run_id"] + CELL + ["seed", "t_train99", "t_grok"] + [c for c in runs.columns if c.startswith("warn_")]].to_csv(
        tables / "early_warning_results.csv", index=False)
    pdg = phase_diagram(runs, cfg)
    pd.DataFrame(pdg).to_csv(tables / "phase_diagram.csv", index=False)
    res = {"sanity": sanity(runs), "n_runs": int(len(runs)),
           "runs_by_stage": runs.stage.value_counts().to_dict()}
    res["hypotheses"] = {"H1": h1(runs, cfg), "H2": h2(runs, cfg), "H3": h3(runs, cfg)}
    if not res["sanity"]["pipeline_valid"]:
        for h in res["hypotheses"].values():
            h["verdict_if_valid"] = h["verdict"]
            h["verdict"] = "inconclusive"
    res["phase_diagram"] = pdg
    res["logrank"] = logrank_family(runs)
    res["spearman"] = spearman_family(runs)
    res["ablations"] = {s: ablation(runs, s, cfg) for s in ("D_init", "E_minibatch", "F_lr", "G_policy")
                        if (runs.stage == s).any()}
    for s, name in (("D_init", "initialization_ablation"), ("E_minibatch", "batch_regime_ablation")):
        if s in res["ablations"]:
            pd.DataFrame([{"comparison": k, **{f"ab_{a}": b for a, b in v["ablation"].items() if not isinstance(b, list)},
                           **{f"ref_{a}": b for a, b in v["reference"].items() if not isinstance(b, list)},
                           "median_difference": v["median_difference"], "p_holm": v["p_holm"]}
                          for k, v in res["ablations"][s].items()]).to_csv(tables / f"{name}.csv", index=False)
    ops = runs[runs.stage.isin(["B_primary", "C_operations"]) & (runs.weight_decay > 0)]
    pd.DataFrame([{"operation": op, "training_fraction": f, "weight_decay": w, **{k: v for k, v in cell_summary(g, cfg).items() if not isinstance(v, list)}}
                  for (op, f, w), g in ops.groupby(["operation", "training_fraction", "weight_decay"])]).to_csv(
        tables / "operation_ablation.csv", index=False)
    res["mlp"] = [r for r in pdg if r["family"] == "mlp"]
    res["mlp_indicators"] = indicator_eval(runs[runs.family == "mlp"]) if (runs.family == "mlp").any() else None
    res["ablation_indicators"] = {s: indicator_eval(runs[runs.stage == s]) for s in ("D_init", "E_minibatch", "F_lr", "G_policy")
                                  if (runs.stage == s).any()}
    es = runs[runs.family == "transformer"]
    gk = es[es.grokked]
    res["early_stopping"] = {"n_transformer_runs": int(len(es)), "n_grokking": int(len(gk)),
                             "stopped_before_grokking": int(gk.es_before_grok.sum()),
                             "share_stopped_before_grokking": float(gk.es_before_grok.mean()) if len(gk) else None,
                             "median_test_accuracy_at_stop_grokking_runs": none(gk.es_test_accuracy.median()),
                             "median_final_test_accuracy_grokking_runs": none(gk.final_test_accuracy.median()),
                             "never_stopped": int(es.es_stop_step.isna().sum())}
    res["runtime"] = runtime(session)
    pd.DataFrame([{"group": k, **{a: b for a, b in v.items() if a != "reasons"}, "reasons": json.dumps(v["reasons"])}
                  for k, v in res["runtime"].items()]).to_csv(tables / "runtime_report.csv", index=False)
    manifest = runs[["run_id"] + CELL + ["seed", "split_seed", "initialization_seed", "rows", "last_step"]]
    manifest.to_csv(tables / "run_manifest.csv", index=False)
    return json.loads(json.dumps(res, default=none))
