"""Exploratory analyses designed after the confirmatory results were seen (not preregistered).

They read only results/<session>/tables/results_per_run.csv and the per-run logs, and write posthoc.json:

  A. decay_clock   Is the time to grokking set by the decoupled-decay time constant 1/(eta * lambda)?
                   Per cell, the Kaplan-Meier median step times eta*lambda (the median in units of the time constant),
                   and a log-log fit of t_grok on eta*lambda over the runs that grokked.
  B. timing        Does an alarm's firing step carry information about *when* a run groks? Spearman correlation
                   between the alarm's delay after t_train and the grokking delay, among runs that grokked.
  C. censored      Where the censored runs of the warning evaluation stood at the end of the budget: final and maximum
                   test accuracy, unmirrored accuracy and Fourier concentration.
  D. no_decay      How far runs without weight decay generalise without meeting the grokking criterion, where the
                   alarms fire in them, and how fast the runs were that the alarms missed.

usage: python -m grokwatch.posthoc ../results/gpu-session-1
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .survival import kaplan_meier


def _km_median(g: pd.DataFrame):
    t = np.where(g.grokked.astype(bool), g.t_grok, g.last_step).astype(float)
    km = kaplan_meier(t, g.grokked.astype(bool).to_numpy())
    return km["median"] if isinstance(km, dict) else km.median


def decay_clock(runs: pd.DataFrame) -> dict:
    tr = runs[(runs.family == "transformer") & (runs.weight_decay > 0) & (runs.initialization_scale == 1.0)
              & (runs.batch_size.isna() | (runs.batch_size <= 0)) & (runs.decay_policy == "all")]
    cells = []
    for (st, op, f, wd, lr), g in tr.groupby(["stage", "operation", "training_fraction", "weight_decay", "learning_rate"]):
        med = _km_median(g)
        cells.append({"stage": st, "operation": op, "training_fraction": f, "weight_decay": wd, "learning_rate": lr,
                      "eta_lambda": lr * wd, "time_constant": 1.0 / (lr * wd), "n": len(g),
                      "n_grokked": int(g.grokked.sum()), "km_median": med,
                      "km_median_in_time_constants": None if med is None or pd.isna(med) else float(med * lr * wd)})
    fits = {}
    for (op, f), g in tr[tr.grokked.astype(bool)].groupby(["operation", "training_fraction"]):
        x, y = np.log10(g.learning_rate * g.weight_decay), np.log10(g.t_grok)
        if x.nunique() >= 2:
            r = stats.linregress(x, y)
            fits[f"{op}-f{int(round(f * 100))}"] = {"slope": r.slope, "slope_se": r.stderr, "r2": r.rvalue ** 2,
                                                   "n": int(len(g))}
    # the learning-rate ablation is the only place where eta varies: does eta*lambda, not lambda, predict it?
    add30 = tr[(tr.operation == "add") & (tr.training_fraction == 0.3)]
    lr_check = []
    for _, c in pd.DataFrame(cells).query("operation == 'add' and training_fraction == 0.3").iterrows():
        lr_check.append({k: c[k] for k in ("stage", "weight_decay", "learning_rate", "eta_lambda", "n_grokked", "km_median",
                                           "km_median_in_time_constants")})
    return {"cells": cells, "loglog_fits": fits, "addition_f30_with_lr_ablation": lr_check,
            "n_runs": int(len(tr)), "n_add30": int(len(add30))}


def timing(runs: pd.DataFrame) -> dict:
    ev = runs[runs.stage.isin(["B_primary", "C_operations"]) & (runs.weight_decay > 0) & runs.grokked.astype(bool)]
    out = {}
    for k in ("saturation", "norm", "fourier", "combined"):
        g = ev[ev[f"warn_{k}_step"].notna()]
        fire = g[f"warn_{k}_step"] - g.t_train99
        delay = g.t_grok - g.t_train99
        rho = stats.spearmanr(fire, delay) if fire.nunique() > 1 else None
        # A rank correlation can come from the weight-decay groups alone; the log-log slope says how much the firing
        # step moves per unit of delay, and the within-decay correlations remove the group effect.
        pos = (fire > 0) & (delay > 0)
        fit = stats.linregress(np.log10(delay[pos]), np.log10(fire[pos])) if fire[pos].nunique() > 1 else None
        within = {}
        for wd, h in g.groupby("weight_decay"):
            fw, dw = h[f"warn_{k}_step"] - h.t_train99, h.t_grok - h.t_train99
            if fw.nunique() > 1 and len(h) >= 5:
                rw = stats.spearmanr(fw, dw)
                within[f"{wd:g}"] = {"rho": float(rw.statistic), "p": float(rw.pvalue), "n": int(len(h))}
        out[k] = {"n": int(len(g)), "median_fire_after_train": float(fire.median()),
                  "fire_range": [float(fire.min()), float(fire.max())],
                  "loglog_slope": None if fit is None else float(fit.slope),
                  "loglog_slope_se": None if fit is None else float(fit.stderr),
                  "within_weight_decay": within,
                  "iqr_fire_after_train": [float(fire.quantile(0.25)), float(fire.quantile(0.75))],
                  "spearman_rho": None if rho is None else float(rho.statistic),
                  "spearman_p": None if rho is None else float(rho.pvalue),
                  "median_fire_fraction_of_delay": float((fire / delay).median())}
    d = ev.t_grok - ev.t_train99
    out["delay_range"] = [float(d.min()), float(d.max())]
    out["n_grokked"] = int(len(ev))
    return out


def censored(runs: pd.DataFrame) -> dict:
    ev = runs[runs.stage.isin(["B_primary", "C_operations"]) & (runs.weight_decay > 0) & ~runs.grokked.astype(bool)]
    rows = []
    for _, r in ev.iterrows():
        rows.append({"run_id": r.run_id, "operation": r.operation, "training_fraction": r.training_fraction,
                     "weight_decay": r.weight_decay, "final_test_accuracy": r.final_test_accuracy,
                     "max_test_accuracy": r.max_test_accuracy, "s5_final": r.s5_final,
                     "norm_alarm": r.warn_norm_outcome == "FP", "fourier_alarm": r.warn_fourier_outcome == "FP"})
    df = pd.DataFrame(rows)
    if not len(df):
        return {"n": 0, "runs": []}
    return {"n": int(len(df)), "by_operation": df.operation.value_counts().to_dict(),
            "median_final_test_accuracy": float(df.final_test_accuracy.median()),
            "n_final_test_above_50": int((df.final_test_accuracy >= 0.5).sum()),
            "n_max_test_above_90": int((df.max_test_accuracy >= 0.9).sum()),
            "median_s5_final": float(df.s5_final.median()), "runs": rows}


def no_decay(runs: pd.DataFrame) -> dict:
    """Runs without weight decay never meet the sustained-grokking criterion; how far do they generalise anyway, and
    where do the alarms fire in them? Also: how fast were the runs that the alarms missed?"""
    out = {}
    for (fam, f), g in runs[runs.weight_decay == 0].groupby(["family", "training_fraction"]):
        out[f"{fam}-f{int(round(f * 100))}"] = {
            "n": int(len(g)), "median_final_test_accuracy": float(g.final_test_accuracy.median()),
            "min_max_test_accuracy": float(g.max_test_accuracy.min()), "max_max_test_accuracy": float(g.max_test_accuracy.max()),
            "median_s5_final": float(g.s5_final.median()) if g.s5_final.notna().any() else None,
            "norm_alarm": int((g.warn_norm_outcome == "FP").sum()), "fourier_alarm": int((g.warn_fourier_outcome == "FP").sum())}
    ev = runs[runs.stage.isin(["B_primary", "C_operations"])]
    fn = {}
    for k in ("norm", "fourier", "combined"):
        h = ev[ev[f"warn_{k}_outcome"] == "FN"]
        fn[k] = {"n": int(len(h)), "max_delay": float((h.t_grok - h.t_train99).max()) if len(h) else None}
    cz = ev[~ev.grokked.astype(bool)]
    fp = {k: {"no_decay": int(((cz[f"warn_{k}_outcome"] == "FP") & (cz.weight_decay == 0)).sum()),
              "with_decay": int(((cz[f"warn_{k}_outcome"] == "FP") & (cz.weight_decay > 0)).sum()),
              "n_no_decay": int((cz.weight_decay == 0).sum()), "n_with_decay": int((cz.weight_decay > 0).sum())}
          for k in ("norm", "fourier", "combined")}
    return {"by_fraction": out, "false_negatives": fn, "false_positives": fp}


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    session = Path(argv[0]) if argv else Path(__file__).resolve().parents[2] / "results" / "gpu-session-1"
    runs = pd.read_csv(session / "tables" / "results_per_run.csv")
    res = {"note": "exploratory, designed after the confirmatory results; not preregistered",
           "decay_clock": decay_clock(runs), "timing": timing(runs), "censored": censored(runs),
           "no_decay": no_decay(runs)}
    (session / "posthoc.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    t = res["timing"]
    print(json.dumps({k: {x: t[k][x] for x in ("median_fire_after_train", "fire_range", "spearman_rho", "loglog_slope",
                                               "loglog_slope_se", "within_weight_decay")}
                      for k in ("norm", "fourier")}, indent=1))
    print(json.dumps(res["decay_clock"]["loglog_fits"], indent=1, default=float))
    print(json.dumps({k: v for k, v in res["censored"].items() if k != "runs"}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
