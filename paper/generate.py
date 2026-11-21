"""Write the paper's numbers (values.tex), tables (tables/*.tex) and figures (figures/) from the saved session.

Reads ../results/gpu-session-1/{analysis.json, session.json, tables/*.csv, figures/*}, ../results/data_audit.json and
../config.yaml. Nothing in the paper's results is typed by hand.

usage: python generate.py [session_dir]
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SESSION = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP / "results" / "gpu-session-1"
BS = chr(92)
WORD = {0: "Zero", 1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine",
        10: "Ten"}
OPS = {"add": "Add", "sub": "Sub", "mul": "Mul"}
OPNAME = {"add": "addition", "sub": "subtraction", "mul": "multiplication"}
FR = {0.3: "Thirty", 0.5: "Fifty", 0.7: "Seventy"}
WD = {0.0: "Zero", 0.1: "Tenth", 0.3: "ThreeTenths", 1.0: "One"}

values: dict[str, str] = {}


def V(name: str, value):
    assert name.isalpha(), name
    values[name] = str(value)


MINUS = BS + "ensuremath{-}"   # a true minus sign in text and in math mode


def steps(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    return f"{int(round(float(x))):,}".replace(",", "{,}").replace("-", MINUS)


def num(x, d=2) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    return f"{float(x):.{d}f}".replace("-", MINUS)


def pct(x, d=0) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    return f"{100 * float(x):.{d}f}"


def pval(p) -> str:
    if p is None:
        return "n/a"
    if p < 1e-4:
        return "<10^{-4}"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.4f}"


def table(name: str, caption: str, label: str, colspec: str, header: str, rows: list[str], note: str = "",
          wide: bool = False, size: str = "small"):
    env = "table*" if wide else "table"
    body = [f"{BS}begin{{{env}}}[t]", f"{BS}centering", f"{BS}{size}", f"{BS}caption{{{caption}}}",
            f"{BS}label{{{label}}}", f"{BS}begin{{tabular}}{{{colspec}}}", f"{BS}toprule", header + f" {BS}{BS}",
            f"{BS}midrule"]
    body += [r + f" {BS}{BS}" if not r.startswith(BS) else r for r in rows]
    body += [f"{BS}bottomrule", f"{BS}end{{tabular}}"]
    if note:
        body.append(f"{BS}par{BS}smallskip{{{BS}footnotesize {note}}}")
    body.append(f"{BS}end{{{env}}}")
    (HERE / "tables" / f"{name}.tex").write_text("\n".join(body) + "\n", encoding="utf-8")


def main():
    cfg = yaml.safe_load((EXP / "config.yaml").read_text(encoding="utf-8"))
    res = json.loads((SESSION / "analysis.json").read_text(encoding="utf-8"))
    ses = json.loads((SESSION / "session.json").read_text(encoding="utf-8"))
    runs = pd.read_csv(SESSION / "tables" / "results_per_run.csv")
    meta = yaml.safe_load((EXP / "metadata.yaml").read_text(encoding="utf-8"))
    (HERE / "tables").mkdir(exist_ok=True)
    (HERE / "figures").mkdir(exist_ok=True)

    # ------------------------------------------------------------------ counts, environment
    V("VNRuns", len(runs))
    V("VNTransformer", int((runs.family == "transformer").sum()))
    V("VNMLP", int((runs.family == "mlp").sum()))
    V("VNGrokked", int(runs.grokked.sum()))
    V("VNCensored", int((~runs.grokked).sum()))
    V("VPreregHash", meta["preregistration"]["sha256"])
    V("VPreregShort", meta["preregistration"]["sha256"][:8])
    env = ses["environment"]
    V("VGPU", env.get("gpu", "CPU").replace("NVIDIA GeForce ", ""))
    V("VTorch", env["torch"].split("+")[0])
    V("VPython", env["python"])
    V("VCUDA", env.get("cuda") or "n/a")
    rt = res["runtime"]
    total_s = sum(v["elapsed_seconds"] for v in rt.values())
    V("VGPUHours", num(total_s / 3600, 1))
    V("VPeakMemGB", num(max([(v["peak_memory_mb"] or 0) for v in rt.values()] or [0]) / 1024, 1))
    V("VTotalUpdates", steps(sum(v["updates"] for v in rt.values())))
    V("VMaxSteps", steps(cfg["max_steps"]))

    # ------------------------------------------------------------------ sanity and reference cell
    s = res["sanity"]
    V("VRefGrokked", s["reference_grokked"])
    pdg = pd.DataFrame(res["phase_diagram"])
    tf = pdg[pdg.family == "transformer"]

    def cell(stage, op, f, wd, **kw):
        g = tf[(tf.stage == stage) & (tf.operation == op) & (tf.training_fraction == f) & (tf.weight_decay == wd)]
        for k, v in kw.items():
            g = g[g[k] == v]
        return g.iloc[0] if len(g) else None

    ref = cell("B_primary", "add", 0.3, 1.0)
    V("VRefKMMedian", steps(ref.km_median_time))
    V("VRefMedianDelay", steps(ref.median_delay_grokked))
    V("VRefTrain", steps(ref.median_t_train99))

    # per-cell macros for the primary and operation blocks: grok count and KM median
    for _, r in tf[tf.stage.isin(["B_primary", "C_operations"])].iterrows():
        key = f"{OPS[r.operation]}{FR[r.training_fraction]}{WD[r.weight_decay]}"
        V(f"VK{key}", int(r.n_grokked))
        V(f"VKM{key}", steps(r.km_median_time) if pd.notna(r.km_median_time) else "not reached")
        V(f"VDelay{key}", steps(r.median_delay_grokked))

    # ------------------------------------------------------------------ H1
    h1 = res["hypotheses"]["H1"]
    V("VHOneVerdict", h1["verdict"])
    V("VHOnePairs", h1["n_pairs_used"])
    V("VHOneMedianD", steps(h1["wilcoxon"]["median"]))
    V("VHOneP", pval(h1["wilcoxon"]["p"]))
    V("VHOneGrokOne", h1["grokked_wd1"])
    V("VHOneGrokTenth", h1["grokked_wd01"])
    V("VHOneN", h1["n_wd1"])
    V("VHOneBothCensored", sum(1 for p in h1["pairs"] if p["both_censored"]))

    # ------------------------------------------------------------------ H2
    h2 = res["hypotheses"]["H2"]
    for name, tag in (("unmirrored", "Um"), ("raw", "Raw")):
        d = h2[name]
        V(f"VHTwo{tag}Precedes", d["precedes"])
        V(f"VHTwo{tag}Eligible", d["eligible"])
        V(f"VHTwo{tag}Share", pct(d["share"]))
        V(f"VHTwo{tag}P", pval(d["binomial_p"]))
        V(f"VHTwo{tag}Verdict", d["verdict"])
        V(f"VHTwo{tag}NoOnset", d["no_onset"])
        V(f"VHTwo{tag}OnsetAfterTrain", steps(d["median_onset_minus_train99"]))
        V(f"VHTwo{tag}Gap", steps(d["median_test50_minus_onset"]))
    V("VHTwoVerdict", h2["verdict"])

    # ------------------------------------------------------------------ H3
    h3 = res["hypotheses"]["H3"]
    V("VHThreeVerdict", h3["verdict"])
    V("VHThreeRuns", h3["n_runs"])
    ind = h3["indicators"]
    V("VHThreeGrokking", ind["norm"]["n_grokking"])
    V("VHThreeCensored", ind["norm"]["n_censored"])
    for k, tag in (("saturation", "Sat"), ("norm", "Norm"), ("fourier", "Fourier"), ("combined", "Comb")):
        m = ind[k]
        V(f"VW{tag}Recall", pct(m["recall"]))
        V(f"VW{tag}FPR", pct(m["false_positive_rate"]))
        V(f"VW{tag}Precision", pct(m["precision"]))
        V(f"VW{tag}Lead", steps(m["median_lead"]))
        V(f"VW{tag}NLead", num(m["median_normalised_lead"]))
        V(f"VW{tag}TP", m["TP"]); V(f"VW{tag}FP", m["FP"]); V(f"VW{tag}TN", m["TN"]); V(f"VW{tag}FN", m["FN"])
        V(f"VW{tag}Useful", "yes" if m["useful"] else "no")

    # ------------------------------------------------------------------ secondary
    sp = res["spearman"]
    for op in ("add", "sub", "mul"):
        if op in sp:
            V(f"VRho{OPS[op]}", num(sp[op]["decay_only"]["rho"]))
            V(f"VRhoP{OPS[op]}", pval(sp[op]["decay_only"]["p"]))
            V(f"VRhoN{OPS[op]}", sp[op]["decay_only"]["n"])
    lr = res["logrank"]
    V("VLogrankSig", sum(1 for v in lr.values() if v["p_holm"] is not None and v["p_holm"] < 0.05))
    V("VLogrankN", len(lr))
    lr_abl = res["ablations"].get("F_lr", {})
    for k, v in lr_abl.items():
        if v["ablation"]["km_median_time"]:
            V("VLrKM" + WD[float(k.replace("wd", "").split("_")[0])], steps(v["ablation"]["km_median_time"]))
    es = res["early_stopping"]
    V("VESStopped", es["stopped_before_grokking"])
    V("VESGrokking", es["n_grokking"])
    V("VESShare", pct(es["share_stopped_before_grokking"]))
    V("VESTestAcc", pct(es["median_test_accuracy_at_stop_grokking_runs"], 1))
    V("VESFinalAcc", pct(es["median_final_test_accuracy_grokking_runs"], 1))
    tr = runs[runs.family == "transformer"]
    V("VTransient", int((tr.transient_crossing == True).sum()))  # noqa: E712
    V("VMedianTrain", steps(tr.t_train99.median()))
    V("VMaxTrain", steps(tr.t_train99.max()))

    # ------------------------------------------------------------------ tables
    grid_rows = []
    names = {"B_primary": "Primary", "C_operations": "Operations", "D_init": "Initialisation",
             "E_minibatch": "Minibatch", "F_lr": "Learning rate", "G_policy": "Decay policy", "H_mlp": "MLP control"}
    for b in cfg["blocks"]:
        n = len(b["operations"]) * len(b["fractions"]) * len(b["weight_decays"]) * len(b["init_scales"]) * len(cfg["seeds"])
        other = []
        if b.get("batch_size"):
            other.append(f"batch {b['batch_size']}")
        if b.get("lr"):
            other.append(f"lr ${b['lr']:g}$".replace("0.0003", "3{" + BS + "times}10^{-4}"))
        if b.get("decay_policy"):
            other.append("no decay on embeddings, biases")
        if b["init_scales"] != [1.0]:
            other.append("$" + BS + "alpha$ " + ", ".join(f"{x:g}" for x in b["init_scales"]))
        grid_rows.append(" & ".join([names[b["stage"]], b["family"], ", ".join({"add": "$+$", "sub": "$-$", "mul": "$" + BS + "times$"}[o] for o in b["operations"]),
                                     ", ".join(f"{f:g}" for f in b["fractions"]), ", ".join(f"{w:g}" for w in b["weight_decays"]),
                                     "; ".join(other) or "none", str(n)]))
    table("grid", "Preregistered grid. Five seeds per cell; every row is full-batch AdamW at learning rate $10^{-3}$ with "
          "initialisation scale 1 unless stated.", "tab:grid", "lllllll",
          "Block & Model & Op. & $f$ & $" + BS + "lambda$ & Changed & Runs", grid_rows)

    # phase diagram: rows op x wd, cols f
    rows = []
    for op in ("add", "sub", "mul"):
        stage = "B_primary" if op == "add" else "C_operations"
        g = tf[(tf.stage == stage) & (tf.operation == op)]
        for wd in sorted(g.weight_decay.unique()):
            cells = []
            for f in (0.3, 0.5, 0.7):
                r = cell(stage, op, f, wd)
                if r is None:
                    cells.append("n/a & n/a")
                    continue
                km = steps(r.km_median_time) if pd.notna(r.km_median_time) else "--"
                cells.append(f"{int(r.n_grokked)}/{int(r.n)} & {km}")
            rows.append(f"{OPNAME[op] if wd == min(g.weight_decay) else ''} & {wd:g} & " + " & ".join(cells))
        rows.append(BS + "addlinespace")
    rows = rows[:-1]
    table("phase", "Phase diagram. For each operation, weight decay $" + BS + "lambda$ and training fraction $f$: runs with "
          "sustained grokking out of five, and the Kaplan--Meier median step to sustained grokking (-- : not reached "
          "within " + steps(cfg["max_steps"]) + " updates, so more than half the runs are censored).", "tab:phase",
          "llrrrrrr", "& & " + " & ".join(f"{BS}multicolumn{{2}}{{c}}{{$f = {f:g}$}}" for f in (0.3, 0.5, 0.7)) +
          f" {BS}{BS} {BS}cmidrule(lr){{3-4}}{BS}cmidrule(lr){{5-6}}{BS}cmidrule(lr){{7-8}} Operation & $" + BS + "lambda$ & "
          + " & ".join(["grok & median"] * 3), rows, wide=True)

    # early warning
    rows = []
    for k, lab in (("saturation", "Saturation (reference)"), ("norm", "Norm decline"), ("fourier", "Fourier rise"),
                   ("combined", "Norm and Fourier")):
        m = ind[k]
        rows.append(" & ".join([lab, str(m["TP"]), str(m["FN"]), str(m["FP"]), str(m["TN"]), pct(m["recall"]),
                                pct(m["false_positive_rate"]), pct(m["precision"]), steps(m["median_lead"]),
                                num(m["median_normalised_lead"]), "yes" if m["useful"] else "no"]))
    table("warning", f"Early-warning alarms on the {h3['n_runs']} runs of the primary and operation blocks "
          f"({ind['norm']['n_grokking']} grokked, {ind['norm']['n_censored']} censored). Recall, false-positive rate "
          "(FPR) and precision in percent; lead in updates; normalised lead is the lead divided by the delay. Useful: "
          "median normalised lead $" + BS + "ge 0.10$ and FPR $" + BS + "le 20$\\%.".replace("\\\\", BS), "tab:warning",
          "lrrrrrrrrrl", "Alarm & TP & FN & FP & TN & Recall & FPR & Prec. & Lead & Norm.\\ lead & Useful".replace("\\\\", BS), rows,
          wide=True)

    # ablations
    rows = []
    labels = {"D_init": "Init.\\ scale", "E_minibatch": "Minibatch 512", "F_lr": "lr $3{\\times}10^{-4}$",
              "G_policy": "Decay policy"}
    for st, comps in res["ablations"].items():
        for k, v in comps.items():
            a, r = v["ablation"], v["reference"]
            rows.append(" & ".join([labels[st].replace("\\\\", BS) if k == list(comps)[0] else "", k.replace("_", " "),
                                    f"{r['n_grokked']}/{r['n']}", steps(r["km_median_time"]) if r["km_median_time"] else "--",
                                    f"{a['n_grokked']}/{a['n']}", steps(a["km_median_time"]) if a["km_median_time"] else "--",
                                    steps(v["median_difference"]), pval(v["p_holm"])]))
        rows.append(BS + "addlinespace")
    if rows:
        rows = rows[:-1]
        table("ablations", "Ablations at addition, $f = 0.3$ (exploratory). Reference: the matching primary cell. "
              "Grok: runs with sustained grokking out of five; median: Kaplan--Meier median step; difference: median "
              "over seeds of the paired difference in time from training saturation to grokking (censored runs at "
              "their bound); $p$: two-sided Wilcoxon, Holm-corrected within each ablation.", "tab:ablations",
              "llrrrrrr", "Ablation & Setting & " + f"{BS}multicolumn{{2}}{{c}}{{Reference}} & {BS}multicolumn{{2}}{{c}}{{Ablation}} & Diff. & $p$" +
              f" {BS}{BS} {BS}cmidrule(lr){{3-4}}{BS}cmidrule(lr){{5-6}} & & grok & median & grok & median & &", rows, wide=True)

    # MLP
    mlp = pd.DataFrame(res["mlp"])
    if len(mlp):
        rows = []
        for wd in sorted(mlp.weight_decay.unique()):
            cells = []
            for f in (0.3, 0.5, 0.7):
                sub = mlp[(mlp.weight_decay == wd) & (mlp.training_fraction == f)]
                if not len(sub):
                    cells.append("n/a & n/a")
                    continue
                r = sub.iloc[0]
                cells.append(f"{int(r.n_grokked)}/{int(r.n)} & " + (steps(r.km_median_time) if pd.notna(r.km_median_time) else "--"))
            rows.append(f"{wd:g} & " + " & ".join(cells))
        table("mlp", "MLP control, addition: sustained grokking out of five and Kaplan--Meier median step.", "tab:mlp",
              "lrrrrrr", "& " + " & ".join(f"{BS}multicolumn{{2}}{{c}}{{$f = {f:g}$}}" for f in (0.3, 0.5, 0.7)) +
              f" {BS}{BS} {BS}cmidrule(lr){{2-3}}{BS}cmidrule(lr){{4-5}}{BS}cmidrule(lr){{6-7}} $" + BS + "lambda$ & " + " & ".join(["grok & median"] * 3), rows)

    # appendix: every transformer cell
    rows = []
    for _, r in tf.sort_values(["stage", "operation", "training_fraction", "weight_decay", "initialization_scale"]).iterrows():
        ci = r.delay_grokked_ci
        rows.append(" & ".join([r.stage.split("_")[0], {"add": "$+$", "sub": "$-$", "mul": "$" + BS + "times$"}[r.operation],
                                f"{r.training_fraction:g}", f"{r.weight_decay:g}", f"{r.initialization_scale:g}",
                                f"{int(r.n_grokked)}/{int(r.n)}", steps(r.median_t_train99),
                                steps(r.km_median_time) if pd.notna(r.km_median_time) else "--",
                                steps(r.median_delay_grokked),
                                (f"[{steps(ci[0])}, {steps(ci[1])}]" if isinstance(ci, list) and ci[0] is not None else "--"),
                                str(int(r.n_transient)), pct(r.median_final_test_accuracy, 1)]))
    table("cells", "Every transformer cell. Block (B primary, C operations, D initialisation, E minibatch, F learning "
          "rate, G decay policy); grok: sustained grokking out of five; $t_{" + BS + "text{train}}$: median step to 99\\% "
          "training accuracy; KM: Kaplan--Meier median step to grokking; delay: median delay among runs that grokked, "
          "with a 95\\% bootstrap interval (conditional on grokking); trans.: runs with a transient 99\\% crossing; "
          "final: median final test accuracy (\\%).", "tab:cells", "llrrrrrrrrrr",
          "Bl. & Op. & $f$ & $" + BS + "lambda$ & $" + BS + "alpha$ & Grok & $t_{" + BS + "text{train}}$ & KM & Delay & 95\\% CI & Trans. & Final",
          rows, wide=True, size="scriptsize")

    # configuration
    o = cfg["optimizer"]
    rows = [f"Modulus $p$ & {cfg['modulus']} (9{{,}}409 pairs per operation)",
            "Input & $[a, b, " + BS + "mathtt{=}]$, vocabulary 98, read at $" + BS + "mathtt{=}$",
            "Transformer & 1 layer, $d = 128$, 4 heads, MLP 512, ReLU, no LayerNorm, untied; 222{,}592 parameters",
            "MLP control & one-hot $a" + BS + "oplus b$ (194) $" + BS + "to$ 256 $" + BS + "to$ 256 $" + BS + "to$ 97; 140{,}385 parameters",
            f"Optimiser & AdamW, lr ${o['lr']:g}$, $" + BS + f"beta = ({o['betas'][0]}, {o['betas'][1]})$, $" + BS + f"epsilon = 10^{{-8}}$, warm-up {o['warmup_steps']}, no clipping",
            "Weight decay & decoupled; all parameters (primary)",
            f"Budget & {steps(cfg['max_steps'])} updates; stop {steps(cfg['grokking']['post_grok_steps'])} after sustained grokking",
            f"Logging & every {cfg['log_every']} updates on all pairs",
            f"Grokking & test accuracy $" + BS + f"ge$ {cfg['grokking']['threshold']} for {cfg['grokking']['sustain']} consecutive evaluations",
            "Seeds & $s = 0..4$; split seed $1000 + s$; initialisation seed $s$",
            f"Fourier & top-{cfg['fourier']['top_k']} share; alarm rise {cfg['fourier']['rise']}",
            f"Norm slope & trailing {cfg['indicators']['slope_window']} updates; persistence {cfg['indicators']['persist']}",
            f"Train-loss stopping & patience {cfg['early_stopping_baseline']['patience_steps']}, min.\\ improvement {int(100 * cfg['early_stopping_baseline']['min_relative_improvement'])}\\%".replace("\\\\", BS),
            "Precision & strict FP32 (no TF32), deterministic kernels",
            f"Hardware & {values['VGPU']}; PyTorch {values['VTorch']}, CUDA {values['VCUDA']}, Python {values['VPython']}"]
    table("config", "Configuration of the session (from the hashed config.yaml).", "tab:config", "ll", "Setting & Value", rows)

    # ------------------------------------------------------------------ exploratory (posthoc.json)
    ph_path = SESSION / "posthoc.json"
    if ph_path.exists():
        ph = json.loads(ph_path.read_text(encoding="utf-8"))
        fits = ph["decay_clock"]["loglog_fits"]
        sl = [v["slope"] for v in fits.values()]
        r2 = [v["r2"] for v in fits.values()]
        V("VPHSlopeMin", num(min(sl))); V("VPHSlopeMax", num(max(sl)))
        V("VPHRTwoMin", num(min(r2))); V("VPHRTwoMax", num(max(r2))); V("VPHFits", len(fits))
        V("VPHSlopeAddThirty", num(fits["add-f30"]["slope"])); V("VPHSlopeAddThirtySE", num(fits["add-f30"]["slope_se"]))
        V("VPHNAddThirty", fits["add-f30"]["n"])
        cl = pd.DataFrame(ph["decay_clock"]["cells"])
        units = cl.km_median_in_time_constants.dropna()
        V("VPHUnitsMin", num(units.min(), 1)); V("VPHUnitsMax", num(units.max(), 1))
        V("VPHUnitsMedian", num(units.median(), 1))
        tm = ph["timing"]
        for k, tag in (("norm", "Norm"), ("fourier", "Fourier")):
            V(f"VPHRho{tag}", num(tm[k]["spearman_rho"]))
            V(f"VPHFire{tag}", steps(tm[k]["median_fire_after_train"]))
            V(f"VPHFrac{tag}", num(tm[k]["median_fire_fraction_of_delay"]))
            V(f"VPHN{tag}", tm[k]["n"])
            V(f"VPHSlope{tag}", num(tm[k]["loglog_slope"])); V(f"VPHSlope{tag}SE", num(tm[k]["loglog_slope_se"]))
            V(f"VPHFireMin{tag}", steps(tm[k]["fire_range"][0])); V(f"VPHFireMax{tag}", steps(tm[k]["fire_range"][1]))
            w = [v["rho"] for v in tm[k]["within_weight_decay"].values()]
            V(f"VPHWithinMin{tag}", num(min(w))); V(f"VPHWithinMax{tag}", num(max(w)))
        V("VPHDelayMin", steps(tm["delay_range"][0])); V("VPHDelayMax", steps(tm["delay_range"][1]))
        cz = ph["censored"]
        V("VPHCensN", cz["n"])
        if cz["n"]:
            V("VPHCensAcc", pct(cz["median_final_test_accuracy"]))
            V("VPHCensAboveHalf", cz["n_final_test_above_50"])
            V("VPHCensSFive", num(cz["median_s5_final"]))
            V("VPHCensOps", ", ".join(f"{n} {OPNAME[o]}" for o, n in cz["by_operation"].items()))
        nd = ph["no_decay"]
        for fam, ftag in (("transformer", "Tr"), ("mlp", "Mlp")):
            for f in (0.3, 0.5, 0.7):
                d = nd["by_fraction"].get(f"{fam}-f{int(round(f * 100))}")
                if d:
                    V(f"VND{ftag}Acc{FR[f]}", pct(d["median_final_test_accuracy"]))
                    V(f"VND{ftag}MaxLo{FR[f]}", pct(d["min_max_test_accuracy"]))
                    V(f"VND{ftag}MaxHi{FR[f]}", pct(d["max_max_test_accuracy"]))
                    if fam == "transformer":
                        V(f"VNDNormAlarm{FR[f]}", d["norm_alarm"]); V(f"VNDFourierAlarm{FR[f]}", d["fourier_alarm"])
        for k, tag in (("norm", "Norm"), ("fourier", "Fourier"), ("combined", "Comb")):
            V(f"VFNMaxDelay{tag}", steps(nd["false_negatives"][k]["max_delay"]))
            fp = nd["false_positives"][k]
            V(f"VFPNoDecay{tag}", fp["no_decay"]); V(f"VFPWithDecay{tag}", fp["with_decay"])
        V("VCensNoDecay", nd["false_positives"]["norm"]["n_no_decay"])
        V("VCensWithDecay", nd["false_positives"]["norm"]["n_with_decay"])
        rows = []
        for op in ("add", "sub", "mul"):
            for f in (0.3, 0.5, 0.7):
                k = f"{op}-f{int(round(f * 100))}"
                if k not in fits:
                    continue
                v = fits[k]
                c = cl[(cl.operation == op) & (cl.training_fraction == f) & (cl.stage != "F_lr")]
                u = c.sort_values("weight_decay").km_median_in_time_constants
                rows.append(" & ".join([OPNAME[op] if f == 0.3 else "", f"{f:g}", str(v["n"]),
                                        f"${v['slope']:.2f} " + BS + f"pm {v['slope_se']:.2f}$", num(v["r2"]),
                                        ", ".join("--" if pd.isna(x) else num(x, 1) for x in u)]))
            rows.append(BS + "addlinespace")
        table("clock", "Exploratory: the time to grokking against the decay rate $" + BS + "eta" + BS + "lambda$. Slope "
              "(with standard error) and $R^2$ of a least-squares fit of $" + BS + "log_{10} t_{" + BS + "text{grok}}$ on $"
              + BS + "log_{10}(" + BS + "eta" + BS + "lambda)$ over the runs that grokked (for addition at $f = 0.3$ "
              "including the learning-rate ablation); a slope of $-1$ means $t_{" + BS + "text{grok}} " + BS + "propto 1/("
              + BS + "eta" + BS + "lambda)$. Last column: the Kaplan--Meier median step multiplied by $" + BS + "eta"
              + BS + "lambda$, that is, measured in decay time constants, for $" + BS + "lambda = 0.1, 0.3, 1$.",
              "tab:clock", "lrrrrl", "Operation & $f$ & $n$ & Slope & $R^2$ & Median in time constants", rows[:-1])

    # ------------------------------------------------------------------ metrics.json and results/results.csv
    full = bool(ses.get("preregistration_sha256"))
    cells = pdg.copy()
    cells["delay_ci_low"] = [c[0] if isinstance(c, list) else None for c in cells.delay_grokked_ci]
    cells["delay_ci_high"] = [c[1] if isinstance(c, list) else None for c in cells.delay_grokked_ci]
    cols = ["stage", "family", "operation", "training_fraction", "weight_decay", "initialization_scale", "learning_rate",
            "batch_size", "decay_policy", "n", "n_grokked", "km_median_time", "median_delay_grokked", "delay_ci_low",
            "delay_ci_high", "median_t_train99", "median_t_test50_um", "median_final_test_accuracy", "n_transient"]
    cells[cols].sort_values(cols[:9]).to_csv(EXP / "results" / "results.csv", index=False, float_format="%.6g")

    def cellm(stage, op, f, wd, fam="transformer"):
        g = pdg[(pdg.stage == stage) & (pdg.family == fam) & (pdg.operation == op) & (pdg.training_fraction == f)
                & (pdg.weight_decay == wd)]
        r = g.iloc[0]
        ci = r.delay_grokked_ci if isinstance(r.delay_grokked_ci, list) else [None, None]
        return {"validation_metric": None, "test_metric": None if pd.isna(r.km_median_time) else float(r.km_median_time),
                "ci_low": ci[0], "ci_high": ci[1], "n_grokked": int(r.n_grokked), "n": int(r.n),
                "median_final_test_accuracy": float(r.median_final_test_accuracy)}

    rt_tot = {"elapsed_seconds": total_s, "updates": sum(v["updates"] for v in rt.values())}
    w = lambda k: {"validation_metric": None, "test_metric": ind[k]["false_positive_rate"],
                   "test_metric_name": "false-positive rate on censored runs", "ci_low": None, "ci_high": None} | {
        "warn_" + x: ind[k][x] for x in ("TP", "FN", "FP", "TN", "recall", "false_positive_rate",
                                                    "median_lead", "median_normalised_lead", "useful")}
    metrics = {
        "schema_version": "0.1.0", "experiment_id": "ADV-003", "status": "COMPLETE" if full else "SMOKE_ONLY",
        "mode": "full" if full else "smoke", "session": SESSION.name,
        "preregistration_sha256": ses.get("preregistration_sha256"),
        "primary_metric": {"name": "H1: paired grokking-delay reduction from weight decay 0.1 to 1.0 (addition, median over "
                                   "15 split/seed pairs)", "value": h1["wilcoxon"]["median"], "p_value": h1["wilcoxon"]["p"],
                           "ci_low": None, "ci_high": None, "unit": "optimizer updates"},
        "hypotheses": [
            {"id": "H1", "statement": h1["statement"], "refutation": h1["refutation"], "verdict": h1["verdict"]},
            {"id": "H2", "statement": "The weight-norm decline starts before the network answers half of the unmirrored "
                                      "test pairs (addition, weight decay > 0, runs that grok)",
             "refutation": "onset first in half of the runs or fewer", "verdict": h2["verdict"],
             "share": h2["unmirrored"]["share"], "p_value": h2["unmirrored"]["binomial_p"],
             "raw_test_accuracy_variant": {"share": h2["raw"]["share"], "p_value": h2["raw"]["binomial_p"],
                                           "verdict": h2["raw"]["verdict"]}},
            {"id": "H3", "statement": "At least one of the norm, Fourier or combined alarms is useful (median normalised "
                                      "lead >= 0.10 and false-positive rate <= 0.20)",
             "refutation": "none useful, each with median normalised lead <= 0 or false-positive rate > 0.30",
             "verdict": h3["verdict"]}],
        "methods": [
            {"method": "MLP on one-hot operands (addition, f 0.3, weight decay 1.0)", "role": "baseline",
             **cellm("H_mlp", "add", 0.3, 1.0, "mlp")},
            {"method": "Transformer, no weight decay (addition, f 0.3)", "role": "baseline", **cellm("B_primary", "add", 0.3, 0.0)},
            {"method": "Transformer + AdamW weight decay 1.0 (addition, f 0.3)", "role": "baseline",
             **cellm("B_primary", "add", 0.3, 1.0)},
            {"method": "Early stopping on train loss", "role": "baseline", "validation_metric": None, "test_metric": None,
             "share_of_grokking_runs_stopped_early": es["share_stopped_before_grokking"],
             "median_test_accuracy_at_stop": es["median_test_accuracy_at_stop_grokking_runs"]},
            {"method": "Norm-decline alarm", "role": "proposed", **w("norm")},
            {"method": "Fourier-rise alarm", "role": "proposed", **w("fourier")},
            {"method": "Norm and Fourier alarm", "role": "proposed", **w("combined")}],
        "metric_note": "test_metric for model rows is the Kaplan-Meier median step to sustained grokking (null: not "
                       "reached in 100,000 updates); ci is the 95% bootstrap interval of the delay among runs that grokked",
        "runs": {"total": len(runs), "grokked": int(runs.grokked.sum()), "censored": int((~runs.grokked).sum())},
        "compute": rt_tot, "dataset_sha256": {k: v["sha256"] for k, v in json.loads((EXP / "results" / "data_audit.json").read_text(encoding="utf-8"))["operations"].items()}, "environment": env, "seeds": cfg["seeds"],
    }
    (EXP / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------ figures and values
    for f in (SESSION / "figures").glob("*.p*"):
        shutil.copy2(f, HERE / "figures" / f.name)
    lines = ["% Generated by paper/generate.py from the saved session. Do not edit."]
    lines += [f"{BS}newcommand{{{BS}{k}}}{{{v}}}" for k, v in sorted(values.items())]
    (HERE / "values.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"values.tex ({len(values)} values), tables and figures written")


if __name__ == "__main__":
    main()
