"""Figures, drawn only from logged trajectories and analysis.json. Censored runs are drawn as censored (open markers,
'not grokked'), never interpolated to a grokking time."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data  # noqa: E402
from .survival import kaplan_meier  # noqa: E402

WD_COL = {0.0: "#7f7f7f", 0.1: "#E69F00", 0.3: "#0072B2", 1.0: "#009E73"}
OP_COL = {"add": "#0072B2", "sub": "#D55E00", "mul": "#009E73"}
OP_NAME = {"add": "addition", "sub": "subtraction", "mul": "multiplication"}
IND_COL = {"saturation": "#7f7f7f", "norm": "#0072B2", "fourier": "#E69F00", "combined": "#CC79A7"}

# Sized for figures about 11 inches wide that are scaled to the text width of a paper (about 6.5 inches).
plt.rcParams.update({"font.size": 12.5, "axes.titlesize": 13, "axes.labelsize": 12.5, "legend.fontsize": 10.5,
                     "xtick.labelsize": 11, "ytick.labelsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 200,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})


KSTEPS = matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v / 1000:g}k")


def save(fig, out: Path, name: str):
    """Save PNG and PDF. Suptitles are dropped: the paper's captions carry that text."""
    if fig._suptitle is not None:
        fig._suptitle.remove()
        fig._suptitle = None
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def load(session: Path):
    runs = pd.read_csv(session / "tables" / "results_per_run.csv")
    res = json.loads((session / "analysis.json").read_text(encoding="utf-8"))
    logs = {f.stem: f for f in (session / "logs").glob("*.csv")}
    return runs, res, logs


def log_of(logs, rid):
    return pd.read_csv(logs[rid])


def sel(runs, **kw):
    m = np.ones(len(runs), bool)
    for k, v in kw.items():
        m &= (runs[k] == v).to_numpy()
    return runs[m]


# ---------------------------------------------------------------------------------------------- figures
def fig_dataset(out):
    p = 97
    fig, ax = plt.subplots(1, 4, figsize=(12, 3.6))
    for a, op in zip(ax[:3], data.OPS):
        a.imshow(data.targets(op, p).reshape(p, p), cmap="twilight", interpolation="nearest")
        a.set_title(f"$(a {['+', '-', r'\times'][data.OPS.index(op)]} b)$ mod 97")
        a.set_xlabel("b"); a.grid(False)
    ax[0].set_ylabel("a")
    from . import splits
    tr, _ = splits.split(p, 0.3, 1000)
    m = splits.mask(p, tr).reshape(p, p).astype(float)
    mirror = m.T
    show = np.where(m == 1, 2, np.where(mirror == 1, 1, 0))
    ax[3].imshow(show, cmap=matplotlib.colors.ListedColormap(["#f2f2f2", "#E69F00", "#0072B2"]), interpolation="nearest")
    ax[3].set_title("split, f = 0.3"); ax[3].set_xlabel("b"); ax[3].grid(False)
    from matplotlib.patches import Patch
    ax[3].legend(handles=[Patch(color="#0072B2", label="train"), Patch(color="#E69F00", label="test, mirror in train"),
                          Patch(color="#f2f2f2", label="test, unmirrored")], loc="upper center",
                 bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False)
    fig.suptitle("Modular arithmetic tables (p = 97, 9,409 pairs each) and a training split", y=1.02)
    save(fig, out, "dataset")


def fig_trajectories(runs, logs, out):
    fig, ax = plt.subplots(2, 4, figsize=(12, 5.2), sharex="col")
    for j, wd in enumerate([0.0, 0.1, 0.3, 1.0]):
        r = sel(runs, stage="B_primary", operation="add", training_fraction=0.3, weight_decay=wd)
        for _, x in r.iterrows():
            d = log_of(logs, x.run_id)
            ax[0, j].plot(d.step, d.train_accuracy, color="#999999", lw=0.8)
            ax[0, j].plot(d.step, d.test_accuracy, color=WD_COL[wd], lw=1.0)
            ax[0, j].plot(d.step, d.test_accuracy_unmirrored, color=WD_COL[wd], lw=0.8, ls=":")
            ax[1, j].semilogy(d.step, d.train_loss, color="#999999", lw=0.8)
            ax[1, j].semilogy(d.step, d.test_loss, color=WD_COL[wd], lw=1.0)
        k = int(r.grokked.sum())
        ax[0, j].set_title(f"$\\lambda$ = {wd:g}: {k}/{len(r)} grokked")
        ax[1, j].set_xlabel("optimizer step"); ax[1, j].xaxis.set_major_formatter(KSTEPS)
    ax[0, 0].set_ylabel("accuracy"); ax[1, 0].set_ylabel("cross-entropy loss")
    ax[0, 0].plot([], [], color="#999999", label="train"); ax[0, 0].plot([], [], color="k", label="test")
    ax[0, 0].plot([], [], color="k", ls=":", label="test, unmirrored pairs"); ax[0, 0].legend(loc="center right")
    fig.suptitle("Addition, training fraction 0.3: five seeds per weight decay (memorisation, then generalisation)")
    fig.tight_layout()
    save(fig, out, "trajectories")


def fig_phase(res, out):
    pdg = pd.DataFrame(res["phase_diagram"])
    prim = pdg[pdg.stage.isin(["B_primary", "C_operations"])]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.0), layout="constrained")
    fr = [0.3, 0.5, 0.7]
    for j, op in enumerate(["add", "sub", "mul"]):
        g = prim[prim.operation == op]
        wds = sorted(g.weight_decay.unique())
        P = np.full((len(wds), 3), np.nan)
        T = np.full((len(wds), 3), np.nan)
        lab = [["" for _ in fr] for _ in wds]
        for _, r in g.iterrows():
            i, k = wds.index(r.weight_decay), fr.index(r.training_fraction)
            P[i, k] = r.p_grok
            T[i, k] = np.log10(r.km_median_time) if pd.notna(r.km_median_time) else np.nan
            lab[i][k] = f"{int(r.n_grokked)}/{int(r.n)}"
        im = ax[0, j].imshow(P, vmin=0, vmax=1, cmap="viridis", origin="lower", aspect="auto")
        im2 = ax[1, j].imshow(T, vmin=2.5, vmax=5, cmap="magma_r", origin="lower", aspect="auto")
        for i in range(len(wds)):
            for k in range(3):
                ax[0, j].text(k, i, lab[i][k], ha="center", va="center", color="w" if (P[i, k] < 0.6) else "k")
                t = T[i, k]
                ax[1, j].text(k, i, "not reached" if np.isnan(t) else f"{10 ** t:,.0f}", ha="center", va="center",
                              color="k" if (np.isnan(t) or t < 3.8) else "w", fontsize=10.5)
        for a in ax[:, j]:
            a.set_xticks(range(3), [f"{f:g}" for f in fr]); a.set_yticks(range(len(wds)), [f"{w:g}" for w in wds])
            a.grid(False)
        ax[0, j].set_title(OP_NAME[op], fontsize=14)
        ax[1, j].set_xlabel("training fraction f")
    ax[0, 0].set_ylabel("runs grokked\n\nweight decay")
    ax[1, 0].set_ylabel("Kaplan-Meier median step\n\nweight decay")
    fig.colorbar(im, ax=ax[0, :], shrink=0.85, label="share of 5 seeds")
    fig.colorbar(im2, ax=ax[1, :], shrink=0.85, label="log10 median step")
    save(fig, out, "phase_diagram")


def fig_km(runs, out):
    fig, ax = plt.subplots(3, 3, figsize=(11, 8), sharex=True, sharey=True)
    for i, op in enumerate(["add", "sub", "mul"]):
        for j, f in enumerate([0.3, 0.5, 0.7]):
            a = ax[i, j]
            g = runs[runs.stage.isin(["B_primary", "C_operations"]) & (runs.operation == op) & (runs.training_fraction == f)]
            for wd in sorted(g.weight_decay.unique()):
                h = g[g.weight_decay == wd]
                km = kaplan_meier(h.time, h.event)
                t = [0] + km["times"] + [100000]
                s = [1] + km["survival"] + [km["survival"][-1] if km["survival"] else 1]
                a.step(t, 1 - np.array(s), where="post", color=WD_COL[wd], lw=1.6)
                cens = h[h.event == 0]
                if len(cens):
                    a.plot(cens.time, [1 - s[-1]] * len(cens), "o", mfc="none", color=WD_COL[wd], ms=5)
            a.set_xscale("log"); a.set_xlim(100, 1.2e5); a.set_ylim(-0.03, 1.03)
            a.set_title(f"{OP_NAME[op]}, f = {f:g}")
            if i == 2:
                a.set_xlabel("optimizer step")
            if j == 0:
                a.set_ylabel("share grokked")
    handles = [matplotlib.lines.Line2D([], [], color=WD_COL[w], lw=2, label=f"$\\lambda$ = {w:g}") for w in WD_COL]
    handles.append(matplotlib.lines.Line2D([], [], color="k", marker="o", mfc="none", ls="none", label="censored"))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False)
    save(fig, out, "km_curves")


def fig_delay(runs, out):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for j, op in enumerate(["add", "sub", "mul"]):
        a = ax[j]
        g = runs[runs.stage.isin(["B_primary", "C_operations"]) & (runs.operation == op) & (runs.weight_decay > 0)]
        for k, f in enumerate([0.3, 0.5, 0.7]):
            h = g[g.training_fraction == f]
            x = np.log10(h.weight_decay) + (k - 1) * 0.04
            gr = h.grokked.astype(bool)
            a.plot(x[gr], h.delay[gr], "o", color=["#0072B2", "#E69F00", "#009E73"][k], ms=4, label=f"f = {f:g}")
            a.plot(x[~gr], h.h1_time[~gr], "^", mfc="none", color=["#0072B2", "#E69F00", "#009E73"][k], ms=5)
        a.set_yscale("log"); a.set_xticks(np.log10([0.1, 0.3, 1.0]), ["0.1", "0.3", "1.0"])
        a.set_xlabel("weight decay"); a.set_title(OP_NAME[op])
    ax[0].set_ylabel("grokking delay (steps)"); ax[0].legend(loc="lower left", fontsize=9.5)
    fig.suptitle("Grokking delay against weight decay (each point one run; open triangles: censored, lower bound)")
    fig.tight_layout()
    save(fig, out, "delay_vs_wd")


def fig_norms(runs, logs, out):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for wd in [0.0, 0.1, 0.3, 1.0]:
        r = sel(runs, stage="B_primary", operation="add", training_fraction=0.3, weight_decay=wd)
        for n, (_, x) in enumerate(r.iterrows()):
            d = log_of(logs, x.run_id)
            ax[0].plot(d.step, d.parameter_l2_norm, color=WD_COL[wd], lw=0.8, label=f"wd {wd:g}" if n == 0 else None)
    ax[0].set_xlabel("optimizer step"); ax[0].set_ylabel("parameter norm")
    ax[0].set_title("total norm, five seeds"); ax[0].legend(fontsize=9.5, loc="lower right")
    x = sel(runs, stage="B_primary", operation="add", training_fraction=0.3, weight_decay=1.0, seed=0).iloc[0]
    d = log_of(logs, x.run_id)
    for c, lab in [("embedding_norm", "embedding"), ("positional_norm", "positional"), ("attention_weight_norm", "attention"),
                   ("feedforward_weight_norm", "MLP"), ("head_norm", "unembedding")]:
        ax[1].plot(d.step, d[c], label=lab)
    for t, ls in [(x.t_train99, "--"), (x.t_grok, "-")]:
        if pd.notna(t):
            for a in ax[1:]:
                a.axvline(t, color="k", ls=ls, lw=0.7)
    ax[1].set_title("parameter groups, $\\lambda$ = 1"); ax[1].set_xlabel("optimizer step")
    ax[1].legend(fontsize=9, loc="upper right", ncol=2, framealpha=0.9); ax[1].set_ylim(0, 55)
    a2 = ax[2]
    a2.plot(d.step, d.parameter_l2_norm / d.parameter_l2_norm.max(), color="#0072B2", label="norm / max")
    a2.plot(d.step, d.test_accuracy_unmirrored, color="#D55E00", label="test acc. (unmirrored)")
    a2.plot(d.step, d.fourier_embedding_top5, color="#E69F00", label="Fourier S5 (embedding)")
    if pd.notna(x.norm_onset):
        a2.axvline(x.norm_onset, color="#0072B2", ls=":", lw=1)
    a2.set_xlabel("optimizer step"); a2.set_title("same run"); a2.legend(fontsize=9, loc="lower right", framealpha=0.9)
    a2.set_xlim(0, (x.t_grok if pd.notna(x.t_grok) else d.step.max()) * 1.6)
    ax[1].set_xlim(a2.get_xlim())
    for a in ax:
        a.xaxis.set_major_formatter(KSTEPS)
    fig.suptitle("Weight-norm dynamics (dashed: train accuracy 99%; solid: sustained grokking; dotted: norm-decline onset)")
    fig.tight_layout()
    save(fig, out, "norms")


def fig_fourier(runs, logs, out):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    for j, op in enumerate(["add", "sub", "mul"]):
        stage = "B_primary" if op == "add" else "C_operations"
        for wd in [0.1, 0.3, 1.0]:
            r = sel(runs, stage=stage, operation=op, training_fraction=0.3, weight_decay=wd)
            for n, (_, x) in enumerate(r.iterrows()):
                d = log_of(logs, x.run_id)
                d = d[d.step > 0]
                ax[j].plot(d.step, d.fourier_embedding_top5, color=WD_COL[wd], lw=0.8, label=f"wd {wd:g}" if n == 0 else None)
        ax[j].set_xscale("log"); ax[j].set_ylim(0, 1)
        ax[j].set_title(f"{OP_NAME[op]}, f = 0.3" + (" (discrete-log basis)" if op == "mul" else ""))
        ax[j].set_xlabel("optimizer step")
    ax[0].set_ylabel("top-5 Fourier energy share, embedding"); ax[0].legend()
    fig.suptitle("Fourier concentration of the operand embedding (random init ~0.12; one sparse algorithm -> 1)")
    fig.tight_layout()
    save(fig, out, "fourier")


def fig_onset(runs, out):
    b = runs[(runs.stage == "B_primary") & (runs.weight_decay > 0) & runs.grokked.astype(bool)]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for wd in [0.1, 0.3, 1.0]:
        h = b[b.weight_decay == wd]
        ax[0].scatter(h.norm_onset - h.t_train99, h.t_test50_um - h.t_train99, color=WD_COL[wd], s=18, label=f"wd {wd:g}")
        ax[1].scatter(h.t_grok - h.t_train99, (h.s5_at_grok - h.s5_at_train99), color=WD_COL[wd], s=18)
    lim = max(10, np.nanmax([ax[0].get_xlim()[1], ax[0].get_ylim()[1]]))
    ax[0].plot([0, lim], [0, lim], "k--", lw=0.7)
    ax[0].set_xlabel("norm-decline onset (steps after saturation)"); ax[0].set_ylabel("50% unmirrored (steps after sat.)")
    ax[0].set_title("H2: above the line, norm falls first"); ax[0].legend(); ax[0].set_xscale("symlog", linthresh=100)
    ax[0].set_yscale("symlog", linthresh=100)
    ax[1].set_xlabel("grokking delay (steps)"); ax[1].set_ylabel(r"rise in $S_5$ during the delay")
    ax[1].set_xscale("log"); ax[1].set_title("Fourier concentration gained")
    fig.tight_layout()
    save(fig, out, "onset")


def fig_warning(res, runs, out):
    ind = res["hypotheses"]["H3"]["indicators"]
    names = ["saturation", "norm", "fourier", "combined"]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    ev = runs[runs.stage.isin(["B_primary", "C_operations"])]
    labels = ["satur.", "norm", "Fourier", "both"]
    data_ = [ev.loc[ev[f"warn_{k}_outcome"] == "TP", f"warn_{k}_nlead"].dropna() for k in names]
    ax[0].boxplot(data_, tick_labels=labels, showfliers=True)
    ax[0].axhline(0.10, color="#D55E00", ls="--", lw=0.8)
    ax[0].set_ylim(0, 1.05)
    ax[0].set_ylabel("lead / delay"); ax[0].set_title("normalised lead (true positives)")
    x = np.arange(4)
    bottom = np.zeros(4)
    for o, c in [("TP", "#009E73"), ("FN", "#E69F00"), ("FP", "#D55E00"), ("TN", "#999999")]:
        v = np.array([ind[k][o] for k in names])
        ax[1].bar(x, v, bottom=bottom, color=c, label=o)
        bottom += v
    ax[1].set_xticks(x, labels); ax[1].set_ylabel("runs"); ax[1].set_title(f"outcomes ({ind['norm']['n_runs']} runs)")
    ax[1].set_ylim(0, 195); ax[1].legend(fontsize=9.5, ncol=4, loc="upper center", handlelength=1, columnspacing=0.8)
    fpr = [ind[k]["false_positive_rate"] if ind[k]["false_positive_rate"] is not None else np.nan for k in names]
    rec = [ind[k]["recall"] if ind[k]["recall"] is not None else np.nan for k in names]
    ax[2].bar(x - 0.18, rec, 0.36, color="#0072B2", label="recall")
    ax[2].bar(x + 0.18, fpr, 0.36, color="#D55E00", label="false-positive rate")
    ax[2].axhline(0.20, color="#D55E00", ls="--", lw=0.8)
    ax[2].set_xticks(x, labels); ax[2].set_ylim(0, 1.3); ax[2].set_title("recall and false-positive rate")
    ax[2].legend(fontsize=9.5, ncol=2, loc="upper center")
    fig.suptitle("Early-warning evaluation (preregistered; addition, subtraction, multiplication; all weight decays)")
    fig.tight_layout()
    save(fig, out, "early_warning")


def fig_ablations(res, out):
    abl = res["ablations"]
    panels = [("D_init", r"initialisation scale $\alpha$"), ("E_minibatch", "minibatch 512"),
              ("F_lr", r"learning rate $3\times10^{-4}$"), ("G_policy", "no decay on emb., biases")]
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True, gridspec_kw={"width_ratios": [2, 1, 1, 1]})
    for a, (s, title) in zip(ax, panels):
        if s not in abl:
            a.set_visible(False)
            continue
        labels, refv, abv, refk, abk = [], [], [], [], []
        for k, v in abl[s].items():
            labels.append(k.replace("wd", "$\\lambda$=").replace("_init", "\n$\\alpha$=").replace("_", "\n"))
            refv.append(v["reference"]["km_median_time"] or np.nan); abv.append(v["ablation"]["km_median_time"] or np.nan)
            refk.append(f"{v['reference']['n_grokked']}/{v['reference']['n']}"); abk.append(f"{v['ablation']['n_grokked']}/{v['ablation']['n']}")
        x = np.arange(len(labels))
        a.bar(x - 0.2, refv, 0.4, color="#999999", label="reference (B, f = 0.3)")
        a.bar(x + 0.2, abv, 0.4, color="#0072B2", label="ablation")
        for i in range(len(x)):
            for dx, v, k in ((-0.2, refv[i], refk[i]), (0.2, abv[i], abk[i])):
                if np.isnan(v):   # median not reached: no bar, label at the floor
                    a.text(x[i] + dx, 6e3, k + "\nnot\nreached", ha="center", va="bottom", fontsize=8.5)
                else:
                    a.text(x[i] + dx, v * 1.1, k, ha="center", fontsize=8.5)
        a.set_xticks(x, labels, fontsize=9.5); a.set_yscale("log"); a.set_ylim(5e3, 3e5); a.set_title(title)
    ax[0].set_ylabel("KM median step"); ax[0].legend(fontsize=9.5, loc="upper right", ncol=2)
    fig.suptitle("Ablations at addition, f = 0.3 (bars: Kaplan-Meier median; labels: grokked/runs; missing bar: median not reached)")
    fig.tight_layout()
    save(fig, out, "ablations")


def fig_mlp(res, runs, logs, out):
    m = runs[runs.family == "mlp"]
    if not len(m):
        return
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for wd in [0.0, 0.1, 0.3, 1.0]:
        r = sel(runs, stage="H_mlp", training_fraction=0.3, weight_decay=wd)
        for n, (_, x) in enumerate(r.iterrows()):
            d = log_of(logs, x.run_id)
            d = d[d.step > 0]
            ax[0].plot(d.step, d.test_accuracy, color=WD_COL[wd], lw=0.8, label=f"wd {wd:g}" if n == 0 else None)
    ax[0].set_xscale("log"); ax[0].set_title("MLP, addition, f = 0.3: test accuracy")
    ax[0].set_xlabel("optimizer step"); ax[0].legend()
    pdg = pd.DataFrame(res["mlp"])
    for f, c, mk, ls, dx in zip([0.3, 0.5, 0.7], ["#0072B2", "#E69F00", "#009E73"], ["o", "s", "^"], ["-", "--", ":"],
                                [-0.08, 0.0, 0.08]):
        g = pdg[pdg.training_fraction == f].sort_values("weight_decay")
        ax[1].plot(np.arange(len(g)) + dx, g.p_grok, marker=mk, ls=ls, color=c, label=f"f = {f:g}")
        ax[1].set_xticks(range(len(g)), [f"{w:g}" for w in g.weight_decay])
    ax[1].set_ylim(-0.05, 1.05); ax[1].set_xlabel("weight decay"); ax[1].set_ylabel("P(sustained grokking)")
    ax[1].set_title("MLP control: share of 5 seeds that grok"); ax[1].legend()
    fig.tight_layout()
    save(fig, out, "mlp")


def fig_runtime(res, out):
    rt = res["runtime"]
    names = list(rt)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    ax[0].barh(range(len(names)), [rt[n]["elapsed_seconds"] / 60 for n in names], color="#0072B2")
    ax[0].set_yticks(range(len(names)), [n.replace("__", " ") for n in names], fontsize=9)
    ax[0].set_xlabel("wall-clock minutes (group of runs trained together)"); ax[0].invert_yaxis()
    ax[1].barh(range(len(names)), [rt[n]["peak_memory_mb"] or 0 for n in names], color="#E69F00")
    ax[1].set_yticks(range(len(names)), [""] * len(names)); ax[1].set_xlabel("peak GPU memory (MB)"); ax[1].invert_yaxis()
    fig.suptitle("Compute per run group (one RTX 5070 Ti Laptop GPU, strict FP32)")
    fig.tight_layout()
    save(fig, out, "runtime")


def fig_clock(runs, out):
    """Exploratory: sustained-grokking step against the decay rate eta * lambda (log-log), with the timing of the two
    alarms against the grokking delay."""
    tr = runs[(runs.family == "transformer") & (runs.weight_decay > 0) & (runs.initialization_scale == 1.0)
              & (runs.batch_size <= 0) & (runs.decay_policy == "all")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
    rng = np.random.default_rng(0)
    for op in ["add", "sub", "mul"]:
        g = tr[tr.operation == op]
        x = g.learning_rate * g.weight_decay * np.exp(rng.normal(0, 0.04, len(g)))   # jitter for visibility only
        gk = g.grokked.astype(bool)
        ax[0].scatter(x[gk], g.t_grok[gk], s=12, color=OP_COL[op], label=OP_NAME[op], alpha=0.8)
        ax[0].scatter(x[~gk], g.last_step[~gk], s=16, marker="^", facecolors="none", edgecolors=OP_COL[op])
    xs = np.array([2.5e-5, 1.4e-3])
    c = float(np.median(tr.t_grok[tr.grokked.astype(bool)] * (tr.learning_rate * tr.weight_decay)[tr.grokked.astype(bool)]))
    ax[0].plot(xs, c / xs, "k:", lw=0.8, label=r"slope $-1$")
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_xlabel(r"decay rate $\eta\lambda$ per step"); ax[0].set_ylabel("step of sustained grokking")
    ax[0].set_title("grokking step vs decay rate"); ax[0].legend(fontsize=9.5)
    ev = runs[runs.stage.isin(["B_primary", "C_operations"]) & (runs.weight_decay > 0) & runs.grokked.astype(bool)]
    d = ev.t_grok - ev.t_train99
    for a, k, title in ((ax[1], "norm", "norm alarm"), (ax[2], "fourier", "Fourier alarm")):
        fire = ev[f"warn_{k}_step"] - ev.t_train99
        for wd in [0.1, 0.3, 1.0]:
            m = (ev.weight_decay == wd) & fire.notna()
            a.scatter(d[m], fire[m], s=12, color=WD_COL[wd], label=f"wd {wd:g}")
        a.plot([100, 1.2e5], [100, 1.2e5], "k--", lw=0.7)
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel("grokking delay (steps)"); a.set_ylabel("alarm step after saturation")
        a.set_title(title)
    ax[1].legend(fontsize=9.5)
    fig.tight_layout()
    save(fig, out, "clock")


def make_all(session: Path, cfg: dict):
    session = Path(session)
    out = session / "figures"
    runs, res, logs = load(session)
    jobs = [("dataset", lambda: fig_dataset(out)), ("trajectories", lambda: fig_trajectories(runs, logs, out)),
            ("phase_diagram", lambda: fig_phase(res, out)), ("km_curves", lambda: fig_km(runs, out)),
            ("delay_vs_wd", lambda: fig_delay(runs, out)), ("norms", lambda: fig_norms(runs, logs, out)),
            ("fourier", lambda: fig_fourier(runs, logs, out)), ("onset", lambda: fig_onset(runs, out)),
            ("early_warning", lambda: fig_warning(res, runs, out)), ("ablations", lambda: fig_ablations(res, out)),
            ("mlp", lambda: fig_mlp(res, runs, logs, out)), ("runtime", lambda: fig_runtime(res, out)),
            ("clock", lambda: fig_clock(runs, out))]
    failed = []
    for name, job in jobs:
        try:
            job()
        except Exception as e:  # a figure whose runs are not finished yet is skipped and reported
            plt.close("all")
            failed.append(f"{name}: {type(e).__name__}: {e}")
    print("figures written to", out)
    for f in failed:
        print("  not drawn:", f)
    return failed
