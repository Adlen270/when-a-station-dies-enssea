"""UM-C45-E: selective parameter sharing among departures (D), arrivals (A) and status (S).

Configurations (pilot.TASK_CONFIGS): independent (3 encoders, reference, B09 size), full_shared (1 encoder, 3 heads), flow_shared
(D+A encoder, separate status encoder), structured_flow ((Q, p) flow encoder from C45-C, separate status) - the last only when
C45-C supports a structured representation (pre-registered condition). Every configuration: identical batches, seeds, steps,
optimiser, learning rate, clipping, loss-scaling rule, inner train/holdout boundary; parameter totals matched within 5%.
Measured: holdout loss/metric per task (transfer = relative change vs independent, per seed), learning curves, gradient cosine
distributions every `pilot_probe_every` steps on every multi-task encoder, gradient-norm imbalance, conflict frequency, lookahead
affinity (Fifty et al. 2021) every `pilot_affinity_every` steps. Negative transfer is judged on holdout losses only, never on
gradient conflict alone.
"""

import numpy as np
import pandas as pd

from ..diagnostics import common as DU
from . import config as C
from . import pilot as PI
from . import stats as ST


def structured_supported(ctx):
    pr = ctx.progress.get("C", {})
    return any(f.get("finding_id") == "C45-C-q_p" and f.get("status") in ("supported_candidate", "requires_C5_confirmation")
               for f in pr.get("findings", []) if isinstance(f, dict))


def run(ctx):
    io = DU.IO(ctx.out, "E")
    cfg = dict(PI.TASK_CONFIGS)
    if not structured_supported(ctx):
        cfg.pop("structured_flow")
        ctx.log("    E: structured_flow omitted (C45-C did not support the (Q, p) representation)")
    res, curves, grads, aff, params = PI.train(ctx, cfg, True, "E-pilot", grad_stats=True)
    R = io.table("pilot_results", res); io.table("learning_curves", curves); GR = io.table("gradient_statistics", grads)
    R = R[R.status == "completed"] if len(R) else R                          # interrupted / not-started runs are never compared
    AF = io.table("lookahead_affinity", aff); PA = io.table("parameter_counts", params)
    metrics = {"D": "nll_D", "A": "nll_A", "S": "ce_S"}
    T = []
    ref = R[R.config == "independent"].set_index("seed") if len(R) else R
    for c in (R.config.unique() if len(R) else []):
        x = R[R.config == c].set_index("seed")
        x = x[x.index.isin(ref.index)]
        for t, m in metrics.items():
            for s in x.index:
                T.append(dict(config=c, task=t, seed=int(s), rel_change=float(x.loc[s, m] / ref.loc[s, m] - 1),
                              macro_f1_S=float(x.loc[s, "macro_f1_S"]) if t == "S" else np.nan))
    TM = io.table("transfer_matrix", T)
    conf = []
    for c in GR.config.unique() if len(GR) else []:
        x = GR[GR.config == c]
        for col in [k for k in x.columns if k.startswith("cos_")]:
            v = x[col].dropna()
            if len(v):
                conf.append(dict(config=c, pair=col[4:], n_observations=len(v), mean_cos=float(v.mean()), conflict_freq=float((v < 0).mean()),
                                 q10=float(v.quantile(0.1)), q90=float(v.quantile(0.9)), median_norm_ratio=float(x.norm_ratio.median())))
    CF = io.table("gradient_conflict_summary", conf)
    findings = []
    if len(TM):
        piv = TM.groupby(["config", "task"]).rel_change.agg(["mean", "max"]).reset_index()
        good = [c for c in TM.config.unique() if c != "independent" and (TM[TM.config == c].rel_change < 0).all()]
        findings.append(ST.finding("C45-E1", "E", "Task transfer under matched parameter budgets (holdout loss vs independent encoders)",
                                   "; ".join(f"{r.config} {r.task}: mean {r['mean']:+.4f} (worst seed {r['max']:+.4f})" for _, r in piv.iterrows()
                                             if r.config != "independent"),
                                   f"configs improving every task in every seed: {good}", f"F1 inner holdout, {ctx.S['pilot_holdout']} origins",
                                   ST.PROTO_EXPL, f"{len(ctx.S['pilot_seeds'])} seeds x {ctx.S['pilot_steps']} steps",
                                   "short training; loss scaling rule; head initialisation", "task grouping",
                                   "independent encoders (matched parameters)", f"{R.train_seconds.sum():.0f} s",
                                   "adopt a grouping in C5 only if it is non-negative for every task (registered C5 test)",
                                   "requires_C5_confirmation" if good else "inconclusive", "neural_pilot_exploratory"))
    if len(CF):
        findings.append(ST.finding("C45-E2", "E", "Gradient compatibility over training (cosine, conflict, norm imbalance, affinity)",
                                   "; ".join(f"{r.config} {r.pair}: mean cos {r.mean_cos:+.3f}, conflict {r.conflict_freq:.2f} (n={r.n_observations})"
                                             for r in CF.itertuples()),
                                   f"max conflict frequency {CF.conflict_freq.max():.2f}", "multi-task encoders", ST.PROTO_EXPL,
                                   f"{len(ctx.S['pilot_seeds'])} seeds", "conflict is optimisation interference, not negative transfer",
                                   "gradient surgery (only if conflict AND negative transfer)", "none", "included in E1",
                                   "no PCGrad unless conflict co-occurs with measured negative transfer", "descriptive", "descriptive"))
    figs = figures(io, TM, GR, AF, pd.DataFrame(curves))
    return findings, figs


@ST.guard_figs
def figures(io, TM, GR, AF, CU):
    plt = DU.plt()
    figs = []
    if len(TM):
        piv = TM.groupby(["config", "task"]).rel_change.mean().unstack().reindex(columns=["D", "A", "S"])
        fig, ax = plt.subplots(figsize=(4.4, 0.45 * len(piv) + 1.4), layout="constrained")
        lim = max(np.nanmax(np.abs(piv.values)), 1e-3)
        im = ax.imshow(-piv.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:+.3f}", ha="center", va="center", fontsize=6.5)
        ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index, fontsize=7)
        ax.set_xticks(range(3)); ax.set_xticklabels(["departures", "arrivals", "status"], fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8, label="transfer (blue = lower holdout loss)")
        figs.append(io.fig(fig, "E_transfer_matrix", "Relative holdout-loss change vs independent encoders (negative = beneficial "
                           "transfer), mean over seeds; parameter totals matched within 5%."))
    if len(GR):
        cols = [c for c in GR.columns if c.startswith("cos_")]
        fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.6), layout="constrained")
        for c in cols:
            for cfg, x in GR.groupby("config"):
                if x[c].notna().any():
                    g = x.groupby("step")[c].mean()
                    axs[0].plot(g.index, g.values, lw=1, label=f"{cfg}: {c[4:].replace('_', ' vs ')}")
        axs[0].axhline(0, color="#888", lw=0.6); axs[0].set_xlabel("step"); axs[0].set_ylabel("gradient cosine")
        axs[0].legend(fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
        for cfg, x in GR.groupby("config"):
            axs[1].plot(x.groupby("step").norm_ratio.mean(), lw=1, label=cfg)
        axs[1].set_yscale("log"); axs[1].set_xlabel("step"); axs[1].set_ylabel("max/min task gradient norm")
        axs[1].legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False)
        figs.append(io.fig(fig, "E_gradient_compatibility", "Per-task gradients on each shared encoder every probe step (mean over "
                           "seeds). Conflict (cosine < 0) is interference, not evidence of negative transfer."))
    if len(CU):
        fig, axs = plt.subplots(1, 3, figsize=(9.0, 3.0), layout="constrained")
        for ax, m in zip(axs, ("nll_D", "nll_A", "ce_S")):
            if m not in CU:
                continue
            for cfg, x in CU.groupby("config"):
                g = x.groupby("step")[m].mean()
                ax.plot(g.index, g.values, marker="o", ms=2.5, lw=1, label=cfg)
            ax.set_title(m, fontsize=8); ax.set_xlabel("step")
        axs[0].legend(fontsize=6)
        figs.append(io.fig(fig, "E_learning_curves", "Inner-holdout losses during the pilot (subset of holdout origins until the final step)."))
    return figs
