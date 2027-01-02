"""C4.7 figures (PNG + PDF via viz.style). Drawn only from the computed tables; failures never discard tables."""

import numpy as np
import pandas as pd

from ..conditional.stats import guard_figs
from ..diagnostics import common as DU
from . import config as C

PAL = ["#2a6fbb", "#d9822b", "#3a9e5f", "#b84a62", "#7b5ea7", "#8c8c8c", "#c9a227", "#4fb3bf", "#6b4226", "#1f1f1f", "#e377c2"]
FCOL = {f: PAL[i % len(PAL)] for i, f in enumerate(C.FAMILIES)}
PRIM = {"departures": "mae", "arrivals": "mae", "status": "macro_f1"}


def _fold_matrix(vals):
    M = np.full((4, 4), np.nan)
    for (a, b), v in vals.items():
        i, j = C.FOLDS.index(a), C.FOLDS.index(b)
        M[i, j] = M[j, i] = v
    np.fill_diagonal(M, 1.0)
    return M


@guard_figs
def fig_A(io, R, ev):
    plt = DU.plt(); out = []
    x = R[(R.fold_a != "all")]
    if len(x):
        fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2), layout="constrained")
        for ax, t in zip(axs, C.TASKS):
            g = x[(x.task == t) & (x.metric == PRIM[t])].groupby(["fold_a", "fold_b"]).spearman.mean().to_dict()
            if not g and t == "status":
                g = x[(x.task == t)].groupby(["fold_a", "fold_b"]).spearman.mean().to_dict()
            M = _fold_matrix(g)
            im = ax.imshow(M, vmin=-1, vmax=1, cmap="RdBu"); ax.grid(False)
            for (i, j), v in np.ndenumerate(M):
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(C.FOLDS); ax.set_yticklabels(C.FOLDS); ax.set_title(t, fontsize=9)
        fig.colorbar(im, ax=list(axs), shrink=0.75, label="mean Spearman rank correlation")
        out.append(io.fig(fig, "A_fold_rank_correlation", "Mean Spearman correlation of candidate rankings between development folds, averaged "
                          "over compatible candidate sets (families x horizons; primary metric: MAE for flows, macro-F1 for status)."))
        g = x.groupby(["task", "fold_a", "fold_b"]).reversals.sum().reset_index()
        fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2), layout="constrained")
        for ax, t in zip(axs, C.TASKS):
            M = _fold_matrix({(r.fold_a, r.fold_b): r.reversals for r in g[g.task == t].itertuples()}); np.fill_diagonal(M, 0)
            im = ax.imshow(M, cmap="Oranges"); ax.grid(False)
            for (i, j), v in np.ndenumerate(M):
                ax.text(j, i, f"{v:.0f}" if np.isfinite(v) else "", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(C.FOLDS); ax.set_yticklabels(C.FOLDS); ax.set_title(t, fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.7)
        out.append(io.fig(fig, "A_ranking_reversals", "Number of pairwise ranking reversals between two folds (strict order swapped), summed over "
                          "candidate sets and metrics; ties excluded. Counts are not independent across metrics and horizons."))
    S = ev.scores[(ev.scores.family == "C3_baselines") & (ev.scores.horizon == 4)]
    if len(S):
        fig, axs = plt.subplots(2, 3, figsize=(10, 5.6), layout="constrained")
        for k, t in enumerate(C.TASKS):
            p = S[(S.task == t) & (S.metric == PRIM[t])].pivot_table(index="candidate", columns="fold", values="value")
            if p.empty:
                continue
            rk = p.rank(ascending=PRIM[t] != "macro_f1")
            for i, m in enumerate(rk.index):
                axs[0, k].plot(range(len(rk.columns)), rk.loc[m], marker="o", ms=4, color=PAL[i % len(PAL)], label=m)
            axs[0, k].invert_yaxis(); axs[0, k].set_xticks(range(len(rk.columns))); axs[0, k].set_xticklabels(rk.columns)
            axs[0, k].set_title(f"{t}: rank (1 = best), 60 min", fontsize=8)
            rel = (p / p.min() - 1) if PRIM[t] != "macro_f1" else (1 - p / p.max())
            im = axs[1, k].imshow(100 * rel.values, cmap="Greys", aspect="auto"); axs[1, k].grid(False)
            for (i, j), v in np.ndenumerate(100 * rel.values):
                axs[1, k].text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6, color="white" if v > 0.6 * np.nanmax(100 * rel.values) else "black")
            axs[1, k].set_yticks(range(len(rel))); axs[1, k].set_yticklabels(rel.index, fontsize=7); axs[1, k].set_xticks(range(len(rel.columns)))
            axs[1, k].set_xticklabels(rel.columns); axs[1, k].set_title(f"% worse than the fold's best ({PRIM[t]})", fontsize=8)
        axs[0, 0].legend(fontsize=6, ncol=2, frameon=False)
        out.append(io.fig(fig, "A_C3_bump_and_matrix", "C3 refit baselines at the 60-min horizon: rank by fold (top) and model-by-fold performance "
                          "relative to the fold's best model (bottom). Full eligible population, seed 0."))
    return out


@guard_figs
def fig_B(io, T):
    plt = DU.plt(); out = []
    if not len(T):
        return out
    a = T.apply(lambda r: r[f"{r.primary}_F1"], axis=1) * 100; b = T.apply(lambda r: r[f"{r.primary}_F2F4"], axis=1) * 100
    fig, ax = plt.subplots(figsize=(5.4, 4.6), layout="constrained")
    for f, g in T.groupby("family"):
        ax.scatter(a[g.index], b[g.index], s=10, alpha=0.7, color=FCOL.get(f), label=f, edgecolors="none")
    lim = np.nanpercentile(np.abs(np.r_[a, b]), 98) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color="0.6", lw=0.8, ls="--"); ax.axhline(0, color="0.5", lw=0.6); ax.axvline(0, color="0.5", lw=0.6)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("F1 relative gain (%, primary metric)"); ax.set_ylabel("pooled F2-F4 relative gain (%)")
    ax.legend(fontsize=5.5, frameon=False, ncol=2)
    out.append(io.fig(fig, "B_F1_vs_subsequent_gain", "Each point is a comparison unit (candidate vs control, task, horizon). Dashed: equal gain; "
                      "axes clipped at the 98th percentile of |gain|. Points share models and are not independent."))
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    for f, g in T[T.pos_F1].groupby("family"):
        med = [np.nanmedian(g.apply(lambda r: r[f"{r.primary}_{x}"], axis=1)) * 100 for x in C.FOLDS]
        axs[0].plot(range(4), med, marker="o", ms=3, color=FCOL.get(f), label=f"{f} (n={len(g)})")
    axs[0].axhline(0, color="0.5", lw=0.6); axs[0].set_xticks(range(4)); axs[0].set_xticklabels(C.FOLDS)
    axs[0].set_ylabel("median relative gain (%)"); axs[0].set_title("units improving on F1", fontsize=8); axs[0].legend(fontsize=5.5, frameon=False)
    ratio = (b / a)[T.pos_F1].replace([np.inf, -np.inf], np.nan).dropna().clip(-2, 3)
    axs[1].hist(ratio, bins=40, color="#2a6fbb", alpha=0.8); axs[1].axvline(1, color="k", lw=0.8, ls="--"); axs[1].axvline(0, color="0.5", lw=0.6)
    axs[1].set_xlabel("pooled F2-F4 gain / F1 gain (clipped to [-2, 3])"); axs[1].set_ylabel("units")
    axs[1].set_title("gain attenuation (< 1) or amplification (> 1)", fontsize=8)
    out.append(io.fig(fig, "B_trajectories_and_attenuation", "Left: median per-fold gain of units that improved on F1, by family. Right: "
                      "distribution of the ratio of the pooled F2-F4 gain to the F1 gain for the same units."))
    M = np.full((4, 4), np.nan)
    for i, fa in enumerate(C.FOLDS):
        for j, fb in enumerate(C.FOLDS):
            g1 = T.apply(lambda r: r[f"{r.primary}_{fa}"], axis=1); g2 = T.apply(lambda r: r[f"{r.primary}_{fb}"], axis=1)
            ok = np.isfinite(g1) & np.isfinite(g2); M[i, j] = (np.sign(g1[ok]) == np.sign(g2[ok])).mean()
    fig, ax = plt.subplots(figsize=(3.8, 3.3), layout="constrained")
    im = ax.imshow(M, vmin=0.5, vmax=1, cmap="Greens"); ax.grid(False)
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(C.FOLDS); ax.set_yticklabels(C.FOLDS)
    fig.colorbar(im, ax=ax, shrink=0.8, label="share of units with the same gain sign")
    out.append(io.fig(fig, "B_sign_agreement", f"Share of the {len(T)} comparison units whose primary-metric gain has the same sign in both folds."))
    x = T[T.family.isin(["C46_temporal", "C4_representation"]) & (T.horizon == 4)]
    if len(x):
        x = x.assign(g1=a[x.index], g24=b[x.index]).sort_values("g1")
        fig, ax = plt.subplots(figsize=(6.4, 0.24 * len(x) + 1.2), layout="constrained")
        y = np.arange(len(x))
        ax.scatter(x.g1, y, color="#d9822b", s=14, label="F1 (discovery)"); ax.scatter(x.g24, y, color="#2a6fbb", s=14, label="pooled F2-F4")
        for i, r in enumerate(x.itertuples()):
            ax.plot([r.g1, r.g24], [i, i], color="0.7", lw=0.8)
        ax.axvline(0, color="0.5", lw=0.6); ax.axvline(1, color="0.7", lw=0.6, ls="--")
        ax.set_yticks(y); ax.set_yticklabels([f"{r.task[:3]} {r.candidate} vs {r.control}" for r in x.itertuples()], fontsize=6)
        ax.set_xlabel("relative gain (%)"); ax.legend(fontsize=6, frameon=False)
        out.append(io.fig(fig, "B_forest_key_modifications", "Temporal-source (C4.6-C) and representation (C4-B) modifications at 60 min: F1 gain "
                          "vs pooled F2-F4 gain (point estimates; per-fold uncertainty is not available for C4.6-C). Dashed: 1% registered minimum."))
    return out


@guard_figs
def fig_C(io, Dd, TH):
    plt = DU.plt(); out = []
    s1 = Dd[Dd.strategy == "S1"]
    rules = [r for r in ("0.01", "decision") if r in set(s1.rule)]
    if rules:
        fig, axs = plt.subplots(1, len(rules), figsize=(4.2 * len(rules), 2.9), layout="constrained", squeeze=False)
        for ax, rule in zip(axs[0], rules):
            g = s1[(s1.rule == rule) & (s1.promoted.notna())]
            M = np.array([[((g.promoted == p) & (g.outcome == o)).sum() for o in ("favourable", "unfavourable", "inconclusive")] for p in (True, False)])
            ax.imshow(M, cmap="Blues"); ax.grid(False)
            for (i, j), v in np.ndenumerate(M):
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8)
            ax.set_xticks(range(3)); ax.set_xticklabels(["favourable", "unfavourable", "inconclusive"], fontsize=7)
            ax.set_yticks(range(2)); ax.set_yticklabels(["promoted", "rejected"], fontsize=7)
            ax.set_title(f"rule: {'>= 1%' if rule == '0.01' else 'registered / >= 1%'}", fontsize=8)
        out.append(io.fig(fig, "C_confusion", "S1 screening (discover on F1) vs the registered outcome on F2-F4 (raw unit counts; inconclusive "
                          "outcomes kept separate). Units share models and are not independent."))
    t = TH[(TH.strategy == "S1") & TH.rule.isin(["0.0", "0.01", "0.02", "0.03"]) & (TH.get("task", pd.Series("all", index=TH.index)) == "all")] \
        if "task" in TH else TH[(TH.strategy == "S1") & TH.rule.isin(["0.0", "0.01", "0.02", "0.03"])]
    if len(t):
        t = t.sort_values("rule"); xs = [float(r) * 100 for r in t.rule]
        fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
        for col, lab, c in (("precision", "precision (preservation)", "#2a6fbb"), ("recall", "recall", "#3a9e5f"),
                            ("false_promotion_prop", "false-promotion proportion", "#b84a62")):
            ax.plot(xs, t[col], marker="o", label=lab, color=c)
        ax.set_xlabel("F1 screening threshold (% gain on every primary metric)"); ax.set_ylim(0, 1.02); ax.legend(fontsize=7, frameon=False)
        out.append(io.fig(fig, "C_threshold_sensitivity", "Descriptive threshold sensitivity of S1 screening (all units). No threshold was selected "
                          "from this plot; the registered rule is fixed in advance."))
    tk = TH[(TH.strategy == "S1") & (TH.rule == "decision") & TH.get("task", pd.Series(dtype=str)).isin(C.TASKS)] if "task" in TH else pd.DataFrame()
    if len(tk):
        fig, ax = plt.subplots(figsize=(5.0, 3.0), layout="constrained")
        xs = np.arange(len(tk))
        ax.bar(xs - 0.2, tk.precision, 0.4, label="precision", color="#2a6fbb"); ax.bar(xs + 0.2, tk.false_promotion_prop, 0.4, label="false promotion", color="#b84a62")
        for i, r in enumerate(tk.itertuples()):
            ax.text(i, 1.02, f"n={r.promoted}", ha="center", fontsize=7)
        ax.set_xticks(xs); ax.set_xticklabels(tk.task); ax.set_ylim(0, 1.12); ax.legend(fontsize=7, frameon=False)
        out.append(io.fig(fig, "C_task_reliability", "Task-specific S1 screening reliability (registered rule where available, else >= 1%); n = promoted units."))
    return out


@guard_figs
def fig_DE(io, SEL, STR):
    plt = DU.plt(); out = []
    if len(SEL):
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained")
        for i, s in enumerate(("S1", "S2", "S3")):
            g = SEL[SEL.strategy == s].rel_regret * 100
            if len(g):
                axs[0].hist(g, bins=30, alpha=0.6, color=PAL[i], label=f"{s} (n={len(g)})")
        axs[0].set_xlabel("relative selection regret (%)"); axs[0].set_ylabel("candidate sets"); axs[0].legend(fontsize=7, frameon=False)
        g = SEL[(SEL.strategy == "S1") & SEL.optimism.notna()]
        fams = sorted(g.family.unique())
        if fams:
            axs[1].boxplot([g[g.family == f].optimism * 100 for f in fams], vert=False, tick_labels=fams)
            axs[1].axvline(0, color="0.5", lw=0.6); axs[1].set_xlabel("selection optimism: F1 gain - F2-F4 gain (pp)"); axs[1].tick_params(axis="y", labelsize=6)
        g = SEL[SEL.strategy == "S1"]
        axs[2].scatter(g.oracle_eval, g.selected_eval, s=10, c=[FCOL.get(f) for f in g.family]); lo, hi = np.nanmin(g.oracle_eval), np.nanmax(g.oracle_eval)
        axs[2].plot([lo, hi], [lo, hi], color="0.6", ls="--", lw=0.8)
        axs[2].set_xlabel("retrospective oracle (F2-F4)"); axs[2].set_ylabel("F1-selected candidate (F2-F4)")
        out.append(io.fig(fig, "D_regret_optimism", "Left: relative regret of selecting the best candidate on the screening folds, evaluated on the "
                          "remaining folds, vs the retrospective oracle (not an available prospective rule). Middle: selection optimism (S1). "
                          "Right: S1-selected vs oracle evaluation score (primary metric)."))
    s = STR[STR.strategy.isin(["S1", "S2", "S3", "S1@F3F4", "S1@F4", "S2@F4"])] if len(STR) else STR
    if len(s):
        fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
        for ax, col, lab in zip(axs, ("precision", "false_promotion_prop", "median_rel_regret"), ("precision", "false-promotion proportion", "median relative regret")):
            ax.scatter(s.screening_cost_share, s[col], color="#2a6fbb")
            for r in s.itertuples():
                ax.annotate(r.strategy, (r.screening_cost_share, getattr(r, col)), fontsize=7, xytext=(3, 3), textcoords="offset points")
            ax.set_xlabel("screening cost share of a 4-fold evaluation"); ax.set_ylabel(lab)
        out.append(io.fig(fig, "E_strategy_comparison", "Screening strategies: reliability vs the share of four-fold cost spent on screening (C3 B06+B09 "
                          "measured seconds per fold). '@' strategies evaluate on a common later population for a fair comparison."))
    return out


@guard_figs
def fig_F(io, SUM, PAIRS):
    plt = DU.plt(); out = []
    if len(SUM):
        fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.2), layout="constrained")
        cols = ["demand_per_station_bin", "flow_missing_share", "status_unknown_share", "empty_share", "full_share"]
        V = SUM.set_index("fold")[cols]
        (V / V.mean()).T.plot.bar(ax=axs[0], color=PAL[:4], width=0.8)
        axs[0].set_ylabel("relative to the mean over folds"); axs[0].tick_params(axis="x", labelsize=6, rotation=20); axs[0].legend(fontsize=6, frameon=False)
        p = PAIRS[PAIRS.fold_a.isin(C.FOLDS)] if len(PAIRS) else PAIRS
        if len(p) and "single_fold_sign_agreement" in p:
            axs[1].scatter(p.activity_wasserstein, p.single_fold_sign_agreement, color="#2a6fbb")
            for r in p.itertuples():
                axs[1].annotate(f"{r.fold_a}-{r.fold_b}", (r.activity_wasserstein, r.single_fold_sign_agreement), fontsize=7, xytext=(3, 3), textcoords="offset points")
            axs[1].set_xlabel("station-activity Wasserstein distance"); axs[1].set_ylabel("single-fold gain sign agreement")
        out.append(io.fig(fig, "F_heterogeneity", "Left: outer-month characteristics of F1-F4. Right: fold-pair distribution distance vs the share of "
                          "comparison units keeping their gain sign between the two folds (6 dependent pairs; descriptive only)."))
    return out
