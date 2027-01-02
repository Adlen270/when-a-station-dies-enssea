"""UM-C4-A: residual intelligence and error decomposition on the saved out-of-fold predictions (flows).

Everything is computed on the C0 'full' eligible population of each outer month. Subgroups are defined from information
available in the fold's training window (station activity, zero frequency, capacity, peak threshold) or from the calendar,
except 'target zero/positive' and 'abrupt change', which are outcome-defined and labelled descriptive.
Oracle selection is NON-DEPLOYABLE (uses the outcome). The deployable comparison is a convex ensemble whose weights are
estimated on the previous fold's outer month (strictly earlier observations) and evaluated on the next fold.
"""

import itertools

import numpy as np
import pandas as pd

from . import common as U
from . import config as C

GROUP_MODELS = ("B02", "B05", "B06", "B09", "B13", "B14", "B15", "B09NR")
ENS = ("B02", "B05", "B06", "B09")


def station_stats(ctx, fold, task):
    E = ctx.R.folds[fold]["train"][1]
    j = C.FLOW.index(task)
    f = ctx.D.flows[:E, :, j]
    v = ctx.D.fv[:E].float()[:, None]
    n = v.sum()
    mean = ((f * v).sum(0) / n).cpu().numpy()
    zero = (((f == 0).float() * v).sum(0) / n).cpu().numpy()
    q95 = np.quantile(f[ctx.D.fv[:E]].cpu().numpy(), 0.95, axis=0)
    return dict(mean=mean, zero=zero, q95=np.maximum(q95, 1.0), cap=np.asarray(ctx.D.cap, float))


def quint(x):
    r = pd.Series(x).rank(method="first").values
    return np.minimum((5 * (r - 1) / len(x)).astype(int), 4)


def groups(ctx, k, st):
    """dict name -> (n, H, N) int codes (or broadcastable) + labels."""
    o = k["origins"]
    n, Hn, N = k["y"].shape
    _, tt = U.eligible_target_indices(o, C.H, k["task"], k["masks"]["full"], ctx.D.T)
    hour = ctx.D.np_hour[tt][..., None]; day = ctx.D.np_daytype[tt][..., None]
    hb = np.digitize(hour, [6, 10, 16, 20])                                   # night, AM peak, midday, PM peak, evening
    y = k["y"].astype(np.float32)
    lastobs = ctx.D.flows[o - 1, :, C.FLOW.index(k["task"])].cpu().numpy()[:, None]
    g = {"activity_quintile": np.broadcast_to(quint(st["mean"]), (n, Hn, N)),
         "zero_freq_quintile": np.broadcast_to(quint(st["zero"]), (n, Hn, N)),
         "capacity_quintile": np.broadcast_to(quint(st["cap"]), (n, Hn, N)),
         "hour_block": np.broadcast_to(hb, (n, Hn, N)), "daytype": np.broadcast_to(day, (n, Hn, N)),
         "peak_vs_station_q95": (y >= st["q95"]).astype(int),
         "target_zero[outcome]": (y > 0).astype(int),
         "abrupt_change_ge3[outcome]": (np.abs(y - lastobs) >= 3).astype(int)}
    return g


def decompose(ctx, k, st, models):
    rows = []
    m = k["masks"]["full"]
    y = k["y"].astype(np.float32)
    g = groups(ctx, k, st)
    for mid in models:
        ae = np.abs(k["preds"][mid] - y)
        e = k["preds"][mid] - y
        for hi, h in enumerate(C.H):
            mk = m[:, hi]
            aeh, eh = ae[:, hi][mk], e[:, hi][mk]                       # masked once per (model, horizon)
            tot_e, tot_n = aeh.sum(), mk.sum()
            for gname, codes in g.items():
                c = np.asarray(codes[:, hi])[mk]
                vals, inv = np.unique(c, return_inverse=True)
                ns_, se_, sb_ = np.bincount(inv), np.bincount(inv, aeh), np.bincount(inv, eh)
                for j, v in enumerate(vals):
                    ns, se = int(ns_[j]), se_[j]
                    rows.append(dict(fold=k["fold"], task=k["task"], model=mid, horizon=h, group=gname, value=int(v), n=ns,
                                     support_share=ns / tot_n, error_share=se / tot_e, excess=se / tot_e - ns / tot_n,
                                     mae=se / ns, bias=float(sb_[j] / ns), overall_mae=tot_e / tot_n))
    return rows


def concentration(k, mid):
    m = k["masks"]["full"]
    ae = np.where(m, np.abs(k["preds"][mid] - k["y"]), 0).sum((0, 1))
    s = np.sort(ae)[::-1]
    cs = np.cumsum(s) / s.sum()
    N = len(s)
    gini = 1 - 2 * np.trapezoid(np.r_[0, np.cumsum(np.sort(ae)) / ae.sum()], dx=1 / N)
    cells = np.sort(np.abs(k["preds"][mid] - k["y"])[m])[::-1]
    cc = np.cumsum(cells) / cells.sum()
    return dict(top10pct_station_share=float(cs[max(int(0.1 * N) - 1, 0)]), top20pct_station_share=float(cs[max(int(0.2 * N) - 1, 0)]),
                gini_station=float(gini), top1pct_cell_share=float(cc[max(int(0.01 * len(cc)) - 1, 0)]),
                top10pct_cell_share=float(cc[max(int(0.1 * len(cc)) - 1, 0)])), cs


def complementarity(k, models):
    m = k["masks"]["full"]
    rows = []
    for hi, h in enumerate(C.H):
        E = {mid: (k["preds"][mid][:, hi] - k["y"][:, hi])[m[:, hi]] for mid in models}
        for a, b in itertools.combinations(models, 2):
            ea, eb = E[a], E[b]
            qa, qb = np.quantile(np.abs(ea), 0.9), np.quantile(np.abs(eb), 0.9)
            fa, fb = np.abs(ea) >= qa, np.abs(eb) >= qb
            rows.append(dict(fold=k["fold"], task=k["task"], horizon=h, a=a, b=b, residual_corr=float(np.corrcoef(ea, eb)[0, 1]),
                             shared_top10_failure=float((fa & fb).mean() / max(fa.mean(), 1e-12)), a_better_share=float((np.abs(ea) < np.abs(eb)).mean())))
    return rows


def oracle_and_ensembles(k, models, unit, n_units, B, weights_prev=None):
    """Per horizon: oracle (non-deployable), equal-weight ensembles, and previous-fold convex weights (deployable)."""
    m = k["masks"]["full"]
    y = k["y"].astype(np.float32)
    rows, W = [], {}
    for hi, h in enumerate(C.H):
        mk = m[:, hi]
        P = np.stack([k["preds"][mid][:, hi] for mid in models])            # (M, n, N)
        ae = np.abs(P - y[:, hi][None])
        base = ae[models.index("B09")] if "B09" in models else ae[0]
        sb, cb = U.day_sums(base, mk, unit, n_units)
        cands = {"oracle_min_abs_error[nondeployable]": ae.min(0), "mean_B05_B09": np.abs(P[[models.index("B05"), models.index("B09")]].mean(0) - y[:, hi])}
        if weights_prev is not None and h in weights_prev:
            w = np.asarray(weights_prev[h])
            cands["prev_fold_convex_weights"] = np.abs(np.tensordot(w, P, 1) - y[:, hi])
        # weights fitted on THIS fold are only stored for the next fold (never evaluated here)
        best, bw = np.inf, None
        for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(models) - 1):
            if sum(w) > 1 + 1e-9:
                continue
            ww = np.r_[w, 1 - sum(w)]
            v = np.abs(np.tensordot(ww, P[:, ::4], 1) - y[::4, hi])[mk[::4]].mean()    # every 4th origin to fit (documented)
            if v < best:
                best, bw = v, ww
        W[h] = bw.tolist()
        for name, a in cands.items():
            sa, ca = U.day_sums(a, mk, unit, n_units)
            est, lo, hi_ = U.paired_rel_gain(sa, ca, sb, cb, B)
            rows.append(dict(fold=k["fold"], task=k["task"], horizon=h, method=name, mae=float(a[mk].mean()), reference="B09",
                             rel_gain_vs_B09=est, ci_lo=lo, ci_hi=hi_))
    return rows, W


def run(ctx):
    io = U.IO(ctx.out, "A")
    S = ctx.S
    dec, comp, conc, ens, mm, curves, findings, c3b = [], [], [], [], [], {}, [], []
    prevW = {}
    for task in C.FLOW:
        for fold in S["folds"]:
            k = ctx.load(fold, task, C.C3_MODELS + C.C3B_MODELS)
            if k is None or not k["preds"]:
                ctx.log(f"  A: no predictions for {fold}/{task}"); continue
            st = station_stats(ctx, fold, task)
            models = [x for x in GROUP_MODELS if x in k["preds"]]
            a = ctx.R.folds[fold]["validation"][0]
            unit = U.day_units(k["origins"], a); nu = int(unit.max()) + 1
            mfull = k["masks"]["full"]
            for mid, p in k["preds"].items():
                e = p - k["y"]
                for hi, h in enumerate(C.H):
                    mk = mfull[:, hi]
                    st_mae = np.where(mk, np.abs(e[:, hi]), 0).sum(0) / np.maximum(mk.sum(0), 1)
                    mm.append(dict(fold=fold, task=task, model=mid, horizon=h, mae=float(np.abs(e[:, hi])[mk].mean()),
                                   rmse=float(np.sqrt((e[:, hi] ** 2)[mk].mean())), bias=float(e[:, hi][mk].mean()),
                                   station_macro_mae=float(st_mae[mk.sum(0) > 0].mean()), n=int(mk.sum())))
            dec += decompose(ctx, k, st, models)
            comp += complementarity(k, models)
            for mid in [x for x in ("B05", "B09") if x in k["preds"]]:
                c, cs = concentration(k, mid)
                conc.append(dict(fold=fold, task=task, model=mid, **c)); curves[(fold, task, mid)] = cs
            if "B09NR" in k["preds"]:
                for mid in ("B13", "B14", "B15"):
                    if mid not in k["preds"]:
                        continue
                    for hi, h in enumerate(C.H):
                        mk = mfull[:, hi]
                        sa, ca = U.day_sums(np.abs(k["preds"][mid][:, hi] - k["y"][:, hi]), mk, unit, nu)
                        sb, cb = U.day_sums(np.abs(k["preds"]["B09NR"][:, hi] - k["y"][:, hi]), mk, unit, nu)
                        g_, lo, hi_ = U.paired_rel_gain(sa, ca, sb, cb, S["boot"])
                        c3b.append(dict(fold=fold, task=task, model=mid, horizon=h, rel_mae_gain_vs_B09NR=g_, ci_lo=lo, ci_hi=hi_))
            if all(x in k["preds"] for x in ENS):
                r, W = oracle_and_ensembles(k, list(ENS), unit, nu, S["boot"], prevW.get(task))
                ens += r; prevW[task] = W
            if fold == S["discovery_fold"]:
                ctx.keep[("A_station", task)] = dict(st=st, k={m_: np.where(mfull, np.abs(k["preds"][m_] - k["y"]), 0).sum((0, 1)) / np.maximum(mfull.sum((0, 1)), 1)
                                                            for m_ in k["preds"]}, bias=None)
                if "B09" in k["preds"]:
                    _, tt = U.eligible_target_indices(k["origins"], C.H, task, mfull, ctx.D.T)
                    e = np.where(mfull, k["preds"]["B09"] - k["y"], np.nan)
                    key = ctx.D.np_daytype[tt] * 24 + ctx.D.np_hour[tt]
                    ctx.keep[("A_heat", task)] = pd.DataFrame(dict(key=np.repeat(key[..., None], e.shape[2], 2).ravel(), h=np.broadcast_to(
                        np.asarray(C.H)[None, :, None], e.shape).ravel(), e=e.ravel())).dropna().groupby(["h", "key"]).e.mean()
            ctx.free()
    MM = io.table("model_metrics", mm); DEC = io.table("subgroup_decomposition", dec); io.table("complementarity", comp)
    io.table("concentration", conc); ENSD = io.table("oracle_and_ensembles", ens); C3BD = io.table("c3b_vs_B09NR", c3b)
    if len(C3BD):
        g = C3BD.groupby(["model", "task"]).agg(gain=("rel_mae_gain_vs_B09NR", "mean"), lo=("ci_lo", "min"), hi=("ci_hi", "max"))
        findings.append(U.finding("C4-A4", "A", "C3B spatio-temporal architectures vs the matched no-refit GRU control (B09NR)",
                                  f"rel. MAE gain vs B09NR (mean over horizons; CI range over horizons): "
                                  f"{ {f'{a}/{b}': (round(r.gain, 4), round(r.lo, 4), round(r.hi, 4)) for (a, b), r in g.iterrows()} }",
                                  f"best {g.gain.max():.4f}", "F1 outer month, all stations", "paired day-block bootstrap per horizon",
                                  "single fold, seed 0, 3-epoch cap (exploratory)", "short training; parameter counts differ (see C3B)",
                                  "graph propagation module (only if C4-C graph-specific information is supported)", "B09NR",
                                  "none (existing predictions)", "requires matched C5 confirmation", "requires_C5_confirmation"))
    CM = pd.DataFrame(comp)
    if len(CM):
        gm = CM[CM.a.isin(["B13", "B14", "B15", "B09NR"]) & CM.b.isin(["B13", "B14", "B15", "B09NR"])]
        gx = CM[CM.a.isin(["B05", "B09"]) & CM.b.isin(["B05", "B09"])]
        if len(gm):
            findings.append(U.finding("C4-A5", "A", "Residuals of the graph models and their GRU control are highly correlated (shared failures)",
                                      f"mean pairwise residual corr among B13/B14/B15/B09NR {gm.residual_corr.mean():.3f} (min {gm.residual_corr.min():.3f}); "
                                      f"B05-B09 {gx.residual_corr.mean():.3f}; shared top-10% failures {gm.shared_top10_failure.mean():.3f}",
                                      f"{gm.residual_corr.mean():.3f}", "F1, flows, all horizons", "descriptive", "single fold",
                                      "common inputs/targets; errors dominated by unpredictable count noise", "diversity via different information "
                                      "(seasonal anchors, inventory) rather than more propagation", "none", "none", "descriptive", "descriptive"))
    # ---- findings
    if len(DEC):
        top = DEC[(DEC.model == "B09") & ~DEC.group.str.contains("outcome")].groupby(["task", "group", "value"]).agg(
            excess=("excess", "mean"), support=("support_share", "mean"), mae=("mae", "mean"), n=("n", "sum")).reset_index()
        top = top[top.support >= 0.02].sort_values("excess", ascending=False).head(8)
        io.table("top_weaknesses_B09", top)
        if len(top):
            t0 = top.iloc[0]
            findings.append(U.finding("C4-A1", "A", "Error concentrated in high-activity / peak subgroups (largest error excess with >=2% support)",
                                      f"B09 top excess: {t0.task} {t0.group}={t0.value}: error share exceeds support share by {t0.excess:.3f}",
                                      f"excess {t0.excess:.3f}", f"{int(t0.n)} cells (all folds/horizons)", "descriptive", "all available folds",
                                      "activity level, count scale (MAE grows with mean)", "station-identity / local scale components",
                                      "station-normalised error and station fixed-effect probe (C)", "none", "descriptive", "descriptive"))
    if len(ENSD):
        ag = ENSD[ENSD.method == "prev_fold_convex_weights"].groupby(["fold"]).rel_gain_vs_B09.mean().to_dict()
        ci = {f: (g.ci_lo.mean(), g.ci_hi.mean()) for f, g in ENSD[ENSD.method == "prev_fold_convex_weights"].groupby("fold")}
        orc = ENSD[ENSD.method.str.startswith("oracle")].rel_gain_vs_B09.mean()
        if ag:
            stt = C.classify(ag, ci)
            findings.append(U.finding("C4-A2", "A", "Complementary errors across naive/tabular/recurrent models are exploitable by a fixed convex blend",
                                      f"previous-fold weights: rel. MAE gain vs B09 by fold {json_round(ag)}; oracle bound (non-deployable) {orc:.3f}",
                                      f"mean {np.mean(list(ag.values())):.4f}", "F2-F4 outer months, all eligible cells", "paired day-block bootstrap (mean CI per fold)",
                                      f"{sum(v > 0 for v in ag.values())}/{len(ag)} folds positive", "weights estimated on one earlier month; horizon-specific",
                                      "horizon-conditioned fusion of seasonal (B05-like) and recurrent branches", "B09 alone", "negligible (inference)",
                                      "accept for C5 investigation" if stt in ("supported_candidate", "requires_C5_confirmation") else "defer", stt))
    if len(MM):
        g = MM[MM.model.isin(["B05", "B09"]) & (MM.horizon == 12)].pivot_table(index=["task", "fold"], columns="model", values="mae").dropna()
        if len(g):
            rel = (1 - g.B09 / g.B05).groupby(level=1).mean().to_dict()
            nb = sum(v < S.get("threshold", 0.01) for v in rel.values())
            st3 = ("supported_candidate" if nb == len(rel) and len(rel) >= 3 else "requires_C5_confirmation" if nb == len(rel)
                   else "rejected" if nb == 0 else "inconclusive")
            findings.append(U.finding("C4-A3", "A", "Recurrent model loses its advantage over the seasonal profile at 180 min",
                                      f"1 - MAE(B09)/MAE(B05) at h=12 by fold: {json_round(rel)}", f"mean {np.mean(list(rel.values())):.4f}",
                                      "all folds, both flow tasks", "fold spread", f"{sum(v < 0.01 for v in rel.values())}/{len(rel)} folds below +1%",
                                      "B09 refit with a 96-step window lacks weekly context", "explicit seasonal-anchor channels / horizon-conditioned fusion",
                                      "B09 vs B09 + seasonal channels (matched)", "small", "accept for C5 investigation" if st3 != "rejected" else "no action", st3))
    figs = figures(ctx, io, MM, curves, comp)
    return findings, figs


def json_round(d):
    return {k: round(float(v), 4) for k, v in d.items()}


@U.guard_figs
def figures(ctx, io, MM, curves, comp):
    plt = U.plt()
    from ..viz import style
    out = []
    for task in C.FLOW:
        z = ctx.keep.get(("A_station", task))
        if z and "B09" in z["k"] and "B05" in z["k"]:
            r = z["k"]["B09"] / np.maximum(z["k"]["B05"], 1e-9) - 1
            fig, ax = plt.subplots(figsize=(4.6, 5))
            lim = float(np.nanpercentile(np.abs(r), 95)) or 0.1
            sc = ax.scatter(ctx.D.lon, ctx.D.lat, c=np.clip(r, -lim, lim), cmap="RdBu_r", vmin=-lim, vmax=lim, s=7, lw=0)
            fig.colorbar(sc, ax=ax, shrink=0.7, label="MAE(B09)/MAE(B05) - 1 (all horizons)")
            ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title(f"{task}: where the GRU beats the seasonal profile")
            ax.set_aspect(1.3)
            out.append(io.fig(fig, f"A_superiority_map_{task}", f"{ctx.S['discovery_fold']} outer month, C0 full population; blue = B09 better. "
                              "Descriptive; station noise not shown."))
    if curves:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        for (fold, task, mid), cs in curves.items():
            if fold != ctx.S["discovery_fold"]:
                continue
            ax.plot(np.arange(1, len(cs) + 1) / len(cs) * 100, cs * 100, color=U.MODEL_COLORS[mid], ls="-" if task == "departures" else "--",
                    label=f"{mid} {task}")
        ax.plot([0, 100], [0, 100], color=style.LIGHT, lw=0.8)
        ax.set_xlabel("stations ranked by total absolute error (%)"); ax.set_ylabel("cumulative share of error (%)"); ax.legend(fontsize=7)
        out.append(io.fig(fig, "A_pareto", "Error concentration across stations (discovery fold, all horizons)."))
    if ("A_heat", "departures") in ctx.keep:
        s = ctx.keep[("A_heat", "departures")]
        fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.6), sharey=True)
        for ax, h in zip(axs, (1, 12)):
            v = s.loc[h].reindex(range(72)).values.reshape(3, 24)
            lim = np.nanmax(np.abs(v)) or 0.1
            im = ax.imshow(v, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["workday", "Saturday", "Sun/holiday"]); ax.set_xlabel("local hour of target")
            ax.set_title(f"B09 mean signed residual, h={h * 15} min"); ax.grid(False)
            fig.colorbar(im, ax=ax, shrink=0.8)
        out.append(io.fig(fig, "A_bias_heatmap_departures", "Prediction - truth; red = over-prediction. Discovery fold outer month."))
    C_ = pd.DataFrame(comp)
    if len(C_):
        d = C_[(C_.fold == ctx.S["discovery_fold"]) & (C_.task == "departures") & (C_.horizon == 1)]
        ms = sorted(set(d.a) | set(d.b), key=lambda x: list(U.MODEL_COLORS).index(x))
        Mx = pd.DataFrame(np.eye(len(ms)), index=ms, columns=ms)
        for r in d.itertuples():
            Mx.loc[r.a, r.b] = Mx.loc[r.b, r.a] = r.residual_corr
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        im = ax.imshow(Mx.values, vmin=0, vmax=1, cmap="Blues"); ax.grid(False)
        ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms, rotation=45); ax.set_yticks(range(len(ms))); ax.set_yticklabels(ms)
        for i in range(len(ms)):
            for j in range(len(ms)):
                ax.text(j, i, f"{Mx.values[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if Mx.values[i, j] > 0.6 else "black")
        fig.colorbar(im, ax=ax, shrink=0.8, label="residual correlation")
        out.append(io.fig(fig, "A_residual_correlation", "Departures, h=15 min, discovery fold; high correlation = shared failures."))
    if len(MM):
        fig, ax = plt.subplots(figsize=(4.8, 3))
        d = MM[(MM.task == "departures")].groupby(["model", "horizon"]).bias.mean().unstack(0)
        for mid in d.columns:
            ax.plot(d.index * 15, d[mid], marker="o", ms=3, color=U.MODEL_COLORS.get(mid, "k"), label=mid)
        ax.axhline(0, color=style.INK2, lw=0.8); ax.set_xscale("log", base=2); ax.set_xticks([15, 30, 60, 180]); ax.set_xticklabels(["15", "30", "60", "180"])
        ax.set_xlabel("horizon (min)"); ax.set_ylabel("mean bias (trips / 15 min)"); ax.legend(fontsize=6, ncol=2)
        out.append(io.fig(fig, "A_bias_by_horizon", "Departures, mean over available folds; prediction - truth on the full population."))
    return out
