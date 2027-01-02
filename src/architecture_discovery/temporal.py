"""UM-C46-C: multi-scale temporal complementarity (lightweight chronological probes; fills only gaps left by C4).

C4 measured each information source standalone over identity+profile (C4-B2 anchors, C4-B3 multires, C4-B4 deviation) and
B09's reliance on the last hour by occlusion (C4-B7). Missing, and measured here: the INCREMENT of daily / weekly lags and of the
weekly seasonal level over recent multi-resolution history, their redundancy with each other and with the training profile.
Probe = Poisson GLM (same estimator, rows, ridge and Newton iterations for every predictor), fitted on the last fit_days of
the fold's training window ([E - fit_days, E), stride fit_stride; every target < E), evaluated on the ENTIRE eligible outer
month. Every feature at origin o uses flow bins <= o - 1 (asserted); the profile and station level use only [0, E).
"""

import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from ..conditional import cells as CE
from ..conditional import glm as G
from ..conditional import stats as ST
from ..diagnostics import common as DU
from . import common as CM_
from . import config as C

DAY, WEEK = 96, 672
P_C = C.PREREG["C"]
SRC = ("I", "R", "D", "W", "Wm", "P")
STANDALONE = (("R", "I"), ("D", "I"), ("W", "I"), ("Wm", "I"), ("P", "I"))


def source(F, name, o, h):
    """(B, N, d) causal features of one information source (both flow channels, log1p)."""
    lg, k = torch.log1p, o + h - 1
    if name == "I":
        return F.group("identity", o, h)
    if name == "R":
        return F.group("multires", o, h)
    if name == "P":
        return F.group("profile", o, h)
    if name in ("D", "W", "Wm"):
        lag = {"D": DAY, "W": WEEK, "Wm": WEEK}[name]
        assert bool((k - lag <= o - 1).all()), "anchor lag would read an unobserved bin"
        if name == "Wm":
            assert int(o.min()) >= 4 * WEEK + DAY
            return lg(sum(F.fl[k - WEEK * q] for q in range(1, 5)) / 4)
        return lg(F.fl[k - lag])
    raise KeyError(name)


def cols(pred):
    """Column indices of predictor `pred` in the stacked SRC design."""
    dims = {"I": 2, "R": 8, "D": 2, "W": 2, "Wm": 2, "P": 2}
    off, out = 0, {}
    for s in SRC:
        out[s] = list(range(off, off + dims[s])); off += dims[s]
    parts = pred.split("+")
    if "I" not in parts:
        parts = ["I"] + parts                                                        # station level is in every predictor
    return sorted(sum((out[p] for p in parts), []))


def stack(F, o, h):
    return torch.cat([source(F, s, o, h) for s in SRC], -1)


def unusual_score(F, o, j):
    """|log1p(mean flow, last hour) - log1p(profile mean, last hour)| for channel j (origin-observable)."""
    m, p = F._win(o, 4)
    return (torch.log1p(m[..., j]) - torch.log1p(p[..., j])).abs()


def run_fold(ctx, fold, task, rec, dev):
    S, D = ctx.S, ctx.D
    j = C.FLOW.index(task)
    E = ctx.R.folds[fold]["train"][1]
    a, b, nd = ctx.month(fold)
    F = ctx.features(fold, task)
    k = ctx.load(fold, task, ())
    if k is None:
        rec["info"].append(dict(task=task, fold=fold, kind="missing_targets")); return
    o_all = np.asarray(k["origins"])
    act, _, _ = CE.station_stats(D, E, j)
    q = np.quantile(act, [0.4, 0.6])
    hi_t, lo_t = torch.as_tensor(act > q[1], device=dev), torch.as_tensor(act < q[0], device=dev)
    for hi, h in enumerate(C.H):
        ctx.budget.check(f"C/{task}/{fold}/h{h}")
        t0 = time.time()
        fo = CE.fit_origins(E, h, S["fit_days"], S["fit_stride"], dev)
        X = stack(F, fo, h)
        thr = float(torch.quantile(unusual_score(F, fo, j).flatten()[::7], 0.8))     # threshold from the fit window only
        X = X.reshape(-1, X.shape[-1])
        y = D.flows[fo + h - 1, :, j].reshape(-1)
        w = D.fv[fo + h - 1][:, None].expand(-1, D.N).reshape(-1)
        fits, fsec = {}, {}
        for p in P_C["predictors"]:
            s0 = time.time()
            fits[p] = G.fit(X[:, cols(p)], y, w, "poisson", ridge=S["ridge"], iters=S["newton_iters"])
            fsec[p] = time.time() - s0
        del X
        mk = np.asarray(k["masks"]["full"][:, hi]).astype(bool)
        rr = np.flatnonzero(mk.any(-1))
        acc = {}
        te = time.time()
        for s0 in range(0, len(rr), 512):
            ii = rr[s0:s0 + 512]
            o = torch.as_tensor(o_all[ii], device=dev)
            Xe = stack(F, o, h).reshape(-1, 18)
            m = torch.as_tensor(mk[ii], device=dev)
            yy = torch.as_tensor(np.asarray(k["y"][ii, hi], np.float32), device=dev)
            day = torch.as_tensor(ST.day_index(o_all[ii], a), device=dev)
            un = unusual_score(F, o, j) > thr
            masks = {"all": m, "active_high": m & hi_t[None], "active_low": m & lo_t[None], "unusual": m & un, "usual": m & ~un}
            for p, P in fits.items():
                pr = G.predict(P, Xe[:, cols(p)]).reshape(len(ii), D.N)
                st = ST.reg_stats_multi(yy, pr, masks, day, nd)
                for g, v in st.items():
                    acc[(p, g)] = acc[(p, g)] + v if (p, g) in acc else v
        for (p, g), v in acc.items():
            rec["stats"][(task, h, g, p)][fold] = v
        for p in fits:
            rec["cost"].append(dict(task=task, fold=fold, horizon=h, predictor=p, dims=len(cols(p)), fit_seconds=round(fsec[p], 3),
                                    fit_rows=int(len(y)), eval_cells=int(mk.sum())))
        rec["unit"].append(time.time() - t0)
        rec["info"].append(dict(task=task, fold=fold, kind="fit", detail=f"h{h}: fit origins [{int(fo[0])}, {int(fo[-1])}] < E={E}; "
                                f"unusual threshold {thr:.4f}; eval {time.time() - te:.1f} s"))
        del fits
        ctx.free()


def run(ctx):
    io = DU.IO(ctx.out, "C")
    dev = ctx.D.flows.device
    rec = dict(info=[], cost=[], unit=[], stats=defaultdict(dict))
    from ..diagnostics.runner import BudgetStop
    from .runner import project_or_stop
    folds = list(ctx.S["folds"])
    stop = False
    for task in C.FLOW:
        for fold in folds:
            try:
                run_fold(ctx, fold, task, rec, dev)
            except BudgetStop as e:
                ST.mark_partial(ctx, "C", f"{task}/{fold}", e); stop = True
            ctx.checkpoint("C", dict(info=rec["info"], cost=rec["cost"]))
            if stop:
                break
            if len(rec["unit"]) == len(C.H) and "C" not in ctx.keep.get("profile", {}):
                left = len(C.FLOW) * len(folds) - 1
                if not project_or_stop(ctx, "C", sum(rec["unit"]), left, "one fold (12 predictors x 4 horizons, fit + full evaluation)"):
                    stop = True; break
        if stop:
            break
    io.table("probe_info", rec["info"]); io.table("cost", rec["cost"])
    CT = io.table("comparisons", compare(rec["stats"]))
    io.table("population_metrics", population(rec["stats"]))
    U = io.table("utility_matrix", utility(CT))
    findings = decide(CT)
    figs = figures(io, CT, U)
    return findings, figs


def compare(stats):
    rows = []
    for task in C.FLOW:
        for sg in P_C["subgroups"]:
            for h in C.H:
                for (a_, b_), fam in [(c, f"{task}|{sg}|h{h}|acceptance") for c in P_C["comparisons"]] + \
                                     [(c, f"{task}|{sg}|h{h}|standalone") for c in STANDALONE]:
                    A, B = stats.get((task, h, sg, a_)), stats.get((task, h, sg, b_))
                    if A and B:
                        rows.append(dict(task=task, subgroup=sg, horizon=h, model=a_, reference=b_, family=fam,
                                         **ST.registered(A, B, "reg", task)))
    return pd.DataFrame(ST.decide(rows, C.MIN_FOLDS_C))


def population(stats):
    from ..validation import compare as CP
    rows = []
    for (task, h, sg, p), d in stats.items():
        for fold, st in d.items():
            s = st.sum(0)
            rows.append(dict(task=task, horizon=h, subgroup=sg, predictor=p, fold=fold, cells=int(s[0]),
                             **{k: float(v) for k, v in CP.reg_metrics(s).items()}))
    return pd.DataFrame(rows)


def added(a_, b_):
    return "+".join(x for x in a_.split("+") if x not in b_.split("+"))


def utility(CT):
    """Horizon x information-source utility: relative MAE gain of adding the source to its matched simpler predictor."""
    if not len(CT):
        return pd.DataFrame()
    x = CT[CT.subgroup.isin(P_C["subgroups"])].copy()
    x["added"] = [added(a, b) for a, b in zip(x.model, x.reference)]
    x["context"] = x.reference
    x["pass"] = [CM_.passes(r, C.MIN_FOLDS_C) for r in x.to_dict("records")]
    return x[["task", "subgroup", "horizon", "added", "context", "family", "mae_rel", "mae_rel_ci_lo", "mae_rel_ci_hi", "rmse_rel",
              "verdict", "folds_pos", "pass", "registered_worse"]]


def decide(CT):
    f = []
    if not len(CT):
        return f
    x = CT[(CT.subgroup == "all") & CT.family.str.endswith("acceptance")].copy()
    x["pass"] = [CM_.passes(r, C.MIN_FOLDS_C) for r in x.to_dict("records")]
    for task in C.FLOW:
        z = x[x.task == task]
        if not len(z):
            continue
        keep = []
        for (a_, b_), g in z.groupby(["model", "reference"]):
            if int(g["pass"].sum()) >= 2 and not g.registered_worse.any():
                keep.append(f"{added(a_, b_)} | {b_}")
        ev = "; ".join(f"+{added(r.model, r.reference)} over {r.reference} h{r.horizon}: {r.mae_rel:+.4f}/{r.rmse_rel:+.4f} ({r.verdict}, "
                       f"{r.folds_pos}/4)" for r in z.itertuples())
        f.append(ST.finding(f"C46-C-{task}", "C", f"Increment of daily / weekly / seasonal sources over recent multi-resolution "
                            f"history ({task})", ev, f"retained (>= 2 horizons, no loss): {keep or 'none'}",
                            "F1-F4 entire eligible outer months; fit on the last 56 training days", ST.PROTO_C2,
                            "4 chronological folds; Holm over the 8 comparisons per task x subgroup x horizon", "linear Poisson probe, not a neural "
                            "backbone; overlapping lags", "multi-scale temporal representation", "matched simpler predictor (same "
                            "estimator, rows and budget)", "see cost.csv", "C5 temporal input = R + retained sources",
                            "supported_candidate" if keep else "inconclusive", "chronological_probe"))
    return f


@ST.guard_figs
def figures(io, CT, U):
    plt = DU.plt()
    figs = []
    if len(U):
        u = U[(U.subgroup == "all") & U.family.str.endswith("acceptance")]
        if len(u):
            fig, axs = plt.subplots(1, len(C.FLOW), figsize=(7.6, 3.4), layout="constrained", squeeze=False)
            v = max(float(np.nanmax(np.abs(u.mae_rel))), 0.01)
            for ax, task in zip(axs[0], C.FLOW):
                piv = u[u.task == task].pivot_table(index=["added", "context"], columns="horizon", values="mae_rel")
                ps = u[u.task == task].pivot_table(index=["added", "context"], columns="horizon", values="pass", aggfunc="max")
                im = ax.imshow(piv.values, cmap="RdBu", vmin=-v, vmax=v, aspect="auto"); ax.grid(False)
                for (i, jx), val in np.ndenumerate(piv.values):
                    ax.text(jx, i, f"{100 * val:+.1f}{'*' if bool(ps.values[i, jx]) else ''}", ha="center", va="center", fontsize=6)
                ax.set_yticks(range(len(piv))); ax.set_yticklabels([f"+{a} | {c}" for a, c in piv.index], fontsize=6.5)
                ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{15 * h} min" for h in piv.columns], fontsize=7)
                ax.set_title(task, fontsize=9)
            fig.colorbar(im, ax=axs[0].tolist(), shrink=0.7, label="relative MAE gain of adding the source")
            figs.append(io.fig(fig, "C_utility_matrix", "Horizon x information-source utility: relative MAE gain (%) of adding a source "
                               "('+source | context predictor'); * = registered C2 pass (MAE and RMSE, CI, Holm, >= 3/4 folds). "
                               "R = recent multi-resolution history, D = same time previous day, W = previous week, Wm = 4-week "
                               "same-time mean, P = training profile. Entire eligible outer months F1-F4."))
        s = U[U.family.str.endswith("acceptance") & U.context.eq("R") & U.subgroup.isin(("active_high", "active_low", "unusual", "usual"))]
        if len(s):
            fig, axs = plt.subplots(1, len(C.FLOW), figsize=(7.6, 3.0), sharey=True, layout="constrained", squeeze=False)
            for ax, task in zip(axs[0], C.FLOW):
                for (src, sg), g in s[s.task == task].groupby(["added", "subgroup"]):
                    g = g.sort_values("horizon")
                    ax.plot(np.arange(len(g)), g.mae_rel, marker="o", ms=3, lw=1, label=f"+{src} ({sg})")
                ax.axhline(0, color="0.5", lw=0.8); ax.set_xticks(range(len(C.H))); ax.set_xticklabels([f"{15 * h} min" for h in C.H])
                ax.set_title(task, fontsize=9)
            axs[0, 0].set_ylabel("relative MAE gain over R")
            axs[0, -1].legend(fontsize=5.5, frameon=False, ncol=2)
            figs.append(io.fig(fig, "C_strata", "Increment of each source over recent history R by horizon within activity strata "
                               "(top / bottom 40% of training activity) and unusual-demand origins (last-hour deviation from the "
                               "profile above the fit-window 80th percentile). Point estimates; see comparisons.csv for CIs."))
    return figs
