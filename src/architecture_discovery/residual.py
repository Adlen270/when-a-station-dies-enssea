"""UM-C46-B: residual spatial learning on frozen B09 OOF flow forecasts (no retraining of B09).

Maturity contract: the one-step residual r1[b, i] = y(bin b, i) - B09(origin b, h=1, i) is observed after bin b closes; at
origin t it is usable only if b <= t - 1 (target bin s + h - 1 <= t - 1 with s = b, h = 1). Every feature at origin t is a
function of {r1[b] : a <= b <= t - 1} of the SAME outer month (one B09 model per month: no residual of a differently trained
model, of the evaluated cell's own target, or of any later bin is ever used). The first 12 origins of each month (fewer than
12 bins of residual history) and cells whose own station has no matured residual in the last 12 bins, or whose neighbourhood
has none under any graph, are excluded uniformly from EVERY comparator and counted; nothing is imputed.

Features (one block of 4 per source): availability-weighted mean of matured r1 over the last 1, 4, 12 bins (an empty shorter
window takes the next longer window's mean, i.e. observed residuals only) + available fraction over 12 bins. Neighbour block =
graph-weighted mean of neighbours' own means over neighbours with history + neighbour weight coverage. Every corrector also
gets log1p(B09 forecast). Correction = gaussian ridge regression of (y - B09) on [1, log1p p, own, (neighbour)], fitted per
task x horizon on a deterministic sample of EARLIER folds' outer months (each with its own fold-local graphs), evaluated on
the entire common population of the later fold. Prediction = max(B09 + correction, 0).
"""

import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from ..conditional import cells as CE
from ..conditional import stats as ST
from ..diagnostics import common as DU
from ..diagnostics.spatial import build_graphs
from . import common as CM_
from . import config as C

P_B = C.PREREG["B"]
NB = ("network", "rand_deg", "rand_dist", "geo", "od_out", "od_in")
MODELS = P_B["models"]
SUBGROUPS = P_B["subgroups"]
HIST = 12


def matured_windows(R1, A1, windows=(1, 4, 12)):
    """R1, A1: (T_month, N) residual and availability on consecutive bins of one month (row j = bin a + j).
    Returns X (T_month, N, len(windows) + 1) where row t uses ONLY rows < t (bins <= t - 1): nested-fallback window means
    and the available fraction over the longest window. Rows t < max(windows) are NaN (insufficient history)."""
    T, N = R1.shape
    z = torch.zeros(1, N, dtype=torch.float64, device=R1.device)
    cs = torch.cat([z, torch.cumsum((R1 * A1).double(), 0)])            # cs[t] = sum of rows < t
    ca = torch.cat([z, torch.cumsum(A1.double(), 0)])
    W = max(windows)
    t = torch.arange(T, device=R1.device)
    ok = t >= W
    tt = t.clamp(min=W)
    means, prev = [], None
    for w in sorted(windows, reverse=True):
        s = cs[tt] - cs[tt - w]; n = ca[tt] - ca[tt - w]
        m = torch.where(n > 0, s / n.clamp(min=1), torch.full_like(s, float("nan")))
        if prev is not None:
            m = torch.where(n > 0, m, prev)                                 # empty shorter window -> longer window mean (observed only)
        means.append(m); prev = m
        if w == W:
            frac = n / W
    X = torch.stack(means[::-1] + [frac], -1).float()                     # order: windows ascending, then fraction
    X[~ok] = float("nan")
    return X


def neighbour_block(Xown, W):
    """Graph-weighted mean of neighbours' own window means over neighbours with history (+ coverage). Xown (T, N, 4)."""
    has = torch.isfinite(Xown[..., 0]) & (Xown[..., -1] > 0)
    hf = has.float()
    den = hf @ W.T                                                          # (T, N) neighbour weight with history
    out = []
    for c in range(Xown.shape[-1] - 1):
        v = torch.where(has, Xown[..., c], torch.zeros((), device=Xown.device))
        out.append(torch.where(den > 0, (v @ W.T) / den.clamp(min=1e-12), torch.full_like(den, float("nan"))))
    return torch.stack(out + [den], -1)


def network_W(N, dev):
    W = torch.full((N, N), 1.0 / max(N - 1, 1), device=dev)
    W.fill_diagonal_(0)
    return W


class Month:
    """One (fold, task) outer month: B09 forecasts, residual features, graphs and the common evaluable population."""

    def __init__(s, ctx, fold, task):
        s.fold, s.task = fold, task
        k = ctx.load(fold, task, ("B09",))
        s.ok = k is not None and "B09" in k["preds"]
        if not s.ok:
            return
        D, dev = ctx.D, ctx.D.flows.device
        s.a, s.b, s.nd = ctx.month(fold)
        o = np.asarray(k["origins"])
        s.origins = o
        rel = o - s.a
        if (rel < 0).any() or (rel >= s.b - s.a).any():
            raise AssertionError(f"{fold}/{task}: origins outside the outer month")
        T, N = s.b - s.a, D.N
        p = np.asarray(k["preds"]["B09"], np.float32); y = np.asarray(k["y"], np.float32)
        full = np.asarray(k["masks"]["full"]).astype(bool)
        # dense one-step residual series of THIS month (bins without an origin or outside the mask are unavailable)
        R1 = np.zeros((T, N), np.float32); A1 = np.zeros((T, N), bool)
        ok1 = full[:, 0] & np.isfinite(p[:, 0]) & np.isfinite(y[:, 0])
        R1[rel] = np.where(ok1, y[:, 0] - p[:, 0], 0); A1[rel] = ok1
        s.R1, s.A1 = R1, A1
        Xd = matured_windows(torch.as_tensor(R1, device=dev), torch.as_tensor(A1, device=dev), ctx.S["resid_windows"])
        Xown = Xd[torch.as_tensor(rel, device=dev)]                                        # (n, N, 4)
        Wn, _, meta = build_graphs(ctx, fold, k=ctx.S["graph_k"], seed=ctx.S["seed"])     # fold-local (train [0, E)) graphs
        s.graph_meta, s.Wn = meta, Wn
        s.geo_bool = (Wn["geo"] > 0).cpu().numpy()
        Ws = {g: (network_W(N, dev) if g == "network" else Wn[g]) for g in NB}
        s.blocks = {"own": Xown}
        for g in NB:
            s.blocks[g] = neighbour_block(Xown, Ws[g])
        hist = rel >= HIST
        own_ok = torch.isfinite(Xown[..., 0]) & (Xown[..., -1] > 0)
        nb_ok = torch.stack([s.blocks[g][..., -1] > 0 for g in NB]).all(0)
        s.common_hist = (own_ok & nb_ok).cpu().numpy() & hist[:, None]
        s.p, s.y, s.full, s.hist = p, y, full, hist
        s.day = (rel // 96).astype(np.int64)
        M = k["masks"]
        act, _, _ = CE.station_stats(D, ctx.R.folds[fold]["train"][1], C.FLOW.index(task))
        q = np.quantile(act, [0.4, 0.6])
        dis = np.asarray(M["dis_reported_affected"]).astype(bool) | np.asarray(M["dis_reported_neighbor"]).astype(bool)
        op = np.asarray(M["operational"]).astype(bool)
        s.sub = lambda hi: {"all": np.ones_like(full[:, hi]), "normal": op[:, hi] & ~dis[:, hi], "unreliable": ~op[:, hi],
                            "active_high": np.broadcast_to(act > q[1], full[:, hi].shape),
                            "active_low": np.broadcast_to(act < q[0], full[:, hi].shape), "disruption": dis[:, hi]}

    def population(s, hi):
        """Common evaluable cells for horizon index hi and the exclusion funnel."""
        el = s.full[:, hi] & np.isfinite(s.p[:, hi])
        pop = el & s.common_hist
        funnel = dict(eligible=int(el.sum()), excluded_first_12_bins=int((el & ~s.hist[:, None]).sum()),
                      excluded_no_matured_residual=int((el & s.hist[:, None] & ~s.common_hist).sum()), used=int(pop.sum()))
        return pop, funnel

    def design(s, name, hi, r, c):
        """Feature matrix (n, d) for corrector `name` at flat cells (r, c)."""
        dev = s.blocks["own"].device
        rt, ct = torch.as_tensor(r, device=dev), torch.as_tensor(c, device=dev)
        cols = [torch.log1p(torch.as_tensor(s.p[r, hi, c], device=dev).clamp(min=0))[:, None], s.blocks["own"][rt, ct]]
        g = name.split("+", 1)[1] if "+" in name else None
        if g:
            cols.append(s.blocks[g][rt, ct])
        return torch.cat(cols, 1).double()


def fit_ridge(X, t, lam):
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    Z = torch.cat([torch.ones(len(X), 1, dtype=X.dtype, device=X.device), (X - mu) / sd], 1)
    A = Z.T @ Z + lam * len(X) * torch.eye(Z.shape[1], dtype=X.dtype, device=X.device)
    A[0, 0] -= lam * len(X)                                                   # intercept not penalised
    beta = torch.linalg.solve(A, Z.T @ t.double())
    return dict(mu=mu, sd=sd, beta=beta)


def predict_ridge(F, X):
    Z = torch.cat([torch.ones(len(X), 1, dtype=X.dtype, device=X.device), (X - F["mu"]) / F["sd"]], 1)
    return Z @ F["beta"]


def run_task(ctx, task, rec, dev, prof):
    S = ctx.S
    folds = list(S["folds"])
    pools = {}                                                                # fold -> hi -> dict(r, c) (sampled fit cells)
    months = {}
    for kf, fold in enumerate(folds):
        ctx.budget.check(f"B/{task}/{fold}")
        t0 = time.time()
        m = Month(ctx, fold, task)
        if not m.ok:
            rec["info"].append(dict(task=task, fold=fold, kind="missing_B09", detail="B09 OOF predictions unavailable or unverified"))
            ctx.free(); continue
        months[fold] = m
        for g, mt in m.graph_meta.items():
            rec["graphs"].append(dict(task=task, fold=fold, graph=g, **mt))
        rec["corr"].extend(residual_correlation(m, ctx))
        pools[fold] = {}
        for hi in range(len(C.H)):
            pop, _ = m.population(hi)
            r, c = np.nonzero(pop)
            rng = np.random.default_rng(10_000 + 100 * C.FOLDS.index(fold) + 10 * hi + C.FLOW.index(task))
            perm = rng.permutation(len(r))[:S["resid_fit_cells"]]
            pools[fold][hi] = (r[perm], c[perm])
        earlier = [f for f in folds[:kf] if f in pools and f != fold]
        if not earlier:
            rec["info"].append(dict(task=task, fold=fold, kind="fit_only", detail="no earlier OOF month: used only as fitting data"))
        else:
            evaluate(ctx, task, fold, m, months, pools, earlier, rec, dev)
        # keep only what later folds need (features of sampled cells); free the dense month
        months[fold] = _shrink(m, pools[fold])
        rec["cost"].append(dict(task=task, fold=fold, seconds=round(time.time() - t0, 2), evaluated=bool(earlier)))
        ctx.free()
        if earlier and not prof.get("done"):
            prof["done"] = True
            per = (time.time() - prof["t0"]) / (kf + 1)
            left = (len(folds) - kf - 1) + len(folds) * (len(C.FLOW) - 1 - C.FLOW.index(task))
            from .runner import project_or_stop
            if not project_or_stop(ctx, "B", per, left, "one outer month (features, graphs, fit, full evaluation)"):
                return False
    return True


class _Pool:
    """Sampled earlier-month cells with their design matrices (all correctors) and targets; the dense month is released."""

    def __init__(s, m, pool):
        s.X, s.t = {}, {}
        for hi, (r, c) in pool.items():
            for name in MODELS[1:]:
                s.X[(name, hi)] = m.design(name, hi, r, c).cpu()
            s.t[hi] = torch.as_tensor(m.y[r, hi, c] - m.p[r, hi, c]).double()


def _shrink(m, pool):
    return _Pool(m, pool)


def evaluate(ctx, task, fold, m, months, pools, earlier, rec, dev):
    S = ctx.S
    for hi, h in enumerate(C.H):
        ctx.budget.check(f"B/{task}/{fold}/h{h}")
        t0 = time.time()
        pop, funnel = m.population(hi)
        rec["funnel"].append(dict(task=task, fold=fold, horizon=h, **funnel))
        r, c = np.nonzero(pop)
        share = S["resid_fit_cells"] // len(earlier)
        fits = {}
        for name in MODELS[1:]:
            X = torch.cat([months[f].X[(name, hi)][:share] for f in earlier]).to(dev)
            t = torch.cat([months[f].t[hi][:share] for f in earlier]).to(dev)
            fits[name] = fit_ridge(X, t, S["ridge"])
            if name == MODELS[1]:
                rec["info"].append(dict(task=task, fold=fold, kind="fit", detail=f"h{h}: {len(t)} cells from {','.join(earlier)}"))
        tf = time.time() - t0
        n, N = m.p.shape[0], m.p.shape[2]
        y = torch.as_tensor(np.where(pop, m.y[:, hi], 0), device=dev)
        sub = m.sub(hi)
        masks = {g: torch.as_tensor(pop & sub[g], device=dev) for g in SUBGROUPS}
        day = torch.as_tensor(m.day, device=dev)
        base = np.where(pop, m.p[:, hi], 0).astype(np.float32)
        for name in MODELS:
            P = torch.as_tensor(base.copy(), device=dev)
            if name != "uncorrected":
                corr = predict_ridge(fits[name], m.design(name, hi, r, c)).float()
                P[torch.as_tensor(r, device=dev), torch.as_tensor(c, device=dev)] = (torch.as_tensor(base[r, c], device=dev) + corr).clamp(min=0)
            st = ST.reg_stats_multi(y, P, masks, day, m.nd)
            for g in SUBGROUPS:
                rec["stats"][(task, h, g, name)][fold] = st[g]
            del P
        rec["cost"].append(dict(task=task, fold=fold, horizon=h, fit_seconds=round(tf, 2), eval_seconds=round(time.time() - t0 - tf, 2),
                                eval_cells=int(pop.sum())))
        ctx.log(f"    B {task} {fold} h{h}: {int(pop.sum())} common cells (excluded {funnel['excluded_first_12_bins']} first-12-bin, "
                f"{funnel['excluded_no_matured_residual']} no-history); {time.time() - t0:.1f} s")


def residual_correlation(m, ctx, n_dist_pairs=20000):
    """Descriptive: correlation of matured one-step residual series between stations of the same month (no fitting)."""
    A = torch.as_tensor(m.A1, device=ctx.D.flows.device).float()
    R = torch.as_tensor(m.R1, device=ctx.D.flows.device).float() * A
    n = A.sum(0).clamp(min=1)
    Z = (R - R.sum(0) / n) * A
    Z = Z / (Z.pow(2).sum(0) / n).sqrt().clamp(min=1e-6)
    Cm = (Z.T @ Z) / (A.T @ A).clamp(min=1)                                   # pairwise over jointly available bins
    Cm.fill_diagonal_(float("nan"))
    Wn = m.Wn
    rows = []
    Cn = Cm.cpu().numpy()
    for g in ("geo", "od_out", "od_in", "rand_deg", "rand_dist"):
        Wb = (Wn[g] > 0).cpu().numpy()
        v = np.where(Wb, Cn, np.nan)
        rows.append(dict(task=m.task, fold=m.fold, kind="station_mean", graph=g, values=np.nanmean(v, 1).round(5).tolist()))
    dist = np.asarray(ctx.D.dist)
    iu = np.triu_indices(len(Cn), 1)
    rng = np.random.default_rng(0)
    sel = rng.choice(len(iu[0]), min(n_dist_pairs, len(iu[0])), replace=False)
    d, cc = dist[iu][sel], Cn[iu][sel]
    bins = [0, 0.25, 0.5, 1, 2, 4, 8, 100]
    for lo, hi in zip(bins[:-1], bins[1:]):
        w = (d >= lo) & (d < hi) & np.isfinite(cc)
        if w.any():
            rows.append(dict(task=m.task, fold=m.fold, kind="distance_bin", graph=f"{lo}-{hi} km", values=[float(np.mean(cc[w])), int(w.sum())]))
    return rows


def run(ctx):
    io = DU.IO(ctx.out, "B")
    dev = ctx.D.flows.device
    rec = dict(info=[], funnel=[], graphs=[], corr=[], cost=[], stats=defaultdict(dict))
    from ..diagnostics.runner import BudgetStop
    prof = dict(t0=time.time())
    for task in C.FLOW:
        try:
            if not run_task(ctx, task, rec, dev, prof):
                break
        except BudgetStop as e:
            ST.mark_partial(ctx, "B", task, e); break
        finally:
            ctx.checkpoint("B", dict(info=rec["info"], funnel=rec["funnel"], cost=rec["cost"]))
            ctx.free()
    io.table("residual_info", rec["info"]); io.table("population_funnel", rec["funnel"]); io.table("graph_meta", rec["graphs"])
    io.table("cost", rec["cost"])
    io.json("residual_correlation", rec["corr"])
    CT = io.table("comparisons", compare(rec["stats"]))
    io.table("population_metrics", population(rec["stats"]))
    findings = decide(CT)
    figs = figures(io, CT, rec["corr"], ctx)
    return findings, figs


GRAPH_MODELS = tuple(f"own+{g}" for g in P_B["graphs"])
CONTROLS = P_B["controls"]
EXTRA = (("own", "uncorrected"), ("own+network", "own"), ("own+rand_deg", "own"), ("own+rand_dist", "own"))


def compare(stats):
    rows = []
    for task in C.FLOW:
        for sg in SUBGROUPS:
            for h in C.H:
                pairs = [(g, ref, f"{task}|{sg}|h{h}|{g}|graph") for g in GRAPH_MODELS for ref in CONTROLS] + \
                        [(a_, b_, f"{task}|{sg}|h{h}|controls") for a_, b_ in EXTRA]
                for a_, b_, fam in pairs:
                    A, B = stats.get((task, h, sg, a_)), stats.get((task, h, sg, b_))
                    if A and B:
                        rows.append(dict(task=task, subgroup=sg, horizon=h, model=a_, reference=b_, family=fam,
                                         **ST.registered(A, B, "reg", task)))
    return pd.DataFrame(ST.decide(rows, C.MIN_FOLDS_B))


def population(stats):
    from ..validation import compare as CP
    rows = []
    for (task, h, sg, name), d in stats.items():
        for fold, st in d.items():
            s = st.sum(0)
            rows.append(dict(task=task, horizon=h, subgroup=sg, model=name, fold=fold, cells=int(s[0]),
                             **{k: float(v) for k, v in CP.reg_metrics(s).items()}))
    return pd.DataFrame(rows)


def decide(CT):
    f = []
    if not len(CT):
        return f
    CT = CT.copy()
    CT["pass"] = [CM_.passes(r, C.MIN_FOLDS_B) for r in CT.to_dict("records")]
    for task in C.FLOW:
        x = CT[(CT.task == task) & (CT.subgroup == "all")]
        if not len(x):
            continue
        acc = []
        for (g, h), z in x[x.model.isin(GRAPH_MODELS)].groupby(["model", "horizon"]):
            if set(z.reference) >= set(CONTROLS) and z["pass"].all():
                acc.append(f"{g} h{h}")
        worst = x[x.model.isin(GRAPH_MODELS)].groupby(["model", "horizon"]).mae_rel.min()
        ev = "; ".join(f"{g} h{h}: min gain over controls {v:+.4f}" for (g, h), v in worst.items())
        f.append(ST.finding(f"C46-B-{task}", "B", f"Graph-propagated matured B09 residuals ({task}) beyond own-residual memory, "
                            "network mean and matched random graphs", ev, f"accepted: {acc or 'none'}",
                            "F2-F4 common population (first 12 bins of each month and cells without matured history excluded uniformly)",
                            ST.PROTO_C2, "3 chronological folds; Holm over the 5 controls per task x subgroup x horizon x graph", "B09 shared failures; residual maturity "
                            "limits the information to bins <= t-1", "spatial residual propagation", "uncorrected B09, own-residual "
                            "memory, network mean, degree- and distance-matched random graphs", "one sparse aggregation per graph",
                            "C5 residual-propagation branch only if accepted", "requires_C5_confirmation" if acc else "inconclusive",
                            "chronological_stacking_limited"))
    own = CT[(CT.subgroup == "all") & (CT.model == "own") & (CT.reference == "uncorrected")]
    if len(own):
        f.append(ST.finding("C46-B-own", "B", "Own matured residual memory (error feedback) vs uncorrected B09",
                            "; ".join(f"{r.task[:3]} h{r.horizon}: {r.mae_rel:+.4f}/{r.rmse_rel:+.4f} ({r.verdict})" for r in own.itertuples()),
                            f"passes {int(own['pass'].sum())}/{len(own)}", "F2-F4", ST.PROTO_C2, "3 chronological folds",
                            "frozen B09 trained without error feedback", "error-feedback / residual memory channel", "uncorrected B09",
                            "negligible", "residual-memory input only if it passes", CM_.secondary_status(own["pass"], own.registered_worse),
                            "chronological_stacking_limited"))
    return f


@ST.guard_figs
def figures(io, CT, corr, ctx):
    plt = DU.plt()
    figs = []
    if len(CT):
        x = CT[CT.model.isin(GRAPH_MODELS) & (CT.family.str.endswith("graph"))]
        if len(x):
            g = x.groupby(["task", "model", "subgroup", "horizon"]).mae_rel.min().reset_index()
            for task in g.task.unique():
                piv = g[g.task == task].pivot_table(index="model", columns=["subgroup", "horizon"], values="mae_rel")
                piv = piv[sorted([c for c in piv.columns if c[0] in SUBGROUPS], key=lambda c: (SUBGROUPS.index(c[0]), c[1]))]
                v = 0.05                                                    # fixed: 5x the 1% decision threshold; values printed
                fig, ax = plt.subplots(figsize=(0.32 * piv.shape[1] + 2.2, 0.4 * piv.shape[0] + 1.6), layout="constrained")
                im = ax.imshow(piv.values, cmap="RdBu", vmin=-v, vmax=v, aspect="auto"); ax.grid(False)
                for (i, jx), val in np.ndenumerate(piv.values):
                    if np.isfinite(val):
                        ax.text(jx, i, f"{100 * val:+.1f}", ha="center", va="center", fontsize=4.5,
                                color="white" if abs(val) > 0.7 * v else "black")
                ax.set_yticks(range(len(piv))); ax.set_yticklabels([m.replace("own+", "") for m in piv.index], fontsize=7)
                ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{s} {15 * h}m" for s, h in piv.columns], fontsize=5.5, rotation=70)
                fig.colorbar(im, ax=ax, shrink=0.7, label="smallest relative MAE gain over the 5 controls")
                figs.append(io.fig(fig, f"B_graph_advantage_{task}", f"{task}: graph-specific incremental MAE gain of each graph's residual "
                                   "correction = its smallest relative gain over uncorrected B09, own-residual memory, network mean and "
                                   "the two matched random graphs (positive = better than every control). F2-F4 pooled, common population. Cell text = gain in %; "
                                   "colour saturates at +/-5% (5x the 1% decision threshold); see comparisons.csv for CIs and support."))
        y = CT[(CT.subgroup == "all") & (CT.reference == "uncorrected")]
        u = CT[(CT.subgroup == "all") & (CT.model.isin(GRAPH_MODELS)) & (CT.reference == "uncorrected")]
        z = pd.concat([y, u]).drop_duplicates(["task", "model", "horizon"])
        if len(z):
            fig, axs = plt.subplots(1, len(C.FLOW), figsize=(7.2, 3.0), sharey=True, layout="constrained", squeeze=False)
            for ax, task in zip(axs[0], C.FLOW):
                for mdl, w in z[z.task == task].groupby("model"):
                    w = w.sort_values("horizon")
                    ax.errorbar(np.arange(len(w)), w.mae_rel, yerr=[w.mae_rel - w.mae_rel_ci_lo, w.mae_rel_ci_hi - w.mae_rel],
                                marker="o", ms=3, lw=1.2, capsize=2, label=mdl)
                ax.axhline(0, color="0.5", lw=0.8); ax.set_xticks(range(len(C.H))); ax.set_xticklabels([f"{15 * h} min" for h in C.H])
                ax.set_title(task, fontsize=9)
            axs[0, 0].set_ylabel("relative MAE gain vs uncorrected B09")
            axs[0, -1].legend(fontsize=6, frameon=False)
            figs.append(io.fig(fig, "B_horizon_performance", "Relative MAE gain (95% day-block bootstrap CI) of each residual corrector over "
                               "uncorrected B09 by horizon; F2-F4 pooled, common population (all subgroups)."))
    sm = [r for r in corr if r["kind"] == "station_mean"]
    if sm:
        D = ctx.D
        for task in C.FLOW:
            gm = {g: np.nanmean([r["values"] for r in sm if r["task"] == task and r["graph"] == g], 0)
                  for g in ("geo", "rand_dist", "od_out")}
            if any(np.ndim(v) == 0 for v in gm.values()):
                continue
            fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.6), layout="constrained")
            sc = axs[0].scatter(D.lon, D.lat, c=gm["geo"], s=5, cmap="viridis"); axs[0].set_title("mean residual corr. with geographic neighbours", fontsize=8)
            fig.colorbar(sc, ax=axs[0], shrink=0.7)
            dd = gm["geo"] - gm["rand_dist"]
            v = float(np.nanpercentile(np.abs(dd), 95)) if np.isfinite(dd).any() else 0.1
            sc = axs[1].scatter(D.lon, D.lat, c=dd, s=5, cmap="RdBu_r", vmin=-v, vmax=v); axs[1].set_title("geographic minus distance-matched random", fontsize=8)
            fig.colorbar(sc, ax=axs[1], shrink=0.7)
            for ax in axs:
                ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_aspect("equal", adjustable="datalim")
            figs.append(io.fig(fig, f"B_residual_correlation_map_{task}", f"{task}: per-station mean Pearson correlation of matured one-step "
                               "B09 residuals with its graph neighbours (pairwise over jointly observed bins of each outer month, averaged "
                               "over months). Descriptive only."))
    return figs
