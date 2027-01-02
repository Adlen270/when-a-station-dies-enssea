"""UM-C4-C: spatial and graph intelligence.

Graphs (all built from the fold's TRAINING window [0, E) or static data; never from outer-month residuals):
  geo        C0 distance kNN kernel (static)                     od_out / od_in  fold-local directed OD counts, top-k
  resid      top-k correlation of deseasonalised training flows   func            top-k correlation of station profiles
  rand_deg   uniform random k neighbours (degree-matched)         rand_dist       random neighbours within the distance band of the
                                                                                  station's OD neighbours (distance-matched)
Analyses:
  * retrospective spatial residual dependence: corr(e_i, mean_{j in N(i)} e_j) at the target time; residual correlation vs distance;
  * incremental graph information (available signal): cross-fitted B09 corrections with own recent deviation (control) vs
    own + graph-lagged recent deviations, per graph, horizon and task;
  * learned topology (C3B B14/B15 adaptive adjacency, from graph_learned.npz): distance, concentration, effective neighbourhood,
    self mass, hubness, overlap with geo/OD/resid graphs, best-vs-last and arrivals-vs-departures stability; oversmoothing from the
    saved C3B representation metrics;
  * frozen graph replacement (C_replacement): B13/B14 inner checkpoints re-run with the fixed support swapped (out of distribution).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import common as U
from . import config as C
from . import engine as EN
from . import probes as PR

GRAPHS = ("geo", "od_out", "od_in", "resid", "func", "rand_deg", "rand_dist")


def topk_rows(S, k, exclude_self=True):
    S = np.array(S, np.float64)
    if exclude_self:
        np.fill_diagonal(S, -np.inf)
    idx = np.argsort(-S, 1)[:, :k]
    W = np.zeros_like(S)
    np.put_along_axis(W, idx, 1.0, 1)
    return W


def build_graphs(ctx, fold, k=10, seed=0):
    """Row-normalised (N, N) float32 neighbour-averaging matrices (no self loops)."""
    D = ctx.D
    E = ctx.R.folds[fold]["train"][1]
    N = D.N
    rng = np.random.default_rng(seed)
    dist = np.asarray(D.dist)
    G = {}
    geo = np.asarray(ctx.adj, np.float64).copy(); np.fill_diagonal(geo, 0)
    G["geo"] = (geo > 0).astype(float)
    od = ctx.fold_od(fold).astype(np.float64); np.fill_diagonal(od, 0)
    G["od_out"] = topk_rows(od + 1e-9 * rng.random(od.shape), k)              # where departures from i go
    G["od_in"] = topk_rows(od.T + 1e-9 * rng.random(od.shape), k)             # where arrivals at i come from
    F = ctx.features(fold, "departures")
    x = D.flows[:E] - F.prof[D.key[:E]]                                      # deseasonalised training flows (T, N, 2)
    m = D.fv[:E].float()[:, None]
    z = (x.sum(-1) * m)
    z = (z - z.mean(0)) / z.std(0).clamp(min=1e-6)
    R = (z.T @ z / z.shape[0]).cpu().numpy()
    G["resid"] = topk_rows(R, k)
    p = F.prof.sum(-1).T                                                     # (N, 288)
    p = (p - p.mean(1, keepdim=True)) / p.std(1, keepdim=True).clamp(min=1e-6)
    G["func"] = topk_rows((p @ p.T / p.shape[1]).cpu().numpy(), k)
    deg = np.maximum(G["geo"].sum(1).astype(int), 1)
    rd = np.zeros((N, N))
    for i in range(N):
        rd[i, rng.choice(np.delete(np.arange(N), i), deg[i], replace=False)] = 1
    G["rand_deg"] = rd
    rdist = np.zeros((N, N))
    odn = G["od_out"] > 0
    for i in range(N):
        lo, hi = dist[i, odn[i]].min(), dist[i, odn[i]].max()
        cand = np.flatnonzero((dist[i] >= lo) & (dist[i] <= hi) & ~odn[i] & (np.arange(N) != i))
        if len(cand) < k:
            cand = np.argsort(np.abs(dist[i] - np.median(dist[i, odn[i]])))[1:4 * k]
            cand = cand[~odn[i, cand]]
        rdist[i, rng.choice(cand, min(k, len(cand)), replace=False)] = 1
    G["rand_dist"] = rdist
    meta = {g: dict(mean_degree=float((W > 0).sum(1).mean()), median_edge_km=float(np.median(dist[W > 0])),
                    jaccard_geo=float(((W > 0) & (G["geo"] > 0)).sum() / max(((W > 0) | (G["geo"] > 0)).sum(), 1))) for g, W in G.items()}
    Wn = {g: torch.as_tensor(W / np.maximum(W.sum(1, keepdims=True), 1e-12), dtype=torch.float32, device=D.flows.device) for g, W in G.items()}
    return Wn, G, meta


def spatial_dependence(k, Wn, models, dist, n_pairs_st=300, seed=0):
    rows, prof = [], []
    m = k["masks"]["full"][:, 0]
    for mid in models:
        e = np.where(m, k["preds"][mid][:, 0] - k["y"][:, 0], 0).astype(np.float32)
        et = torch.as_tensor(e, device=next(iter(Wn.values())).device)
        for g, W in Wn.items():
            lag = (et @ W.T).cpu().numpy()
            rows.append(dict(fold=k["fold"], task=k["task"], model=mid, graph=g, residual_spatial_corr=float(np.corrcoef(e[m], lag[m])[0, 1])))
        rng = np.random.default_rng(seed)
        st = rng.choice(e.shape[1], min(n_pairs_st, e.shape[1]), replace=False)
        Z = (e[:, st] - e[:, st].mean(0)) / np.maximum(e[:, st].std(0), 1e-9)
        Rr = Z.T @ Z / len(Z)
        dd = np.asarray(dist)[np.ix_(st, st)]
        iu = np.triu_indices(len(st), 1)
        bins = [0, 0.5, 1, 2, 4, 8, 50]
        b = np.digitize(dd[iu], bins) - 1
        for j in range(len(bins) - 1):
            sel = b == j
            if sel.any():
                prof.append(dict(fold=k["fold"], task=k["task"], model=mid, dist_lo=bins[j], dist_hi=bins[j + 1], pairs=int(sel.sum()),
                                 mean_corr=float(Rr[iu][sel].mean())))
    return rows, prof


def run(ctx):
    io = U.IO(ctx.out, "C")
    S = ctx.S
    dep, prof, inc, gmeta, findings = [], [], [], [], []
    for fold in S["folds"]:
        ctx.budget.check(f"C/{fold}")
        Wn, G, meta = build_graphs(ctx, fold, S["graph_k"], S["seed"])
        gmeta += [dict(fold=fold, graph=g, **v) for g, v in meta.items()]
        if fold == S["discovery_fold"]:
            ctx.keep["C_graphs"] = G
        for task in C.FLOW:
            k = ctx.load(fold, task, C.C3_MODELS + C.C3B_MODELS)
            if k is None or "B09" not in k["preds"]:
                continue
            a = ctx.R.folds[fold]["validation"][0]
            unit = U.day_units(k["origins"], a); nu = int(unit.max()) + 1
            models = [x for x in ("B05", "B09", "B13", "B14", "B15", "B09NR") if x in k["preds"]]
            r, p = spatial_dependence(k, Wn, models, ctx.D.dist, seed=S["seed"])
            dep += r; prof += p
            F = ctx.features(fold, task)
            base = k["preds"]["B09"]
            own = ["deviation", "deseason"]
            for hi, h in enumerate(C.H):
                mk = k["masks"]["full"][:, hi]
                p0 = PR.correction_probe(F, own, h, hi, k, base, a, iters=S["probe_iters"])
                s0 = PR.score_flow(p0, k["y"][:, hi], mk, unit, nu, base[:, hi], S["boot"])
                inc.append(dict(fold=fold, task=task, horizon=h, graph="own_only", **s0, rel_mae_gain_vs_own=0.0, inc_ci_lo=0.0, inc_ci_hi=0.0))
                P = {}
                for g, W in Wn.items():
                    ex = (lambda W_: (lambda oo, idx: PR.graph_lag(F.build(own, oo, h), W_)))(W)
                    P[g] = PR.correction_probe(F, own, h, hi, k, base, a, iters=S["probe_iters"], extra=ex)
                yy = k["y"][:, hi].astype(np.float32)
                rnd = min(("rand_deg", "rand_dist"), key=lambda g: np.abs(P[g] - yy)[mk].mean())   # stronger random control (conservative)
                for g, pg in P.items():
                    sg = PR.score_flow(pg, k["y"][:, hi], mk, unit, nu, base[:, hi], S["boot"])
                    sv = PR.score_flow(pg, k["y"][:, hi], mk, unit, nu, p0, S["boot"])
                    sr = PR.score_flow(pg, k["y"][:, hi], mk, unit, nu, P[rnd], S["boot"])
                    inc.append(dict(fold=fold, task=task, horizon=h, graph=g, **sg, rel_mae_gain_vs_own=sv["rel_mae_gain"],
                                    inc_ci_lo=sv["mae_ci_lo"], inc_ci_hi=sv["mae_ci_hi"], random_control=rnd,
                                    rel_mae_gain_vs_random=sr["rel_mae_gain"], rnd_ci_lo=sr["mae_ci_lo"], rnd_ci_hi=sr["mae_ci_hi"]))
            ctx.checkpoint("C", dict(dep=dep, inc=inc))
            ctx.free()
    DEP = io.table("residual_spatial_dependence", dep); PROF = io.table("residual_corr_vs_distance", prof)
    INC = io.table("incremental_graph_information", inc); io.table("graph_metadata", gmeta)
    LT, OV = learned_topology(ctx, io)
    findings += decide(INC, DEP, LT, OV, S)
    figs = figures(ctx, io, INC, PROF, LT)
    return findings, figs


def learned_topology(ctx, io):
    rows, ov = [], []
    G = ctx.keep.get("C_graphs") or build_graphs(ctx, ctx.S["discovery_fold"], ctx.S["graph_k"])[1]
    dist = np.asarray(ctx.D.dist)
    tops = {}
    for r in ctx.art.rows:
        if r["source"] != "C3B" or r["model"] not in ("B14", "B15") or r["state"] != "done":
            continue
        p = Path(r["job_dir"]) / "graph_learned.npz"
        if not p.exists():
            continue
        z = np.load(p)
        for which in ("best", "last"):
            if f"{which}_A" not in z.files:
                continue
            A = z[f"{which}_A"].astype(np.float64)
            P = A / np.maximum(A.sum(1, keepdims=True), 1e-12)
            off = ~np.eye(len(P), dtype=bool)
            ent = -(np.where(P > 0, P * np.log(np.where(P > 0, P, 1)), 0)).sum(1)
            order = np.argsort(-np.where(off, P, -np.inf), 1)[:, :10]
            T = np.zeros_like(P, bool); np.put_along_axis(T, order, True, 1)
            tops[(r["model"], r["task"], which)] = T
            ins = P.sum(0)
            srt = np.sort(ins)
            gini = 1 - 2 * np.sum(np.cumsum(srt) / srt.sum()) / len(srt) + 1 / len(srt)
            row = dict(model=r["model"], task=r["task"], fold=r["fold"], checkpoint=which, self_mass=float(np.diag(P).mean()),
                       effective_neighbours_median=float(np.median(np.exp(ent))), top10_mass=float(np.take_along_axis(P, order, 1).sum(1).mean()),
                       top10_median_km=float(np.median(dist[T])), geo_knn_median_km=float(np.median(dist[G["geo"] > 0])),
                       mass_weighted_km=float((P * dist * off).sum() / max((P * off).sum(), 1e-12)), in_strength_gini=float(gini),
                       in_strength_max_over_mean=float(ins.max() / ins.mean()))
            for g in ("geo", "od_out", "resid", "func", "rand_deg"):
                Gb = G[g] > 0
                row[f"jaccard_top10_{g}"] = float((T & Gb).sum() / max((T | Gb).sum(), 1))
            rows.append(row)
    for (m_, t_, w_), T in tops.items():
        if w_ == "best" and (m_, t_, "last") in tops:
            L = tops[(m_, t_, "last")]
            ov.append(dict(model=m_, comparison=f"{t_}: best vs last epoch", jaccard_top10=float((T & L).sum() / max((T | L).sum(), 1))))
    for m_ in ("B14", "B15"):
        if (m_, "departures", "best") in tops and (m_, "arrivals", "best") in tops:
            a, b = tops[(m_, "departures", "best")], tops[(m_, "arrivals", "best")]
            ov.append(dict(model=m_, comparison="departures vs arrivals model", jaccard_top10=float((a & b).sum() / max((a | b).sum(), 1))))
    rep = []
    for r in ctx.art.rows:
        p = Path(r["job_dir"]) / "representation_metrics.csv"
        if r["source"] == "C3B" and p.exists():
            rep.append(pd.read_csv(p))
    if rep:
        io.table("c3b_representation_metrics", pd.concat(rep))
    return io.table("learned_topology", rows), io.table("learned_graph_stability", ov)


def decide(INC, DEP, LT, OV, S):
    out = []
    if len(INC):
        for g in GRAPHS:
            d = INC[INC.graph == g]
            if not len(d):
                continue
            gf = d.groupby("fold").rel_mae_gain_vs_own.mean().to_dict()
            if g.startswith("rand"):
                out.append(U.finding(f"C4-C-{g}", "C", f"Control: neighbour aggregation over a {g} graph",
                                     f"rel. MAE gain over own-only correction by fold {_r(gf)} (generic smoothing / shared-shock information)",
                                     f"mean {np.mean(list(gf.values())):.4f}", "all stations, outer months", "paired day-block bootstrap",
                                     f"{len(gf)} folds", "n/a (control)", "none (control)", "own-only", "low", "control for graph findings", "descriptive"))
                continue
            gr = d.groupby("fold").rel_mae_gain_vs_random.mean().to_dict()
            ci = {f: (x.rnd_ci_lo.mean(), x.rnd_ci_hi.mean()) for f, x in d.groupby("fold")}
            st = C.classify(gr, ci, S.get("threshold", 0.01))
            out.append(U.finding(f"C4-C-{g}", "C", f"Graph-specific information of neighbour recent deviations ({g} graph)",
                                 f"rel. MAE gain over the stronger degree/distance-matched random graph by fold {_r(gr)}; over own-only {_r(gf)}; "
                                 f"best horizon {d.groupby('horizon').rel_mae_gain_vs_random.mean().idxmax()}",
                                 f"mean {np.mean(list(gr.values())):.4f}", "all stations, outer months", "paired day-block bootstrap",
                                 f"{sum(v > 0 for v in gr.values())}/{len(gr)} folds positive", "linear aggregate only; random control chosen on the same month (conservative)",
                                 f"{g} message passing", "degree/distance-matched random graphs (and own-only)", "low",
                                 "candidate graph" if st in ("supported_candidate", "requires_C5_confirmation") else "do not prioritise", st))
    if len(LT):
        b = LT[LT.checkpoint == "best"]
        out.append(U.finding("C4-C-learned", "C", "C3B learned adjacency structure",
                             f"effective neighbours median {b.effective_neighbours_median.median():.0f}, top-10 median distance {b.top10_median_km.median():.2f} km "
                             f"(geo kNN {b.geo_knn_median_km.median():.2f} km), Jaccard with geo {b.jaccard_top10_geo.mean():.3f}, OD {b.jaccard_top10_od_out.mean():.3f}; "
                             f"stability {OV.jaccard_top10.round(3).tolist() if len(OV) else 'n/a'}",
                             "descriptive", "B14/B15, F1, seed 0", "single seed, 3-epoch cap", "single fold (exploratory)",
                             "short training; dense softmax adjacency", "sparse learned graph (top-k) or none", "fixed graphs", "none",
                             "requires matched C5 confirmation", "requires_C5_confirmation"))
    return out


def _r(d):
    return {k: round(float(v), 4) for k, v in d.items()}


@U.guard_figs
def figures(ctx, io, INC, PROF, LT):
    plt = U.plt()
    out = []
    if len(INC):
        d = INC[INC.graph != "own_only"].groupby(["graph", "horizon"]).rel_mae_gain_vs_own.mean().unstack(1).reindex([g for g in GRAPHS if g in set(INC.graph)]) * 100
        fig, ax = plt.subplots(figsize=(5, 3))
        im = ax.imshow(d.values, cmap="RdBu", vmin=-max(abs(d.values).max(), 0.5), vmax=max(abs(d.values).max(), 0.5), aspect="auto")
        ax.set_yticks(range(len(d))); ax.set_yticklabels(d.index); ax.set_xticks(range(d.shape[1])); ax.set_xticklabels([f"{h * 15}" for h in d.columns])
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                ax.text(j, i, f"{d.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
        ax.set_xlabel("horizon (min)"); ax.grid(False); fig.colorbar(im, ax=ax, label="MAE gain over own-only (%)")
        out.append(io.fig(fig, "C_graph_information", "Cross-fitted B09 corrections; graph-lagged recent deviations added to own deviations. Mean over "
                          "flow tasks and folds; random graphs are the controls."))
    if len(PROF):
        fig, ax = plt.subplots(figsize=(4.6, 3))
        for mid, g in PROF[PROF.fold == ctx.S["discovery_fold"]].groupby("model"):
            g = g.groupby("dist_hi").mean_corr.mean()
            ax.plot(g.index, g.values, marker="o", ms=3, color=U.MODEL_COLORS.get(mid, "k"), label=mid)
        ax.set_xscale("log"); ax.set_xlabel("pair distance upper bin edge (km)"); ax.set_ylabel("mean residual correlation"); ax.legend(fontsize=6)
        out.append(io.fig(fig, "C_residual_corr_distance", "h=15 min residuals, 300 sampled stations, discovery fold (retrospective)."))
    G = ctx.keep.get("C_graphs")
    if len(LT) and G is not None:
        cols = [c for c in LT.columns if c.startswith("jaccard")]
        d = LT[LT.checkpoint == "best"].set_index(["model", "task"])[cols]
        fig, ax = plt.subplots(figsize=(5.2, 2.6))
        im = ax.imshow(d.values, cmap="Blues", vmin=0, aspect="auto"); ax.grid(False)
        ax.set_yticks(range(len(d))); ax.set_yticklabels([f"{a} {b}" for a, b in d.index]); ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c.replace("jaccard_top10_", "") for c in cols])
        fig.colorbar(im, ax=ax, label="Jaccard of top-10 neighbours")
        out.append(io.fig(fig, "C_learned_topology_overlap", "C3B adaptive adjacencies (inner-best checkpoint, F1, seed 0) vs training-only graphs."))
    return out


# ------------------------------------------------------------------ frozen graph replacement
def replacement_supports(ctx, G):
    from ..stgnn import graph as SG
    out = {}
    N = ctx.D.N
    geo = np.asarray(ctx.adj, np.float64)
    out["geo[original]"] = SG.supports(geo)[0]
    for g in ("od_out", "resid", "rand_deg"):
        A = G[g] + G[g].T
        A = (A > 0).astype(np.float64)
        dd = np.asarray(ctx.D.dist)
        A = A * np.exp(-(dd / max(np.median(dd[A > 0]), 1e-3)) ** 2) + A * 1e-3            # Gaussian distance weights, symmetric
        out[g] = SG.supports(A)[0]
    z = np.zeros((N, N), np.float32)
    out["self_only"] = dict(cheb=z, trans=z, trans_bwd=z)
    return out


def run_replacement(ctx):
    io = U.IO(ctx.out, "C_replacement")
    G = ctx.keep.get("C_graphs") or build_graphs(ctx, ctx.S["discovery_fold"], ctx.S["graph_k"])[1]
    sups = replacement_supports(ctx, G)
    rows = []
    for task in C.FLOW:
        for mid in ("B13", "B14"):
            ctx.budget.check(f"C_rep/{mid}/{task}")
            base = None
            for name, sup in sups.items():
                fz = ctx.frozen("C3B", mid, task, ctx.S["discovery_fold"], supports=sup, verify=name.startswith("geo"))
                if fz is None:
                    break
                model, cfg, v, period, origins = fz
                p, y, m = EN.infer(model, v, task, cfg["lookback"], period, origins, None, ctx.mb(mid))
                for hi, h in enumerate(C.H):
                    mae = float(np.abs(p[:, hi] - y[:, hi])[m[:, hi]].mean())
                    if name.startswith("geo"):
                        base = base or {}
                        base[h] = mae
                    rows.append(dict(model=mid, task=task, graph=name, horizon=h, mae=mae, rel_change_vs_original=mae / base[h] - 1 if base else np.nan))
                del model; ctx.free()
            ctx.checkpoint("C_replacement", dict(rows=rows))
    D = io.table("graph_replacement", rows)
    figs, findings = [], []
    if len(D):
        plt = U.plt()
        d = D.groupby(["model", "graph"]).rel_change_vs_original.mean().unstack(0) * 100
        fig, ax = plt.subplots(figsize=(4.8, 3)); d.plot.barh(ax=ax); ax.axvline(0, color="#888", lw=0.6)
        ax.set_xlabel("MAE change vs original geographic support (%)")
        figs.append(io.fig(fig, "C_graph_replacement", "Frozen C3B inner checkpoints (F1, seed 0), fixed support swapped at inference only: out of "
                           "distribution. Small changes = the model makes little use of the fixed graph."))
        so = D[D.graph == "self_only"].groupby("model").rel_change_vs_original.mean().to_dict()
        findings.append(U.finding("C4-C-replace", "C_replacement", "Dependence of trained STGNNs on their fixed graph",
                                  f"MAE change when the fixed support is removed (self only): {_r(so)}", "descriptive", "F1, flows",
                                  "deterministic; single seed", "single fold", "out-of-distribution intervention; adaptive graph in B14 remains",
                                  "graph module necessity", "original support", "inference only", "requires matched C5 confirmation",
                                  "requires_C5_confirmation"))
    return findings, figs
