"""UM-C45-B: is spatial information more useful when a station's own observations are unreliable?

Chronological matched probes (per fold, flow task, horizon): Poisson GLMs fitted on the fold's TRAINING window [E - fit_days, E)
(origin stride), evaluated on its outer month. All predictors share the OWN block (station level, seasonal profile at the target,
own multi-resolution levels and deviations, origin-visible reliability: missing / stale / reported-closed / age / network flow
gap / corruption indicator). They differ only in the NEIGHBOUR block (availability-weighted mean of neighbours' deviations and the
available-neighbour fraction) through: geo, od_out, od_in, resid, func (training-only graphs from C4), degree- and distance-matched
random graphs, and a generic network-level aggregate; each in a plain and a RELIABILITY-GATED variant (neighbour block x
own-unreliable indicator added). Capacity: every graph predictor and its controls have identical feature counts.

Corruption (simulated, labelled): station-level removal of the last `corrupt_bins` flow bins of own history for a random
`corrupt_frac` of (origin, station) cells. The SAME draw is applied to every predictor at evaluation; an independent draw is used
for training augmentation (all predictors alike). Targets are never altered. Neighbour aggregates exclude corrupted neighbours.

Evaluation subgroups (pre-registered, config.PREREG['B']): natural, origin-visible conditions on clean inputs (normal, reported-
closed station / neighbour from the C0 masks, stale status, network flow gap, outage duration so far) and corruption subgroups
(corrupted cells, uncorrupted geo-neighbours = spill-over, remaining cells). No frozen checkpoints are used here; closure results
are associations, not customer displacement.
"""

import numpy as np
import pandas as pd
import torch

from ..diagnostics import common as DU
from ..diagnostics.spatial import build_graphs
from . import cells as CE
from . import config as C
from . import glm as G
from . import stats as ST

WINDOWS = (4, 12, 24, 96)
NB_DIM = 9


class Feats:
    def __init__(s, F, D, cb):
        s.F, s.D, s.cb = F, D, cb
        s.O = CE.Origin(D, F.E)

    def _range(s, lo, hi):
        F = s.F
        n = (F.cv[hi] - F.cv[lo]).clamp(min=1)[:, None, None]
        return (F.cs[hi] - F.cs[lo]) / n, (F.pcs[hi] - F.pcs[lo]) / (hi - lo)[:, None, None].float()

    def own(s, o, h, corrupt):
        """(B, N, d_own) own block and (B, N, 8) deviation features (for neighbours), (B, N) unreliable flag."""
        F, D = s.F, s.D
        lg = torch.log1p
        lev, dev = [], []
        for w in WINDOWS:
            m, p = F._win(o, w)
            if corrupt is not None:
                if w <= s.cb:
                    mc, pc = p, p
                else:
                    mc, pc = s._range(o - w, o - s.cb)
                c3 = corrupt[..., None]
                m, p = torch.where(c3, mc, m), torch.where(c3, pc, p)
            lev.append(lg(m)); dev.append(torch.sign(m - p) * lg((m - p).abs()))
        dev = torch.cat(dev, -1)
        fl = s.O.flags(o)
        B, N = len(o), D.N
        cflag = corrupt.float() if corrupt is not None else torch.zeros(B, N, device=F.dev)
        rel = torch.stack([fl["missing"].float(), fl["stale"].float(), fl["closed"].float(), torch.log1p(fl["age"].clamp(min=0)) / 7,
                           fl["gap"].float(), cflag], -1)
        X = torch.cat([F.group("identity", o, h), F.group("profile", o, h), torch.cat(lev, -1), dev, rel], -1)
        unrel = fl["missing"] | fl["stale"] | fl["closed"] | (corrupt if corrupt is not None else torch.zeros_like(fl["closed"]))
        return X, dev, unrel

    @staticmethod
    def neighbour(dev, W, avail):
        """Availability-weighted neighbour mean of deviations (B, N, 8) and available-neighbour fraction (B, N, 1)."""
        a = avail.float()
        num = torch.einsum("ij,bjd->bid", W, dev * a[..., None])
        den = torch.einsum("ij,bj->bi", W, a)
        return torch.cat([num / den.clamp(min=1e-6)[..., None], den[..., None]], -1)


def predictor_names(names):
    return ["own"] + [x for g in names for x in (g, f"{g}+gate")]


def block(p, Xown, dev, unrel, avail, Wd):
    """Feature tensor (B, N, d) of one predictor: own block, + neighbour block, + gated copy (neighbour x own-unreliable)."""
    if p == "own":
        return Xown
    g = p.removesuffix("+gate")
    nb = Feats.neighbour(dev, Wd[g], avail)
    return torch.cat([Xown, nb], -1) if p == g else torch.cat([Xown, nb, nb * unrel[..., None].float()], -1)


def predictor_blocks(Xown, dev, unrel, avail, Wd, names):
    """dict predictor -> feature tensor (B, N, d). Plain and gated variants for every non-own predictor (small batches only;
    the fit and evaluation loops build one block at a time)."""
    return {p: block(p, Xown, dev, unrel, avail, Wd) for p in predictor_names(names)}


def _draw(shape, frac, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return (torch.rand(shape, generator=g) < frac).to(dev)


def _subgroups(k, hi, rows, fl, corrupt, geo_bool):
    """Boolean (n_rows, N) numpy masks per pre-registered subgroup (intersected with the full population)."""
    M = k["masks"]
    full = M["full"][rows, hi]
    clo = fl["closed"].cpu().numpy(); st = fl["stale"].cpu().numpy(); gap = fl["gap"].cpu().numpy(); run = fl["run"].cpu().numpy()
    mis = fl["missing"].cpu().numpy()
    nbc = M["dis_reported_neighbor"][rows, hi]
    out = {"all": full,
           "normal": M["operational"][rows, hi] & ~clo & ~nbc & ~st & ~mis & ~gap,
           "closed_station": M["dis_reported_affected"][rows, hi], "closed_neighbor": nbc,
           "stale": full & st, "flow_gap": full & gap,
           "outage_lt1h": full & clo & (run <= 4), "outage_1to6h": full & clo & (run > 4) & (run < CE.OUTAGE_CAP),
           "outage_ge6h": full & clo & (run >= CE.OUTAGE_CAP)}
    if corrupt is not None:
        c = corrupt.cpu().numpy()
        nb = (c.astype(np.float32) @ geo_bool.T.astype(np.float32)) > 0          # some geo-neighbour j of i corrupted
        out = {"corrupted": full & c, "spillover_neighbor": full & ~c & nb, "corruption_clean": full & ~c & ~nb}
    return out


def eval_chunk(fx, P, Wd, names, k, hi, h, rr, cor, geo_bool, a, nd, acc, support, fold, task):
    """Predict every predictor for origins k['origins'][rr] and add per-day statistics per subgroup into `acc`."""
    D = fx.D
    origins = k["origins"]
    o = torch.as_tensor(origins[rr], device=fx.F.dev)
    Xo, dv, ur = fx.own(o, h, cor)
    av = ~cor if cor is not None else torch.ones_like(ur)
    fl = fx.O.flags(o)
    sub = _subgroups(k, hi, rr, fl, cor, geo_bool)
    dd = ST.day_index(origins[rr], a)
    for sg, m in sub.items():
        if m.any():
            r_, c_ = np.nonzero(m)
            support.setdefault((fold, task, h, sg), set()).update(np.unique(c_ * 10000 + dd[r_]).tolist())
    masks = {sg: torch.as_tensor(m, device=fx.F.dev) for sg, m in sub.items() if m.any()}
    yy = torch.as_tensor(k["y"][rr, hi].astype(np.float32), device=fx.F.dev)
    day = torch.as_tensor(dd, device=fx.F.dev)
    for p in predictor_names(names):
        X = block(p, Xo, dv, ur, av, Wd)
        mu = G.predict(P[p], X.reshape(-1, X.shape[-1])).reshape(len(rr), D.N)
        for sg, st_ in ST.reg_stats_multi(yy, mu, masks, day, nd).items():
            acc[(sg, p)] = acc[(sg, p)] + st_ if (sg, p) in acc else st_


def evaluate_task(ctx, fold, task, Wd, geo_bool, rec_metrics, rec_stats, support):
    S, D = ctx.S, ctx.D
    E = ctx.R.folds[fold]["train"][1]
    a = ctx.R.folds[fold]["validation"][0]
    j = C.FLOW.index(task)
    F = ctx.features(fold, task)
    k = ctx.load(fold, task)
    if k is None:
        ctx.log(f"    B: no verified targets for {fold}/{task}; skipped"); return
    fx = Feats(F, D, S["corrupt_bins"])
    names = list(C.PREREG["B"]["predictors"][1:])
    origins = k["origins"]
    nd = int(ST.day_index(origins, a).max()) + 1
    for hi, h in enumerate(C.H):
        if h not in S["spatial_h"]:
            continue
        ctx.budget.check(f"B/{fold}/{task}/h{h}")
        # ---- fit on the training window (targets stay inside [0, E))
        fo = CE.fit_origins(E, h, S["fit_days"], S["fit_stride"], F.dev)
        cfit = _draw((len(fo), D.N), S["corrupt_frac"], 1000 * C.FOLDS.index(fold) + 10 * j + hi + 1, F.dev)
        Xo, dv, ur = fx.own(fo, h, cfit)
        y = D.flows[fo + h - 1, :, j].reshape(-1)
        w = D.fv[fo + h - 1][:, None].expand(-1, D.N).reshape(-1)
        P = {}
        for p in predictor_names(names):                                        # one design matrix on the device at a time
            X = block(p, Xo, dv, ur, ~cfit, Wd)
            P[p] = G.fit(X.reshape(-1, X.shape[-1]), y, w, "poisson", ridge=S["ridge"], iters=S["newton_iters"])
            del X
        del Xo, dv
        ctx.free()
        # ---- evaluate on the outer month: clean pass and identical corruption draw
        rows_ok = np.flatnonzero(k["masks"]["full"][:, hi].any(-1))
        ceval = _draw((len(origins), D.N), S["corrupt_frac"], 1000 * C.FOLDS.index(fold) + 10 * j + hi + 500, F.dev)
        for mode in ("clean", "corrupt"):
            acc = {}
            for s0 in range(0, len(rows_ok), 384):
                rr = rows_ok[s0:s0 + 384]
                cor = ceval[rr] if mode == "corrupt" else None
                eval_chunk(fx, P, Wd, names, k, hi, h, rr, cor, geo_bool, a, nd, acc, support, fold, task)
            for (sg, p), st_ in acc.items():
                rec_stats[(task, h, sg, p)][fold] = st_
                n = st_[:, 0].sum()
                rec_metrics.append(dict(fold=fold, task=task, horizon=h, pass_=mode, subgroup=sg, predictor=p, n=int(n),
                                        mae=st_[:, 1].sum() / max(n, 1), rmse=np.sqrt(st_[:, 2].sum() / max(n, 1)),
                                        days=int((st_[:, 0] > 0).sum())))
        ctx.log(f"    B {fold}/{task}/h{h}: {len(P)} predictors fitted and evaluated")
        del P
        ctx.free()


def run(ctx):
    from collections import defaultdict
    S = ctx.S
    io = DU.IO(ctx.out, "B")
    rec_metrics, support = [], {}
    rec_stats = defaultdict(dict)
    meta_rows = []
    from ..diagnostics.runner import BudgetStop
    for fold in S["folds"]:
      try:
        ctx.budget.check(f"B/{fold}")
        Wn, Graw, meta = build_graphs(ctx, fold, k=S["graph_k"], seed=S["seed"])
        N = ctx.D.N
        net = torch.full((N, N), 1.0 / max(N - 1, 1), device=ctx.D.flows.device); net.fill_diagonal_(0)
        Wd = {g: Wn[g] for g in C.PREREG["B"]["predictors"][1:] if g != "network"}
        Wd["network"] = net
        geo_bool = Graw["geo"] > 0
        meta_rows += [dict(fold=fold, graph=g, **v) for g, v in meta.items()]
        for task in C.FLOW:
            evaluate_task(ctx, fold, task, Wd, geo_bool, rec_metrics, rec_stats, support)
        ctx.checkpoint("B", dict(metrics=rec_metrics))
        ctx.free()
      except BudgetStop as e:                                                # completed (fold, task, horizon) probes are kept
        ST.mark_partial(ctx, "B", fold, e); break
    io.table("graph_metadata", meta_rows)
    M = io.table("subgroup_metrics", pd.DataFrame(rec_metrics).rename(columns={"pass_": "pass"}))
    sup = io.table("event_support", [dict(fold=f, task=t, horizon=h, subgroup=sg, station_days=len(v), days=len({x % 10000 for x in v}))
                                     for (f, t, h, sg), v in support.items()])
    comp = compare(rec_stats, sup)
    CT = io.table("graph_comparisons", comp)
    findings, R = decide(CT, M)
    io.table("subgroup_decisions", R)
    io.table("gating_comparisons", decide_gating(CT))
    figs = figures(io, CT, M)
    return findings, figs


# ------------------------------------------------------------------ registered comparisons and decisions
UNRELIABLE = ("closed_station", "closed_neighbor", "stale", "flow_gap", "outage_lt1h", "outage_1to6h", "outage_ge6h", "corrupted")


def extra_features(pred, ref):
    """Feature-count difference (predictor minus reference): neighbour block = NB_DIM, gate adds another NB_DIM."""
    n = lambda q: 0 if q == "own" else (2 * NB_DIM if q.endswith("+gate") else NB_DIM)          # noqa: E731
    return n(pred) - n(ref)


def compare(rec_stats, sup):
    """Registered comparisons. Spatial evidence: each real graph (plain and gated) vs own-only and vs EVERY capacity-matched
    control of the same variant. Gating evidence (exploratory): each gated graph vs the same graph ungated."""
    P = C.PREREG["B"]
    rows = []
    keys = sorted({(t, h, sg) for (t, h, sg, p) in rec_stats})
    for (t, h, sg) in keys:
        s_ = sup[(sup.task == t) & (sup.horizon == h) & (sup.subgroup == sg)] if len(sup) else sup
        okf = s_[(s_.station_days >= P["min_station_days"]) & (s_.days >= P["min_days"])] if len(s_) else s_
        sup_cols = dict(min_station_days=int(s_.station_days.min()) if len(s_) else 0, min_days=int(s_.days.min()) if len(s_) else 0,
                        support_folds=int(okf.fold.nunique()) if len(okf) else 0)
        for variant in ("", "+gate"):
            ctl_names = [f"{c}{variant}" for c in P["controls"]]
            for g in P["real_graphs"]:
                pred = f"{g}{variant}"
                A = rec_stats.get((t, h, sg, pred))
                if not A:
                    continue
                refs = [("own", "own")] + [(c, "control") for c in ctl_names] + ([(g, "ungated")] if variant else [])
                for ref, kind in refs:
                    Bs = rec_stats.get((t, h, sg, ref))
                    if not Bs:
                        continue
                    r = ST.registered(A, Bs, "reg", t)
                    fam = f"{t}|{h}|{sg}|gate_vs_plain" if kind == "ungated" else f"{t}|{h}|{sg}|{ref}"
                    rows.append(dict(task=t, horizon=h, subgroup=sg, predictor=pred, reference=ref, ref_kind=kind,
                                     extra_features=extra_features(pred, ref), **sup_cols, family=fam, **r))
    rows = ST.decide(rows, P["min_folds"])
    return pd.DataFrame(rows)


def row_pass(r, P, min_gain):
    """Every registered requirement for one comparison row (MAE AND RMSE)."""
    return bool(r.get("registered_pass", False) and r.get("mae_verdict") == "A better" and r.get("rmse_verdict") == "A better"
                and r.get("mae_rel", -1) >= min_gain and r.get("rmse_rel", -1) >= min_gain
                and r.get("mae_rel_ci_lo", -1) > 0 and r.get("rmse_rel_ci_lo", -1) > 0
                and r.get("folds_pos", 0) >= P["min_folds"] and r.get("support_folds", 0) >= P["min_folds"]
                and r.get("informative_blocks", 0) >= C.MIN_INFORMATIVE_BLOCKS)


def decide_spatial(CT, P=None):
    """One row per (task, horizon, predictor, subgroup): accepted only if EVERY required comparison (own-only and each control
    of the same variant) is present and passes, and normal-operation non-inferiority holds. Missing -> not accepted."""
    P = P or C.PREREG["B"]
    nor = CT[(CT.subgroup == "normal") & (CT.reference == "own")].set_index(["task", "horizon", "predictor"]).mae_rel_ci_lo
    rows = []
    for (t, h, p, sg), x in CT[CT.ref_kind.isin(["own", "control"])].groupby(["task", "horizon", "predictor", "subgroup"]):
        variant = "+gate" if p.endswith("+gate") else ""
        required = ["own"] + [f"{c}{variant}" for c in P["controls"]]
        have = {r.reference: r._asdict() for r in x.itertuples(index=False)}
        missing = [q for q in required if q not in have]
        passed = {q: row_pass(have[q], P, P["min_gain"]) for q in required if q in have}
        ctl = [have[q] for q in required[1:] if q in have]
        ni = nor.get((t, h, p), np.nan) if sg != "all" else np.nan
        ni_ok = sg == "all" or (np.isfinite(ni) and ni >= P["clean_noninferiority"])
        ok = not missing and all(passed.values()) and ni_ok
        rows.append(dict(task=t, horizon=h, predictor=p, subgroup=sg, n_required=len(required), n_present=len(have),
                         n_passed=int(sum(passed.values())), missing=",".join(missing), failing=",".join(q for q, v in passed.items() if not v),
                         gain_vs_own=have["own"]["mae_rel"] if "own" in have else np.nan,
                         rmse_gain_vs_own=have["own"]["rmse_rel"] if "own" in have else np.nan,
                         min_gain_vs_controls=min((c["mae_rel"] for c in ctl), default=np.nan),
                         min_rmse_gain_vs_controls=min((c["rmse_rel"] for c in ctl), default=np.nan),
                         weakest_control=min(ctl, key=lambda c: c["mae_rel"])["reference"] if ctl else "",
                         folds_pos=min((v["folds_pos"] for v in have.values()), default=0),
                         support_folds=int(x.support_folds.min()), min_informative_blocks=int(x.informative_blocks.min()),
                         normal_ci_lo=ni, accepted=ok))
    return pd.DataFrame(rows)


def decide_gating(CT):
    """Gated vs the same graph ungated (exploratory: the gate adds NB_DIM features; 1% registered rule)."""
    x = CT[CT.ref_kind == "ungated"].copy()
    if not len(x):
        return x
    P = C.PREREG["B"]
    x["gate_pass"] = [row_pass(r._asdict(), P, C.MIN_REL) for r in x.itertuples(index=False)]
    x["unreliable_subgroup"] = x.subgroup.isin(UNRELIABLE)
    return x[["task", "horizon", "subgroup", "predictor", "reference", "extra_features", "mae_rel", "rmse_rel", "mae_rel_ci_lo",
              "rmse_rel_ci_lo", "verdict", "folds_pos", "support_folds", "informative_blocks", "p_holm", "registered_pass",
              "registered_worse", "gate_pass", "unreliable_subgroup"]]


def decide(CT, M):
    P = C.PREREG["B"]
    f = []
    if not len(CT):
        return f, pd.DataFrame()
    R = decide_spatial(CT, P)
    Rs = R[R.subgroup != "all"]
    acc = Rs[Rs.accepted]
    best = Rs.sort_values("min_gain_vs_controls", ascending=False).head(3)
    desc = "; ".join(f"{r.predictor} {r.subgroup} {r.task} h{r.horizon}: vs own {r.gain_vs_own:+.3f}, min vs controls "
                     f"{r.min_gain_vs_controls:+.3f} ({r.weakest_control}), {r.n_passed}/{r.n_required} pass" for r in best.itertuples())
    GT = decide_gating(CT)
    gate_ok = GT[GT.gate_pass & GT.unreliable_subgroup] if len(GT) else GT
    f.append(ST.finding("C45-B1", "B", "Spatial information conditional on observation reliability (real graph vs own-only AND every "
                        "capacity-matched control)",
                        f"{len(acc)}/{len(Rs)} predictor x subgroup x task x horizon cells accepted (MAE and RMSE >= 5% vs own-only and "
                        f"vs EACH of {list(P['controls'])}, CIs > 0, Holm, >= 3/4 folds, support, clean non-inferiority; missing "
                        f"comparisons never accepted); largest worst-case gains: {desc}",
                        f"max min-gain vs controls {Rs.min_gain_vs_controls.max():+.3f}" if len(Rs) else "n/a",
                        "4 folds x 2 flow tasks x horizons (1, 4, 12)", ST.PROTO_C2, "chronological, 4 folds",
                        "linear probes; simulated corruption is feature-level; closures are associations",
                        "spatial propagation (gating judged separately in C45-B3)", "own-only, degree/distance-matched random graphs, network mean",
                        "probes (seconds per fit)", "include spatial propagation in C5" if len(acc) else
                        "do not make spatial propagation a default component; at most an optional C5 control",
                        "supported_candidate" if len(acc) else ("inconclusive" if (Rs.min_gain_vs_controls > 0).any() else "rejected"),
                        "chronological_probe"))
    g = R[R.subgroup == "all"]
    if len(g):
        f.append(ST.finding("C45-B2", "B", "Global graph-specific gain under the C2 rule (all cells, clean inputs)",
                            "per predictor: " + "; ".join(f"{r.predictor} {r.task} h{r.horizon}: own {r.gain_vs_own:+.4f}, min ctl "
                                                         f"{r.min_gain_vs_controls:+.4f}, {r.n_passed}/{r.n_required}"
                                                         for r in g.sort_values("min_gain_vs_controls", ascending=False).head(6).itertuples()),
                            f"accepted {int(g.accepted.sum())}/{len(g)} (all required comparisons pass)", "all cells", ST.PROTO_C2,
                            "chronological, 4 folds", "linear probes", "graph propagation (global)", "own-only and every matched control",
                            "probes", "global graph gain only if it passes against own-only and every control",
                            "supported_candidate" if g.accepted.any() else "inconclusive", "chronological_probe"))
    if len(GT):
        f.append(ST.finding("C45-B3", "B", "Reliability gating: gated graph vs the SAME graph ungated (+9 features)",
                            f"gate passes (1% registered rule, MAE and RMSE) in unreliable subgroups: {len(gate_ok)}/"
                            f"{int(GT.unreliable_subgroup.sum())}; in reliable / all cells: {int((GT.gate_pass & ~GT.unreliable_subgroup).sum())}/"
                            f"{int((~GT.unreliable_subgroup).sum())}; registered losses: {int(GT.registered_worse.sum())}",
                            f"median gain {GT.mae_rel.median():+.4f}", "4 folds x 2 flow tasks x horizons (1, 4, 12)", ST.PROTO_C2,
                            "chronological, 4 folds; comparison not part of the pre-registered B acceptance rule (exploratory)",
                            "the gate adds NB_DIM=9 features (capacity confound partly controlled by the ungated graph)",
                            "reliability gate on the spatial branch", "same graph without gate", "probes",
                            "gate only if it helps in unreliable subgroups without registered losses elsewhere",
                            "requires_C5_confirmation" if len(gate_ok) and not GT.registered_worse.any() else
                            ("rejected" if GT.registered_worse.any() and not len(gate_ok) else "inconclusive"),
                            "chronological_probe_exploratory"))
    return f, R


@ST.guard_figs
def figures(io, CT, M):
    plt = DU.plt()
    figs = []
    x = CT[(CT.reference == "own") & (CT.subgroup != "all")]
    if len(x):
        for t in C.FLOW:
            sub = x[x.task == t]
            if not len(sub):
                continue
            hs = sorted(sub.horizon.unique())
            fig, axs = plt.subplots(1, len(hs), figsize=(3.9 * len(hs), 3.8), squeeze=False, layout="constrained")
            for ax, h in zip(axs[0], hs):
                T = sub[sub.horizon == h].pivot_table(index="subgroup", columns="predictor", values="mae_rel")
                lim = max(np.nanpercentile(np.abs(T.values), 95), 1e-3)                  # robust scale; larger values saturate
                im = ax.imshow(T.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False)
                ax.set_xticks(range(T.shape[1])); ax.set_xticklabels(T.columns, rotation=70, fontsize=6)
                ax.set_yticks(range(T.shape[0])); ax.set_yticklabels(T.index, fontsize=6.5)
                ax.set_title(f"{t}, h={h} ({15 * h} min)", fontsize=8)
                fig.colorbar(im, ax=ax, shrink=0.7, label="relative MAE gain vs own-only")
            figs.append(io.fig(fig, f"B_graph_utility_{t}", "Pooled F1-F4 outer months (chronological probes fitted on each fold's "
                               "training window). Blue = predictor beats the own-history-only probe on that subgroup. Corruption "
                               "subgroups are simulated (identical draws for all predictors). Colour scale = 95th percentile of |gain| "
                               "(saturated beyond); exact values and supports in graph_comparisons.csv / event_support.csv."))
    y = CT[(CT.ref_kind == "control") & CT.predictor.str.endswith("+gate")]
    if len(y):
        best = y.groupby(["task", "horizon", "subgroup", "predictor"]).mae_rel.min().reset_index()
        piv = best.groupby(["subgroup", "horizon"]).mae_rel.max().unstack()
        fig, ax = plt.subplots(figsize=(4.8, 3.8), layout="constrained")
        lim = max(np.nanpercentile(np.abs(piv.values), 95), 1e-3)
        im = ax.imshow(piv.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False)
        ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index, fontsize=6.5)
        ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{15 * h} min" for h in piv.columns], fontsize=7)
        for i in range(piv.shape[0]):
            for jj in range(piv.shape[1]):
                ax.text(jj, i, f"{piv.values[i, jj]:+.3f}", ha="center", va="center", fontsize=6)
        fig.colorbar(im, ax=ax, shrink=0.8, label="gain of best gated real graph over its best matched control")
        figs.append(io.fig(fig, "B_reliability_horizon_gain", "Graph-specific gain = relative MAE gain of the best reliability-gated "
                           "real graph over the strongest capacity-matched control (random degree/distance graphs, network mean), max over "
                           "tasks. Positive values only matter where the C2 rule and support criteria also hold (graph_comparisons.csv)."))
    return figs
