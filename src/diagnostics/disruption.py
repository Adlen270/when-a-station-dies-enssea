"""UM-C4-H: disruption-associated errors (observational) and robustness to input corruption (frozen checkpoints).

H_obs (saved predictions; descriptive, NO causal displacement claims):
  * C0 disruption populations (reported = origin-visible; confirmed/any = retrospective outage list -> sensitivity only);
  * placebo: the same stations in operational cells outside their affected cells;
  * distance decay: error by distance from the nearest station reported closed at the origin;
  * recently reopened stations (closed within the previous 24 h, open at t); stale status (age at origin);
    origins with missing flow bins in the previous 6 hours.
H_corruption: the registered C2-E scenarios (validation.robustness) applied to inputs only on frozen checkpoints (C3 B09 refit;
C3B inner checkpoints), targets unchanged; plus an extension removing per-station flow history (x_flow_avail channel).
Degradation is split between corrupted stations and uncorrupted stations (spill-over through graph propagation).
"""

import numpy as np
import pandas as pd
import torch

from ..validation import robustness as RB
from . import common as U
from . import config as C
from . import engine as EN

POPS = ("operational", "dis_reported_affected", "dis_reported_neighbor", "dis_confirmed_affected", "dis_confirmed_neighbor")


def _score(task, p, y, m):
    if task == "status":
        ok = m & (y >= 0)
        ll = -np.log(np.clip(np.take_along_axis(p, np.clip(y, 0, 2)[..., None], -1)[..., 0], 1e-7, 1))
        return ll, ok
    return np.abs(p - y.astype(np.float32)), m


def run_obs(ctx):
    io = U.IO(ctx.out, "H_obs")
    S = ctx.S
    rows, ring, cond, findings = [], [], [], []
    D = ctx.D
    dist = np.asarray(D.dist)
    for fold in S["folds"]:
        ctx.budget.check(f"H_obs/{fold}")
        for task in C.FLOW + ("status",):
            k = ctx.load(fold, task, C.C3_MODELS + C.C3B_MODELS)
            if k is None:
                continue
            o = k["origins"]
            ot = torch.as_tensor(o, device=D.flows.device)
            closed = (((D.rel[ot] >> 2) & 1) == 1).cpu().numpy()
            reopen = np.zeros_like(closed)
            for q in range(1, 97):
                reopen |= (((D.rel[ot - q] >> 2) & 1) == 1).cpu().numpy()
            reopen &= ~closed
            age = D.age[ot].float().cpu().numpy()
            gap = np.zeros(len(o), bool)
            fvn = D.fv.cpu().numpy()
            for q in range(1, 25):
                gap |= ~fvn[o - q]
            mind = np.full(closed.shape, np.inf, np.float32)
            for i in np.flatnonzero(closed.any(1)):
                mind[i] = dist[:, closed[i]].min(1)
            for mid, p in k["preds"].items():
                for hi, h in enumerate(C.H):
                    e, ok = _score(task, p[:, hi], k["y"][:, hi], k["masks"]["full"][:, hi])
                    full = float(e[ok].mean())
                    for pop in POPS:
                        if pop not in k["masks"]:
                            continue
                        s = k["masks"][pop][:, hi] & ok
                        r = dict(fold=fold, task=task, model=mid, horizon=h, population=pop, n=int(s.sum()), score=float(e[s].mean()) if s.any() else np.nan,
                                 rel_to_full=float(e[s].mean() / full - 1) if s.any() else np.nan)
                        if pop.endswith("affected") or pop.endswith("neighbor"):
                            ever = s.any(0)
                            pl = k["masks"]["operational"][:, hi] & ok & ever[None] & ~k["masks"][pop][:, hi]
                            r["placebo_score"] = float(e[pl].mean()) if pl.any() else np.nan
                            r["rel_to_placebo"] = r["score"] / r["placebo_score"] - 1 if pl.any() and s.any() else np.nan
                        rows.append(r)
                    if mid in ("B05", "B09", "B13", "B14", "B15"):
                        b = np.digitize(mind, [0.25, 0.5, 1, 2, 4])
                        for j, lab in enumerate(("<0.25 (incl. self)", "0.25-0.5", "0.5-1", "1-2", "2-4", ">4 or none")):
                            s = ok & (b == j)
                            if s.sum() > 200:
                                ring.append(dict(fold=fold, task=task, model=mid, horizon=h, ring_km=lab, n=int(s.sum()), rel_to_full=float(e[s].mean() / full - 1)))
                        for cname, s in (("recently_reopened", reopen), ("status_age_gt_60min", age > 60), ("status_age_gt_360min", age > 360),
                                         ("flow_gap_prev_6h", np.broadcast_to(gap[:, None], ok.shape))):
                            s = s & ok
                            if s.sum() > 200:
                                cond.append(dict(fold=fold, task=task, model=mid, horizon=h, condition=cname, n=int(s.sum()), rel_to_full=float(e[s].mean() / full - 1)))
            ctx.free()
        ctx.checkpoint("H_obs", dict(rows=rows))
    R = io.table("disruption_populations", rows); RG = io.table("closure_distance_decay", ring); CD = io.table("reliability_conditions", cond)
    if len(R):
        b = R[(R.model == "B09") & (R.population == "dis_reported_neighbor")]
        a = R[(R.model == "B09") & (R.population == "dis_reported_affected")]
        findings.append(U.finding("C4-H1", "H_obs", "Errors around origin-visible closures (descriptive)",
                                  f"B09 score relative to placebo (same stations, other times): neighbours {b.rel_to_placebo.mean():+.3f}, affected {a.rel_to_placebo.mean():+.3f}",
                                  f"{b.rel_to_placebo.mean():+.3f}", f"{int(b.n.sum())} neighbour cells", "descriptive", f"{b.fold.nunique()} folds",
                                  "closure timing correlates with season, events and maintenance; no causal displacement claim",
                                  "closure-aware masking / neighbour reweighting module", "placebo cells", "none",
                                  "requires matched C5 confirmation", "requires_C5_confirmation"))
    if len(CD):
        c = CD[(CD.model == "B09")].groupby(["task", "condition"]).rel_to_full.mean()
        findings.append(U.finding("C4-H2", "H_obs", "Reliability conditions at the origin (reopening, stale status, flow gaps)",
                                  f"B09 relative error vs full population: {_r(c.to_dict())}", "descriptive", "all folds", "descriptive",
                                  f"{CD.fold.nunique()} folds", "conditions co-occur with low activity", "explicit reliability/age embedding",
                                  "none", "none", "descriptive", "descriptive"))
    figs = []
    if len(RG):
        plt = U.plt()
        fig, ax = plt.subplots(figsize=(5, 3))
        order = ["<0.25 (incl. self)", "0.25-0.5", "0.5-1", "1-2", "2-4", ">4 or none"]
        for mid, g in RG[RG.task == "departures"].groupby("model"):
            g = g.groupby("ring_km").rel_to_full.mean().reindex(order)
            ax.plot(range(len(order)), g.values * 100, marker="o", ms=3, color=U.MODEL_COLORS.get(mid, "k"), label=mid)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=30, fontsize=6); ax.axhline(0, color="#888", lw=0.6)
        ax.set_xlabel("distance to nearest station reported closed at origin (km)"); ax.set_ylabel("MAE relative to full (%)"); ax.legend(fontsize=6)
        figs.append(io.fig(fig, "H_closure_distance", "Departures, all horizons and folds. Descriptive association, not displacement."))
    return findings, figs


def run_corruption(ctx):
    io = U.IO(ctx.out, "H_corruption")
    S = ctx.S
    rows = []
    dist = np.asarray(ctx.D.dist)
    jobs = [(t, f, "C3", "B09") for f in S["corruption_folds"] for t in ("departures", "arrivals", "status")]
    jobs += [("departures", S["discovery_fold"], "C3B", m) for m in ("B13", "B14", "B15", "B09NR")]
    scen = list(RB.grid()) + [("station_interruption", dict(n_stations=12, hours=24, flows_too=True))]
    for task, fold, src, mid in jobs:
        ctx.budget.check(f"H_corr/{mid}/{task}")
        fz = ctx.frozen(src, mid, task, fold)
        if fz is None:
            continue
        model, cfg, v, period, origins = fz
        L = cfg["lookback"]
        p0, y, m = EN.infer(model, v, task, L, period, origins, None, ctx.mb(mid))
        e0, ok = _score(task, p0, y, m)
        for name, p in scen:
            p = dict(p); ft = p.pop("flows_too", False)
            pc, _, _ = EN.infer(model, v, task, L, period, origins, EN.scenario_hook(name, p, dist, S["seed"], ft), ctx.mb(mid))
            e, _ = _score(task, pc, y, m)
            Msk = np.stack([RB.scenario_mask(name, L, len(dist), int(oo), S["seed"], dist, **p)[-16:].any(0) for oo in origins])   # last 4 h
            hit = np.broadcast_to(Msk[:, None], ok.shape)
            r = dict(task=task, fold=fold, model=mid, source=src, scenario=name + ("+flows" if ft else ""), params=str(p),
                     degradation=float(e[ok].mean() / e0[ok].mean() - 1))
            r["degr_corrupted_st"] = float(e[ok & hit].mean() / e0[ok & hit].mean() - 1) if (ok & hit).any() else np.nan
            r["degr_uncorrupted_st"] = float(e[ok & ~hit].mean() / e0[ok & ~hit].mean() - 1) if (ok & ~hit).any() else np.nan
            rows.append(r)
        ctx.checkpoint("H_corruption", dict(rows=rows))
        del model; ctx.free()
    D = io.table("corruption_degradation", rows)
    figs, findings = [], []
    if len(D):
        plt = U.plt()
        d = D[D.task == "departures"].assign(lab=lambda x: x.scenario + " " + x.params.str.replace("[{}' ]", "", regex=True))
        piv = d.pivot_table(index="lab", columns="model", values="degradation") * 100
        fig, ax = plt.subplots(figsize=(6, 4))
        piv.plot.barh(ax=ax, width=0.8, color=[U.MODEL_COLORS.get(c, "k") for c in piv.columns]); ax.axvline(0, color="#888", lw=0.6)
        ax.set_xlabel("MAE degradation vs clean inputs (%)"); ax.set_ylabel(""); ax.legend(fontsize=6)
        figs.append(io.fig(fig, "H_corruption_curves", "Departures; C2-E scenarios on inputs only, frozen checkpoints (B09 refit C3; C3B inner, F1). "
                           "Models were not trained with missingness augmentation."))
        sp = D[D.source == "C3B"].groupby("model").degr_uncorrupted_st.mean().to_dict()
        findings.append(U.finding("C4-H3", "H_corruption", "Robustness to missing inputs and spill-over to uncorrupted stations",
                                  f"mean degradation by model {_r(D.groupby('model').degradation.mean().to_dict())}; spill-over on uncorrupted stations {_r(sp)}",
                                  "descriptive", "F1 outer month", "deterministic masks; no CI", "single fold",
                                  "out-of-distribution corruption", "mask-aware encoder + missingness augmentation (Marisca et al. 2024)",
                                  "clean inputs", "inference only", "requires matched C5 confirmation", "requires_C5_confirmation"))
    return findings, figs


def _r(d):
    return {str(k): round(float(v), 4) for k, v in d.items()}
