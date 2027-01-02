"""UM-C4-E: inventory and state transitions (status task) and inventory <-> flow usefulness.

Origin state = status class at instant t (contract input); target = class at t+h. Transition categories are defined by
(origin class, target class) and are therefore outcome-defined: they DESCRIBE where errors are, they are not deployable groups.
Deployable conditioning variables: origin class, bikes / docks at t, time already spent in the current state (<= 24 h).
Usefulness probes are cross-fitted B09 corrections (alternating weeks inside the outer month):
  status <- inventory / recent net flow / multi-resolution flow;   flows <- inventory.
Inventory-balance discrepancy = |bikes(t+1) - bikes(t) - (arrivals_t - departures_t)| >= 2 in the fold TRAINING window
(rebalancing is only one of several explanations: feed latency, e-bike docking, counting conventions).
"""

import numpy as np
import pandas as pd
import torch

from ..research.common import spearman
from . import common as U
from . import config as C
from . import probes as PR

CLS = ("empty", "normal", "full")
BIKE_BINS = [0, 1, 2, 3, 5, 10, 1000]


def time_in_state(D, o, cap=96):
    c0 = D.cls[o]
    same = torch.ones_like(c0, dtype=torch.bool)
    rl = torch.zeros(c0.shape, device=c0.device, dtype=torch.int16)
    for q in range(1, cap + 1):
        same &= D.cls[o - q] == c0
        rl += same.short()
    return rl


def run(ctx):
    io = U.IO(ctx.out, "E")
    S = ctx.S
    tr, bd, tis, usef, disc, findings = [], [], [], [], [], []
    for fold in S["folds"]:
        ctx.budget.check(f"E/{fold}")
        k = ctx.load(fold, "status", C.C3_MODELS)
        if k is None or "B09" not in k["preds"]:
            continue
        D = ctx.D
        o = torch.as_tensor(k["origins"], device=D.flows.device)
        c0 = D.cls[o].cpu().numpy().astype(int)                                   # (n, N)
        bikes = D.bikes[o].cpu().numpy(); docks = D.docks[o].cpu().numpy()
        rl = time_in_state(D, o).cpu().numpy()
        a = ctx.R.folds[fold]["validation"][0]
        unit = U.day_units(k["origins"], a); nu = int(unit.max()) + 1
        models = [x for x in ("B02", "B05", "B06", "B09") if x in k["preds"]]
        for hi, h in enumerate(C.H):
            ok = k["masks"]["full"][:, hi] & (k["y"][:, hi] >= 0) & (c0 >= 0)
            y = k["y"][:, hi]
            for mid in models:
                p = k["preds"][mid][:, hi]
                am = p.argmax(-1)
                pt = np.take_along_axis(p, np.clip(y, 0, 2)[..., None], -1)[..., 0]
                for i0 in range(3):
                    for i1 in range(3):
                        s = ok & (c0 == i0) & (y == i1)
                        if s.sum():
                            tr.append(dict(fold=fold, horizon=h, model=mid, origin=CLS[i0], target=CLS[i1], n=int(s.sum()), share=float(s.sum() / ok.sum()),
                                           recall=float((am[s] == i1).mean()), mean_p_true=float(pt[s].mean()),
                                           log_loss=float(-np.log(np.clip(pt[s], 1e-7, 1)).mean())))
                if mid == "B09":
                    for cname, ci, inv in (("empty", 0, bikes), ("full", 2, docks)):
                        b = np.digitize(inv, BIKE_BINS) - 1
                        for j in range(len(BIKE_BINS) - 1):
                            s = ok & (b == j) & (inv >= 0)
                            if s.sum() > 100:
                                bd.append(dict(fold=fold, horizon=h, cls=cname, inventory=f"{BIKE_BINS[j]}-{BIKE_BINS[j + 1] - 1}", n=int(s.sum()),
                                               mean_pred=float(p[..., ci][s].mean()), obs_freq=float((y[s] == ci).mean())))
                    for i0 in (0, 2):
                        for lo, hi_ in ((0, 1), (1, 4), (4, 16), (16, 48), (48, 97)):
                            s = ok & (c0 == i0) & (rl >= lo) & (rl < hi_)
                            if s.sum() > 100:
                                tis.append(dict(fold=fold, horizon=h, origin=CLS[i0], steps_in_state=f"{lo}-{hi_ - 1}", n=int(s.sum()),
                                                persist_obs=float((y[s] == i0).mean()), persist_pred=float(p[..., i0][s].mean()),
                                                log_loss=float(-np.log(np.clip(pt[s], 1e-7, 1)).mean())))
            # usefulness probes (status <- inventory / flows), cross-fitted
            F = ctx.features(fold, "departures")
            for name, groups in (("inventory", ["inventory"]), ("netflow", ["netflow"]), ("multires_flow", ["multires"]),
                                 ("inventory+netflow", ["inventory", "netflow"])):
                p = PR.correction_probe(F, groups, h, hi, k, k["preds"]["B09"], a, iters=S["probe_iters"], family="multinomial")
                usef.append(dict(fold=fold, direction="flow/inventory -> status", horizon=h, group=name,
                                 **PR.score_status(p, k["y"][:, hi], k["masks"]["full"][:, hi], unit, nu, k["preds"]["B09"][:, hi], S["boot"])))
        for task in C.FLOW:
            kf = ctx.load(fold, task, ("B09",))
            if kf is None or "B09" not in kf["preds"]:
                continue
            F = ctx.features(fold, task)
            for hi, h in enumerate(C.H):
                mk = kf["masks"]["full"][:, hi]
                p = PR.correction_probe(F, ["inventory"], h, hi, kf, kf["preds"]["B09"], a, iters=S["probe_iters"])
                sc = PR.score_flow(p, kf["y"][:, hi], mk, unit, nu, kf["preds"]["B09"][:, hi], S["boot"])
                usef.append(dict(fold=fold, direction=f"inventory -> {task}", horizon=h, group="inventory", rel_logloss_gain=np.nan,
                                 ci_lo=sc["mae_ci_lo"], ci_hi=sc["mae_ci_hi"], rel_mae_gain=sc["rel_mae_gain"], rel_dev_gain=sc["rel_dev_gain"]))
        disc += discrepancy(ctx, fold, k)
        ctx.checkpoint("E", dict(tr=tr, usef=usef))
        ctx.free()
    TR = io.table("transition_performance", tr); io.table("boundary_calibration", bd); TIS = io.table("time_in_state", tis)
    US = io.table("usefulness_probes", usef); DS = io.table("inventory_discrepancy", disc)
    findings += decide(TR, US, DS, S)
    figs = figures(ctx, io, TR, pd.DataFrame(bd), TIS)
    return findings, figs


def discrepancy(ctx, fold, k):
    D = ctx.D
    E = ctx.R.folds[fold]["train"][1]
    b0, b1 = D.bikes[:E - 1], D.bikes[1:E]
    ok = (b0 >= 0) & (b1 >= 0) & ((D.rel[:E - 1] & 3) == 0) & ((D.rel[1:E] & 3) == 0) & D.fv[:E - 1][:, None]
    # flows[t] is the bin [t, t+1): compare with the inventory change between instants t and t+1
    net = D.flows[:E - 1, :, 1] - D.flows[:E - 1, :, 0]
    big = ((b1 - b0 - net).abs() >= 2) & ok
    rate = (big.float().sum(0) / ok.float().sum(0).clamp(min=1)).cpu().numpy()
    mk = k["masks"]["full"][:, 0] & (k["y"][:, 0] >= 0)
    p = k["preds"]["B09"][:, 0]
    ll = -np.log(np.clip(np.take_along_axis(p, np.clip(k["y"][:, 0], 0, 2)[..., None], -1)[..., 0], 1e-7, 1))
    st_ll = np.where(mk, ll, 0).sum(0) / np.maximum(mk.sum(0), 1)
    rho = spearman(rate, st_ll)
    ctx.keep[("E_disc", fold)] = rate
    return [dict(fold=fold, mean_station_rate=float(rate.mean()), p90_station_rate=float(np.quantile(rate, 0.9)),
                 spearman_rate_vs_B09_status_logloss_h1=float(rho if np.isscalar(rho) else rho[0]))]


def decide(TR, US, DS, S):
    out = []
    if len(TR):
        t = TR[(TR.model.isin(["B02", "B09"])) & (TR.origin != TR.target)].groupby(["model", "horizon"]).apply(
            lambda g: np.average(g.recall, weights=g.n)).unstack(0)
        if "B09" in t:
            out.append(U.finding("C4-E1", "E", "State transitions (persistence failures) are where status models fail",
                                 f"recall on changed-state cells by horizon (B09): {_r(t['B09'].to_dict())}; persistence B02: {_r(t.get('B02', pd.Series(dtype=float)).to_dict())}",
                                 f"h1 recall {t['B09'].iloc[0]:.3f}", "cells whose class changes (outcome-defined)", "descriptive",
                                 f"{TR.fold.nunique()} folds", "rare classes; transition labels use the outcome",
                                 "transition-aware status head (hazard of leaving state, inventory dynamics)", "B09 status", "none", "descriptive", "descriptive"))
    for direction, fid, module in (("flow/inventory -> status", "C4-E2", "inventory/flow-informed status head"),
                                   ("inventory -> departures", "C4-E3", "inventory censoring input for flows"),
                                   ("inventory -> arrivals", "C4-E4", "inventory censoring input for flows")):
        d = US[(US.direction == direction)]
        if direction.endswith("status"):
            d = d[d.group == "inventory+netflow"]
            col = "rel_logloss_gain"
        else:
            col = "rel_mae_gain"
        if not len(d):
            continue
        g = d.groupby("fold")[col].mean().to_dict()
        ci = {f: (x.ci_lo.mean(), x.ci_hi.mean()) for f, x in d.groupby("fold")}
        st = C.classify(g, ci, S.get("threshold", 0.01))
        out.append(U.finding(fid, "E", f"{direction}: information not used by B09 (cross-fitted correction)",
                             f"rel. {col.replace('rel_', '').replace('_gain', '')} gain by fold {_r(g)}", f"mean {np.mean(list(g.values())):.4f}",
                             "outer months", "paired day-block bootstrap", f"{sum(v > 0 for v in g.values())}/{len(g)} folds positive",
                             "B09 already sees inventory channels; gain = under-use", module, "uncorrected B09", "low",
                             "candidate component" if st != "rejected" else "do not prioritise", st))
    if len(DS):
        out.append(U.finding("C4-E5", "E", "Inventory-balance discrepancies (not all rebalancing) and status difficulty",
                             f"station discrepancy rate mean {DS.mean_station_rate.mean():.3f}; Spearman with B09 status log loss {DS.spearman_rate_vs_B09_status_logloss_h1.mean():.3f}",
                             "descriptive", "all stations, training windows", "descriptive", f"{len(DS)} folds", "activity level drives both",
                             "unobserved-intervention (rebalancing) state / station reliability embedding", "none", "none", "descriptive", "descriptive"))
    return out


def _r(d):
    return {k: round(float(v), 4) for k, v in d.items()}


@U.guard_figs
def figures(ctx, io, TR, BD, TIS):
    plt = U.plt()
    out = []
    if len(TR):
        d = TR[(TR.model == "B09") & (TR.horizon == 4)]
        n = d.pivot_table(index="origin", columns="target", values="n", aggfunc="sum").reindex(index=CLS, columns=CLS)
        rc = d.groupby(["origin", "target"]).apply(lambda g: np.average(g.recall, weights=g.n)).unstack().reindex(index=CLS, columns=CLS)
        fr = n.div(n.sum(1), axis=0)
        fig, ax = plt.subplots(figsize=(4, 3.4))
        im = ax.imshow(fr.values, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{fr.values[i, j]:.3f}\nrecall {rc.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if fr.values[i, j] > 0.6 else "black")
        ax.set_xticks(range(3)); ax.set_xticklabels(CLS); ax.set_yticks(range(3)); ax.set_yticklabels(CLS)
        ax.set_xlabel("class at t + 60 min"); ax.set_ylabel("class at origin t"); fig.colorbar(im, ax=ax, label="row share")
        out.append(io.fig(fig, "E_transition_diagram", "Observed transition shares (all folds) and B09 argmax recall per cell; h = 60 min."))
    if len(BD):
        fig, axs = plt.subplots(1, 2, figsize=(7, 2.8), sharey=True)
        for ax, cls in zip(axs, ("empty", "full")):
            for h, g in BD[BD.cls == cls].groupby("horizon"):
                g = g.groupby("inventory", sort=False)[["mean_pred", "obs_freq"]].mean()
                ax.plot(range(len(g)), g.obs_freq, marker="o", ms=3, label=f"observed h{h}")
                ax.plot(range(len(g)), g.mean_pred, ls="--", lw=0.8, color=ax.lines[-1].get_color())
                ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, fontsize=6)
            ax.set_xlabel("bikes at origin" if cls == "empty" else "docks at origin"); ax.set_title(f"P({cls}) near the boundary")
        axs[0].set_ylabel("frequency (solid) / B09 mean prob. (dashed)"); axs[1].legend(fontsize=6)
        out.append(io.fig(fig, "E_boundary_calibration", "B09 status calibration conditioned on the inventory at the origin; all folds."))
    return out
