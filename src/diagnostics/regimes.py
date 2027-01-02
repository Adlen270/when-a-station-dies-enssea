"""UM-C4-F: dynamic regimes observable at the forecast origin (no outcome information).

Regime variables at origin t (network level; thresholds = terciles in the fold TRAINING window):
  calendar      hour block of the origin x day type (workday / Saturday / Sunday+holiday)
  demand_anom   log network trips in the last hour minus log of its training profile at the same slots
  volatility    coefficient of variation of the network trip count over the last 3 hours
  scarcity      share of stations empty or full at t
  missingness   share of stations whose status is missing or stale at t
  closures      share of stations reported closed at t
Analyses: regime error profiles and model rankings; value beyond calendar (cross-fitted B09 correction with calendar dummies vs
calendar + data regimes); simple gating (best of B05/B06/B09 per regime cell chosen on alternating weeks) vs fixed B09.
No HMM / mixture of experts is fitted: they are only motivated if these simpler controls show value.
"""

import numpy as np
import pandas as pd
import torch

from . import common as U
from . import config as C
from . import probes as PR

VARS = ("demand_anom", "volatility", "scarcity", "missingness", "closures")


def regime_series(ctx, fold):
    """Per-origin regime values (T,) numpy for all t in [0, TRAIN_END) and training-window tercile thresholds."""
    D = ctx.D
    E = ctx.R.folds[fold]["train"][1]
    F = ctx.features(fold, "departures")
    tot = (D.flows * D.fv[:, None, None].float()).sum((1, 2))
    ptot = F.prof.sum((1, 2))[D.key]
    cs, pcs = torch.cat([tot.new_zeros(1), tot.cumsum(0)]), torch.cat([tot.new_zeros(1), ptot.cumsum(0)])
    T = len(tot)
    t = torch.arange(T, device=tot.device)
    tm4 = (t - 4).clamp(min=0); tm12 = (t - 12).clamp(min=0)
    last = cs[t] - cs[tm4]; plast = pcs[t] - pcs[tm4]
    v = {"demand_anom": torch.log1p(last) - torch.log1p(plast)}
    win = torch.stack([tot[(t - q).clamp(min=0)] for q in range(1, 13)], 1)
    v["volatility"] = win.std(1) / win.mean(1).clamp(min=1)
    known = D.cls >= 0
    v["scarcity"] = (((D.cls == 0) | (D.cls == 2)) & known).float().mean(1)
    v["missingness"] = ((D.rel & 3) != 0).float().mean(1)
    v["closures"] = (((D.rel >> 2) & 1) == 1).float().mean(1)
    out, thr = {}, {}
    for kk, x in v.items():
        x = x.cpu().numpy()
        out[kk] = x
        q = np.quantile(x[2688:E], [1 / 3, 2 / 3])
        if q[0] == q[1]:                                                      # degenerate (e.g. closures mostly 0): zero vs positive
            q = np.array([x[2688:E].min() + 1e-12, np.inf])
        thr[kk] = q
    out["calendar"] = np.digitize(D.np_hour, [6, 10, 16, 20]) * 3 + D.np_daytype
    return out, thr


def codes(series, thr, o):
    c = {kk: np.digitize(series[kk][o], thr[kk]) for kk in VARS}
    c["calendar"] = series["calendar"][o]
    return c


def run(ctx):
    io = U.IO(ctx.out, "F")
    S = ctx.S
    prof, probe, gate, findings = [], [], [], []
    for fold in S["folds"]:
        ctx.budget.check(f"F/{fold}")
        ser, thr = regime_series(ctx, fold)
        for task in C.FLOW:
            k = ctx.load(fold, task, C.C3_MODELS)
            if k is None or not all(x in k["preds"] for x in ("B05", "B06", "B09")):
                continue
            o = k["origins"]
            cd = codes(ser, thr, o)
            a = ctx.R.folds[fold]["validation"][0]
            unit = U.day_units(o, a); nu = int(unit.max()) + 1
            part = ((o - a) // 672) % 2
            F = ctx.features(fold, task)
            for hi, h in enumerate(C.H):
                mk = k["masks"]["full"][:, hi]
                y = k["y"][:, hi].astype(np.float32)
                AE = {m_: np.abs(k["preds"][m_][:, hi] - y) for m_ in ("B02", "B05", "B06", "B09") if m_ in k["preds"]}
                for var in ("calendar",) + VARS:
                    for val in np.unique(cd[var]):
                        s = (cd[var] == val)[:, None] & mk
                        if s.sum() < 1000:
                            continue
                        r = dict(fold=fold, task=task, horizon=h, regime=var, value=int(val), n=int(s.sum()), share=float(s.sum() / mk.sum()))
                        for m_, ae in AE.items():
                            r[f"mae_{m_}"] = float(ae[s].mean()); r[f"p90_{m_}"] = float(np.quantile(ae[s], 0.9))
                        r["best"] = min(AE, key=lambda m_: r[f"mae_{m_}"])
                        prof.append(r)
                # value beyond calendar
                cal1h = np.eye(15, dtype=np.float32)[cd["calendar"]]
                dat1h = np.concatenate([np.eye(3, dtype=np.float32)[cd[v_]] for v_ in VARS], 1)

                def ex(M_):
                    return lambda oo, idx: torch.as_tensor(M_[idx], device=oo.device)[:, None].expand(len(idx), ctx.D.N, M_.shape[1])
                pc = PR.correction_probe(F, [], h, hi, k, k["preds"]["B09"], a, iters=S["probe_iters"], extra=ex(cal1h))
                pd_ = PR.correction_probe(F, [], h, hi, k, k["preds"]["B09"], a, iters=S["probe_iters"], extra=ex(np.concatenate([cal1h, dat1h], 1)))
                s1 = PR.score_flow(pc, k["y"][:, hi], mk, unit, nu, k["preds"]["B09"][:, hi], S["boot"])
                s2 = PR.score_flow(pd_, k["y"][:, hi], mk, unit, nu, pc, S["boot"])
                probe.append(dict(fold=fold, task=task, horizon=h, calendar_gain_vs_B09=s1["rel_mae_gain"], data_regime_gain_vs_calendar=s2["rel_mae_gain"],
                                  ci_lo=s2["mae_ci_lo"], ci_hi=s2["mae_ci_hi"]))
                # simple gating: best model per regime cell chosen on the other weeks
                for gname, cell in (("calendar", cd["calendar"]), ("calendar x demand_anom", cd["calendar"] * 3 + cd["demand_anom"])):
                    choice = np.zeros(len(o), dtype=object)
                    for p in (0, 1):
                        fit = part == p
                        for c_ in np.unique(cell):
                            sf = (fit & (cell == c_))[:, None] & mk
                            best = min(("B05", "B06", "B09"), key=lambda m_: AE[m_][sf].mean() if sf.any() else (0 if m_ == "B09" else 1))
                            choice[(~fit) & (cell == c_)] = best
                    ge = np.stack([AE[choice[i]][i] for i in range(len(o))])
                    sg, cg = U.day_sums(ge, mk, unit, nu); sb, cb = U.day_sums(AE["B09"], mk, unit, nu)
                    g_, lo, hi_ = U.paired_rel_gain(sg, cg, sb, cb, S["boot"])
                    gate.append(dict(fold=fold, task=task, horizon=h, gating=gname, rel_mae_gain_vs_B09=g_, ci_lo=lo, ci_hi=hi_,
                                     share_B09=float(np.mean(choice == "B09"))))
            ctx.checkpoint("F", dict(prof=prof, probe=probe, gate=gate))
            ctx.free()
    PF = io.table("regime_profiles", prof); PB = io.table("regime_value_beyond_calendar", probe); GT = io.table("regime_gating", gate)
    if len(PB):
        g = PB.groupby("fold").data_regime_gain_vs_calendar.mean().to_dict()
        ci = {f: (x.ci_lo.mean(), x.ci_hi.mean()) for f, x in PB.groupby("fold")}
        st = C.classify(g, ci, S.get("threshold", 0.01))
        findings.append(U.finding("C4-F1", "F", "Data-driven regimes add information beyond the calendar (cross-fitted)",
                                  f"rel. MAE gain of calendar+data regimes over calendar-only correction by fold {_r(g)}", f"mean {np.mean(list(g.values())):.4f}",
                                  "outer months", "paired day-block bootstrap", f"{sum(v > 0 for v in g.values())}/{len(g)} folds positive",
                                  "network-level regimes only; linear dummies", "regime-conditioned gating / FiLM on network state", "calendar dummies",
                                  "low", "candidate component" if st != "rejected" else "calendar conditioning suffices", st))
    if len(GT):
        for gname, gg in GT.groupby("gating"):
            g = gg.groupby("fold").rel_mae_gain_vs_B09.mean().to_dict()
            ci = {f: (x.ci_lo.mean(), x.ci_hi.mean()) for f, x in gg.groupby("fold")}
            st = C.classify(g, ci, S.get("threshold", 0.01))
            findings.append(U.finding(f"C4-F-gate-{gname.replace(' ', '')}", "F", f"Regime gating among B05/B06/B09 ({gname})",
                                      f"rel. MAE gain vs B09 by fold {_r(g)}; B09 chosen in {gg.share_B09.mean():.2f} of origins",
                                      f"mean {np.mean(list(g.values())):.4f}", "outer months", "paired day-block bootstrap",
                                      f"{sum(v > 0 for v in g.values())}/{len(g)} folds positive", "selection noise in small cells",
                                      "regime-aware expert gating", "B09 alone", "negligible",
                                      "candidate component" if st != "rejected" else "do not prioritise", st))
    figs = []
    if len(PF):
        plt = U.plt()
        d = PF[(PF.regime != "calendar") & (PF.horizon == 4)].groupby(["regime", "value"])[["mae_B05", "mae_B09"]].mean()
        rel = (d.mae_B09 / d.mae_B05 - 1).unstack(1) * 100
        fig, ax = plt.subplots(figsize=(5, 3))
        rel.plot.bar(ax=ax, width=0.8); ax.axhline(0, color="#888", lw=0.6)
        ax.set_ylabel("MAE(B09)/MAE(B05) - 1 (%)"); ax.set_xlabel(""); ax.legend(title="tercile", fontsize=6)
        figs.append(io.fig(fig, "F_regime_profiles", "h = 60 min, flows, all folds. Negative = the GRU beats the seasonal profile in that regime. "
                           "Terciles from each fold's training window."))
    return findings, figs


def _r(d):
    return {k: round(float(v), 4) for k, v in d.items()}
