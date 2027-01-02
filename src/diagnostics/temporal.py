"""UM-C4-B: temporal intelligence.

Retrospective (descriptive): residual ACF / PACF / spectrum along consecutive origins (h = 15 min), daily/weekly residual peaks.
Available signal (causal, leakage-safe):
  * matched DIRECT probes trained in the fold's training window comparing representations (identity+profile base; + raw recent,
    multi-resolution, daily/weekly anchors, deseasonalised, deviation);
  * cross-fitted RESIDUAL-CORRECTION probes of B09 with each representation group and with lagged own residuals (forecast errors
    of origins <= t-1 whose targets are already observed at t).
Frozen-checkpoint occlusion (B_occlusion): remove the most recent k steps of flow and/or status history at inference.
"""

import numpy as np
import pandas as pd
import torch

from ..research.common import acf
from . import common as U
from . import config as C
from . import engine as EN
from . import probes as PR

REPS = {"base": ["identity", "profile"], "+recent": ["identity", "profile", "recent"],
        "+multires": ["identity", "profile", "multires"], "+anchors": ["identity", "profile", "anchors"],
        "+deseason": ["identity", "profile", "deseason"], "+deviation": ["identity", "profile", "deviation"],
        "+all": ["identity", "profile", "multires", "anchors", "deseason", "deviation"]}
CORR = {"anchors": ["anchors"], "multires": ["multires"], "deseason": ["deseason"], "deviation": ["deviation"],
        "lagged_residual": []}


def pacf_from_acf(r, p=8):
    """Durbin-Levinson partial autocorrelations from an autocorrelation vector r[0..p]."""
    out, phi = [], np.zeros((p + 1, p + 1))
    for k in range(1, p + 1):
        num = r[k] - sum(phi[k - 1, j] * r[k - j] for j in range(1, k))
        den = 1 - sum(phi[k - 1, j] * r[j] for j in range(1, k))
        phi[k, k] = num / den if abs(den) > 1e-12 else 0.0
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        out.append(phi[k, k])
    return np.array(out)


def residual_structure(ctx, k, models, maxlag=700):
    rows, curves, spec = [], {}, {}
    m = k["masks"]["full"][:, 0]
    for mid in models:
        e = torch.as_tensor(k["preds"][mid][:, 0] - k["y"][:, 0], device=ctx.D.flows.device, dtype=torch.float32)
        mt = torch.as_tensor(m, device=e.device)
        r, cnt = acf(e, mt, maxlag)
        r = r.mean(1).cpu().numpy()
        curves[mid] = r
        pa = pacf_from_acf(r, 8)
        z = (e - (e * mt).sum(0) / mt.sum(0).clamp(min=1)) * mt
        P = (torch.fft.rfft(z, dim=0).abs() ** 2).mean(1).cpu().numpy()
        f = np.fft.rfftfreq(z.shape[0], d=1.0)                                     # cycles per 15-min step
        spec[mid] = (f, P)
        near = lambda per: P[np.argmin(np.abs(f - 1 / per))] / np.median(P[1:])
        rows.append(dict(fold=k["fold"], task=k["task"], model=mid, acf1=r[1], acf2=r[2], acf4=r[4], acf96=r[96], acf672=r[672] if maxlag >= 672 else np.nan,
                         pacf1=pa[0], pacf2=pa[1], pacf4=pa[3], daily_peak_over_median=near(96), half_daily_peak=near(48), weekly_peak=near(672)))
    return rows, curves, spec


def lagged_residual_extra(k, base, a):
    """Own past h=1 forecast errors of origins o-1..o-4 (targets flows[o-q] observed at o). Zero + indicator before month start."""
    o = k["origins"]; pos = {int(x): i for i, x in enumerate(o)}
    e1 = (base[:, 0] - k["y"][:, 0]) * k["masks"]["full"][:, 0]

    def extra(oo, idx):
        cols = []
        for q in range(1, 5):
            j = np.array([pos.get(int(x) - q, -1) for x in o[idx]])
            v = np.where((j >= 0)[:, None], e1[np.maximum(j, 0)], 0.0)
            cols += [np.sign(v) * np.log1p(np.abs(v)), np.broadcast_to((j >= 0)[:, None], v.shape).astype(np.float32)]
        return torch.as_tensor(np.stack(cols, -1).astype(np.float32), device=oo.device)
    return extra


def run(ctx):
    io = U.IO(ctx.out, "B")
    S = ctx.S
    rs, direct, corr, findings = [], [], [], []
    curves = spec = None
    for task in C.FLOW:
        for fold in S["folds"]:
            ctx.budget.check(f"B/{task}/{fold}")
            k = ctx.load(fold, task, C.C3_MODELS + C.C3B_MODELS)
            if k is None or "B09" not in k["preds"]:
                continue
            E = ctx.R.folds[fold]["train"][1]
            a = ctx.R.folds[fold]["validation"][0]
            unit = U.day_units(k["origins"], a); nu = int(unit.max()) + 1
            models = [x for x in ("B05", "B09", "B13", "B14", "B15") if x in k["preds"]]
            r, cv, sp = residual_structure(ctx, k, models)
            rs += r
            if fold == S["discovery_fold"] and task == "departures":
                curves, spec = cv, sp
            F = ctx.features(fold, task)
            base = k["preds"]["B09"]
            for hi, h in enumerate(C.H):
                mk = k["masks"]["full"][:, hi]
                # matched direct probes (training window only)
                ref = None
                for name, groups in REPS.items():
                    p, _ = PR.direct_probe(F, groups, h, (E - S["fit_days"] * 96, E), k["origins"], stride=S["probe_stride"], iters=S["probe_iters"], eval_mask=mk)
                    if name == "base":
                        ref = p
                    sc = PR.score_flow(p, k["y"][:, hi], mk, unit, nu, ref, S["boot"])
                    sb = PR.score_flow(p, k["y"][:, hi], mk, unit, nu, base[:, hi], S["boot"])
                    direct.append(dict(fold=fold, task=task, horizon=h, representation=name, dims=int(F.build(groups, torch.as_tensor(k["origins"][:1], device=F.dev), h).shape[-1]),
                                       **sc, rel_mae_gain_vs_B09=sb["rel_mae_gain"]))
                # cross-fitted residual corrections of B09
                for name, groups in CORR.items():
                    extra = lagged_residual_extra(k, base, a) if name == "lagged_residual" else None
                    p = PR.correction_probe(F, groups, h, hi, k, base, a, iters=S["probe_iters"], extra=extra)
                    corr.append(dict(fold=fold, task=task, horizon=h, group=name, **PR.score_flow(p, k["y"][:, hi], mk, unit, nu, base[:, hi], S["boot"])))
            ctx.checkpoint("B", dict(rs=rs, direct=direct, corr=corr))
            ctx.free()
    RS = io.table("residual_acf_spectrum", rs); DI = io.table("direct_representation_probes", direct); CO = io.table("residual_correction_probes", corr)
    findings += decide(DI, CO, RS, S)
    figs = figures(ctx, io, curves, spec, DI, CO)
    return findings, figs


def _by_fold(df, col, ci=None):
    d = df.groupby("fold")[col].mean().to_dict()
    c = {f: (g[ci[0]].mean(), g[ci[1]].mean()) for f, g in df.groupby("fold")} if ci else None
    return d, c


def decide(DI, CO, RS, S):
    out = []
    if len(RS):
        b = RS[RS.model == "B09"]
        out.append(U.finding("C4-B1", "B", "Residual temporal dependence left by B09 (retrospective)",
                             f"mean residual ACF lag1 {b.acf1.mean():.3f}, lag96 {b.acf96.mean():.3f}, lag672 {b.acf672.mean():.3f}; daily spectral peak / median {b.daily_peak_over_median.mean():.1f}",
                             f"ACF1 {b.acf1.mean():.3f}", "all stations, h=15 min residuals", "station-averaged; no CI", f"{b.fold.nunique()} folds",
                             "shared shocks across stations; heteroscedasticity", "seasonal-anchor / residual memory channels",
                             "available-signal probes below", "none", "descriptive (motivates B2/B3)", "descriptive"))
    for name, fid, module in (("+anchors", "C4-B2", "daily/weekly seasonal anchor channels"), ("+multires", "C4-B3", "multi-resolution history encoder"),
                              ("+deviation", "C4-B4", "deviation-from-profile representation")):
        d = DI[DI.representation == name]
        if not len(d):
            continue
        g, ci = _by_fold(d, "rel_mae_gain", ("mae_ci_lo", "mae_ci_hi"))
        st = C.classify(g, ci, S.get("threshold", 0.01))
        out.append(U.finding(fid, "B", f"{name[1:]} adds forecast information over identity+profile (matched direct probe)",
                             f"rel. MAE gain vs identity+profile probe by fold {_r(g)}; by horizon {_r(d.groupby('horizon').rel_mae_gain.mean().to_dict())}",
                             f"mean {np.mean(list(g.values())):.4f}", "all eligible cells, outer months", "paired day-block bootstrap",
                             f"{sum(v > 0 for v in g.values())}/{len(g)} folds positive", "linear Poisson probe; dims differ between groups",
                             module, "identity+profile probe (same estimator, rows)", "low", "candidate component" if st != "rejected" else "do not prioritise", st))
    for name, fid in (("anchors", "C4-B5"), ("lagged_residual", "C4-B6")):
        d = CO[CO.group == name]
        if not len(d):
            continue
        g, ci = _by_fold(d, "rel_mae_gain", ("mae_ci_lo", "mae_ci_hi"))
        st = C.classify(g, ci, S.get("threshold", 0.01))
        out.append(U.finding(fid, "B", f"B09 misses {name.replace('_', ' ')} information (cross-fitted correction)",
                             f"rel. MAE gain of corrected B09 by fold {_r(g)}; deviance gain {d.rel_dev_gain.mean():.4f}",
                             f"mean {np.mean(list(g.values())):.4f}", "outer months, alternating-week cross-fitting", "paired day-block bootstrap",
                             f"{sum(v > 0 for v in g.values())}/{len(g)} folds positive", "correction fitted on one month's other weeks",
                             "weekly anchors in the input" if name == "anchors" else "error-feedback / residual memory channel",
                             "uncorrected B09", "low", "candidate component" if st != "rejected" else "do not prioritise", st))
    return out


def _r(d):
    return {k: round(float(v), 4) for k, v in d.items()}


@U.guard_figs
def figures(ctx, io, curves, spec, DI, CO):
    plt = U.plt()
    out = []
    if curves:
        fig, axs = plt.subplots(1, 2, figsize=(8, 2.8))
        for mid, r in curves.items():
            axs[0].plot(np.arange(len(r)) / 4, r, lw=1, color=U.MODEL_COLORS.get(mid, "k"), label=mid)
            f, P = spec[mid]
            sel = f > 0
            axs[1].loglog(1 / f[sel] / 4, P[sel], lw=0.7, color=U.MODEL_COLORS.get(mid, "k"), label=mid)
        axs[0].axhline(0, color="#888", lw=0.6); axs[0].set_xlabel("lag (hours)"); axs[0].set_ylabel("mean residual ACF"); axs[0].legend(fontsize=6)
        for per in (24, 168):
            axs[1].axvline(per, color="#888", lw=0.6, ls=":")
        axs[1].set_xlabel("period (hours)"); axs[1].set_ylabel("residual power"); axs[1].invert_xaxis()
        out.append(io.fig(fig, "B_residual_acf_spectrum", "Departures, h=15 min residuals, discovery fold, station-averaged. Retrospective "
                          "dependence; not by itself exploitable signal."))
    if len(DI):
        d = DI[DI.representation != "base"].groupby(["representation", "horizon"]).rel_mae_gain.mean().unstack(0) * 100
        fig, ax = plt.subplots(figsize=(4.8, 3))
        for c in d.columns:
            ax.plot(d.index * 15, d[c], marker="o", ms=3, label=c)
        ax.axhline(0, color="#888", lw=0.6); ax.axhline(1, color="#888", lw=0.6, ls=":")
        ax.set_xscale("log", base=2); ax.set_xticks([15, 30, 60, 180]); ax.set_xticklabels(["15", "30", "60", "180"])
        ax.set_xlabel("horizon (min)"); ax.set_ylabel("MAE gain vs identity+profile (%)"); ax.legend(fontsize=6)
        out.append(io.fig(fig, "B_representation_probes", "Matched linear Poisson probes fitted in the fold training window; mean over flow tasks "
                          "and folds. Dotted line = registered 1% threshold."))
    if len(CO):
        d = CO.groupby(["group", "horizon"]).rel_mae_gain.mean().unstack(0) * 100
        fig, ax = plt.subplots(figsize=(4.8, 3))
        d.plot.bar(ax=ax, width=0.8); ax.axhline(0, color="#888", lw=0.6)
        ax.set_xlabel("horizon (steps of 15 min)"); ax.set_ylabel("MAE gain of corrected B09 (%)"); ax.legend(fontsize=6)
        out.append(io.fig(fig, "B_residual_correction", "Cross-fitted (alternating weeks) corrections of B09; positive = information B09 does not use."))
    return out


# ------------------------------------------------------------------ frozen-checkpoint occlusion
OCCLUSIONS = [("both", 1), ("both", 4), ("both", 16), ("both", 48), ("flow", 4), ("status", 4), ("flow", 16), ("status", 16)]


def run_occlusion(ctx):
    io = U.IO(ctx.out, "B_occlusion")
    S = ctx.S
    rows = []
    jobs = [(t, f, "C3", "B09") for f in S["occlusion_folds"] for t in ("departures", "arrivals", "status")]
    jobs += [("departures", S["discovery_fold"], "C3B", m) for m in ("B13", "B14", "B15", "B09NR")]
    jobs += [("arrivals", S["discovery_fold"], "C3B", m) for m in ("B13", "B14", "B15", "B09NR")]
    for task, fold, src, mid in jobs:
        ctx.budget.check(f"B_occ/{mid}/{task}/{fold}")
        fz = ctx.frozen(src, mid, task, fold)
        if fz is None:
            continue
        model, cfg, v, period, origins = fz
        p0, y, m = EN.infer(model, v, task, cfg["lookback"], period, origins, None, ctx.mb(mid))
        rows.append(_occ_row(task, fold, mid, src, "clean", 0, p0, p0, y, m))
        for what, kk in OCCLUSIONS:
            p, _, _ = EN.infer(model, v, task, cfg["lookback"], period, origins, EN.occlusion_hook(kk, what), ctx.mb(mid))
            rows.append(_occ_row(task, fold, mid, src, what, kk, p, p0, y, m))
        ctx.checkpoint("B_occlusion", dict(rows=rows))
        del model; ctx.free()
    D = io.table("occlusion", rows)
    figs, findings = [], []
    if len(D):
        plt = U.plt()
        fig, axs = plt.subplots(1, 2, figsize=(8, 2.8))
        for ax, task in zip(axs, ("departures", "status")):
            d = D[(D.task == task) & (D.what == "both")]
            for (mid, fold), g in d.groupby(["model", "fold"]):
                g = g.groupby("k").degradation.mean()
                ax.plot(g.index / 4, g.values * 100, marker="o", ms=3, color=U.MODEL_COLORS.get(mid, "k"), label=f"{mid} {fold}")
            ax.set_xscale("symlog", linthresh=0.25); ax.set_xlabel("hours of most recent history removed"); ax.set_title(task)
            ax.set_ylabel("score degradation vs clean (%)"); ax.legend(fontsize=6)
        figs.append(io.fig(fig, "B_occlusion_curves", "Frozen checkpoints, all horizons pooled; flows: MAE, status: log loss. Inputs flagged missing "
                           "(C2-E semantics); models never saw such gaps in training, so values bound reliance, not robustness."))
        b = D[(D.model == "B09") & (D.what == "both") & (D.k == 4)]
        if len(b):
            out = b.groupby("task").degradation.mean().to_dict()
            findings.append(U.finding("C4-B7", "B_occlusion", "Reliance of B09 on the most recent hour of history",
                                      f"degradation when the last hour is removed: {_r(out)}", f"{np.mean(list(out.values())):.3f}",
                                      f"folds {S['occlusion_folds']}", "deterministic; no CI", "2 folds", "out-of-distribution input pattern",
                                      "short-term (nowcast) branch + seasonal fallback", "clean inference", "inference only", "descriptive", "descriptive"))
    return findings, figs


def _occ_row(task, fold, mid, src, what, kk, p, p0, y, m):
    if task == "status":
        ok = m & (y >= 0)
        yc = np.clip(y, 0, 2)
        sc = lambda q: float(-np.log(np.clip(np.take_along_axis(q, yc[..., None], -1)[..., 0], 1e-7, 1))[ok].mean())
    else:
        sc = lambda q: float(np.abs(q - y)[m].mean())
    s, s0 = sc(p), sc(p0)
    return dict(task=task, fold=fold, model=mid, source=src, what=what, k=kk, score=s, clean=s0, degradation=s / s0 - 1)
