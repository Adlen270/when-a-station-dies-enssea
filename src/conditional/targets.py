"""UM-C45-C: target representation engineering for the two flow targets.

Matched chronological probes (per fold, horizon): identical features (station level, seasonal profile at the target, multi-
resolution levels and deviations of BOTH flows), identical fit rows ([E - fit_days, E), stride), identical Newton estimator.
  independent      Poisson(D | x), Poisson(A | x)
  q_p              Poisson(Q | x), Binomial(A | n = Q, p(x)) (Q-weighted: targets E[A|x] / E[Q|x]); D = Q(1-p), A = Q p
  q_p_unweighted   same, but the share A/Q fitted with weight 1 per Q > 0 cell (a mean of ratios; shown as the INCORRECT
                   parameterisation for reconstructing means: it ignores that busy cells carry more trips)
  q_n              Poisson(Q | x), least-squares N = A - D; N clipped to [-Q, Q]; D = (Q - N)/2, A = (Q + N)/2
Zero-total cells: contribute 0 to the binomial likelihood (n = 0) and are still predicted (p from x); the reconstruction is
non-negative by construction. Every representation is evaluated on the ORIGINAL departures and arrivals on one common
population (cells valid for both tasks). Then a matched neural pilot (pilot.FLOW_CONFIGS) on the F1 inner window.
"""

import time

import numpy as np
import pandas as pd
import torch

from ..diagnostics import common as DU
from . import cells as CE
from . import config as C
from . import glm as G
from . import pilot as PI
from . import stats as ST

GROUPS = ("identity", "profile", "multires", "deviation")
REPS = C.PREREG["C"]["representations"]


def fit_reps(X, yd, ya, w, ridge, iters):
    Q = yd + ya
    P, t = {}, {}
    s = time.time(); P["independent"] = (G.fit(X, yd, w, "poisson", ridge=ridge, iters=iters), G.fit(X, ya, w, "poisson", ridge=ridge, iters=iters)); t["independent"] = time.time() - s
    s = time.time(); q = G.fit(X, Q, w, "poisson", ridge=ridge, iters=iters); tq = time.time() - s
    pos = w.float() * (Q > 0).float()
    s = time.time(); P["q_p"] = (q, G.fit(X, ya, w.float(), "binomial", trials=Q, ridge=ridge, iters=iters)); t["q_p"] = tq + time.time() - s
    s = time.time()
    share = torch.where(Q > 0, ya / Q.clamp(min=1), torch.zeros_like(Q))
    P["q_p_unweighted"] = (q, G.fit(X, share, pos, "binomial", trials=torch.ones_like(Q), ridge=ridge, iters=iters)); t["q_p_unweighted"] = tq + time.time() - s
    s = time.time(); P["q_n"] = (q, G.fit(X, ya - yd, w, "gaussian", ridge=ridge, iters=iters)); t["q_n"] = tq + time.time() - s
    return P, t


def reconstruct(rep, P, X):
    """-> D, A (non-negative), Q, N predictions and the clipped flag (q_n)."""
    a, b = P
    if rep == "independent":
        d, ar = G.predict(a, X), G.predict(b, X)
        return d, ar, d + ar, ar - d, torch.zeros_like(d, dtype=torch.bool)
    q = G.predict(a, X)
    if rep.startswith("q_p"):
        p = G.predict(b, X)
        return q * (1 - p), q * p, q, q * (2 * p - 1), torch.zeros_like(q, dtype=torch.bool)
    n = G.predict(b, X)
    clip = n.abs() > q
    n = torch.maximum(torch.minimum(n, q), -q)
    return (q - n) / 2, (q + n) / 2, q, n, clip


def common_population(kd, ka):
    """Cells valid for both flow tasks on identical origins (asserted)."""
    if not np.array_equal(kd["origins"], ka["origins"]):
        from ..diagnostics.artifacts import Critical
        raise Critical("STOP: departures and arrivals target origins differ (C45-C common population)")
    return kd["masks"]["full"] & ka["masks"]["full"]


def run_probes(ctx):
    from collections import defaultdict
    S, D = ctx.S, ctx.D
    stats = defaultdict(dict)                    # (rep, task, h, pop) -> {fold: day stats}
    rows, aux = [], []
    from ..diagnostics.runner import BudgetStop
    for fold in S["folds"]:
      try:
        ctx.budget.check(f"C/{fold}")
        E = ctx.R.folds[fold]["train"][1]; a = ctx.R.folds[fold]["validation"][0]
        F = ctx.features(fold, "departures")
        kd = ctx.load(fold, "departures"); ka = ctx.load(fold, "arrivals")
        if kd is None or ka is None:
            continue
        mk = common_population(kd, ka)
        act, _, _ = CE.station_stats(D, E, None)
        high = act >= np.quantile(act, 0.8)
        o_all = kd["origins"]
        nd = int(ST.day_index(o_all, a).max()) + 1
        for hi, h in enumerate(C.H):
            ctx.budget.check(f"C/{fold}/h{h}")
            fo = CE.fit_origins(E, h, S["fit_days"], S["fit_stride"], F.dev)
            X = F.build(GROUPS, fo, h); X = X.reshape(-1, X.shape[-1])
            yd = D.flows[fo + h - 1, :, 0].reshape(-1); ya = D.flows[fo + h - 1, :, 1].reshape(-1)
            w = D.fv[fo + h - 1][:, None].expand(-1, D.N).reshape(-1)
            P, secs = fit_reps(X, yd, ya, w, S["ridge"], S["newton_iters"])
            del X
            rr = np.flatnonzero(mk[:, hi].any(-1))
            acc = {}
            ag = {r: np.zeros(8) for r in REPS}           # sum |Q err|, sum |N err|, sum Qhat, sum Ahat, sum Q, sum A, n, clipped
            st_mae = {r: np.zeros((2, 2, D.N)) for r in REPS}   # station-macro WAPE: (task, [sum |e|, sum y], N)
            for s0 in range(0, len(rr), 512):
                ii = rr[s0:s0 + 512]
                o = torch.as_tensor(o_all[ii], device=F.dev)
                Xe = F.build(GROUPS, o, h).reshape(-1, len(P["independent"][0]["mu"]))
                m = torch.as_tensor(mk[ii, hi], device=F.dev)
                yD = torch.as_tensor(kd["y"][ii, hi].astype(np.float32), device=F.dev)
                yA = torch.as_tensor(ka["y"][ii, hi].astype(np.float32), device=F.dev)
                day = torch.as_tensor(ST.day_index(o_all[ii], a), device=F.dev)
                pops = {"all": m, "high_activity": m & torch.as_tensor(high, device=F.dev)[None]}
                for r in REPS:
                    dd, aa, qq, nn, cl = [z.reshape(len(ii), D.N) for z in reconstruct(r, P[r], Xe)]
                    for task, pr, y in (("departures", dd, yD), ("arrivals", aa, yA)):
                        for pop, pm in pops.items():
                            st_ = ST.reg_stats_t(y, pr, pm, day, nd)
                            acc[(r, task, pop)] = acc[(r, task, pop)] + st_ if (r, task, pop) in acc else st_
                        ti = 0 if task == "departures" else 1
                        st_mae[r][ti, 0] += ST.mz((pr - y).abs(), m).sum(0).double().cpu().numpy(); st_mae[r][ti, 1] += ST.mz(y, m).sum(0).double().cpu().numpy()
                    mf = m.float()
                    ag[r] += np.array([float(ST.mz((qq - (yD + yA)).abs(), m).sum()), float(ST.mz((nn - (yA - yD)).abs(), m).sum()),
                                       float(ST.mz(qq, m).sum()), float(ST.mz(aa, m).sum()), float(ST.mz(yD + yA, m).sum()), float(ST.mz(yA, m).sum()),
                                       float(mf.sum()), float((cl & m).sum())])
            for (r, task, pop), st_ in acc.items():
                stats[(r, task, h, pop)][fold] = st_
                n = st_[:, 0].sum()
                smac = st_mae[r][0 if task == "departures" else 1]
                rows.append(dict(fold=fold, representation=r, task=task, horizon=h, population=pop, n=int(n),
                                 mae=st_[:, 1].sum() / n, rmse=np.sqrt(st_[:, 2].sum() / n), wape=st_[:, 1].sum() / max(st_[:, 3].sum(), 1),
                                 station_macro_wape=float(np.mean(smac[0][smac[1] > 0] / smac[1][smac[1] > 0])) if pop == "all" else np.nan,
                                 params=int(P[r][0]["n_params"] + P[r][1]["n_params"]), fit_seconds=round(secs[r], 2)))
            for r in REPS:
                g = ag[r]
                aux.append(dict(fold=fold, representation=r, horizon=h, mae_total_Q=g[0] / g[6], mae_net_N=g[1] / g[6],
                                share_pred=g[3] / max(g[2], 1e-9), share_obs=g[5] / max(g[4], 1e-9),
                                allocation_bias=g[3] / max(g[2], 1e-9) - g[5] / max(g[4], 1e-9), clipped_fraction=g[7] / g[6]))
            del P
            ctx.free()
        ctx.log(f"    C probes {fold} done")
      except BudgetStop as e:                                                # completed (fold, horizon) probes are kept
        ST.mark_partial(ctx, "C", fold, e); break
    return stats, pd.DataFrame(rows), pd.DataFrame(aux)


def compare(stats):
    rows = []
    for (r, task, h, pop), A in stats.items():
        if r == "independent" or pop != "all":
            continue
        Bs = stats.get(("independent", task, h, pop))
        rows.append(dict(representation=r, task=task, horizon=h, family=r, **ST.registered(A, Bs, "reg", task)))
    return pd.DataFrame(ST.decide(rows, 3))


def residual_dependence(ctx):
    """Cross-task dependence of the B09 residuals after common factors (structure the representations exploit), per fold."""
    out = []
    for fold in ctx.S["folds"]:
        kd = ctx.load(fold, "departures"); ka = ctx.load(fold, "arrivals")
        if kd is None or ka is None or "B09" not in kd["preds"] or "B09" not in ka["preds"]:
            continue
        mk = common_population(kd, ka)
        for hi, h in enumerate(C.H):
            m = mk[:, hi]
            ed = (kd["preds"]["B09"][:, hi] - kd["y"][:, hi]).astype(np.float32); ea = (ka["preds"]["B09"][:, hi] - ka["y"][:, hi]).astype(np.float32)
            q = (kd["y"][:, hi] + ka["y"][:, hi]).astype(np.float32)
            out.append(dict(fold=fold, horizon=h, corr_resid=float(np.corrcoef(ed[m], ea[m])[0, 1]),
                            corr_resid_sum_vs_diff=float(np.corrcoef((ed + ea)[m], (ea - ed)[m])[0, 1]),
                            zero_total_share=float((q[m] == 0).mean())))
    return pd.DataFrame(out)


def run(ctx):
    io = DU.IO(ctx.out, "C")
    stats, M, AUX = run_probes(ctx)                                   # a budget stop inside keeps completed horizons (partial)
    io.table("probe_metrics", M); io.table("decomposition_diagnostics", AUX)
    CT = io.table("representation_comparisons", compare(stats))
    RD = io.table("residual_dependence", residual_dependence(ctx))
    findings = []
    P = C.PREREG["C"]
    for r in REPS[1:]:
        x = CT[CT.representation == r]
        if not len(x):
            continue
        both = x.groupby("horizon").registered_pass.all()
        worse = bool(x.registered_worse.any())
        ok = int(both.sum()) >= 2 and not worse
        findings.append(ST.finding(
            f"C45-C-{r}", "C", f"Flow targets represented as {r} (reconstructed D and A) vs independent predictors",
            "relative MAE gain by task/horizon: " + "; ".join(f"{t[:3]} h{h}: {g:+.4f}" for t, h, g in zip(x.task, x.horizon, x.mae_rel)),
            f"mean {x.mae_rel.mean():+.4f}", "common population, 4 folds", ST.PROTO_C2, f"min folds positive {int(x.folds_pos.min())}/4",
            "linear probes: the representation changes the functional form (multiplicative share vs two log-linear means)",
            "structured multi-task flow head" if r != "q_p_unweighted" else "none (parameterisation check)", "independent Poisson probes",
            f"{M[M.representation == r].fit_seconds.mean():.2f} s per fit", "adopt only if C2 rule passes for both tasks at >= 2 horizons "
            "with no registered loss", "supported_candidate" if ok and r != "q_p_unweighted" else
            ("rejected" if worse else "inconclusive"), "chronological_probe"))
    if len(AUX):
        b = AUX.groupby("representation").allocation_bias.mean()
        findings.append(ST.finding("C45-C-check", "C", "Reconstruction checks (allocation bias, clipping, zero totals)",
                                   f"mean allocation bias (predicted - observed arrival share of trips): {b.round(4).to_dict()}; "
                                   f"q_n clipped fraction {AUX[AUX.representation == 'q_n'].clipped_fraction.mean():.4f}; "
                                   f"zero-total share {RD.zero_total_share.mean() if len(RD) else float('nan'):.3f}",
                                   "descriptive", "4 folds", ST.PROTO_EXPL, "4 folds", "", "parameterisation", "observed shares",
                                   "none", "Q-weighted share is the correct allocation estimator for reconstructing means",
                                   "descriptive", "descriptive"))
    # ---- matched neural pilot (F1 inner window)
    figs = []
    try:
        ctx.budget.check("C/pilot")
        res, curves, grads, aff, params = PI.train(ctx, PI.FLOW_CONFIGS, False, "C-pilot")
        R = io.table("neural_pilot_results", res); io.table("neural_pilot_curves", curves); io.table("neural_pilot_params", params)
        R = R[R.status == "completed"]                                        # interrupted / not-started runs are never compared
        ref = R[R.config == "independent_flows"].set_index("seed")
        rel = []
        for cfg in R.config.unique():
            if cfg == "independent_flows":
                continue
            x = R[R.config == cfg].set_index("seed")
            x = x[x.index.isin(ref.index)]                                    # seeds where the reference also completed
            if not len(x):
                continue
            for t in ("D", "A"):
                rel.append(dict(config=cfg, task=t, **{f"seed{s}": float(1 - x.loc[s, f"nll_{t}"] / ref.loc[s, f"nll_{t}"]) for s in x.index},
                                mae_gain_mean=float(np.mean([1 - x.loc[s, f"ae_{t}"] / ref.loc[s, f"ae_{t}"] for s in x.index]))))
        REL = io.table("neural_pilot_relative", rel)
        if len(REL):
            sc = [c for c in REL.columns if c.startswith("seed")]
            good = REL.groupby("config").apply(lambda z: bool((z[sc] > 0).all().all()))
            struct = [c for c in ("shared_q_p", "shared_q_n") if good.get(c, False)]
            findings.append(ST.finding("C45-C-pilot", "C", "Matched neural pilot: (Q,p) / (Q,N) heads on a shared flow encoder vs independent "
                                       "encoders (shared_direct shown as the sharing-only control)", "holdout NLL gain vs independent per seed: " +
                                       "; ".join(f"{r.config} {r.task}: " + ", ".join(f"{r[c]:+.4f}" for c in sc) for _, r in REL.iterrows()),
                                       f"configs improving both tasks in all seeds: {[c for c, v in good.items() if v]}",
                                       f"F1 inner holdout, {ctx.S['pilot_holdout']} origins", ST.PROTO_EXPL,
                                       f"{len(sc)} seeds, {ctx.S['pilot_steps']} steps", "short training; parameter-matched",
                                       "structured flow head", "independent encoders (matched parameters)", "minutes",
                                       "C5 candidate only together with probe evidence; shared_direct informs task grouping (E), not target representation",
                                       "requires_C5_confirmation" if struct else "inconclusive",
                                       "neural_pilot_exploratory"))
    except Exception as e:                                            # budget stop or failure: keep the probe results
        from ..diagnostics.runner import BudgetStop
        if isinstance(e, BudgetStop):
            ctx.log(f"    C neural pilot not run: {e}")
        else:
            raise
    figs += figures(io, CT, AUX)
    return findings, figs


@ST.guard_figs
def figures(io, CT, AUX):
    plt = DU.plt()
    figs = []
    if len(CT):
        fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
        for ax, t in zip(axs, C.FLOW):
            for r, mk in zip(REPS[1:], ("o", "s", "^")):
                x = CT[(CT.task == t) & (CT.representation == r)].sort_values("horizon")
                ax.errorbar(np.arange(len(x)) + 0.08 * REPS.index(r), x.mae_rel, yerr=[x.mae_rel - x.mae_rel_ci_lo, x.mae_rel_ci_hi - x.mae_rel],
                            marker=mk, ms=4, lw=1, capsize=2, label=r)
                ax.set_xticks(range(len(x))); ax.set_xticklabels([f"{15 * h} min" for h in x.horizon], fontsize=7)
            ax.axhline(0, color="#888", lw=0.6); ax.axhspan(-0.01, 0.01, color="#eee", zorder=0); ax.set_title(t, fontsize=8)
        axs[0].set_ylabel("relative MAE gain vs independent"); axs[0].legend(fontsize=6)
        figs.append(io.fig(fig, "C_representation_comparison", "Reconstructed departures/arrivals from each representation vs "
                           "independent Poisson probes; pooled F1-F4, C2 block-bootstrap 95% CI; grey band = 1% minimum."))
    if len(AUX):
        fig, ax = plt.subplots(figsize=(4.2, 3.0))
        for r in AUX.representation.unique():
            x = AUX[AUX.representation == r].groupby("horizon").allocation_bias.mean()
            ax.plot(range(len(x)), x.values, marker="o", ms=3, label=r)
        ax.set_xticks(range(len(x))); ax.set_xticklabels([f"{15 * h} min" for h in x.index], fontsize=7)
        ax.axhline(0, color="#888", lw=0.6); ax.set_ylabel("predicted - observed arrival share"); ax.legend(fontsize=6)
        figs.append(io.fig(fig, "C_allocation_bias", "Trip-weighted arrival share of predicted vs observed flows (mean over folds)."))
    return figs
