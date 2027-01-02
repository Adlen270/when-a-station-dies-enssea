"""UM-C45-A: conditional model specialisation from existing aligned OOF predictions (no retraining of any baseline).

Chronological stacking: for evaluation fold F_k (k >= 2) every combination weight is fitted on OOF predictions of the EARLIER
folds F_1..F_{k-1} only (their targets lie inside earlier outer months, all matured before F_k starts); F1 has no earlier OOF and
is reported as a missing comparison. Methods (same cells): each constituent; the strongest predetermined constituent (best on the
earlier folds per task x horizon); the fixed equal-weight B05/B09 average; a horizon-specific convex combination; a regularised
conditional softmax weighting w(z) over all constituents from origin-observable conditions z (FFORMA-style, linear in one-hot
condition codes); and the per-cell oracle (NON-DEPLOYABLE diagnostic). Flow weights minimise MAE; status weights minimise the log
loss of the probability mixture (macro-F1 is the evaluated metric). Condition thresholds come from training rows [0, E) or (for
forecast disagreement) from the earlier folds' fit cells. C3B models are analysed separately vs B09NR on F1 (descriptive).
"""

import numpy as np
import pandas as pd
import torch

from ..diagnostics import common as DU
from ..validation import compare as CP
from . import cells as CE
from . import config as C
from . import stats as ST

VARS = ("horizon", "activity_q", "capacity_t", "zero_t", "tod_block", "daytype", "recent_dev", "volatility_t", "age_bin", "avail",
        "disruption", "disagreement_t")


def _disagree(k, task, hi):
    a, b = k["preds"]["B05"][:, hi], k["preds"]["B09"][:, hi]
    if task == "status":
        return 0.5 * np.abs(a - b).sum(-1)
    return np.abs(a - b) / (a + b + 0.5)


class FoldData:
    """Verified OOF, targets and condition codes for one (fold, task)."""

    def __init__(s, ctx, fold, task, models):
        s.fold, s.task = fold, task
        s.k = ctx.load(fold, task)
        if s.k is None:
            s.ok = False; return
        s.ok = True
        s.models = [m for m in models if m in s.k["preds"]]
        F = ctx.features(fold, task)
        s.codes, s.levels = CE.condition_codes(ctx, fold, task, s.k["origins"], F)
        s.a = ctx.R.folds[fold]["validation"][0]


def _rows(fd, hi, sel=None):
    m = fd.k["masks"]["full"][:, hi]
    if fd.task == "status":
        m = m & (fd.k["y"][:, hi] >= 0)
    idx = np.flatnonzero(m.reshape(-1))
    return idx if sel is None else idx[sel(len(idx))]


def design(fd, hi, idx, dcut):
    """(R, V) int codes for cells `idx` (flat over origin x station) at horizon index hi."""
    n, N = fd.k["masks"]["full"].shape[0], fd.k["masks"]["full"].shape[2]
    cols = []
    for v in VARS:
        if v == "horizon":
            cols.append(np.full(len(idx), hi, np.int16))
        elif v == "disagreement_t":
            cols.append(np.searchsorted(dcut, _disagree(fd.k, fd.task, hi).reshape(-1)[idx], side="right").astype(np.int16))
        else:
            cols.append(np.asarray(fd.codes[v]).reshape(-1)[idx].astype(np.int16))
    return np.stack(cols, 1)


LEVELS = dict(horizon=4, activity_q=5, capacity_t=3, zero_t=3, tod_block=6, daytype=3, recent_dev=3, volatility_t=3, age_bin=4, avail=2,
              disruption=2, disagreement_t=3)
OFFS = np.cumsum([0] + [LEVELS[v] for v in VARS])[:-1]


def stack_preds(fd, models, hi, idx):
    P = np.stack([np.asarray(fd.k["preds"][m][:, hi]).reshape((-1,) + fd.k["preds"][m].shape[3:])[idx] for m in models], 1)
    y = np.asarray(fd.k["y"][:, hi]).reshape(-1)[idx]
    return P.astype(np.float32), y


def fit_gate(Z, P, y, task, use_vars, S, dev):
    """Softmax weights over constituents from one-hot codes of `use_vars` (embedding sum). Z (R, V), P (R, K[, 3]), y (R,)."""
    K = P.shape[1]
    cols = [VARS.index(v) for v in use_vars]
    Zt = torch.as_tensor(Z[:, cols].astype(np.int64) + OFFS[cols], device=dev)
    Pt = torch.as_tensor(P, device=dev); yt = torch.as_tensor(y.astype(np.int64 if task == "status" else np.float32), device=dev)
    theta = torch.zeros(int(OFFS[-1] + LEVELS[VARS[-1]]), K, device=dev, requires_grad=True)
    bias = torch.zeros(K, device=dev, requires_grad=True)
    opt = torch.optim.Adam([theta, bias], lr=S["gate_lr"])
    for _ in range(S["gate_steps"]):
        w = torch.softmax(theta[Zt].sum(1) + bias, -1)
        if task == "status":
            mix = (w[..., None] * Pt).sum(1).clamp(min=1e-7)
            loss = -torch.log(mix.gather(1, yt[:, None])[:, 0]).mean()
        else:
            loss = ((w * Pt).sum(1) - yt).abs().mean()
        loss = loss + S["gate_ridge"] * (theta ** 2).sum() / len(cols)
        opt.zero_grad(); loss.backward(); opt.step()
    return dict(theta=theta.detach(), bias=bias.detach(), cols=cols)


@torch.no_grad()
def apply_gate(G_, Z, P, dev):
    Zt = torch.as_tensor(Z[:, G_["cols"]].astype(np.int64) + OFFS[G_["cols"]], device=dev)
    w = torch.softmax(G_["theta"][Zt].sum(1) + G_["bias"], -1)
    Pt = torch.as_tensor(P, device=dev)
    out = (w[..., None] * Pt).sum(1) if Pt.dim() == 3 else (w * Pt).sum(1)
    return out.cpu().numpy(), w.cpu().numpy()


def _score_cells(task, pred, y):
    if task == "status":
        return -np.log(np.clip(pred[np.arange(len(y)), y], 1e-7, 1))
    return np.abs(pred - y)


def _metric_on(task, pred, y):
    if task == "status":
        from ..validation.compare import macro_f1_from_cm
        cm = np.zeros((3, 3)); np.add.at(cm, (y, pred.argmax(-1)), 1)
        return -float(macro_f1_from_cm(cm))                          # lower is better (for selection)
    return float(np.abs(pred - y).mean())


def day_stats(task, pred, y, origins_flat, a, nd, dev):
    """Per-day stats for flat cells (prediction arrays (R,) or (R, 3))."""
    day = torch.as_tensor(((origins_flat - a) // 96).astype(np.int64), device=dev)
    if task == "status":
        return ST.cls_stats_t(torch.as_tensor(y[:, None], device=dev), torch.as_tensor(pred[:, None], device=dev),
                              torch.ones(len(y), 1, dtype=torch.bool, device=dev), day, nd)
    return ST.reg_stats_t(torch.as_tensor(y[:, None], device=dev), torch.as_tensor(pred[:, None], device=dev),
                          torch.ones(len(y), 1, dtype=torch.bool, device=dev), day, nd)


def run_task(ctx, task, io, out_rows, comp_stats, weights_rows, cond_rows, dev):
    from collections import defaultdict
    S = ctx.S
    models = list(C.PREREG["A"]["constituents_status" if task == "status" else "constituents_flow"])
    rng = np.random.default_rng(S["seed"])
    fds = {}
    for fold in S["folds"]:
        fd = FoldData(ctx, fold, task, models)
        if fd.ok:
            fds[fold] = fd
    if not fds:
        return
    common = [m for m in models if all(m in fd.models for fd in fds.values())]
    out_rows.append(dict(task=task, kind="constituents", value=",".join(common), dropped=",".join(sorted(set(models) - set(common)))))
    folds = [f for f in C.FOLDS if f in fds]
    # descriptive specialisation map on all folds (per condition level and horizon)
    for fold in folds:
        fd = fds[fold]
        dcut = np.quantile(_disagree(fd.k, task, 0).reshape(-1)[_rows(fd, 0)][::50], [1 / 3, 2 / 3])
        for hi, h in enumerate(C.H):
            idx = _rows(fd, hi)
            Z = design(fd, hi, idx, dcut)
            P, y = stack_preds(fd, common, hi, idx)
            for mi, m in enumerate(common):
                e = _score_cells(task, P[:, mi], y.astype(np.int64) if task == "status" else y.astype(np.float32))
                for vi, v in enumerate(VARS[1:], 1):
                    s_ = np.bincount(Z[:, vi], e, LEVELS[v]); c_ = np.bincount(Z[:, vi], None, LEVELS[v])
                    for lv in range(LEVELS[v]):
                        if c_[lv]:
                            cond_rows.append(dict(task=task, fold=fold, horizon=h, variable=v, level=lv, model=m, score=s_[lv] / c_[lv], n=int(c_[lv])))
        ctx.free()
    # chronological stacking: F_k evaluated with weights fitted on F_1..F_{k-1}
    for kf, fold in enumerate(folds):
        if kf == 0:
            out_rows.append(dict(task=task, kind="missing_comparison", value=fold, dropped="no earlier OOF predictions (first fold)"))
            continue
        ctx.budget.check(f"A/{task}/{fold}")
        earlier = folds[:kf]
        fd_e = fds[fold]
        nd = int(((fd_e.k["origins"] - fd_e.a) // 96).max()) + 1
        for hi, h in enumerate(C.H):
            ctx.budget.check(f"A/{task}/{fold}/h{h}")
            # ---- fit cells from earlier folds (uniform sample, recorded)
            parts = []
            tot = sum(len(_rows(fds[f], hi)) for f in earlier)
            dref = np.concatenate([_disagree(fds[f].k, task, hi).reshape(-1)[_rows(fds[f], hi)][::50] for f in earlier])
            dcut = np.quantile(dref, [1 / 3, 2 / 3])
            for f in earlier:
                idx = _rows(fds[f], hi)
                take = min(len(idx), int(S["gate_fit_cells"] * len(idx) / max(tot, 1)))
                idx = np.sort(rng.choice(idx, take, replace=False))
                P, y = stack_preds(fds[f], common, hi, idx)
                parts.append((design(fds[f], hi, idx, dcut), P, y))
            Zf = np.concatenate([p[0] for p in parts]); Pf = np.concatenate([p[1] for p in parts]); yf = np.concatenate([p[2] for p in parts])
            if task == "status":
                yf = yf.astype(np.int64)
            strongest = common[int(np.argmin([_metric_on(task, Pf[:, i], yf) for i in range(len(common))]))]
            hv = fit_gate(Zf, Pf, yf, task, ("horizon",), S, dev)                         # horizon-specific convex combination
            cg = fit_gate(Zf, Pf, yf, task, VARS, S, dev)                                 # conditional weighting
            del Zf, Pf, yf
            # ---- evaluate on the fold's own outer month
            idx = _rows(fd_e, hi)
            Z = design(fd_e, hi, idx, dcut)
            P, y = stack_preds(fd_e, common, hi, idx)
            y = y.astype(np.int64) if task == "status" else y.astype(np.float32)
            orig = np.repeat(fd_e.k["origins"], fd_e.k["masks"]["full"].shape[2])[idx]
            preds = {f"const_{m}": P[:, i] for i, m in enumerate(common)}
            preds["strongest"] = P[:, common.index(strongest)]
            ip = [common.index("B05"), common.index("B09")] if {"B05", "B09"} <= set(common) else None
            if ip:
                preds["equal_B05_B09"] = P[:, ip].mean(1)
            preds["horizon_convex"], _ = apply_gate(hv, Z, P, dev)
            preds["conditional"], W = apply_gate(cg, Z, P, dev)
            e = np.stack([_score_cells(task, P[:, i], y) for i in range(len(common))], 1)
            preds["oracle_nondeployable"] = P[np.arange(len(y)), e.argmin(1)]
            for name, pr in preds.items():
                comp_stats[(task, h, name)][fold] = day_stats(task, pr, y, orig, fd_e.a, nd, dev)
            sub = np.random.default_rng(0).choice(len(W), min(len(W), 20000), replace=False)
            for i, m in enumerate(common):
                q = np.quantile(W[:, i], [0.1, 0.5, 0.9])
                weights_rows.append(dict(task=task, fold=fold, horizon=h, model=m, mean_weight=float(W[:, i].mean()), q10=q[0], q50=q[1], q90=q[2],
                                         horizon_convex_weight=float(torch.softmax(hv["theta"][OFFS[0] + hi] + hv["bias"], -1)[i]),
                                         sample=",".join(f"{x:.3f}" for x in W[sub[:200], i])))
            out_rows.append(dict(task=task, kind="strongest_predetermined", value=f"{fold} h{h}: {strongest}", dropped=""))
            del P, Z, preds, e
            ctx.free()
        ctx.log(f"    A {task} {fold} evaluated (fit on {earlier})")


def gw_test(ctx, task, lags=96):
    """Giacomini-White-type conditional test of E[d_t | h_t] = 0 for d_t = origin-mean |e_B09| - |e_B05| (flows) or log-loss difference
    (status), instruments h_t = [1, network recent deviation, sin/cos hour]; Newey-West covariance with `lags` origins."""
    from scipy import stats as sst
    rows = []
    for fold in ctx.S["folds"]:
        k = ctx.load(fold, task)
        if k is None or not {"B05", "B09"} <= set(k["preds"]):
            continue
        F = ctx.features(fold, task)
        o = k["origins"]
        dv, _ = CE.recent_stats(F, torch.as_tensor(o, device=F.dev), None if task == "status" else C.FLOW.index(task))
        netdev = dv.mean(1).cpu().numpy()
        hr = ctx.D.np_hour[o] + ctx.D.np_slot[o] % 4 / 4
        for hi, h in enumerate(C.H):
            m = k["masks"]["full"][:, hi]
            y = k["y"][:, hi]
            if task == "status":
                m = m & (y >= 0)
                sc = {mm: -np.log(np.clip(np.take_along_axis(k["preds"][mm][:, hi], np.clip(y, 0, 2)[..., None].astype(np.int64), -1)[..., 0], 1e-7, 1)) for mm in ("B05", "B09")}
            else:
                sc = {mm: np.abs(k["preds"][mm][:, hi] - y) for mm in ("B05", "B09")}
            cnt = m.sum(1)
            ok = cnt > 0
            d = (np.where(m, sc["B09"] - sc["B05"], 0).sum(1)[ok] / cnt[ok])
            Hm = np.stack([np.ones(ok.sum()), (netdev[ok] - netdev[ok].mean()) / (netdev[ok].std() + 1e-9),
                           np.sin(2 * np.pi * hr[ok] / 24), np.cos(2 * np.pi * hr[ok] / 24)], 1)
            Zm = Hm * d[:, None]
            n, q = Zm.shape
            zb = Zm.mean(0); Zc = Zm - zb
            Om = Zc.T @ Zc / n
            for L in range(1, lags + 1):
                G_ = Zc[L:].T @ Zc[:-L] / n
                Om += (1 - L / (lags + 1)) * (G_ + G_.T)
            T = float(n * zb @ np.linalg.pinv(Om) @ zb)
            # state dependence beyond the mean: HAC Wald test of the instrument slopes in d_t = h_t' beta + u_t
            beta = np.linalg.lstsq(Hm, d, rcond=None)[0]
            U = Hm * (d - Hm @ beta)[:, None]
            Sm = U.T @ U / n
            for L in range(1, lags + 1):
                G_ = U[L:].T @ U[:-L] / n
                Sm += (1 - L / (lags + 1)) * (G_ + G_.T)
            Qi = np.linalg.pinv(Hm.T @ Hm / n)
            V = Qi @ Sm @ Qi / n
            sl = beta[1:]
            W = float(sl @ np.linalg.pinv(V[1:, 1:]) @ sl)
            rows.append(dict(task=task, fold=fold, horizon=h, n_origins=int(n), mean_diff=float(d.mean()), gw_stat=T, df=q,
                             p_value=float(sst.chi2.sf(T, q)), slope_wald=W, slope_df=q - 1, slope_p_value=float(sst.chi2.sf(W, q - 1)),
                             coef_netdev=float(beta[1]), coef_sin=float(beta[2]), coef_cos=float(beta[3])))
    return rows


def c3b_conditional(ctx):
    """C3B models vs B09NR on their actual F1 flow population, by condition level (descriptive, single fold)."""
    rows = []
    for task in C.FLOW:
        k = ctx.load("F1", task)
        if k is None or "B09NR" not in k["preds"]:
            continue
        F = ctx.features("F1", task)
        codes, _ = CE.condition_codes(ctx, "F1", task, k["origins"], F)
        for hi, h in enumerate(C.H):
            m = k["masks"]["full"][:, hi]
            y = k["y"][:, hi].astype(np.float32)
            eb = np.abs(k["preds"]["B09NR"][:, hi] - y)
            for mid in ("B13", "B14", "B15"):
                if mid not in k["preds"]:
                    continue
                e = np.abs(k["preds"][mid][:, hi] - y)
                for v in ("activity_q", "tod_block", "recent_dev", "volatility_t", "disruption", "avail"):
                    cd = np.asarray(codes[v])
                    for lv in np.unique(cd[m]):
                        s = m & (cd == lv)
                        rows.append(dict(task=task, horizon=h, model=mid, variable=v, level=int(lv), n=int(s.sum()),
                                         rel_mae_gain_vs_B09NR=float(1 - e[s].mean() / max(eb[s].mean(), 1e-12))))
    return rows


def run(ctx):
    from collections import defaultdict
    io = DU.IO(ctx.out, "A")
    dev = ctx.D.flows.device
    out_rows, weights_rows, cond_rows = [], [], []
    comp_stats = defaultdict(dict)
    from ..diagnostics.runner import BudgetStop
    for task in C.FLOW + ("status",):
        try:
            run_task(ctx, task, io, out_rows, comp_stats, weights_rows, cond_rows, dev)
        except BudgetStop as e:                                              # completed (task, fold, horizon) evaluations are kept
            ST.mark_partial(ctx, "A", task, e); break
        finally:
            ctx.checkpoint("A", dict(info=out_rows, weights=weights_rows))
    io.table("stacking_info", out_rows)
    W = io.table("learned_weights", weights_rows)
    CM = io.table("conditional_performance", cond_rows)
    rows = []
    for task in C.FLOW + ("status",):
        kind = "cls" if task == "status" else "reg"
        for h in C.H:
            for a_, b_ in (("conditional", "strongest"), ("conditional", "horizon_convex"), ("conditional", "equal_B05_B09"),
                           ("horizon_convex", "strongest"), ("horizon_convex", "const_B09"), ("conditional", "const_B05"),
                           ("conditional", "const_B09")):
                A = comp_stats.get((task, h, a_)); B = comp_stats.get((task, h, b_))
                if A and B:
                    rows.append(dict(task=task, horizon=h, method=a_, reference=b_, family=f"{task}|{a_}|{b_}", **ST.registered(A, B, kind, task)))
    CT = io.table("chronological_comparisons", pd.DataFrame(ST.decide(rows, 3)))
    orc = []
    for (task, h, name), st in comp_stats.items():
        if name in ("oracle_nondeployable", "strongest", "conditional"):
            s = np.concatenate(list(st.values())).sum(0)
            orc.append(dict(task=task, horizon=h, method=name, **({"mae": s[1] / s[0], "rmse": np.sqrt(s[2] / s[0])} if task != "status" else
                                                                   {"macro_f1": float(CP.cls_metrics(s)["macro_f1"])})))
    io.table("oracle_ceiling_nondeployable", orc)
    GW = io.table("giacomini_white", [r for t in C.FLOW + ("status",) for r in gw_test(ctx, t)])
    C3B = io.table("c3b_conditional_F1", c3b_conditional(ctx))
    findings = decide(CT, GW, C3B, ctx)
    figs = figures(io, CM, W, CT, C3B)
    return findings, figs


def decide(CT, GW, C3B, ctx):
    f = []
    if len(CT):
        for task in C.FLOW + ("status",):
            x = CT[CT.task == task]
            s1 = x[(x.method == "conditional") & (x.reference == "strongest")]
            s2 = x[(x.method == "conditional") & (x.reference == "horizon_convex")]
            if not len(s1) or not len(s2):
                continue
            s3 = x[(x.method == "conditional") & (x.reference == "equal_B05_B09")]
            both = (s1.set_index("horizon").registered_pass & s2.set_index("horizon").registered_pass)
            if len(s3):                                                          # equal-weight simple combination, where available
                both = both & s3.set_index("horizon").registered_pass.reindex(both.index, fill_value=False)
            key = "macro_f1_rel" if task == "status" else "mae_rel"
            f.append(ST.finding(
                f"C45-A-{task}", "A", f"Conditional expert weighting ({task}) vs strongest predetermined constituent and horizon convex blend",
                "gain vs strongest: " + ", ".join(f"h{h} {g:+.4f}" for h, g in zip(s1.horizon, s1[key])) + "; vs horizon convex: " +
                ", ".join(f"h{h} {g:+.4f}" for h, g in zip(s2.horizon, s2[key])),
                f"horizons passing all controls (strongest, horizon convex{', equal B05/B09' if len(s3) else ''}): {int(both.sum())}/{len(both)}", "F2-F4 outer months (weights from earlier folds); F1 missing",
                ST.PROTO_C2, f"limited chronological replication: folds positive {int(s1.folds_pos.min())}/3",
                "constituents trained on different windows than the weights; disagreement thresholds from earlier folds",
                "conditional expert fusion (seasonal / recurrent / GLM gate)", "strongest constituent; horizon-specific convex blend; equal-weight B05/B09",
                "seconds", "C5 candidate only if every control is beaten; else keep the simpler fusion",
                "requires_C5_confirmation" if both.any() else ("rejected" if s1.registered_worse.any() or s2.registered_worse.any() else "inconclusive"),
                "chronological_stacking_limited"))
            hc = x[(x.method == "horizon_convex") & (x.reference == "strongest")]
            if len(hc):
                f.append(ST.finding(f"C45-A-hconvex-{task}", "A", f"Horizon-specific convex blend ({task}) vs strongest constituent",
                                    ", ".join(f"h{h} {g:+.4f}" for h, g in zip(hc.horizon, hc[key])),
                                    f"passes {int(hc.registered_pass.sum())}/{len(hc)}", "F2-F4", ST.PROTO_C2,
                                    f"limited chronological replication {int(hc.folds_pos.min())}/3", "", "horizon-conditioned fusion",
                                    "strongest constituent", "seconds", "simplest fusion control for C5",
                                    "requires_C5_confirmation" if hc.registered_pass.any() else "inconclusive", "chronological_stacking_limited"))
    if len(GW):
        sig = GW[GW.slope_p_value < 0.05 / max(len(GW), 1)]
        f.append(ST.finding("C45-A-GW", "A", "Relative B09 vs B05 accuracy is predictable from origin conditions (Giacomini-White type)",
                            f"state dependence (HAC Wald on instrument slopes): {len(sig)}/{len(GW)} fold x task x horizon tests reject at "
                            f"Bonferroni 0.05; full GW test (incl. mean difference) rejects in {int((GW.p_value < 0.05 / len(GW)).sum())}/{len(GW)}",
                            f"{len(sig)}/{len(GW)}", "all folds", "exploratory: GW Wald test with Newey-West (96 lags); Bonferroni",
                            "per fold", "network-level instruments only", "conditional fusion", "unconditional comparison", "seconds",
                            "supports conditioning the fusion on observable state", "descriptive", "descriptive"))
    if len(C3B):
        b = C3B.groupby(["model", "variable"]).rel_mae_gain_vs_B09NR.agg(["min", "max"]).round(3)
        f.append(ST.finding("C45-A-C3B", "A", "Where C3B spatio-temporal models differ from B09NR (F1 flows)",
                            "; ".join(f"{m} {v}: {r['min']:+.3f}..{r['max']:+.3f}" for (m, v), r in b.iterrows())[:900], "descriptive",
                            "F1 only, seed 0, 3-epoch cap", ST.PROTO_EXPL, "single fold", "no-refit vs refit protocols never mixed",
                            "graph module (conditional)", "B09NR", "none", "context only", "descriptive", "single_fold_exploratory"))
    return f


@ST.guard_figs
def figures(io, CM, W, CT, C3B):
    plt = DU.plt()
    figs = []
    if len(CM):
        for task in CM.task.unique():
            x = CM[CM.task == task].groupby(["variable", "level", "horizon", "model"]).apply(lambda z: np.average(z.score, weights=z.n)).reset_index(name="score")
            best = x.loc[x.groupby(["variable", "level", "horizon"]).score.idxmin()]
            models = sorted(x.model.unique())
            lab = [f"{v}={l}" for v, l in best[["variable", "level"]].drop_duplicates().itertuples(index=False)]
            piv = best.assign(lab=best.variable + "=" + best.level.astype(str)).pivot(index="lab", columns="horizon", values="model").reindex(lab)
            num = piv.apply(lambda col: col.map(lambda m: models.index(m) if isinstance(m, str) else np.nan))
            fig, ax = plt.subplots(figsize=(4.4, 0.16 * len(piv) + 1.2))
            cmap = plt.get_cmap("tab10", len(models))
            ax.imshow(num.values.astype(float), cmap=cmap, vmin=-0.5, vmax=len(models) - 0.5, aspect="auto"); ax.grid(False)
            ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index, fontsize=5.5)
            ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels([f"{15 * h} min" for h in piv.columns], fontsize=7)
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    if isinstance(piv.values[i, j], str):
                        ax.text(j, i, piv.values[i, j], ha="center", va="center", fontsize=5)
            ax.set_title(f"Best constituent by condition ({task})", fontsize=8)
            figs.append(io.fig(fig, f"A_specialization_{task}", "Lowest mean error (MAE flows / log loss status) per origin-observable "
                               "condition level and horizon, pooled over F1-F4 outer months (descriptive)."))
            prof = x[x.model.isin(["B05", "B09"])].pivot_table(index=["variable", "level", "horizon"], columns="model", values="score")
            if {"B05", "B09"} <= set(prof.columns):
                prof["rel"] = 1 - prof.B09 / prof.B05
                fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.8), sharey=True)
                for ax, v in zip(axs, ("recent_dev", "volatility_t", "activity_q")):
                    pv = prof.loc[v].rel.unstack("horizon")
                    for h in pv.columns:
                        ax.plot(pv.index, pv[h], marker="o", ms=3, label=f"{15 * h} min")
                    ax.axhline(0, color="#888", lw=0.6); ax.set_xlabel(v + " code"); ax.set_title(v, fontsize=8)
                axs[0].set_ylabel("B09 gain over B05 (rel.)"); axs[0].legend(fontsize=6)
                figs.append(io.fig(fig, f"A_conditional_profile_{task}", "Relative accuracy of the GRU (B09) over the seasonal profile "
                                   "(B05) by condition level and horizon; > 0 = GRU better. Codes: recent deviation below/near/above "
                                   "profile; volatility and activity training-quantile bins."))
    if len(W):
        fig, axs = plt.subplots(1, W.task.nunique(), figsize=(3.2 * W.task.nunique(), 2.8), squeeze=False)
        for ax, (task, x) in zip(axs[0], W.groupby("task")):
            piv = x.groupby(["horizon", "model"]).mean_weight.mean().unstack()
            bottom = np.zeros(len(piv))
            for m in piv.columns:
                ax.bar(range(len(piv)), piv[m], bottom=bottom, label=m, color=DU.MODEL_COLORS.get(m), edgecolor="white", lw=0.8)
                bottom += piv[m].values
            ax.set_xticks(range(len(piv))); ax.set_xticklabels([f"{15 * h}" for h in piv.index], fontsize=7); ax.set_xlabel("horizon (min)")
            ax.set_title(task, fontsize=8)
        axs[0][0].set_ylabel("mean conditional weight"); axs[0][-1].legend(fontsize=5.5, bbox_to_anchor=(1, 1))
        figs.append(io.fig(fig, "A_learned_weights", "Mean conditional softmax weight per constituent on the F2-F4 evaluation cells "
                           "(weights fitted on earlier folds only); quantiles in learned_weights.csv."))
    if len(C3B):
        x = C3B.groupby(["model", "variable", "level"]).rel_mae_gain_vs_B09NR.mean().unstack(["model"])
        fig, ax = plt.subplots(figsize=(4.2, 0.15 * len(x) + 1.0))
        lim = max(np.nanmax(np.abs(x.values)), 1e-3)
        im = ax.imshow(x.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False)
        ax.set_yticks(range(len(x))); ax.set_yticklabels([f"{v}={l}" for v, l in x.index], fontsize=5.5)
        ax.set_xticks(range(x.shape[1])); ax.set_xticklabels(x.columns, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.7, label="rel. MAE gain vs B09NR")
        figs.append(io.fig(fig, "A_c3b_conditional", "C3B (no-refit, 3-epoch cap, seed 0) vs the matched B09NR control on F1 flows, by "
                           "condition level (mean over horizons; descriptive single-fold)."))
    return figs
