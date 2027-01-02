"""UM-C45-D: inventory dynamics and state transitions for the status task.

Conceptual balance B(t+1) = B(t) + A(t) - D(t) + U(t); U (unexplained change: rebalancing, reporting delay, measurement) is NOT
assumed zero and NOT identified as rebalancing. It enters only as a reliability feature: the discrepancy
|bikes(s) - bikes(s-1) - (arrivals(s-1) - departures(s-1))| at instants s whose three inputs are observed (s <= origin).

Predictors (chronological probes, fitted on [E - fit_days, E) of each fold, evaluated on its outer month; same cells for all):
  B02 persistence and B09 GRU (stored OOF);
  direct          one multinomial on inventory, net flow, multi-resolution flows and calendar;
  transition      persistence-anchored: one multinomial PER CURRENT STATE (unknown / empty / normal / full) on calendar and the
                  station's historical transition probabilities (estimated on rows BEFORE the fit window);
  reliability_transition  transition + boundary distances, recent net flow, expected cumulative net inflow over the horizon from
                  the training profile summed over EVERY intervening bin (no sparse-horizon sums), expected end inventory,
                  observation age / stale flag, recent (24 h) and historical inventory-balance discrepancy.
Observed trips are censored by empty/full states; nothing here estimates latent demand.
"""

import numpy as np
import pandas as pd
import torch

from ..diagnostics import common as DU
from ..validation import compare as CP
from . import cells as CE
from . import config as C
from . import glm as G
from . import stats as ST

STATES = (-1, 0, 1, 2)
CLS = ("empty", "normal", "full")


class Dyn:
    """Per-fold causal inventory dynamics features."""

    def __init__(s, ctx, fold):
        D = ctx.D
        s.D, s.dev = D, D.flows.device
        s.E = ctx.R.folds[fold]["train"][1]
        s.fs = s.E - ctx.S["fit_days"] * 96                                       # fit-window start
        s.F = ctx.features(fold, "status")
        s.cap = torch.as_tensor(np.maximum(D.cap, 1), device=s.dev, dtype=torch.float32)
        b = D.bikes
        ok = (b[1:] >= 0) & (b[:-1] >= 0) & D.fv[:-1, None]
        net = D.flows[:-1, :, 1] - D.flows[:-1, :, 0]
        disc = torch.where(ok, (b[1:] - b[:-1] - net).abs(), torch.zeros((), device=s.dev))      # discrepancy at instant s = 1..T-1
        z = torch.zeros(1, D.N, device=s.dev)
        s.cd = torch.cat([z, z, disc.cumsum(0)]); s.cn = torch.cat([z, z, ok.float().cumsum(0)])  # cumulative to instant index
        s.hist_disc = ((s.cd[s.fs] - s.cd[2785]) / (s.cn[s.fs] - s.cn[2785]).clamp(min=1))         # rows before the fit window
        s.O = CE.Origin(D, s.E)
        s._rates = {}

    def recent_disc(s, o, w=96):
        return (s.cd[o + 1] - s.cd[o + 1 - w]) / (s.cn[o + 1] - s.cn[o + 1 - w]).clamp(min=1)

    def rates(s, h):
        """(4 states, N, 3) smoothed transition probabilities state -> class at t+h from instants in [2784, fs - h)."""
        if h not in s._rates:
            D = s.D
            t = torch.arange(2784, s.fs - h, 2, device=s.dev)
            c0 = D.cls[t].long(); c1 = D.cls[t + h].long(); v = D.cv[t + h].bool() & (c1 >= 0)
            cnt = torch.zeros(4, D.N, 3, device=s.dev)
            st = (c0 + 1).clamp(0, 3)
            idx = st * D.N * 3 + torch.arange(D.N, device=s.dev)[None] * 3 + c1.clamp(min=0)
            cnt.view(-1).index_add_(0, idx[v], torch.ones(int(v.sum()), device=s.dev))
            glob = cnt.sum(1, keepdim=True)                                                 # state-level pooled counts
            allc = cnt.sum((0, 1)).expand_as(glob) + 1.0                                     # back-off: all-state class frequencies
            glob = torch.where(glob.sum(-1, keepdim=True) > 0, glob, allc)                   # (a state never seen in training)
            glob = glob / glob.sum(-1, keepdim=True)
            s._rates[h] = (cnt + 5 * glob) / (cnt.sum(-1, keepdim=True) + 5)
        return s._rates[h]

    def build(s, o, h):
        """dict of (B, N, d) feature blocks and the current state (B, N)."""
        D, F = s.D, s.F
        B, N = len(o), D.N
        state = D.cls[o].long()
        hr = torch.as_tensor(D.np_hour, device=s.dev)[o] // 4; dt = torch.as_tensor(D.np_daytype, device=s.dev)[o]
        cal = torch.cat([torch.nn.functional.one_hot(hr, 6), torch.nn.functional.one_hot(dt, 3)], -1).float()[:, None].expand(B, N, 9)
        inv = F.group("inventory", o, h)
        netf = F.group("netflow", o, h)
        multi = F.group("multires", o, h)
        R = s.rates(h)[(state + 1).clamp(0, 3), torch.arange(N, device=s.dev)[None].expand(B, N)]          # (B, N, 3)
        hist = torch.cat([R, torch.log(R.clamp(min=1e-4))], -1)
        k = torch.as_tensor(D.key, device=s.dev) if not torch.is_tensor(D.key) else D.key
        pn = F.prof[..., 1] - F.prof[..., 0]                                                             # (288, N) expected net inflow
        exp_net = sum(pn[k[o + j]] for j in range(h))                                                    # all intervening bins
        ok = (D.bikes[o] >= 0)
        bk = torch.where(ok, D.bikes[o], torch.zeros((), device=s.dev)); dk = torch.where(D.docks[o] >= 0, D.docks[o], torch.zeros((), device=s.dev))
        fl = s.O.flags(o)
        dyn = torch.stack([bk / s.cap, dk / s.cap, torch.log1p(bk), torch.log1p(dk), exp_net / s.cap, (bk + exp_net) / s.cap,
                           ((bk + exp_net) <= 0.5).float(), ((dk - exp_net) <= 0.5).float(), torch.log1p(fl["age"].clamp(min=0)) / 7,
                           fl["stale"].float(), torch.log1p(s.recent_disc(o)), torch.log1p(s.hist_disc)[None].expand(B, N), ok.float()], -1)
        return dict(direct=torch.cat([inv, netf, multi, cal], -1), transition=torch.cat([cal, hist], -1),
                    reliability_transition=torch.cat([cal, hist, dyn, netf, multi], -1)), state


def fit_fold(dy, h, S):
    D = dy.D
    fo = torch.arange(dy.fs, dy.E - h, S["fit_stride"], device=dy.dev)
    assert int(fo.max()) + h < dy.E
    X, state = dy.build(fo, h)
    y = D.cls[fo + h].long(); w = D.cv[fo + h].bool() & (y >= 0)
    P = {"direct": G.fit(X["direct"].reshape(-1, X["direct"].shape[-1]), y.reshape(-1), w.reshape(-1), "multinomial", ridge=S["ridge"], iters=S["newton_iters"])}
    for name in ("transition", "reliability_transition"):
        P[name] = {}
        for c in STATES:
            sel = (state == c) & w
            if int(sel.sum()) < 200:
                P[name][c] = None
                continue
            Xc = X[name][sel]
            P[name][c] = G.fit(Xc, y[sel], torch.ones(len(Xc), device=dy.dev), "multinomial", ridge=S["ridge"], iters=S["newton_iters"])
    return P


@torch.no_grad()
def predict_fold(P, X, state, prior):
    out = {"direct": G.predict(P["direct"], X["direct"].reshape(-1, X["direct"].shape[-1])).reshape(state.shape + (3,))}
    for name in ("transition", "reliability_transition"):
        pr = prior.clone()
        for c in STATES:
            sel = state == c
            if P[name][c] is not None and sel.any():
                pr[sel] = G.predict(P[name][c], X[name][sel])
        out[name] = pr
    return out


def run(ctx):
    from collections import defaultdict
    S, D = ctx.S, ctx.D
    io = DU.IO(ctx.out, "D")
    stats = defaultdict(dict)
    extra, calib, strat, trans_mat, fail = [], [], [], [], []
    from ..diagnostics.runner import BudgetStop
    for fold in S["folds"]:
      try:
        ctx.budget.check(f"D/{fold}")
        k = ctx.load(fold, "status")
        if k is None or not {"B02", "B09"} <= set(k["preds"]):
            continue
        dy = Dyn(ctx, fold)
        a = ctx.R.folds[fold]["validation"][0]
        o_all = k["origins"]; nd = int(ST.day_index(o_all, a).max()) + 1
        for hi, h in enumerate(C.H):
            ctx.budget.check(f"D/{fold}/h{h}")
            P = fit_fold(dy, h, S)
            m_all = k["masks"]["full"][:, hi] & (k["y"][:, hi] >= 0)
            rr = np.flatnonzero(m_all.any(-1))
            acc = {}
            ex = defaultdict(lambda: np.zeros(6))        # transitions n, correct; stable n, correct; n, sum max-prob
            cb = defaultdict(lambda: np.zeros((10, 3)))  # calibration bins: count, conf, accuracy
            sb = defaultdict(lambda: np.zeros(2))        # reliability strata: n, sum brier
            tm = np.zeros((4, 3))
            for s0 in range(0, len(rr), 384):
                ii = rr[s0:s0 + 384]
                o = torch.as_tensor(o_all[ii], device=dy.dev)
                X, state = dy.build(o, h)
                prior = dy.rates(h)[(state + 1).clamp(0, 3), torch.arange(D.N, device=dy.dev)[None].expand(len(ii), D.N)]
                pr = predict_fold(P, X, state, prior)
                for mm in ("B02", "B09"):
                    pr[mm] = torch.as_tensor(np.asarray(k["preds"][mm][ii, hi]), device=dy.dev).float()
                y = torch.as_tensor(k["y"][ii, hi].astype(np.int64), device=dy.dev)
                m = torch.as_tensor(m_all[ii], device=dy.dev)
                day = torch.as_tensor(ST.day_index(o_all[ii], a), device=dy.dev)
                st_np = state.cpu().numpy(); y_np = k["y"][ii, hi]; m_np = m_all[ii]
                np.add.at(tm, ((st_np + 1)[m_np], y_np[m_np]), 1)
                stale = dy.O.flags(o)["stale"]
                dq = torch.bucketize(torch.log1p(dy.hist_disc), torch.quantile(torch.log1p(dy.hist_disc), torch.tensor([1 / 3, 2 / 3], device=dy.dev)))
                for name, p in pr.items():
                    p = p / p.sum(-1, keepdim=True).clamp(min=1e-12)
                    p = torch.where(m[..., None], p, torch.full_like(p, 1 / 3))        # masked-out NaN / Inf cannot reach any sum
                    st_ = ST.cls_stats_t(y, p, m, day, nd)
                    acc[name] = acc[name] + st_ if name in acc else st_
                    am = p.argmax(-1)
                    tr = m & (state >= 0) & (y != state); sb_ = m & (state >= 0) & (y == state)
                    ex[name] += np.array([float(tr.sum()), float((tr & (am == y)).sum()), float(sb_.sum()), float((sb_ & (am == y)).sum()),
                                          float(m.sum()), float(ST.mz(p.max(-1).values, m).sum())])
                    conf = p.max(-1).values[m]; corr = (am == y)[m].float()
                    bi = (conf * 10).long().clamp(max=9)
                    cb[name][:, 0] += torch.bincount(bi, minlength=10).cpu().numpy()
                    cb[name][:, 1] += torch.bincount(bi, conf, minlength=10).cpu().numpy()
                    cb[name][:, 2] += torch.bincount(bi, corr, minlength=10).cpu().numpy()
                    br = ((p - torch.nn.functional.one_hot(y.clamp(min=0), 3)) ** 2).sum(-1)
                    for lab, sm in (("stale", m & stale), ("fresh", m & ~stale), *((f"disc_t{q}", m & (dq == q)[None]) for q in range(3))):
                        sb[(name, lab)] += np.array([float(sm.sum()), float(ST.mz(br, sm).sum())])
            for name, st_ in acc.items():
                stats[(name, h)][fold] = st_
                met = CP.cls_metrics(st_.sum(0))
                cm = st_.sum(0)[:9].reshape(3, 3)
                e = ex[name]
                extra.append(dict(fold=fold, horizon=h, predictor=name, macro_f1=float(met["macro_f1"]), brier=float(met["brier"]),
                                  log_loss=float(met["log_loss"]), transition_recall=e[1] / max(e[0], 1), stable_accuracy=e[3] / max(e[2], 1),
                                  n_transitions=int(e[0]), **{f"precision_{c}": cm[i, i] / max(cm[:, i].sum(), 1) for i, c in enumerate(CLS)},
                                  **{f"recall_{c}": cm[i, i] / max(cm[i].sum(), 1) for i, c in enumerate(CLS)}))
                c_ = cb[name]
                ece = float(np.sum(c_[:, 0] / max(c_[:, 0].sum(), 1) * np.abs(c_[:, 1] / np.maximum(c_[:, 0], 1) - c_[:, 2] / np.maximum(c_[:, 0], 1))))
                calib += [dict(fold=fold, horizon=h, predictor=name, bin=b, n=int(c_[b, 0]), confidence=c_[b, 1] / max(c_[b, 0], 1),
                               accuracy=c_[b, 2] / max(c_[b, 0], 1), ece=ece) for b in range(10)]
            for (name, lab), v in sb.items():
                strat.append(dict(fold=fold, horizon=h, predictor=name, stratum=lab, n=int(v[0]), brier=v[1] / max(v[0], 1)))
            trans_mat += [dict(fold=fold, horizon=h, origin_state=["unknown", *CLS][i], **{f"to_{c}": tm[i, j] for j, c in enumerate(CLS)}) for i in range(4)]
            del P
            ctx.free()
        # persistence-failure map: per-station share of transitions at h=4 among known-state cells
        hi4 = C.H.index(4)
        y4 = k["y"][:, hi4]; m4 = k["masks"]["full"][:, hi4] & (y4 >= 0)
        st0 = D.cls[torch.as_tensor(o_all, device=dy.dev)].cpu().numpy()
        known = m4 & (st0 >= 0)
        fail += [dict(fold=fold, station=i, lat=D.lat[i], lon=D.lon[i], transition_share=float(((y4 != st0) & known)[:, i].sum() / max(known[:, i].sum(), 1)),
                      b09_miss=float(((np.asarray(k["preds"]["B09"][:, hi4]).argmax(-1) != y4) & known)[:, i].sum() / max(known[:, i].sum(), 1)))
                 for i in range(D.N)]
        ctx.checkpoint("D", dict(metrics=extra))
        ctx.log(f"    D {fold} done")
      except BudgetStop as e:                                                # completed (fold, horizon) evaluations are kept
        ST.mark_partial(ctx, "D", fold, e); break
    X = io.table("status_metrics", extra); io.table("calibration_bins", calib); io.table("reliability_strata", strat)
    io.table("transition_matrices", trans_mat); FM = io.table("persistence_failure_map", fail)
    rows = []
    for name in ("direct", "transition", "reliability_transition"):
        for ref in ("B02", "B09"):
            for h in C.H:
                A, B = stats.get((name, h)), stats.get((ref, h))
                if A and B:
                    rows.append(dict(predictor=name, reference=ref, horizon=h, family=f"{name}|{ref}", **ST.registered(A, B, "cls", "status")))
    CT = io.table("registered_comparisons", pd.DataFrame(ST.decide(rows, 3)))
    findings = decide(CT, X)
    figs = figures(io, X, pd.DataFrame(calib), pd.DataFrame(trans_mat), FM)
    return findings, figs


def decide(CT, X):
    P = C.PREREG["D"]
    f = []
    if not len(CT):
        return f
    M = X.groupby(["predictor", "horizon"])[["transition_recall", "stable_accuracy", "brier", "macro_f1"]].mean()
    for name in ("direct", "transition", "reliability_transition"):
        res = []
        for h in C.H:
            a = CT[(CT.predictor == name) & (CT.horizon == h)].set_index("reference")
            if not {"B02", "B09"} <= set(a.index):
                continue
            f1 = bool(a.loc["B02"].registered_pass and a.loc["B09"].registered_pass)
            tr = M.loc[(name, h), "transition_recall"] >= M.loc[("B09", h), "transition_recall"] + P["min_transition_gain"]
            br = M.loc[(name, h), "brier"] <= min(M.loc[("B02", h), "brier"], M.loc[("B09", h), "brier"]) * (1 + P["max_brier_loss"])
            sa = M.loc[(name, h), "stable_accuracy"] >= M.loc[("B09", h), "stable_accuracy"] - P["max_stable_drop"]
            res.append(dict(h=h, f1=f1, tr=bool(tr), br=bool(br), sa=bool(sa), ok=f1 and tr and br and sa))
        if not res:
            continue
        r = pd.DataFrame(res)
        x = CT[CT.predictor == name]
        f.append(ST.finding(
            f"C45-D-{name}", "D", f"Status predictor '{name}' vs persistence (B02) and GRU (B09)",
            "macro-F1 rel. gain vs B02 / B09: " + "; ".join(f"h{h}: {x[(x.horizon == h) & (x.reference == 'B02')].macro_f1_rel.iloc[0]:+.4f} / "
                                                            f"{x[(x.horizon == h) & (x.reference == 'B09')].macro_f1_rel.iloc[0]:+.4f}" for h in r.h)
            + "; transition recall " + ", ".join(f"h{h} {M.loc[(name, h), 'transition_recall']:.3f} (B09 {M.loc[('B09', h), 'transition_recall']:.3f})" for h in r.h),
            f"horizons meeting all criteria: {int(r.ok.sum())}/{len(r)}", "4 folds, all status cells", ST.PROTO_C2,
            f"min folds positive vs B09 {int(x[x.reference == 'B09'].folds_pos.min())}/4",
            "probes fitted on 56 training days; B09 trained on all rows; profile-based expected net flow fitted on [0, E)",
            {"direct": "inventory/flow-informed status head", "transition": "persistence-anchored transition head",
             "reliability_transition": "reliability-aware inventory/flow transition head"}[name], "B02 and B09", "seconds",
            "adopt for the C5 status head only if the full rule holds at >= 2 horizons",
            "supported_candidate" if int(r.ok.sum()) >= 2 else ("rejected" if x.registered_worse.all() else "inconclusive"), "chronological_probe"))
    return f


@ST.guard_figs
def figures(io, X, CAL, TM, FM):
    plt = DU.plt()
    figs = []
    if len(TM):
        fig, axs = plt.subplots(1, 4, figsize=(9.6, 2.6))
        for ax, h in zip(axs, C.H):
            t = TM[TM.horizon == h].groupby("origin_state")[[f"to_{c}" for c in CLS]].sum().reindex(["unknown", *CLS])
            v = t.values / np.maximum(t.values.sum(1, keepdims=True), 1)
            ax.imshow(v, cmap="Blues", vmin=0, vmax=1); ax.grid(False)
            for i in range(4):
                for j in range(3):
                    ax.text(j, i, f"{v[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if v[i, j] > 0.6 else "black")
            ax.set_xticks(range(3)); ax.set_xticklabels(CLS, fontsize=6); ax.set_yticks(range(4)); ax.set_yticklabels(t.index, fontsize=6)
            ax.set_title(f"{15 * h} min", fontsize=8)
        figs.append(io.fig(fig, "D_transition_matrices", "Observed origin state -> target class frequencies (row-normalised), pooled F1-F4 "
                           "outer-month status cells."))
    if len(X):
        fig, axs = plt.subplots(1, 3, figsize=(9.0, 2.8))
        g = X.groupby(["predictor", "horizon"])[["macro_f1", "transition_recall", "brier"]].mean().reset_index()
        for ax, met in zip(axs, ("macro_f1", "transition_recall", "brier")):
            for p_ in g.predictor.unique():
                x = g[g.predictor == p_]
                ax.plot(range(len(x)), x[met], marker="o", ms=3, label=p_, color=DU.MODEL_COLORS.get(p_))
            ax.set_xticks(range(len(C.H))); ax.set_xticklabels([f"{15 * h}" for h in C.H], fontsize=7); ax.set_title(met, fontsize=8)
            ax.set_xlabel("horizon (min)")
        axs[0].legend(fontsize=6)
        figs.append(io.fig(fig, "D_status_predictors", "Mean over F1-F4 outer months; transition recall = share of cells whose class "
                           "changes from the origin state that are predicted correctly (persistence = 0 by construction)."))
    if len(CAL):
        fig, axs = plt.subplots(1, 4, figsize=(9.6, 2.6), sharey=True)
        for ax, h in zip(axs, C.H):
            for p_ in CAL.predictor.unique():
                x = CAL[(CAL.horizon == h) & (CAL.predictor == p_)].groupby("bin")[["n", "confidence", "accuracy"]].sum()
                cnt = CAL[(CAL.horizon == h) & (CAL.predictor == p_)].groupby("bin").apply(lambda z: np.average(z.confidence, weights=np.maximum(z.n, 1e-9)))
                acc = CAL[(CAL.horizon == h) & (CAL.predictor == p_)].groupby("bin").apply(lambda z: np.average(z.accuracy, weights=np.maximum(z.n, 1e-9)))
                keep = x.n > 0
                ax.plot(cnt[keep], acc[keep], marker="o", ms=2.5, lw=1, label=p_, color=DU.MODEL_COLORS.get(p_))
            ax.plot([0, 1], [0, 1], color="#888", lw=0.6); ax.set_title(f"{15 * h} min", fontsize=8); ax.set_xlabel("confidence")
        axs[0].set_ylabel("accuracy"); axs[0].legend(fontsize=5.5)
        figs.append(io.fig(fig, "D_calibration", "Top-label reliability (10 confidence bins), pooled F1-F4 outer months."))
    if len(FM):
        x = FM.groupby("station")[["lat", "lon", "transition_share", "b09_miss"]].mean()
        fig, axs = plt.subplots(1, 2, figsize=(8.0, 3.6))
        for ax, c, lab in ((axs[0], "transition_share", "share of status changes (persistence failures), 60 min"),
                           (axs[1], "b09_miss", "B09 misclassification share, 60 min")):
            sc = ax.scatter(x.lon, x.lat, c=x[c], s=5, cmap="viridis"); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            fig.colorbar(sc, ax=ax, shrink=0.75, label=lab)
        figs.append(io.fig(fig, "D_persistence_failure_map", "Per station, known origin state, F1-F4 outer months mean."))
    return figs
