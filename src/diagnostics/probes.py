"""Causal feature engine and lightweight GPU probes (GLMs with optional station / calendar fixed effects).

Two probe designs, both leakage-safe:
  * DIRECT matched probes: fitted on the fold's TRAINING window (last `fit_days` days before E, origin stride), evaluated on the
    outer month. Same estimator, same rows, same base features; only the representation group differs.
  * RESIDUAL-CORRECTION probes: log mu = log(base prediction) + X beta (Poisson) or logits = log p + X B (multinomial), cross-fitted
    INSIDE the outer month by alternating ISO-like weeks (fit on even weeks, evaluate on odd weeks and vice versa). The
    observations used to fit a correction are never used to evaluate it.
Every feature at origin t uses flow bins <= t-1 and status instants <= t (asserted); fitted profiles use only [0, E).
"""

import numpy as np
import torch

from . import common as U
from . import config as C

DAY, WEEK = 96, 672


class Features:
    def __init__(s, D, E, task):
        """D: research.common.C1Data (rows [0, TRAIN_END)); E: fold training end; task: flow task or 'status'."""
        s.D, s.E, s.task = D, E, task
        dev = D.flows.device
        s.dev = dev
        fl = D.flows * D.fv[:, None, None].float()
        s.fl = fl
        s.cs = torch.cat([torch.zeros(1, D.N, 2, device=dev), fl.cumsum(0)])                    # exact for integer counts < 2^24
        s.cv = torch.cat([torch.zeros(1, device=dev), D.fv.float().cumsum(0)])
        s.prof = D.seasonal_ref(D.flows, (0, E))                                                    # (288, N, 2), fit on [0, E)
        pt = s.prof[D.key]                                                                          # (T, N, 2) profile at each bin
        s.pcs = torch.cat([torch.zeros(1, D.N, 2, device=dev), pt.cumsum(0)])
        s.smean = (fl[:E].sum(0) / D.fv[:E].float().sum()).clamp(min=1e-3)                          # (N, 2)
        s.j = None if task == "status" else ("departures", "arrivals").index(task)

    def _win(s, o, w):
        """mean flow over bins [o-w, o) per station (B, N, 2) and the matching profile mean."""
        n = (s.cv[o] - s.cv[o - w]).clamp(min=1)[:, None, None]
        return (s.cs[o] - s.cs[o - w]) / n, (s.pcs[o] - s.pcs[o - w]) / w

    def group(s, name, o, h):
        """(B, N, d) float32 features of group `name` for origins o (B,) and horizon h. Causal by construction."""
        assert int(o.min()) >= 4 * WEEK + DAY, "origins too early for weekly anchors"
        D, lg = s.D, torch.log1p
        k = o + h - 1                                                                               # flow target bin
        B, N = len(o), D.N
        if name == "identity":                                                                      # station level (train mean)
            return lg(s.smean)[None].expand(B, N, 2)
        if name == "profile":                                                                       # seasonal profile at target
            return lg(s.prof[D.key[k]])
        if name == "recent":
            return lg(torch.stack([s.fl[o - q] for q in range(1, 9)], -2)).reshape(B, N, 16)
        if name == "multires":
            return lg(torch.cat([s._win(o, w)[0] for w in (4, 12, 24, 96)], -1))
        if name == "anchors":
            assert bool((k - DAY <= o - 1).all())
            wk = sum(s.fl[k - WEEK * q] for q in range(1, 5)) / 4
            return lg(torch.cat([s.fl[k - DAY], s.fl[k - WEEK], wk], -1))
        if name == "deseason":                                                                     # recent level / profile level
            out = []
            for w in (4, 12):
                m, p = s._win(o, w)
                out.append(lg(m) - lg(p))
            return torch.cat(out, -1)
        if name == "deviation":                                                                    # multires deviations
            out = []
            for w in (4, 12, 24, 96):
                m, p = s._win(o, w)
                out.append(torch.sign(m - p) * lg((m - p).abs()))
            return torch.cat(out, -1)
        if name == "inventory":                                                                    # status as of instant o
            st = D.bikes[o], D.docks[o]
            cap = torch.as_tensor(np.maximum(D.cap, 1), device=s.dev, dtype=torch.float32)
            ok = (D.rel[o] & 1) == 0
            b = torch.where(ok & (st[0] >= 0), st[0] / cap, torch.zeros((), device=s.dev))
            d = torch.where(ok & (st[1] >= 0), st[1] / cap, torch.zeros((), device=s.dev))
            c = D.cls[o].long()
            oh = torch.nn.functional.one_hot((c + 1).clamp(0, 3), 4).float()
            return torch.cat([b[..., None], d[..., None], (b[..., None] < 0.05).float(), (d[..., None] < 0.05).float(), oh], -1)
        if name == "netflow":                                                                      # recent net inflow
            out = []
            for w in (4, 12):
                m, _ = s._win(o, w)
                out.append(((m[..., 1] - m[..., 0]) * w)[..., None])
            return torch.sign(torch.cat(out, -1)) * lg(torch.cat(out, -1).abs())
        raise KeyError(name)

    def build(s, groups, o, h):
        return torch.cat([s.group(g, o, h) for g in groups], -1) if groups else torch.zeros(len(o), s.D.N, 0, device=s.dev)


def graph_lag(X, W):
    """X (B, N, d), W (N, N) row-normalised (torch) -> neighbour aggregate (B, N, d)."""
    return torch.einsum("ij,bjd->bid", W, X)


# ------------------------------------------------------------------ GLM
def fit_glm(X, y, w, family, offset=None, station=None, n_st=0, key=None, n_key=0, ridge=1e-3, iters=60):
    """X (R, d) float32, y (R,) counts or int classes, w (R,) bool. Optional fixed effects via station (R,) / key (R,) indices.
    Returns params dict. Standardisation statistics are taken from the fit rows only."""
    dev = X.device
    K = 3 if family == "multinomial" else 1
    w = w.float()
    mu_x = (X * w[:, None]).sum(0) / w.sum().clamp(min=1)
    sd_x = (((X - mu_x) ** 2 * w[:, None]).sum(0) / w.sum().clamp(min=1)).sqrt().clamp(min=1e-4)
    Z = (X - mu_x) / sd_x
    P = dict(beta=torch.zeros(X.shape[1], K, device=dev, requires_grad=True), b0=torch.zeros(K, device=dev, requires_grad=True))
    if n_st:
        P["a"] = torch.zeros(n_st, K, device=dev, requires_grad=True)
    if n_key:
        P["c"] = torch.zeros(n_key, K, device=dev, requires_grad=True)
    if offset is None and family == "poisson":
        P["b0"].data[:] = torch.log(((y * w).sum() / w.sum()).clamp(min=1e-3))
    opt = torch.optim.LBFGS(list(P.values()), lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    nw = w.sum().clamp(min=1)

    def eta_of(Pp, Z_, off, st, ky):
        e = Z_ @ Pp["beta"] + Pp["b0"]
        if off is not None:
            e = e + off
        if "a" in Pp:
            e = e + Pp["a"][st]
        if "c" in Pp:
            e = e + Pp["c"][ky]
        return e

    def closure():
        opt.zero_grad()
        e = eta_of(P, Z, offset, station, key)
        if family == "poisson":
            e = e[:, 0]
            nll = torch.exp(e.clamp(max=20)) - y * e
        else:
            nll = torch.nn.functional.cross_entropy(e, y.clamp(min=0), reduction="none")
        loss = (nll * w).sum() / nw + ridge * sum((v ** 2).sum() for k_, v in P.items() if k_ != "b0")
        loss.backward()
        return loss
    opt.step(closure)
    out = {k_: v.detach() for k_, v in P.items()}
    out.update(mu_x=mu_x, sd_x=sd_x, family=family)
    return out


@torch.no_grad()
def predict_glm(P, X, offset=None, station=None, key=None):
    Z = (X - P["mu_x"]) / P["sd_x"]
    e = Z @ P["beta"] + P["b0"]
    if offset is not None:
        e = e + offset
    if "a" in P:
        e = e + P["a"][station]
    if "c" in P:
        e = e + P["c"][key]
    if P["family"] == "poisson":
        return torch.exp(e[:, 0].clamp(max=20))
    return torch.softmax(e, -1)


# ------------------------------------------------------------------ probe drivers (flows)
def flow_target(D, o, h, j):
    k = o + h - 1
    return D.flows[k, :, j], D.fv[k][:, None].expand(-1, D.N)


def direct_probe(F, groups, h, fit_range, eval_origins, stride=3, station_fe=False, key_fe=False, iters=60, eval_mask=None):
    """Fit y_{t+h} ~ features on origins in fit_range (training window, stride); return eval predictions (n, N) numpy."""
    D, j = F.D, F.j
    a, b = fit_range
    fo = torch.arange(a, b - h, stride, device=F.dev)                                     # targets stay inside [0, E)
    assert int(fo.max()) + h - 1 < F.E, "direct probe target outside the training window"
    X = F.build(groups, fo, h)
    X = X.reshape(-1, X.shape[-1])
    y, m = flow_target(D, fo, h, j)
    st = torch.arange(D.N, device=F.dev).repeat(len(fo))
    ky = D.key[fo + h - 1][:, None].expand(-1, D.N).reshape(-1)
    P = fit_glm(X, y.reshape(-1), m.reshape(-1), "poisson", station=st if station_fe else None, n_st=D.N if station_fe else 0,
                key=ky if key_fe else None, n_key=288 if key_fe else 0, iters=iters)
    eval_origins = np.asarray(eval_origins)
    if eval_mask is None:
        eval_mask = np.broadcast_to((eval_origins + h - 1 < D.T)[:, None], (len(eval_origins), D.N))
    U.eligible_target_indices(eval_origins, [h], "flow", np.asarray(eval_mask)[:, None, :], D.T)
    rows = np.flatnonzero(np.asarray(eval_mask).any(-1))
    out = np.zeros((len(eval_origins), D.N), dtype=np.float32)
    for s in range(0, len(rows), 256):
        ii = rows[s:s + 256]
        eo = torch.as_tensor(eval_origins[ii], device=F.dev)
        Xe = F.build(groups, eo, h).reshape(-1, X.shape[1])
        st_e = torch.arange(D.N, device=F.dev).repeat(len(eo)); ky_e = D.key[eo + h - 1][:, None].expand(-1, D.N).reshape(-1)
        out[ii] = predict_glm(P, Xe, station=st_e, key=ky_e).reshape(len(eo), D.N).cpu().numpy()
    return out, P


def week_split(origins, a):
    return ((np.asarray(origins) - a) // WEEK) % 2


def correction_probe(F, groups, h, hi, k, base, a, stride=1, iters=60, extra=None, family="poisson"):
    """Cross-fitted residual correction of `base` predictions (n, H, N[,3]) on the outer month. extra: optional callable
    (origins tensor) -> (B, N, d) additional features (e.g. graph-lagged, lagged residuals). Returns corrected (n, N[,3])."""
    D = F.D
    o = k["origins"]
    part = week_split(o, a)
    mk = k["masks"]["full"][:, hi]
    U.eligible_target_indices(o, [h], "status" if family == "multinomial" else "flow", mk[:, None, :], D.T)
    usable = mk.any(-1)
    y = k["y"][:, hi]
    out = np.zeros(base[:, hi].shape, np.float32)

    def feats(idx):
        oo = torch.as_tensor(o[idx], device=F.dev)
        X = F.build(groups, oo, h)
        if extra is not None:
            X = torch.cat([X, extra(oo, idx)], -1)
        return X.reshape(-1, X.shape[-1])

    def off(idx):
        b = torch.as_tensor(base[idx, hi], device=F.dev)
        return (torch.log(b.clamp(min=1e-6)).reshape(-1, 1) if family == "poisson"
                else torch.log(b.clamp(min=1e-7)).reshape(-1, 3))
    for p in (0, 1):
        fit = np.flatnonzero((part == p) & usable)[::stride]
        ev = np.flatnonzero((part != p) & usable)
        if not len(fit) or not len(ev):
            # No held-out fit/evaluation population in this partition: use the
            # original prediction, not a fabricated correction.
            out[ev] = base[ev, hi]
            continue
        yy = torch.as_tensor(y[fit].astype(np.int64 if family == "multinomial" else np.float32), device=F.dev).reshape(-1)
        ww = torch.as_tensor(mk[fit], device=F.dev).reshape(-1)
        P = fit_glm(feats(fit), yy, ww, family, offset=off(fit), iters=iters)
        for s in range(0, len(ev), 256):
            idx = ev[s:s + 256]
            pr = predict_glm(P, feats(idx), offset=off(idx))
            out[idx] = pr.reshape(out[idx].shape).cpu().numpy()
    return out


def score_flow(pred, y, mk, unit, nu, base_pred, B=500):
    """Relative MAE and Poisson-deviance gains of pred over base_pred with paired day-block CIs."""
    yy = y.astype(np.float32)
    ae, ab = np.abs(pred - yy), np.abs(base_pred - yy)
    sa, ca = U.day_sums(ae, mk, unit, nu); sb, cb = U.day_sums(ab, mk, unit, nu)
    g, lo, hi = U.paired_rel_gain(sa, ca, sb, cb, B)

    def dev(p):
        p = np.maximum(p, 1e-6)
        return 2 * (np.where(yy > 0, yy * np.log(np.maximum(yy, 1e-12) / p), 0) - (yy - p))
    da, db = dev(pred), dev(base_pred)
    sa, ca = U.day_sums(da, mk, unit, nu); sb, cb = U.day_sums(db, mk, unit, nu)
    gd, lod, hid = U.paired_rel_gain(sa, ca, sb, cb, B)
    return dict(mae=float(ae[mk].mean()), base_mae=float(ab[mk].mean()), rel_mae_gain=g, mae_ci_lo=lo, mae_ci_hi=hi,
                rel_dev_gain=gd, dev_ci_lo=lod, dev_ci_hi=hid)


def score_status(prob, y, mk, unit, nu, base_prob, B=500):
    ok = mk & (y >= 0)
    yc = np.clip(y, 0, 2)
    ll = -np.log(np.clip(np.take_along_axis(prob, yc[..., None], -1)[..., 0], 1e-7, 1))
    lb = -np.log(np.clip(np.take_along_axis(base_prob, yc[..., None], -1)[..., 0], 1e-7, 1))
    sa, ca = U.day_sums(ll, ok, unit, nu); sb, cb = U.day_sums(lb, ok, unit, nu)
    g, lo, hi = U.paired_rel_gain(sa, ca, sb, cb, B)
    return dict(logloss=float(ll[ok].mean()), base_logloss=float(lb[ok].mean()), rel_logloss_gain=g, ci_lo=lo, ci_hi=hi)
