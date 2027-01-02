"""Origin-observable conditions and reliability flags, shared by C45-A, B and D.

Every array is indexed (origin, station) for origins o: it uses status/reliability at instants <= o, flow bins <= o-1, and
station-level statistics fitted on the fold's training rows [0, E) only (quantile thresholds included). Fixed thresholds are
pre-registered constants. Retrospective outage validation is never used here (evaluation populations come from the C0 masks).
"""

import numpy as np
import torch

REL = {"missing": 0, "stale": 1, "closed": 2}
DEV_CUTS = (-0.5, 0.5)                     # recent (1 h) flow relative to profile: below / near / above (pre-registered)
AGE_CUTS = (15.0, 60.0)                    # minutes since last status observation
GAP_BINS = 24                              # flow-history gap window (6 h)
OUTAGE_CAP = 25                            # closure run length counted up to 25 instants (>= 6 h)


def bit(rel, name):
    return ((rel.long() >> REL[name]) & 1).bool()


def fit_origins(E, h, fit_days, stride, dev="cpu"):
    """Training-window origins for a horizon-h flow probe: every target flows[o + h - 1] lies strictly before E."""
    fo = torch.arange(E - fit_days * 96, E - h + 1, stride, device=dev)
    assert len(fo) and int(fo[0]) >= 96 and int(fo.max()) + h - 1 < E, "fit window crosses the evaluated period"
    return fo


class Origin:
    """Per-fold origin-level reliability state (GPU tensors, computed lazily for a batch of origins)."""

    def __init__(s, D, E):
        s.D, s.E = D, E
        s.dev = D.flows.device
        s.fvc = torch.cat([torch.zeros(1, device=s.dev), (~D.fv).float().cumsum(0)])

    def flags(s, o):
        D = s.D
        rel = D.rel[o]
        closed, stale, missing = bit(rel, "closed"), bit(rel, "stale"), bit(rel, "missing")
        run = torch.zeros_like(closed, dtype=torch.int16)
        alive = closed.clone()
        for q in range(OUTAGE_CAP):
            if q:
                alive &= bit(D.rel[(o - q).clamp(min=0)], "closed")
            run += alive.to(torch.int16)
        gap = ((s.fvc[o] - s.fvc[o - GAP_BINS]) > 0)[:, None].expand_as(closed)
        age = D.age[o].float()
        return dict(closed=closed, stale=stale, missing=missing, run=run, gap=gap, age=age)


def station_stats(D, E, j=None):
    """Training-window station statistics: activity (mean flow of channel j, or total), zero share, capacity."""
    fl = D.flows[:E] * D.fv[:E, None, None].float()
    x = fl.sum(-1) if j is None else fl[..., j]
    n = D.fv[:E].float().sum().clamp(min=1)
    act = (x.sum(0) / n).cpu().numpy()
    zero = (((x == 0) & D.fv[:E, None]).float().sum(0) / n).cpu().numpy()
    return act, zero, np.asarray(D.cap, float)


def qcodes(x, ref, q):
    """Codes 0..len(q) using quantile thresholds taken from `ref` (training data)."""
    cuts = np.quantile(ref, q)
    return np.searchsorted(cuts, x, side="right").astype(np.int8), cuts


def recent_stats(F, o, j=None, w_dev=4, w_vol=16):
    """Recent deviation from the training profile (relative, last hour) and volatility (std of the last 4 h relative to the
    profile level) for origins o. Uses flow bins <= o-1 only. j None = total of both channels."""
    m, p = F._win(o, w_dev)
    if j is None:
        m, p = m.sum(-1), p.sum(-1)
    else:
        m, p = m[..., j], p[..., j]
    dev = (m - p) / (p + 0.25)
    x = torch.stack([F.fl[o - q] for q in range(1, w_vol + 1)], 0)            # (w, B, N, 2)
    x = x.sum(-1) if j is None else x[..., j]
    vol = x.std(0) / (p + 0.25)
    return dev, vol


def condition_codes(ctx, fold, task, origins, F, chunk=512):
    """(n, N) int8 codes per condition for the given origins (numpy). Thresholds from training rows [0, E)."""
    D = ctx.D
    E = ctx.R.folds[fold]["train"][1]
    j = None if task == "status" else ("departures", "arrivals").index(task)
    act, zero, cap = station_stats(D, E, j)
    N = D.N
    act_q, _ = qcodes(act, act, [0.2, 0.4, 0.6, 0.8])
    cap_t, _ = qcodes(cap, cap, [1 / 3, 2 / 3])
    zero_t, _ = qcodes(zero, zero, [1 / 3, 2 / 3])
    # volatility thresholds from a training-window sample of origins
    ref_o = torch.arange(E - 28 * 96, E, 7, device=F.dev)
    _, vref = recent_stats(F, ref_o, j)
    vcut = np.quantile(vref.flatten().cpu().numpy(), [1 / 3, 2 / 3])
    O = Origin(D, E)
    n = len(origins)
    out = {k: np.zeros((n, N), np.int8) for k in ("recent_dev", "volatility_t", "age_bin", "avail", "disruption")}
    for s in range(0, n, chunk):
        o = torch.as_tensor(np.asarray(origins[s:s + chunk]), device=F.dev)
        dv, vl = recent_stats(F, o, j)
        fl = O.flags(o)
        out["recent_dev"][s:s + chunk] = np.searchsorted(np.asarray(DEV_CUTS), dv.cpu().numpy(), side="right")
        out["volatility_t"][s:s + chunk] = np.searchsorted(vcut, vl.cpu().numpy(), side="right")
        age = fl["age"].cpu().numpy()
        out["age_bin"][s:s + chunk] = np.where(age < 0, 3, np.searchsorted(np.asarray(AGE_CUTS), age, side="right"))
        out["avail"][s:s + chunk] = (fl["gap"] | fl["missing"] | fl["stale"]).cpu().numpy().astype(np.int8)
        out["disruption"][s:s + chunk] = fl["closed"].cpu().numpy().astype(np.int8)
    o = np.asarray(origins)
    out["tod_block"] = np.broadcast_to((D.np_hour[o] // 4)[:, None], (n, N)).astype(np.int8)
    out["daytype"] = np.broadcast_to(D.np_daytype[o][:, None], (n, N)).astype(np.int8)
    out["activity_q"] = np.broadcast_to(act_q[None], (n, N))
    out["capacity_t"] = np.broadcast_to(cap_t[None], (n, N))
    out["zero_t"] = np.broadcast_to(zero_t[None], (n, N))
    levels = dict(recent_dev=3, volatility_t=3, age_bin=4, avail=2, disruption=2, tod_block=6, daytype=3, activity_q=5,
                  capacity_t=3, zero_t=3)
    return out, levels
