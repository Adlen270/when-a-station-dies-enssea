"""UM-C1-E Disruption intelligence (central question). Input-visible reported-closure episodes; matched-placebo
difference-in-differences event studies for neighbouring stations; reliability mechanisms. Training only.
Confirmed outage tiers are used only as an outcome-conditioned sensitivity population. No causal claim."""

import numpy as np
import pandas as pd
import torch

from .common import (DAY, PERIODS, REL, SEED, Timer, ci_of, cluster_boot, cluster_boot_samples, finding, jdump, to_np)

EXP = "UM-C1-E"
PRE, POST = 32, 96                    # 8 h before, 24 h after the anchor (15-min steps)
OFFS = np.arange(-PRE, POST)
PLACEBO_K = (-4, -3, -2, -1, 1, 2, 3, 4)   # same local weekday/slot, +-1..4 weeks
RINGS = np.array([0, 0.25, 0.5, 1.0, 2.0])
DUR_CLASSES = ((1, 4, "flicker <1h"), (4, 16, "1-4h"), (16, 96, "4-24h"), (96, 10 ** 9, ">=24h"))

PREREG = dict(
    experiment_id=EXP, question="What changes around reported station closures, unreliable observations and reopenings?",
    hypotheses={"H-E1": "during a reported closure, nearby stations' flows rise relative to matched normal periods",
                "H-E2": "OD-coupled neighbours respond differently from geographic neighbours",
                "H-E3": "responses depend on duration, distance, activity and time of day (decay with distance)",
                "H-E4": "stale observations, feed problems and reported closures are different mechanisms (own-trip O/E differs)"},
    variables="reliability bits at instant t (input-visible), 15-min flows, discovery seasonal reference, distances, training OD",
    population="reported-closure episodes >= 2 h fully inside training with a clean 24 h pre-period and operational 2 h pre-period; "
               "neighbours: geo = 5 nearest within 1 km (pre-registered), OD = top-5 by symmetric training OD, rings to 2 km",
    measurements="difference-in-differences: neighbour residual flow minus the mean of up to 8 same-slot placebo windows (+-1..4 weeks) "
                 "with no closure at the closed station; relative effect = sum DiD / sum expected flow during the closure (<= 24 h)",
    controls="matched placebo periods; placebo event times (+3 days, no closure); far (3-8 km) activity-decile-matched stations "
             "at the same event times; pre-event trend; overlapping-closure exclusion",
    minimum_effects={"H-E1": "relative neighbour effect >= 2% with cluster-bootstrap CI excluding 0, pre-trend CI including 0, same sign in "
                             "discovery and confirmation, placebo-time CI including 0",
                     "H-E2": "OD minus geo relative effect CI excludes 0 (joint bootstrap)",
                     "H-E3": "effect at <= 0.5 km minus effect at 1-2 km CI excludes 0",
                     "H-E4": "own-station trip O/E during reported closure and during stale-only periods differ with non-overlapping CIs"},
    uncertainty="cluster bootstrap over closed stations (1,000 resamples)",
    acceptance="candidate only when all listed criteria hold; otherwise inconclusive or rejected; confirmed tiers never decide status",
    budget="< 8 min L4")


def _runs(mask):
    """Runs of True along time for each station: returns (station, start, end) with end exclusive; censored runs dropped."""
    T, N = mask.shape
    m = mask.to(torch.int8)
    pad = torch.zeros(1, N, dtype=torch.int8, device=mask.device)
    dif = torch.cat([pad, m, pad]).diff(dim=0)
    st = torch.nonzero(dif == 1); en = torch.nonzero(dif == -1)
    o1 = torch.argsort(st[:, 1] * (T + 2) + st[:, 0]); o2 = torch.argsort(en[:, 1] * (T + 2) + en[:, 0])
    st, en = st[o1], en[o2]
    n, s, e = to_np(st[:, 1]), to_np(st[:, 0]), to_np(en[:, 0])
    keep = (s > 0) & (e < T)
    return n[keep], s[keep], e[keep]


class _Win:
    """Window gathers on device with closure checks via cumulative counts."""

    def __init__(self, d, Y, mu_tot, closed):
        self.d, self.Y, self.mu, self.T = d, Y, mu_tot, d.T
        self.Cc = torch.cat([torch.zeros(1, d.N, dtype=torch.int32, device=d.device), closed.int().cumsum(0, dtype=torch.int32)])

    def closed_in(self, t0, t1, n):
        t0 = t0.clamp(0, self.T); t1 = t1.clamp(0, self.T)
        return (self.Cc[t1, n] - self.Cc[t0, n]) > 0

    def did(self, anchor, ev_station, j, offs, own=False, chunk=8192):
        """anchor, ev_station, j: (P,) long tensors. Returns DiD (P, W, 3), expected flow (P, W, 3), valid (P,)."""
        dev = self.d.device
        offs_t = torch.as_tensor(offs, device=dev)
        lo, hi = int(offs.min()), int(offs.max()) + 1
        outD, outM, outV = [], [], []
        for s in range(0, len(anchor), chunk):
            t, n, jj = anchor[s:s + chunk], ev_station[s:s + chunk], j[s:s + chunk]
            idx = t[:, None] + offs_t[None]
            ok = (t + lo >= 0) & (t + hi <= self.T)
            idx = idx.clamp(0, self.T - 1)
            if not own:
                ok &= ~self.closed_in(t + lo, t + hi, jj)
            y = self.Y[idx, jj[:, None]]
            pl_sum = torch.zeros_like(y); pl_n = torch.zeros(len(t), device=dev)
            for k in PLACEBO_K:
                tp = t + k * 7 * DAY
                okp = (tp + lo >= 0) & (tp + hi <= self.T)
                okp &= ~self.closed_in(tp + lo - DAY, tp + hi, n) & ~self.closed_in(tp + lo, tp + hi, jj)
                ip = (tp[:, None] + offs_t[None]).clamp(0, self.T - 1)
                pl_sum += self.Y[ip, jj[:, None]] * okp[:, None, None]
                pl_n += okp
            ok &= pl_n >= 2
            outD.append(y - pl_sum / pl_n.clamp(min=1)[:, None, None])
            outM.append(self.mu[idx, jj[:, None]])
            outV.append(ok)
        return torch.cat(outD), torch.cat(outM), torch.cat(outV)


def _summ(Dd, Mm, V, clus, dur, mask=None, ch=2):
    """Per-pair window sums -> cluster-level sums. Returns dict of (sums, mu-sums) per window for channel ch."""
    m = V if mask is None else (V & mask)
    W = Dd.shape[1]
    e = torch.arange(W, device=Dd.device) - PRE
    during = (e[None] >= 0) & (e[None] < torch.as_tensor(np.minimum(dur, POST), device=Dd.device)[:, None])
    wins = {"pre": (e[None] < 0).expand(len(dur), -1), "early_2h": ((e >= 0) & (e < 8))[None].expand(len(dur), -1), "during": during}
    K = int(clus.max()) + 1 if len(clus) else 1
    ct = torch.as_tensor(clus, device=Dd.device)
    out = {}
    for nm, wm in wins.items():
        x = (Dd[..., ch] * wm).sum(1) * m; mu = (Mm[..., ch] * wm).sum(1) * m
        out[nm] = (to_np(torch.zeros(K, device=Dd.device, dtype=torch.float64).index_add_(0, ct, x.double())),
                   to_np(torch.zeros(K, device=Dd.device, dtype=torch.float64).index_add_(0, ct, mu.double())))
    out["n_pairs"] = int(m.sum())
    return out


def _rel(s):
    """Relative effects (sum DiD / sum expected) with cluster-bootstrap CI for each window."""
    r = {"n_pairs": s["n_pairs"]}
    for nm in ("pre", "early_2h", "during"):
        a, b = s[nm]
        keep = b > 0
        if keep.sum() < 5:
            r[nm] = [None, None, None]; continue
        est, lo, hi = cluster_boot(a[keep][:, None], b[keep][:, None])
        r[nm] = [float(est[0]), float(lo[0]), float(hi[0])]
    return r


def _curve(Dd, V, clus, ch=2, during_dur=None):
    """Event-time mean DiD per step with cluster-bootstrap CI (optionally only steps while still closed)."""
    W = Dd.shape[1]
    e = torch.arange(W, device=Dd.device) - PRE
    w = V[:, None].float().expand(-1, W).clone()
    if during_dur is not None:
        dd = torch.as_tensor(during_dur, device=Dd.device)[:, None]
        w = w * ((e[None] < 0) | (e[None] < dd)).float()
    K = int(clus.max()) + 1
    ct = torch.as_tensor(clus, device=Dd.device)
    S = torch.zeros(K, W, device=Dd.device, dtype=torch.float64).index_add_(0, ct, (Dd[..., ch] * w).double())
    C = torch.zeros(K, W, device=Dd.device, dtype=torch.float64).index_add_(0, ct, w.double())
    keep = to_np(C.sum(1)) > 0
    return cluster_boot(to_np(S)[keep], to_np(C)[keep], B=500)


def run(ctx):
    d, dev, log, tm = ctx.d, ctx.device, ctx.log, Timer()
    out = ctx.expdir(EXP)
    rng = np.random.default_rng(SEED)
    N, T = d.N, d.T
    mu, z = d.ref_D()
    Y = torch.cat([z, z.sum(-1, keepdim=True)], -1)                       # residual dep, arr, total
    mu3 = torch.cat([mu, mu.sum(-1, keepdim=True)], -1)[d.key]           # expected dep, arr, total (T, N, 3)
    tot = d.flows.sum(-1)
    closed = d.bit("reported_closed")
    stale_only = d.bit("stale") & ~closed & ~d.bit("reported_partial")
    res = {"n_stations": N}

    # 1) episodes and durations
    n_c, s_c, e_c = _runs(closed)
    dur = e_c - s_c
    n_s, s_s, e_s = _runs(stale_only)
    dur_s = e_s - s_s
    res["reported_closure_episodes"] = dict(total=int(len(dur)), by_class={lab: int(((dur >= a) & (dur < b)).sum()) for a, b, lab in DUR_CLASSES},
                                            stations_with_any=int(len(np.unique(n_c))), median_steps=float(np.median(dur)) if len(dur) else None,
                                            closed_station_hours=float(closed.sum().item() / 4))
    res["stale_only_episodes"] = dict(total=int(len(dur_s)), median_steps=float(np.median(dur_s)) if len(dur_s) else None,
                                      ge_2h=int((dur_s >= 8).sum()))
    np.savez_compressed(out / "episodes.npz", n=n_c, s=s_c, e=e_c, n_stale=n_s, s_stale=s_s, e_stale=e_s,
                        closed_hours=to_np(closed.sum(0)) / 4, lat=d.lat, lon=d.lon, activity=d.activity)

    # 2) own-station observed/expected trips by reliability condition, discovery and confirmation; cluster = station
    cls_map = torch.zeros(T + 1, N, dtype=torch.int16, device=dev)
    for ci, (a_, b_, lab) in enumerate(DUR_CLASSES):
        sel = (dur >= a_) & (dur < b_)
        if sel.any():
            nn_ = torch.as_tensor(n_c[sel], device=dev)
            cls_map.index_put_((torch.as_tensor(s_c[sel], device=dev), nn_), torch.full((int(sel.sum()),), ci + 1, dtype=torch.int16, device=dev), accumulate=True)
            cls_map.index_put_((torch.as_tensor(e_c[sel], device=dev), nn_), torch.full((int(sel.sum()),), -(ci + 1), dtype=torch.int16, device=dev), accumulate=True)
    cls_cell = cls_map.cumsum(0)[:T]
    fvm = d.flow_mask()
    conds = {"operational": d.op_mask(), "reported_closed": closed, "stale_only": stale_only, "missing": d.bit("missing"),
             "reported_partial": d.bit("reported_partial"), "zero_capacity": d.bit("zero_capacity"),
             "feed_inconsistent": d.bit("feed_inconsistent"), "network_gap": d.bit("network_gap"), "unknown_state": d.bit("unknown_state")}
    for ci, (_, _, lab) in enumerate(DUR_CLASSES):
        conds[f"closed {lab}"] = closed & (cls_cell == ci + 1)
    oe = {}
    expt = mu3[..., 2]
    for per, (a, b) in PERIODS.items():
        oe[per] = {}
        for nm, cm in conds.items():
            c = (cm & fvm)[a:b]
            O = (tot[a:b] * c).sum(0); E = (expt[a:b] * c).sum(0)
            nz = ((tot[a:b] > 0) & c).sum(0).float(); pz = ((1 - torch.exp(-expt[a:b])) * c).sum(0)
            keep = to_np(E) > 0
            if keep.sum() < 3:
                oe[per][nm] = None; continue
            est, lo, hi = cluster_boot(to_np(O)[keep][:, None], to_np(E)[keep][:, None])
            oe[per][nm] = dict(cells=int(c.sum()), stations=int(keep.sum()), obs_over_exp=[float(est[0]), float(lo[0]), float(hi[0])],
                               share_cells_with_trips=float(nz.sum() / c.sum().clamp(min=1)), expected_share_with_trips=float(pz.sum() / c.sum().clamp(min=1)))
    res["own_trips_obs_over_expected"] = oe
    log(f"  E: episodes and O/E {tm()} s")

    # 3) reliability bit co-occurrence (training cells)
    names = list(REL)
    bits = [d.bit(b_) for b_ in names]
    cnt = np.array([float(b_.sum()) for b_ in bits])
    co = np.array([[float((bi & bj).sum()) for bj in bits] for bi in bits])
    trips_pos = (tot > 0) & fvm
    res["reliability_cooccurrence"] = dict(bits=names, cell_counts=cnt, cond_prob_j_given_i=co / np.maximum(cnt[:, None], 1),
                                           jaccard=co / np.maximum(cnt[:, None] + cnt[None] - co, 1),
                                           share_with_trips={b_: float((bits[i] & trips_pos).sum() / max(cnt[i], 1)) for i, b_ in enumerate(names)})
    del bits

    # 4) event study around reported-closure starts
    Cc = torch.cat([torch.zeros(1, N, dtype=torch.int32, device=dev), closed.int().cumsum(0, dtype=torch.int32)])
    op = d.op_mask()
    Co = torch.cat([torch.zeros(1, N, dtype=torch.int32, device=dev), op.int().cumsum(0, dtype=torch.int32)])
    st_t, n_t = torch.as_tensor(s_c, device=dev), torch.as_tensor(n_c, device=dev)
    if len(st_t):
        s_cl, s_m, s_8 = st_t.clamp(max=T), (st_t - DAY).clamp(min=0), (st_t - 8).clamp(min=0)
        pre_clean = (st_t >= DAY) & (st_t + POST <= T) & ((Cc[s_cl, n_t] - Cc[s_m, n_t]) == 0) & ((Co[s_cl, n_t] - Co[s_8, n_t]) == 8)
    else:
        pre_clean = torch.zeros(0, dtype=torch.bool, device=dev)
    elig = to_np(pre_clean) & (dur >= 8)
    ev_n, ev_s, ev_d = n_c[elig], s_c[elig], dur[elig]
    E_ = len(ev_n)
    res["event_study_eligible_events"] = int(E_)
    if E_ < 10:
        res["findings"] = [finding("D-E0", "Too few eligible closure events", f"{E_} events", "", "", "", "inconclusive")]
        jdump(res, out / "result.json"); return res
    order = np.argsort(d.dist, 1)
    geo = [[j for j in order[i, 1:6] if d.dist[i, j] <= 1.0] for i in range(N)]
    odsym = d.od + d.od.T
    odn = [[j for j in np.argsort(-odsym[i])[:5] if odsym[i, j] > 0] for i in range(N)]
    ring_nb = [np.where((d.dist[i] > 0) & (d.dist[i] <= RINGS[-1]))[0] for i in range(N)]
    win = _Win(d, Y, mu3, closed)

    # pairs: own, geo, od, rings (cap 12 per ring per event, seeded), far matched controls
    act_dec = pd.qcut(d.activity, 10, labels=False, duplicates="drop")
    P = {"ev": [], "j": [], "kind": [], "ring": []}
    def add(e, j, kind, ring=-1):
        P["ev"].append(e); P["j"].append(j); P["kind"].append(kind); P["ring"].append(ring)
    KINDS = {"own": 0, "geo": 1, "od": 2, "ring": 3, "far_ctrl": 4}
    for e in range(E_):
        n = ev_n[e]
        add(e, n, 0)
        for j in geo[n]:
            add(e, j, 1)
            cand = np.where((act_dec == act_dec[j]) & (d.dist[n] >= 3) & (d.dist[n] <= 8))[0]
            if len(cand):
                add(e, int(rng.choice(cand)), 4)
        for j in odn[n]:
            add(e, j, 2)
        rn = ring_nb[n]
        rb = np.digitize(d.dist[n, rn], RINGS) - 1
        for r_ in range(len(RINGS) - 1):
            cj = rn[rb == r_]
            if len(cj) > 12:
                cj = rng.choice(cj, 12, replace=False)
            for j in cj:
                add(e, int(j), 3, r_)
    for k_ in P:
        P[k_] = np.array(P[k_])
    pe = torch.as_tensor(P["ev"], device=dev)
    anchor = torch.as_tensor(ev_s, device=dev)[pe]; evst = torch.as_tensor(ev_n, device=dev)[pe]
    jt = torch.as_tensor(P["j"], device=dev)
    own = P["kind"] == 0
    Dd = torch.zeros(len(pe), len(OFFS), 3, device=dev); Mm = torch.zeros_like(Dd); V = torch.zeros(len(pe), dtype=torch.bool, device=dev)
    for flag in (True, False):
        sel = np.where(own == flag)[0]
        if len(sel):
            st_ = torch.as_tensor(sel, device=dev)
            a_, b_, c_ = win.did(anchor[st_], evst[st_], jt[st_], OFFS, own=flag)
            Dd[st_], Mm[st_], V[st_] = a_, b_, c_
    clus_map = {s_: i for i, s_ in enumerate(np.unique(ev_n))}
    clus = np.array([clus_map[ev_n[e]] for e in P["ev"]])
    pdur = ev_d[P["ev"]]
    kind_t = torch.as_tensor(P["kind"], device=dev)
    log(f"  E: event windows {tm()} s ({len(pe)} pairs, {E_} events)")

    # covariates for strata
    ev_period = np.where(ev_s < PERIODS["discovery"][1], "discovery", "confirmation")[P["ev"]]
    ev_hour = d.np_hour[ev_s][P["ev"]]
    ev_act = pd.qcut(d.activity, 3, labels=["low", "mid", "high"]).astype(str)[ev_n][P["ev"]]
    near1 = [np.where((d.dist[i] > 0) & (d.dist[i] <= 1.0))[0] for i in range(N)]
    overl = np.zeros(E_, bool)
    for e in range(E_):
        nb_ = near1[ev_n[e]]
        if len(nb_):
            a0, a1 = max(ev_s[e] - PRE, 0), min(ev_s[e] + POST, T)
            overl[e] = bool(((Cc[a1, torch.as_tensor(nb_, device=dev)] - Cc[a0, torch.as_tensor(nb_, device=dev)]) > 0).any())
    p_overl = overl[P["ev"]]
    mk = lambda arr: torch.as_tensor(arr, device=dev)
    def rel_for(kind, extra=None, ch=2):
        m = kind_t == KINDS[kind]
        if extra is not None:
            m &= mk(extra)
        return _rel(_summ(Dd, Mm, V, clus, pdur, m, ch))
    es = {}
    for kind in KINDS:
        es[kind] = {c_: rel_for(kind, ch=ci) for ci, c_ in enumerate(("departures", "arrivals", "total"))}
    strata = {}
    for kind in ("geo", "od"):
        strata[kind] = {
            "duration": {lab: rel_for(kind, (pdur >= a_) & (pdur < b_)) for a_, b_, lab in DUR_CLASSES[1:]},
            "period": {p_: rel_for(kind, ev_period == p_) for p_ in PERIODS},
            "closed_station_activity": {a_: rel_for(kind, ev_act == a_) for a_ in ("low", "mid", "high")},
            "start_time": {"day 07-19": rel_for(kind, (ev_hour >= 7) & (ev_hour < 19)), "night": rel_for(kind, (ev_hour < 7) | (ev_hour >= 19))},
            "no_overlapping_closure_within_1km": rel_for(kind, ~p_overl)}
    rings = {f"{RINGS[r_]}-{RINGS[r_ + 1]} km": rel_for("ring", P["ring"] == r_) for r_ in range(len(RINGS) - 1)}
    # joint-bootstrap contrasts: OD vs geo; near (<=0.5 km) vs 1-2 km; geo vs far control
    def joint(maskA, maskB, ch=2):
        sa = _summ(Dd, Mm, V, clus, pdur, mk(maskA), ch)["during"]; sb = _summ(Dd, Mm, V, clus, pdur, mk(maskB), ch)["during"]
        est, reps = cluster_boot_samples(np.column_stack([sa[0], sb[0]]), np.column_stack([sa[1], sb[1]]))
        dlt = reps[:, 0] - reps[:, 1]
        return dict(a=float(est[0]), b=float(est[1]), diff=float(est[0] - est[1]), ci=ci_of(dlt))
    kinds = P["kind"]
    contrasts = {"od_minus_geo": joint(kinds == 2, kinds == 1),
                 "near_le_0.5km_minus_1_2km": joint((kinds == 3) & (P["ring"] <= 1), (kinds == 3) & (P["ring"] == 3)),
                 "geo_minus_far_control": joint(kinds == 1, kinds == 4)}
    es_cur = {}
    for kind in ("own", "geo", "od", "far_ctrl"):
        m = (kind_t == KINDS[kind]) & V
        sel = to_np(m)
        if sel.sum() >= 10:
            est, lo, hi = _curve(Dd[mk(sel)], V[mk(sel)], clus[sel], 2, during_dur=pdur[sel])
            es_cur[kind] = np.stack([est, lo, hi])
    log(f"  E: event study summaries {tm()} s")

    # 5) placebo event times (+3 days, same slot, closed station not closed): identical pipeline, geo neighbours
    fake = ev_s + 3 * DAY
    okf = (fake + POST <= T)
    okf &= np.array([not bool(win.closed_in(torch.tensor([int(f) - DAY], device=dev), torch.tensor([int(f) + POST], device=dev),
                                            torch.tensor([int(n)], device=dev))[0]) if o else False for f, n, o in zip(fake, ev_n, okf)])
    gp = [(e, j) for e in np.where(okf)[0] for j in geo[ev_n[e]]]
    if len(gp) >= 10:
        ge = np.array([a_ for a_, _ in gp]); gj = np.array([b_ for _, b_ in gp])
        a_, b_, c_ = win.did(torch.as_tensor(fake[ge], device=dev), torch.as_tensor(ev_n[ge], device=dev), torch.as_tensor(gj, device=dev), OFFS)
        res["placebo_event_time_geo"] = _rel(_summ(a_, b_, c_, np.array([clus_map[ev_n[e]] for e in ge]), ev_d[ge]))
    else:
        res["placebo_event_time_geo"] = None

    # 6) reopening-aligned own and geo trajectories
    ro = np.arange(-16, 32)
    re_t = torch.as_tensor(ev_s + ev_d, device=dev)
    sel_g = np.where(kinds == 1)[0]; sel_o = np.where(kinds == 0)[0]
    reo = {}
    for nm, sel in (("own", sel_o), ("geo", sel_g)):
        st_ = torch.as_tensor(sel, device=dev)
        a_, b_, c_ = win.did(re_t[pe[st_]], evst[st_], jt[st_], ro, own=(nm == "own"))
        W = len(ro)
        ct = torch.as_tensor(clus[sel], device=dev); K = int(clus.max()) + 1
        S_ = torch.zeros(K, W, device=dev, dtype=torch.float64).index_add_(0, ct, (a_[..., 2] * c_[:, None]).double())
        C_ = torch.zeros(K, W, device=dev, dtype=torch.float64).index_add_(0, ct, c_[:, None].double().expand(-1, W))
        kp = to_np(C_.sum(1)) > 0
        reo[nm] = np.stack(cluster_boot(to_np(S_)[kp], to_np(C_)[kp], B=500))
    # 7) stale-only onsets (>= 2 h), own trajectory: do trips continue?
    elig_s = (dur_s >= 8) & (s_s >= PRE) & (s_s + POST <= T)
    if elig_s.sum() >= 10:
        a_, b_, c_ = win.did(torch.as_tensor(s_s[elig_s], device=dev), torch.as_tensor(n_s[elig_s], device=dev),
                             torch.as_tensor(n_s[elig_s], device=dev), OFFS, own=True)
        cl_s = np.unique(n_s[elig_s], return_inverse=True)[1]
        res["stale_onset_own"] = _rel(_summ(a_, b_, c_, cl_s, dur_s[elig_s]))
        est, lo, hi = _curve(a_, c_, cl_s, 2, during_dur=dur_s[elig_s])
        es_cur["stale_own"] = np.stack([est, lo, hi])
    else:
        res["stale_onset_own"] = None

    # 8) confirmed outage tier (outcome-conditioned sensitivity only)
    iv = pd.read_csv(d.cache / "retro/outage_intervals.csv")
    iv = iv[(iv.tier == "confirmed") & (iv.start_idx >= PRE) & (iv.start_idx + POST <= T)]
    pos = np.searchsorted(d.st, iv.node_index.values)
    inn = (pos < N) & (d.st[np.minimum(pos, N - 1)] == iv.node_index.values)
    iv, pos = iv[inn], pos[inn]
    gp = [(int(np.ceil(s0)), int(n0), j, int(np.ceil(e0 - s0))) for s0, e0, n0 in zip(iv.start_idx, iv.end_idx, pos) for j in geo[n0]]
    if len(gp) >= 10:
        a_, b_, c_ = win.did(torch.as_tensor([g[0] for g in gp], device=dev), torch.as_tensor([g[1] for g in gp], device=dev),
                             torch.as_tensor([g[2] for g in gp], device=dev), OFFS)
        res["confirmed_tier_geo_sensitivity"] = dict(n_intervals=int(len(iv)), **_rel(_summ(a_, b_, c_, np.unique([g[1] for g in gp], return_inverse=True)[1],
                                                                                           np.array([g[3] for g in gp]))))
    else:
        res["confirmed_tier_geo_sensitivity"] = dict(n_intervals=int(len(iv)), note="fewer than 10 neighbour pairs")

    # documented example event map: eligible >= 4 h discovery episode at the station with most geo neighbours (earliest)
    ng = np.array([len(geo[n]) for n in ev_n])
    cand = np.where((ev_d >= 16) & (ev_s < PERIODS["discovery"][1]))[0]
    ex = None
    if len(cand):
        ex = int(cand[np.lexsort((ev_s[cand], -ng[cand]))][0])
        msk = (P["ev"] == ex) & (kinds == 3)
        dd_ = to_np(Dd[mk(msk)][:, PRE:PRE + min(int(ev_d[ex]), POST), 2].sum(1))
        np.savez_compressed(out / "example_event.npz", station=ev_n[ex], start=ev_s[ex], dur=ev_d[ex], nbrs=P["j"][msk], did=dd_,
                            valid=to_np(V[mk(msk)]))
    res.update(event_study=es, strata=strata, rings=rings, contrasts=contrasts,
               example_event=None if ex is None else dict(node_index=int(d.st[ev_n[ex]]), start_utc=str(pd.Timestamp("2024-11-01", tz="UTC") + pd.Timedelta(minutes=15 * int(ev_s[ex]))),
                                                          duration_steps=int(ev_d[ex]), criterion="eligible >=4 h discovery episode; most geo neighbours <=1 km; earliest"),
               pair_counts={k_: int((kinds == v_).sum()) for k_, v_ in KINDS.items()})
    np.savez_compressed(out / "event_curves.npz", offs=OFFS, reopen_offs=ro, **{f"curve_{k_}": v_ for k_, v_ in es_cur.items()},
                        **{f"reopen_{k_}": v_ for k_, v_ in reo.items()})
    res["findings"] = findings(res)
    res["elapsed_s"] = tm()
    jdump(res, out / "result.json")
    return res


def findings(r):
    F = []
    g = r["event_study"]["geo"]["total"]
    ok = lambda x: x is not None and x[0] is not None
    sgn = lambda x: 0 if not ok(x) else (1 if x[1] > 0 else -1 if x[2] < 0 else 0)
    pre_ok = ok(g["pre"]) and g["pre"][1] <= 0 <= g["pre"][2]
    per = r["strata"]["geo"]["period"]
    same = ok(per["discovery"]["during"]) and ok(per["confirmation"]["during"]) and np.sign(per["discovery"]["during"][0]) == np.sign(per["confirmation"]["during"][0])
    plc = r.get("placebo_event_time_geo")
    plc_ok = plc is not None and ok(plc["during"]) and plc["during"][1] <= 0 <= plc["during"][2]
    dur_ = g["during"]
    big = ok(dur_) and abs(dur_[0]) >= 0.02 and sgn(dur_) != 0
    status = "candidate" if big and pre_ok and same and plc_ok else ("inconclusive" if ok(dur_) and sgn(dur_) != 0 else "rejected")
    fc = r["contrasts"]["geo_minus_far_control"]
    F.append(finding("D-E1", "Neighbour flow change during reported closures",
                     f"geo neighbours (<=1 km, 5-NN): relative DiD during closure {dur_}; pre-period {g['pre']}; discovery {per['discovery']['during']}, "
                     f"confirmation {per['confirmation']['during']}; placebo event times {None if plc is None else plc['during']}; geo minus far control "
                     f"{fc['diff']:.4f} {fc['ci']}; eligible events {r['event_study_eligible_events']}",
                     f"{dur_[0] if ok(dur_) else None}", "cluster bootstrap over closed stations", f"same sign D/C: {same}", status,
                     confounding="closures may coincide with events, weather or rebalancing; reported closure != physical closure",
                     intervention="disruption-aware message passing (re-weight edges of closed stations)",
                     smallest_test="C5 event-level paired evaluation with/without closure-aware edges", priority="high", cost="medium",
                     hypothesis="H-E1"))
    c = r["contrasts"]["od_minus_geo"]
    F.append(finding("D-E2", "OD-coupled versus geographic neighbour response",
                     f"OD {c['a']:.4f} vs geo {c['b']:.4f}; difference {c['diff']:.4f} {c['ci']}", f"{c['diff']:.4f}", "joint cluster bootstrap",
                     "pooled", "candidate" if c["ci"][0] > 0 or c["ci"][1] < 0 else "inconclusive",
                     confounding="OD neighbours are farther on average", intervention="OD-weighted disruption propagation",
                     smallest_test="C5 compare geo vs OD neighbourhoods for disruption edges", priority="high", cost="low", hypothesis="H-E2"))
    c = r["contrasts"]["near_le_0.5km_minus_1_2km"]
    F.append(finding("D-E3", "Spatial decay of disruption-associated change",
                     f"rings (during) {str({k: v['during'] for k, v in r['rings'].items()})}"
                     + f"; near minus 1-2 km {c['diff']:.4f} {c['ci']}",
                     f"{c['diff']:.4f}", "joint cluster bootstrap", "pooled", "candidate" if c["ci"][0] > 0 or c["ci"][1] < 0 else "inconclusive",
                     confounding="ring samples capped at 12 stations per ring per event", intervention="distance-decayed disruption kernel",
                     smallest_test="C5 receptive-field ablation for closure edges", priority="medium", cost="low", hypothesis="H-E3"))
    oe = r["own_trips_obs_over_expected"]["discovery"]
    cl, st = oe.get("reported_closed"), oe.get("stale_only")
    if cl and st:
        sep = cl["obs_over_exp"][2] < st["obs_over_exp"][1] or st["obs_over_exp"][2] < cl["obs_over_exp"][1]
        F.append(finding("D-E4", "Reported closures, stale feeds and other flags are different mechanisms",
                         f"own trips O/E (discovery): reported_closed {cl['obs_over_exp']}, stale_only {st['obs_over_exp']}, operational "
                         f"{oe['operational']['obs_over_exp']}; by closure class " + str({k: (v['obs_over_exp'] if v else None) for k, v in oe.items() if k.startswith('closed ')}),
                         f"closed {cl['obs_over_exp'][0]:.3f} vs stale {st['obs_over_exp'][0]:.3f}", "cluster bootstrap over stations",
                         "confirmation in result.json", "candidate" if sep else "inconclusive",
                         confounding="expected flow from a discovery reference fitted on all valid steps",
                         intervention="separate reliability channels (closure vs staleness) rather than one unreliability flag",
                         smallest_test="C5 single vs factorised reliability encoding", priority="high", cost="low", hypothesis="H-E4"))
    return F


# ---------------------------------------------------------------- figures
def figures(root, figdir):
    import json
    import matplotlib.pyplot as plt
    from . import figs as G
    G.setup()
    o = root / EXP
    r = json.loads((o / "result.json").read_text(encoding="utf-8"))
    made = []
    Ep = np.load(o / "episodes.npz")
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    bins = np.geomspace(1, max(2, (Ep["e"] - Ep["s"]).max(), (Ep["e_stale"] - Ep["s_stale"]).max() if len(Ep["s_stale"]) else 2) + 1, 40)
    ax.hist((Ep["e"] - Ep["s"]) / 4, bins=bins / 4, color=G.CAT[0], alpha=0.75, label=f"reported closure (n={len(Ep['s'])})")
    if len(Ep["s_stale"]):
        ax.hist((Ep["e_stale"] - Ep["s_stale"]) / 4, bins=bins / 4, histtype="step", color=G.CAT[1], lw=1.4, label=f"stale-only (n={len(Ep['s_stale'])})")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Episode duration (hours)"); ax.set_ylabel("Episodes")
    for x in (1, 4, 24):
        ax.axvline(x, color="#bbb", lw=0.6, ls=":")
    ax.set_title("Durations of input-visible reliability episodes (training)"); ax.legend(fontsize=7)
    made.append(G.save(fig, figdir, "c1e_01_episode_durations"))

    fig, ax = plt.subplots(figsize=(6, 6.4))
    ch = Ep["closed_hours"]
    G.geo(ax, Ep["lat"], Ep["lon"], c="#e0e0e0", s=3)
    m = ch > 0
    sc = ax.scatter(Ep["lon"][m], Ep["lat"][m], c=np.log10(ch[m]), cmap=G.SEQ, s=6, lw=0)
    fig.colorbar(sc, ax=ax, shrink=0.6, label="log10 reported-closed hours (training)")
    ax.set_title(f"Reported closures by station ({int(m.sum())} stations with >= 1 closed step)")
    made.append(G.save(fig, figdir, "c1e_02_closure_map"))

    C = np.load(o / "event_curves.npz")
    offs = C["offs"] / 4
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, lab, col in (("geo", "geo neighbours <=1 km", G.CAT[0]), ("od", "OD neighbours", G.CAT[1]), ("far_ctrl", "far matched controls (3-8 km)", "#8c8c8c")):
        if f"curve_{k}" in C:
            est, lo, hi = C[f"curve_{k}"]
            axs[0].plot(offs, est, color=col, label=lab); axs[0].fill_between(offs, lo, hi, color=col, alpha=0.15, lw=0)
    axs[0].axvline(0, color="#191919", lw=0.7); axs[0].axhline(0, color="#666", lw=0.6)
    axs[0].set_xlabel("Hours from reported closure start"); axs[0].set_ylabel("DiD residual trips per 15 min (dep+arr)")
    axs[0].set_title("Neighbour flows vs matched placebo periods"); axs[0].legend(fontsize=7)
    for k, lab, col in (("own", "closed station", G.CAT[0]), ("stale_own", "stale-only onset (own station)", G.CAT[1])):
        if f"curve_{k}" in C:
            est, lo, hi = C[f"curve_{k}"]
            axs[1].plot(offs, est, color=col, label=lab); axs[1].fill_between(offs, lo, hi, color=col, alpha=0.15, lw=0)
    axs[1].axvline(0, color="#191919", lw=0.7); axs[1].axhline(0, color="#666", lw=0.6)
    axs[1].set_xlabel("Hours from episode start"); axs[1].set_title("Own-station flows (validation of the flag)"); axs[1].legend(fontsize=7)
    made.append(G.save(fig, figdir, "c1e_03_event_study",
                       G.NOTE + f" {r['event_study_eligible_events']} eligible reported closures >= 2 h; steps after reopening excluded; 95% cluster-bootstrap bands."))

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ro = C["reopen_offs"] / 4
    for k, lab, col in (("own", "reopened station", G.CAT[0]), ("geo", "geo neighbours", G.CAT[2])):
        if f"reopen_{k}" in C:
            est, lo, hi = C[f"reopen_{k}"]
            ax.plot(ro, est, color=col, label=lab); ax.fill_between(ro, lo, hi, color=col, alpha=0.15, lw=0)
    ax.axvline(0, color="#191919", lw=0.7); ax.axhline(0, color="#666", lw=0.6)
    ax.set_xlabel("Hours from reopening"); ax.set_ylabel("DiD residual trips per 15 min"); ax.legend(fontsize=7)
    ax.set_title("Reopening trajectories")
    made.append(G.save(fig, figdir, "c1e_04_reopening"))

    rg = r["rings"]
    labs = list(rg)
    v = np.array([rg[k]["during"] if rg[k]["during"][0] is not None else [np.nan] * 3 for k in labs], float)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    x = np.arange(len(labs))
    ax.errorbar(x, 100 * v[:, 0], yerr=[100 * (v[:, 0] - v[:, 1]), 100 * (v[:, 2] - v[:, 0])], fmt="o", color=G.CAT[0], capsize=3)
    ax.axhline(0, color="#666", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_xlabel("Distance from closed station"); ax.set_ylabel("Relative DiD during closure (%)")
    ax.set_title("Neighbour response versus distance")
    made.append(G.save(fig, figdir, "c1e_05_distance_decay", G.NOTE + " Up to 12 stations per ring per event; 95% cluster-bootstrap CI."))

    st = r["strata"]
    rows = []
    for kind in ("geo", "od"):
        for fam, dct in st[kind].items():
            if isinstance(dct, dict) and "during" in dct:
                rows.append((f"{kind} | {fam}", dct["during"]))
            else:
                for k, v_ in dct.items():
                    rows.append((f"{kind} | {fam}: {k}", v_["during"]))
    rows = [(a, b) for a, b in rows if b[0] is not None]
    fig, ax = plt.subplots(figsize=(7, 0.22 * len(rows) + 1))
    y = np.arange(len(rows))
    e_ = np.array([b for _, b in rows], float)
    ax.errorbar(100 * e_[:, 0], y, xerr=[100 * (e_[:, 0] - e_[:, 1]), 100 * (e_[:, 2] - e_[:, 0])], fmt="o", ms=3, color=G.CAT[0], capsize=2)
    ax.axvline(0, color="#666", lw=0.6); ax.set_yticks(y); ax.set_yticklabels([a for a, _ in rows], fontsize=6.5); ax.invert_yaxis()
    ax.set_xlabel("Relative DiD during closure (%)"); ax.set_title("Heterogeneity of neighbour response")
    made.append(G.save(fig, figdir, "c1e_06_strata"))

    co = r["reliability_cooccurrence"]
    Mx = np.array(co["cond_prob_j_given_i"], float)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(Mx, cmap=G.SEQ, vmin=0, vmax=1)
    for i in range(len(Mx)):
        for j in range(len(Mx)):
            ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if Mx[i, j] > 0.6 else "#191919")
    ax.set_xticks(range(len(Mx))); ax.set_xticklabels(co["bits"], rotation=45, ha="right"); ax.set_yticks(range(len(Mx))); ax.set_yticklabels(co["bits"])
    ax.set_xlabel("bit j"); ax.set_ylabel("bit i"); ax.grid(False)
    ax.set_title("P(bit j | bit i) over training station-steps")
    fig.colorbar(im, ax=ax, shrink=0.8)
    made.append(G.save(fig, figdir, "c1e_07_reliability_cooccurrence"))

    oe = r["own_trips_obs_over_expected"]
    names = [k for k in oe["discovery"] if oe["discovery"][k]]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    y = np.arange(len(names))
    for k, (per, col) in enumerate((("discovery", G.CAT[0]), ("confirmation", G.CAT[1]))):
        v = np.array([oe[per][n]["obs_over_exp"] if oe[per].get(n) else [np.nan] * 3 for n in names], float)
        ax.errorbar(v[:, 0], y + (k - 0.5) * 0.25, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=3, color=col, capsize=2, label=per)
    ax.axvline(1, color="#666", lw=0.6); ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlabel("Own-station trips observed / expected"); ax.legend(fontsize=7)
    ax.set_title("Do trips happen while the feed flags a condition?")
    made.append(G.save(fig, figdir, "c1e_08_reliability_trips_OE", G.NOTE + " Expected = discovery seasonal reference; 95% cluster bootstrap over stations."))

    if (o / "example_event.npz").exists():
        X = np.load(o / "example_event.npz")
        lat, lon = Ep["lat"], Ep["lon"]
        fig, ax = plt.subplots(figsize=(5.6, 5.6))
        s0 = int(X["station"])
        sel = X["valid"]
        G.geo(ax, lat, lon, c="#e3e3e3", s=4)
        nb_, dv = X["nbrs"][sel], X["did"][sel]
        lim = max(1e-6, np.abs(dv).max())
        sc = ax.scatter(lon[nb_], lat[nb_], c=dv, cmap=G.DIV, vmin=-lim, vmax=lim, s=18, lw=0.3, edgecolor="#444")
        ax.scatter([lon[s0]], [lat[s0]], marker="X", s=80, c="#191919", label="closed station")
        pad = 0.02
        ax.set_xlim(lon[s0] - pad / 0.76, lon[s0] + pad / 0.76); ax.set_ylim(lat[s0] - pad, lat[s0] + pad)
        fig.colorbar(sc, ax=ax, shrink=0.7, label="DiD trips during closure (sum)")
        ax.legend(fontsize=7, loc="lower left")
        ex = r["example_event"]
        ax.set_title(f"Example closure: node {ex['node_index']}, {ex['start_utc'][:16]} UTC, {ex['duration_steps'] / 4:.1f} h", fontsize=8)
        made.append(G.save(fig, figdir, "c1e_09_example_event_map", G.NOTE + " Selection: " + ex["criterion"] + "; single event, illustrative only."))
    return made
