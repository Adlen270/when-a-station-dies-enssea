"""UM-C1-C Multi-task intelligence: departures/arrivals coupling, inventory/status information for flows, flow
information for status, transitions, inventory balance residuals, condition dependence (training only; no MTL)."""

import numpy as np
import torch

from .common import (DAY, HORIZONS, PERIODS, SEED, Timer, ccov, cluster_boot, cluster_boot_samples, ci_of, cond_ce, finding,
                     jdump, kmeans_select, median_ci, status_pairs, to_np)

EXP = "UM-C1-C"
FILL_EDGES = (0.1, 0.3, 0.7, 0.9)          # bins: 0 empty | (0,.1] | (.1,.3] | (.3,.7] | (.7,.9] | (.9,1) | 6 full
FILL_LABELS = ["empty", "(0,0.1]", "(0.1,0.3]", "(0.3,0.7]", "(0.7,0.9]", "(0.9,1)", "full"]

PREREG = dict(
    experiment_id=EXP, question="Which tasks share information and which contain distinct mechanisms?",
    hypotheses={"H-C1": "arrivals and departures share deseasonalised variation",
                "H-C2": "inventory/status carries information about future flows not in flow history (demand censoring at empty/full)",
                "H-C3": "cross-task information depends on horizon",
                "H-C4": "empty/full transitions behave differently from normal conditions"},
    variables="departure/arrival residuals, bikes and docks at status instants, status class with cls_valid, age, reliability",
    population="training; operational origins for status-conditioned analyses; jointly valid task cells",
    measurements="residual correlations and lead-lag CCF; conditional mean residual by fill bin; plug-in conditional cross-entropy "
                 "(fit discovery, score confirmation); transition matrices; inventory balance residual between consecutive fresh observations",
    controls="calendar-conditioned residuals (discovery reference; same-block reference for the fill-conditioned contrast); mid-fill (0.3-0.7] reference bin; daytime-only strata; "
             "station-activity stratification via per-station clusters",
    minimum_effects={"H-C1": "median hourly residual corr(dep, arr) after network-factor removal >= 0.10, CI > 0, positive in confirmation",
                     "H-C2": "daytime departures at empty minus mid-fill <= -10% of expected departures (CI excludes 0) and arrivals at full likewise",
                     "H-C3": "information gain of fill bin over class differs between h=1 and h=12 (non-overlapping CIs)",
                     "H-C4": "recent net-flow residual adds >= 0.005 bits beyond class and fill (CI > 0)"},
    uncertainty="cluster bootstrap over stations (1,000)",
    acceptance="candidate only if the criterion holds on confirmation (out-of-block) data",
    budget="< 5 min L4")


def fill_bin(d):
    b, f = d.bikes, d.docks
    known = (b >= 0) & (f >= 0)
    tot = (b + f).clamp(min=1)
    fr = b / tot
    fb = torch.full(b.shape, -1, dtype=torch.long, device=b.device)
    fb[known] = 3
    fb[known & (b == 0)] = 0
    fb[known & (f == 0) & (b > 0)] = 6
    mid = known & (b > 0) & (f > 0)
    e = FILL_EDGES
    fb[mid & (fr <= e[0])] = 1; fb[mid & (fr > e[0]) & (fr <= e[1])] = 2
    fb[mid & (fr > e[1]) & (fr <= e[2])] = 3; fb[mid & (fr > e[2]) & (fr <= e[3])] = 4; fb[mid & (fr > e[3])] = 5
    return fb


def run(ctx):
    d, dev, log, tm = ctx.d, ctx.device, ctx.log, Timer()
    out = ctx.expdir(EXP)
    N, T = d.N, d.T
    mu, z = d.ref_D()
    m = d.flow_mask()
    res = {"n_stations": N}

    # 1) departures-arrivals coupling: 15-min and hourly residual correlation per station; lead-lag CCF (discovery)
    def corr_cols(A, B, M):
        Mf = M.float(); n = Mf.sum(0).clamp(min=1)
        A = A - (A * Mf).sum(0) / n; B = B - (B * Mf).sum(0) / n
        return to_np((A * B * Mf).sum(0) / torch.sqrt((A * A * Mf).sum(0) * (B * B * Mf).sum(0)).clamp(min=1e-9))
    cc = {}
    for per, (a, b) in PERIODS.items():
        H = (b - a) // 4
        zh = z[a:b].reshape(H, 4, N, 2).sum(1); xh = d.flows[a:b].reshape(H, 4, N, 2).sum(1)
        hv = d.fv[a:b].reshape(H, 4).all(1)[:, None].expand(-1, N)
        f = (zh.sum(-1) * hv).sum(1, keepdim=True)                                   # network hourly residual (common factor)
        def adj(y):
            yv = y * hv; ff = f * hv[:, :1]
            beta = (yv * ff).sum(0) / (ff * ff).sum(0).clamp(min=1e-9)
            return y - ff * beta
        cc[per] = dict(res_15m=corr_cols(z[a:b, :, 0], z[a:b, :, 1], m[a:b]), res_hourly=corr_cols(zh[..., 0], zh[..., 1], hv),
                       raw_hourly=corr_cols(xh[..., 0], xh[..., 1], hv),
                       res_hourly_factor_adj=corr_cols(adj(zh[..., 0]), adj(zh[..., 1]), hv))
    res["dep_arr_corr"] = {per: {k: median_ci(v) for k, v in dct.items()} for per, dct in cc.items()}
    a, b = PERIODS["discovery"]
    cx, _ = ccov(z[a:b, :, 0], z[a:b, :, 1], m[a:b], m[a:b], 8)
    sd = torch.sqrt(((z[a:b] ** 2) * m[a:b, :, None]).sum(0) / m[a:b].sum(0)[:, None].clamp(min=1))
    ccf = to_np(cx / (sd[:, 0] * sd[:, 1]).clamp(min=1e-9))
    res["ccf_dep_arr_lags_m8_8"] = dict(median=np.median(ccf, 1).tolist(),
                                        note="c[l] = corr(dep[t+l], arr[t]); l > 0 means arrivals precede departures")

    # 2) inventory/status -> future flow residual (censoring), by fill bin at origin, daytime operational origins
    fb = fill_bin(d)
    op = d.op_mask()
    day = ((d.hour >= 7) & (d.hour < 20))[:, None].expand(-1, N)
    cens = {}
    for per, (a, b) in PERIODS.items():
        cens[per] = {}
        # same-block calendar reference (descriptive conditioning control; the discovery reference is level-shifted in summer)
        mu_p = d.seasonal_ref(d.flows, (a, b))
        z_p = d.flows - mu_p[d.key]
        for h in HORIZONS:
            t0, t1 = a, b - h + 1
            ok = op[t0:t1] & day[t0:t1] & m[t0 + h - 1:t1 + h - 1] & (fb[t0:t1] >= 0)
            zz = z_p[t0 + h - 1:t1 + h - 1]; ex = mu_p[d.key[t0 + h - 1:t1 + h - 1]]
            fbin = fb[t0:t1]
            S = torch.zeros(7, N, 2, device=dev, dtype=torch.float64); E = torch.zeros_like(S); C = torch.zeros(7, N, 1, device=dev, dtype=torch.float64)
            for k in range(7):
                w = (ok & (fbin == k)).double()[..., None]
                S[k] = (zz * w).sum(0); E[k] = (ex * w).sum(0); C[k] = w.sum(0)
            # relative residual per bin (sum residual / sum expected) with station-cluster bootstrap; contrast vs mid bin 3
            rb = {}
            for ch, nm in ((0, "departures"), (1, "arrivals")):
                Sn, En = to_np(S[..., ch]).T, to_np(E[..., ch]).T                     # (N, 7)
                est, reps = cluster_boot_samples(Sn, En)
                rb[nm] = dict(rel_resid_by_bin=est.tolist(), ci_by_bin=[ci_of(reps[:, k]) for k in range(7)],
                              empty_minus_mid=[float(est[0] - est[3])] + ci_of(reps[:, 0] - reps[:, 3]),
                              full_minus_mid=[float(est[6] - est[3])] + ci_of(reps[:, 6] - reps[:, 3]))
            rb["cells_by_bin"] = to_np(C.sum((1, 2))).tolist()
            cens[per][str(h)] = rb
    res["flow_given_fill_daytime"] = cens
    log(f"  C: coupling and censoring {tm()} s")

    # 3) status information: CE of class at t+h; keys hour x daytype2 [x class x fill x net-flow tercile]; fit D, score C
    net = z[..., 1] - z[..., 0]
    cnet = torch.cat([torch.zeros(1, N, device=dev), net.cumsum(0)])
    a, b = PERIODS["discovery"]
    net1h = torch.zeros(T, N, device=dev); net1h[4:] = cnet[4:T] - cnet[0:T - 4]
    q = torch.quantile(net1h[a + 4:b][torch.rand(b - a - 4, N, generator=torch.Generator().manual_seed(0)).to(dev) < min(1.0, 2e6 / ((b - a) * N))],
                       torch.tensor([1 / 3, 2 / 3], device=dev))
    ter = (net1h > q[0]).long() + (net1h > q[1]).long()
    hk = d.hour * 2 + (d.daytype > 0).long()
    ce = {}
    for h in HORIZONS:
        keys = {}
        for per in PERIODS:
            tt, nn, c0, c1 = status_pairs(d, h, PERIODS[per])
            k0 = hk[tt]; k1 = k0 * 3 + c0; k2 = k1 * 7 + fb[tt, nn].clamp(min=0); k3 = k2 * 3 + ter[tt, nn]
            keys[per] = (nn, c1, [k0, k1, k2, k3])
        nk = [48, 144, 1008, 3024]
        nnC, yC, kC = keys["confirmation"]; nnD, yD, kD = keys["discovery"]
        sums = []
        r_ = {}
        for i, nm in enumerate(("calendar", "+class", "+fill", "+netflow1h")):
            mce, s_, c_ = cond_ce(kD[i], yD, kC[i], yC, nk[i], station_eval=nnC, n_st=N)
            r_[nm] = mce; sums.append(s_)
        cnts = c_
        Smat = np.column_stack(sums); Cmat = np.column_stack([cnts] * 4)
        est, reps = cluster_boot_samples(Smat, Cmat)
        r_["gain_fill_over_class"] = [float(est[1] - est[2])] + ci_of(reps[:, 1] - reps[:, 2])
        r_["gain_netflow_over_fill"] = [float(est[2] - est[3])] + ci_of(reps[:, 2] - reps[:, 3])
        r_["gain_class_over_calendar"] = [float(est[0] - est[1])] + ci_of(reps[:, 0] - reps[:, 1])
        r_["n_eval"] = int(len(yC))
        ce[str(h)] = r_
    res["status_cross_entropy_bits_conf"] = ce

    # 4) transitions and empty/full episode durations (discovery)
    trans = {}
    for h in HORIZONS:
        tt, nn, c0, c1 = status_pairs(d, h, PERIODS["discovery"], operational=False)
        M = torch.bincount(c0 * 3 + c1, minlength=9).reshape(3, 3).double()
        trans[str(h)] = (M / M.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
    tt, nn, c0, c1 = status_pairs(d, 4, PERIODS["discovery"], operational=False)
    hr = d.hour[tt]
    leave = {}
    for c, nm in ((0, "empty"), (2, "full")):
        sel = c0 == c
        num = torch.bincount(hr[sel], weights=(c1[sel] != c).double(), minlength=24)
        den = torch.bincount(hr[sel], minlength=24).double().clamp(min=1)
        leave[nm] = to_np(num / den).tolist()
    from .disruption import _runs
    cv = d.cv
    a, b = PERIODS["discovery"]
    durs = {}
    for c, nm in ((0, "empty"), (2, "full")):
        n_, s_, e_ = _runs((d.cls[a:b] == c) & cv[a:b])
        durs[nm] = dict(n=int(len(s_)), median_h=float(np.median(e_ - s_) / 4) if len(s_) else None,
                        p90_h=float(np.percentile(e_ - s_, 90) / 4) if len(s_) else None)
        np.save(out / f"durations_{nm}.npy", (e_ - s_).astype(np.int32))
    res["transition_matrices_discovery"] = trans
    res["leave_within_1h_by_local_hour"] = leave
    res["empty_full_episode_durations"] = durs
    log(f"  C: status information and transitions {tm()} s")

    # 5) inventory balance residual between consecutive fresh observations (gap 1..8 steps)
    new = (d.age >= 0) & (d.age < 15) & (d.bikes >= 0) & ~d.bit("reported_closed")
    ar = torch.arange(T, device=dev)[:, None].expand(-1, N)
    last = torch.where(new, ar, torch.full_like(ar, -1)).cummax(0).values
    prev = torch.cat([torch.full((1, N), -1, device=dev, dtype=last.dtype), last[:-1]])
    okp = new & (prev >= 0) & ((ar - prev) <= 8)
    tt, nn = torch.nonzero(okp, as_tuple=True)
    tp = prev[tt, nn]
    cnf = torch.cat([torch.zeros(1, N, device=dev), (d.flows[..., 1] - d.flows[..., 0]).cumsum(0)])
    cfv = torch.cat([torch.zeros(1, device=dev), (~d.fv).float().cumsum(0)])
    okv = (cfv[tt] - cfv[tp]) == 0
    tt, nn, tp = tt[okv], nn[okv], tp[okv]
    r = (d.bikes[tt, nn] - d.bikes[tp, nn]) - (cnf[tt, nn] - cnf[tp, nn])
    g = tt - tp
    bal = {"n_pairs": int(len(r)), "share_zero": float((r == 0).float().mean()), "share_abs_ge3": float((r.abs() >= 3).float().mean()),
           "share_abs_ge10": float((r.abs() >= 10).float().mean()),
           "quantiles": torch.quantile(r[torch.randperm(len(r), device=dev)[:2_000_000]], torch.tensor([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], device=dev)).tolist(),
           "by_gap_mean_abs": [float(r[g == k].abs().mean()) if (g == k).any() else None for k in range(1, 9)]}
    hr = d.hour[tt]
    big_pos = torch.bincount(hr[r >= 3], minlength=24).double(); big_neg = torch.bincount(hr[r <= -3], minlength=24).double()
    allh = torch.bincount(hr, minlength=24).double().clamp(min=1)
    bal["share_ge3_by_hour"] = to_np(big_pos / allh).tolist(); bal["share_le_m3_by_hour"] = to_np(big_neg / allh).tolist()
    # timing vs persistent discrepancy: lag-1 correlation of consecutive residuals at a station; daily cancellation ratio
    o = torch.argsort(nn * T + tt)
    rs, ns = r[o], nn[o]
    same = ns[1:] == ns[:-1]
    x1, x2 = rs[1:][same], rs[:-1][same]
    bal["lag1_corr_consecutive"] = float(((x1 - x1.mean()) * (x2 - x2.mean())).mean() / (x1.std() * x2.std()).clamp(min=1e-9))
    ld = d.lday[tt]
    cell = nn * (int(d.lday.max()) + 1) + ld
    ds = torch.zeros(N * (int(d.lday.max()) + 1), device=dev).index_add_(0, cell, r)
    da = torch.zeros_like(ds).index_add_(0, cell, r.abs())
    bal["daily_net_over_abs"] = float(ds.abs().sum() / da.sum().clamp(min=1))
    sd_st = torch.zeros(N, device=dev).index_add_(0, nn, r ** 2) / torch.bincount(nn, minlength=N).clamp(min=1)
    res["inventory_balance_residual"] = bal
    hist_edges = np.arange(-15.5, 16.5)
    res_hist = np.histogram(to_np(r.clamp(-15, 15)), bins=hist_edges)[0]
    np.save(out / "balance_hist.npy", res_hist)

    # 6) station task-relationship groups (discovery fit, confirmation consistency)
    def st_feats(per):
        a, b = PERIODS[per]
        tt_, nn_, c0_, c1_ = status_pairs(d, 4, PERIODS[per], operational=False)
        stay_e = torch.bincount(nn_[c0_ == 0], weights=(c1_[c0_ == 0] == 0).double(), minlength=N) / torch.bincount(nn_[c0_ == 0], minlength=N).clamp(min=1)
        stay_f = torch.bincount(nn_[c0_ == 2], weights=(c1_[c0_ == 2] == 2).double(), minlength=N) / torch.bincount(nn_[c0_ == 2], minlength=N).clamp(min=1)
        v = d.cv[a:b] & (d.cls[a:b] >= 0)
        er = ((d.cls[a:b] == 0) & v).sum(0) / v.sum(0).clamp(min=1); fr = ((d.cls[a:b] == 2) & v).sum(0) / v.sum(0).clamp(min=1)
        fl = d.flows[a:b].sum(0)
        imb = (fl[:, 1] - fl[:, 0]) / fl.sum(1).clamp(min=1)
        sel = (tt >= a) & (tt < b)
        bsd = torch.sqrt(torch.zeros(N, device=dev).index_add_(0, nn[sel], r[sel] ** 2) / torch.bincount(nn[sel], minlength=N).clamp(min=1))
        return np.column_stack([cc[per]["res_hourly"], to_np(er), to_np(fr), to_np(stay_e), to_np(stay_f), to_np(imb), to_np(bsd)])
    FD, FC = st_feats("discovery"), st_feats("confirmation")
    FD, FC = np.nan_to_num(FD), np.nan_to_num(FC)
    km, sc, k, sil = kmeans_select(FD)
    labC = km.predict(sc.transform(FC))
    res["task_groups"] = dict(k=k, silhouette=sil, sizes=np.bincount(km.labels_).tolist(), consistency_on_C=float((km.labels_ == labC).mean()),
                              feature_names=["res_corr_dep_arr_h", "empty_rate", "full_rate", "stay_empty_1h", "stay_full_1h", "net_imbalance", "balance_resid_sd"],
                              centroids=sc.inverse_transform(km.cluster_centers_).round(4).tolist())

    # 7) condition dependence: pooled standardised dep-arr residual correlation and balance |residual| by reliability condition
    zs = z / torch.sqrt(((z ** 2) * m[..., None]).sum(0) / m.sum(0)[:, None].clamp(min=1)).clamp(min=1e-6)
    conds = {"operational": op, "stale": d.bit("stale"), "reported_closed": d.bit("reported_closed"), "reported_partial": d.bit("reported_partial"),
             "feed_inconsistent": d.bit("feed_inconsistent"), "missing": d.bit("missing")}
    cd = {}
    for nm, cmask in conds.items():
        w = (cmask & m)
        nn_ = w.sum()
        if nn_ < 100:
            cd[nm] = None; continue
        x, y = zs[..., 0][w], zs[..., 1][w]
        bsel = cmask[tp, nn] if len(tp) else None
        cd[nm] = dict(cells=int(nn_), pooled_dep_arr_corr=float(((x - x.mean()) * (y - y.mean())).mean() / (x.std() * y.std()).clamp(min=1e-9)),
                      balance_mean_abs_resid=float(r[bsel].abs().mean()) if bsel is not None and bsel.any() else None)
    res["by_condition"] = cd
    np.savez_compressed(out / "multitask.npz", ccf=np.median(ccf, 1), ccf_q=np.percentile(ccf, [25, 75], 1),
                        corr_hourly_D=cc["discovery"]["res_hourly"], corr_hourly_C=cc["confirmation"]["res_hourly"], raw_hourly_D=cc["discovery"]["raw_hourly"],
                        labels=km.labels_, FD=FD, lat=d.lat, lon=d.lon, bal_hist=res_hist, bal_edges=hist_edges,
                        **{f"trans_{h}": trans[str(h)] for h in HORIZONS})
    res["findings"] = findings(res)
    res["elapsed_s"] = tm()
    jdump(res, out / "result.json")
    return res


def findings(r):
    F = []
    cD, cC = r["dep_arr_corr"]["discovery"]["res_hourly_factor_adj"], r["dep_arr_corr"]["confirmation"]["res_hourly_factor_adj"]
    F.append(finding("D-C1", "Departures and arrivals share deseasonalised variation",
                     f"median hourly residual corr(dep, arr) after removing the network factor: discovery {cD}, confirmation {cC}; without factor removal "
                     f"{r['dep_arr_corr']['confirmation']['res_hourly']}; raw hourly {r['dep_arr_corr']['discovery']['raw_hourly']}",
                     f"{cC[0]:.3f}", "station bootstrap CI", "discovery and confirmation",
                     "candidate" if cC[0] >= 0.10 and cC[1] > 0 and cD[0] > 0 else "rejected", confounding="shared exogenous demand (weather, events)",
                     intervention="shared flow encoder for departures and arrivals", smallest_test="C5 shared vs separate flow heads",
                     priority="high", cost="low", hypothesis="H-C1"))
    cs = r["flow_given_fill_daytime"]["confirmation"]["1"]
    ed, fa = cs["departures"]["empty_minus_mid"], cs["arrivals"]["full_minus_mid"]
    ok = ed[0] <= -0.10 and ed[2] < 0 and fa[0] <= -0.10 and fa[2] < 0
    F.append(finding("D-C2", "Inventory state censors flows (empty -> fewer departures, full -> fewer arrivals)",
                     f"confirmation, daytime, h=15 min: departures relative residual empty minus mid-fill {ed}; arrivals full minus mid-fill {fa}; "
                     f"h=180 min: dep {r['flow_given_fill_daytime']['confirmation']['12']['departures']['empty_minus_mid']}, "
                     f"arr {r['flow_given_fill_daytime']['confirmation']['12']['arrivals']['full_minus_mid']}",
                     f"dep {ed[0]:.3f}, arr {fa[0]:.3f}", "station cluster bootstrap (joint)", "confirmation (discovery in result.json)",
                     "candidate" if ok else "inconclusive" if (ed[2] < 0 or fa[2] < 0) else "rejected",
                     confounding="empty/full stations are selected by demand imbalance; residual uses calendar reference only",
                     intervention="feed inventory/fill state into flow heads; censoring-aware flow loss", smallest_test="C5 flow model with vs without status inputs",
                     priority="high", cost="low", hypothesis="H-C2"))
    ce = r["status_cross_entropy_bits_conf"]
    g1, g12 = ce["1"]["gain_fill_over_class"], ce["12"]["gain_fill_over_class"]
    F.append(finding("D-C3", "Inventory information for status decays with horizon",
                     "gain of fill bin over class (bits, confirmation): " + ", ".join(f"h={h}: {ce[h]['gain_fill_over_class']}" for h in ce),
                     f"h1 {g1[0]:.4f} vs h12 {g12[0]:.4f}", "joint station bootstrap", "fit discovery, score confirmation",
                     "candidate" if g1[1] > g12[2] or g12[1] > g1[2] else "inconclusive", intervention="horizon-specific status heads",
                     smallest_test="C5 per-horizon vs shared status head", priority="medium", cost="low", hypothesis="H-C3"))
    gn = {h: ce[h]["gain_netflow_over_fill"] for h in ce}
    pos = [h for h, v in gn.items() if v[0] >= 0.005 and v[1] > 0]
    F.append(finding("D-C4", "Recent flow anomalies add status information beyond inventory",
                     "gain of last-hour net-flow residual tercile over class+fill (bits): " + ", ".join(f"h={h}: {v}" for h, v in gn.items()),
                     f"max {max(v[0] for v in gn.values()):.4f} bits", "joint station bootstrap", "fit discovery, score confirmation",
                     "candidate" if pos else "rejected", intervention="flow-to-status cross-task input", smallest_test="C5 status model with/without flow history",
                     priority="high", cost="low", hypothesis="H-C3/H-C4"))
    b = r["inventory_balance_residual"]
    F.append(finding("D-C5", "Inventory balance discrepancies",
                     f"{b['n_pairs']} consecutive fresh-observation pairs; share zero {b['share_zero']:.3f}; |r|>=3 {b['share_abs_ge3']:.4f}; |r|>=10 {b['share_abs_ge10']:.4f}; "
                     f"lag-1 corr {b['lag1_corr_consecutive']:.3f}; daily |net|/sum|r| {b['daily_net_over_abs']:.3f}",
                     f"{b['share_abs_ge3']:.4f}", "descriptive", "training",
                     "candidate" if b["share_abs_ge3"] >= 0.01 else "rejected",
                     confounding="timing mismatch between trip bins and status sampling; ebike/dock reporting; not confirmed rebalancing",
                     intervention="inventory-consistency features (residual since last fresh observation)",
                     smallest_test="C4 residual analysis of baseline status errors around large discrepancies", priority="medium", cost="low", hypothesis="H-C2"))
    return F


def figures(root, figdir):
    import json
    import matplotlib.pyplot as plt
    from . import figs as G
    G.setup()
    o = root / EXP
    r = json.loads((o / "result.json").read_text(encoding="utf-8"))
    Z = np.load(o / "multitask.npz")
    made = []
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.3))
    lags = np.arange(-8, 9) * 15
    axs[0].plot(lags, Z["ccf"], color=G.CAT[0], marker="o", ms=3); axs[0].fill_between(lags, Z["ccf_q"][0], Z["ccf_q"][1], color=G.CAT[0], alpha=0.15, lw=0)
    axs[0].axvline(0, color="#666", lw=0.6); axs[0].axhline(0, color="#666", lw=0.6)
    axs[0].set_xlabel("Lag l (minutes); corr(dep[t+l], arr[t])"); axs[0].set_ylabel("Residual cross-correlation (median, IQR)")
    axs[0].set_title("Departure-arrival lead-lag (discovery)")
    bins = np.linspace(-0.3, 1, 40)
    axs[1].hist(Z["raw_hourly_D"], bins=bins, color="#8c8c8c", alpha=0.6, label="raw hourly")
    axs[1].hist(Z["corr_hourly_D"], bins=bins, color=G.CAT[0], alpha=0.75, label="residual, discovery")
    axs[1].hist(Z["corr_hourly_C"], bins=bins, histtype="step", color=G.CAT[1], lw=1.4, label="residual, confirmation")
    axs[1].set_xlabel("Station corr(departures, arrivals), hourly"); axs[1].set_ylabel("Stations"); axs[1].legend(fontsize=7)
    axs[1].set_title("Same-station task coupling")
    made.append(G.save(fig, figdir, "c1c_01_dep_arr_coupling"))

    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.4), sharey=True)
    for ax, ch in zip(axs, ("departures", "arrivals")):
        for h in HORIZONS:
            v = r["flow_given_fill_daytime"]["confirmation"][str(h)][ch]
            est = 100 * np.array(v["rel_resid_by_bin"]); ci = 100 * np.array(v["ci_by_bin"])
            x = np.arange(7) + (HORIZONS.index(h) - 1.5) * 0.12
            ax.errorbar(x, est, yerr=[est - ci[:, 0], ci[:, 1] - est], fmt="o-", ms=3, lw=1, color=G.HCOL[h], label=G.HLAB[h], capsize=1.5)
        ax.axhline(0, color="#666", lw=0.6); ax.set_xticks(range(7)); ax.set_xticklabels(FILL_LABELS, rotation=35, ha="right", fontsize=7)
        ax.set_title(f"{ch.capitalize()} at t+h given fill at t"); ax.set_xlabel("Fill fraction (bikes / (bikes + docks)) at origin")
    axs[0].set_ylabel("Residual vs same-block calendar reference (% of expected)"); axs[0].legend(title="Horizon", fontsize=7)
    made.append(G.save(fig, figdir, "c1c_02_flow_given_inventory", G.NOTE + " Confirmation block, daytime (07-20 local) operational origins; 95% station-cluster bootstrap."))

    ce = r["status_cross_entropy_bits_conf"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    reps = ("calendar", "+class", "+fill", "+netflow1h")
    for i, nm in enumerate(reps):
        ax.plot([G.HLAB[h] for h in HORIZONS], [ce[str(h)][nm] for h in HORIZONS], marker="o", color=["#8c8c8c", G.CAT[0], G.CAT[1], G.CAT[2]][i], label=nm)
    ax.set_ylabel("Cross-entropy of status at t+h (bits)"); ax.set_xlabel("Horizon")
    ax.set_title("Status information by conditioning set (fit discovery, score confirmation)"); ax.legend(fontsize=7)
    made.append(G.save(fig, figdir, "c1c_03_status_information"))

    fig, axs = plt.subplots(1, 4, figsize=(11, 2.9))
    lab = ["empty", "normal", "full"]
    for ax, h in zip(axs, HORIZONS):
        M = Z[f"trans_{h}"]
        ax.imshow(M, cmap=G.SEQ, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > 0.6 else "#191919")
        ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=7); ax.set_yticks(range(3)); ax.set_yticklabels(lab, fontsize=7); ax.grid(False)
        ax.set_title(f"h = {G.HLAB[h]}"); ax.set_xlabel("class at t+h")
    axs[0].set_ylabel("class at t")
    made.append(G.save(fig, figdir, "c1c_04_status_transitions", G.NOTE + " Rows sum to 1; discovery; labelled targets (cls_valid)."))

    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.2))
    e = Z["bal_edges"]; hcount = Z["bal_hist"]
    axs[0].bar((e[:-1] + e[1:]) / 2, hcount, width=0.9, color=G.CAT[0])
    axs[0].set_yscale("log"); axs[0].set_xlabel("Balance residual (bikes), clipped to +-15"); axs[0].set_ylabel("Observation pairs")
    axs[0].set_title("dB - (arrivals - departures) between fresh observations")
    b = r["inventory_balance_residual"]
    axs[1].plot(range(24), 100 * np.array(b["share_ge3_by_hour"]), color=G.CAT[2], label="residual >= +3 (bikes added)")
    axs[1].plot(range(24), 100 * np.array(b["share_le_m3_by_hour"]), color=G.CAT[1], label="residual <= -3 (bikes removed)")
    axs[1].set_xlabel("Local hour"); axs[1].set_ylabel("% of observation pairs"); axs[1].legend(fontsize=7)
    axs[1].set_title("Large discrepancies by hour (not confirmed rebalancing)")
    made.append(G.save(fig, figdir, "c1c_05_inventory_balance"))

    lab = Z["labels"]; k = int(lab.max()) + 1
    fig = plt.figure(figsize=(11, 3.2))
    axes = [fig.add_subplot(1, k, g + 1) for g in range(k)]
    G.small_multiple_map(fig, axes, Z["lat"], Z["lon"], lab, "task group {g} (n={n})")
    made.append(G.save(fig, figdir, "c1c_06_task_groups", G.NOTE + " Features: " + ", ".join(r["task_groups"]["feature_names"]) +
                       f"; consistency on confirmation {r['task_groups']['consistency_on_C']:.2f}."))
    return made
