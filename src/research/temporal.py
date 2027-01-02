"""UM-C1-A Temporal intelligence (training only; discovery-fitted references; confirmation = out-of-block check)."""

import numpy as np
import pandas as pd
import torch

from .common import (BLOCKS, DAY, HORIZONS, PERIODS, SEED, Timer, acf, acov, bh, finding, jdump, kmeans_select,
                     lin_info_multi, median_ci, representation_bank, spearman, step_time, to_np)

EXP = "UM-C1-A"
KEY_LAGS = (1, 2, 4, 8, 16, 32, 96, 672)
RAW_FAMILY = (1, 2, 4, 8, 16, 32, 64, 96, 192, 384, 672)

PREREG = dict(
    experiment_id=EXP, question="Which historical time scales and temporal dependencies carry potentially useful information per task and horizon?",
    hypotheses={"H-A1": "relevant memory (lookback knee) differs across horizons",
                "H-A2": "stations have heterogeneous temporal dependence (stable groups)",
                "H-A3": "short-term and periodic (same-slot previous days) information are complementary",
                "H-A4": "part of raw dependence disappears after removing training-only seasonal reference"},
    variables="departures/arrivals per 15-min bin, flow_time_valid; status reliability for sensitivity",
    population="all 1,200 stations, training rows only; discovery [0,19488) fit, confirmation [19488,29184) out-of-block; "
               "linear-information on an activity-stratified 240-station sample (seed 0)",
    measurements="masked ACF/PACF-free YW linear information; periodogram; Morlet CWT (3 documented stations); conditional MI",
    controls="Poisson draws from the discovery seasonal reference (seasonality-preserving null); CMI at a 28-day same-slot shift; "
             "identical masks across representations",
    minimum_effects={"H-A1": "median OOS lookback knee differs by >= 2x between h=1 and h=12",
                     "H-A2": "silhouette >= 0.25 and discovery->confirmation cluster consistency >= 0.70",
                     "H-A3": "median OOS R2 gain of seasonal lags over raw16 >= 0.005 with station-bootstrap CI > 0 and positive in discovery",
                     "H-A4": "median seasonal-null share of raw lag-1 ACF >= 0.5"},
    uncertainty="station bootstrap (1,000) for medians; 4 chronological blocks for stability; BH-FDR 5% for per-station tests",
    acceptance="candidate only if magnitude criterion met, control does not explain it, and same direction in discovery and confirmation",
    budget="< 6 min L4")


def _series(x):
    """(T, N, 2) -> (T, 2N) columns [departures stations..., arrivals stations...]."""
    return x.permute(0, 2, 1).reshape(x.shape[0], -1)


def _cmi(xb, valid, strata, n_series, lags, nst=24, nb=5):
    """Plug-in conditional MI (bits, Miller-Madow corrected) between x_t and x_{t-l} given strata, per series."""
    out = {}
    T = xb.shape[0]
    for l in lags:
        a = xb[l:]; b = xb[:-l]
        ok = (valid[l:] & valid[:-l])[:, None].expand_as(a)
        s = strata[l:, None].expand_as(a)
        col = torch.arange(n_series, device=xb.device)[None, :].expand_as(a)
        idx = (((col * nst + s) * nb + a) * nb + b)[ok]
        cnt = torch.bincount(idx, minlength=n_series * nst * nb * nb).reshape(n_series, nst, nb, nb).double()
        n_s = cnt.sum((2, 3))
        def H(p_counts, dims):
            n = p_counts.sum(dims)
            p = p_counts / n.clamp(min=1).reshape(n.shape + (1,) * len(dims))
            h = -(p * torch.log2(p.clamp(min=1e-300))).sum(dims)
            k = (p_counts > 0).sum(dims).double()
            return h + (k - 1).clamp(min=0) / (2 * n.clamp(min=1) * np.log(2))
        Hxy = H(cnt, (2, 3)); Hx = H(cnt.sum(3), (2,)); Hy = H(cnt.sum(2), (2,))
        I = (Hx + Hy - Hxy).clamp(min=0)
        out[l] = to_np((I * n_s).sum(1) / n_s.sum(1).clamp(min=1))
    return out


def _cwt(x, dt_h=0.25, periods_h=None, w0=6.0):
    x = (x - x.mean()) / (x.std() + 1e-9)
    n = len(x)
    f = np.fft.fft(x)
    om = 2 * np.pi * np.fft.fftfreq(n, dt_h)
    fourier_factor = 4 * np.pi / (w0 + np.sqrt(2 + w0 ** 2))
    P = []
    for p in periods_h:
        s = p / fourier_factor
        psi = np.pi ** -0.25 * np.exp(-0.5 * (s * om - w0) ** 2) * (om > 0) * np.sqrt(2 * np.pi * s / dt_h)
        P.append(np.abs(np.fft.ifft(f * psi)) ** 2)
    return np.array(P)


def run(ctx):
    d, dev, log, tm = ctx.d, ctx.device, ctx.log, Timer()
    out = ctx.expdir(EXP)
    a, b = PERIODS["discovery"]; c0, c1 = PERIODS["confirmation"]
    mu, z = d.ref_D()
    X, Z = _series(d.flows), _series(z)
    M = d.flow_mask(); M2 = torch.cat([M, M], 1)
    Mop = d.flow_mask(operational=True); Mop2 = torch.cat([Mop, Mop], 1)
    N = d.N
    res = {"n_stations": N, "periods": PERIODS}

    # 1) ACF raw / residual / seasonal-Poisson null (discovery) + operational-mask sensitivity
    g = torch.Generator(device=dev).manual_seed(SEED)
    null = _series(torch.poisson(mu[d.key[a:b]].clamp(min=0), generator=g))
    acf_raw = to_np(acf(X[a:b], M2[a:b], 700)[0])
    acf_res = to_np(acf(Z[a:b], M2[a:b], 700)[0])
    acf_null = to_np(acf(null, M2[a:b], 700)[0])
    acf_res_op = to_np(acf(Z[a:b], Mop2[a:b], 700)[0])
    acf_res_C = to_np(acf(Z[c0:c1], M2[c0:c1], 700)[0])
    log(f"  A: ACFs done {tm()} s")
    kl = np.array(KEY_LAGS)
    res["acf_key_lags"] = {nm: {str(l): median_ci(arr[l]) for l in KEY_LAGS} for nm, arr in
                           (("raw", acf_raw), ("residual", acf_res), ("seasonal_null", acf_null), ("residual_operational_mask", acf_res_op),
                            ("residual_confirmation", acf_res_C))}
    share = acf_null[1] / np.where(np.abs(acf_raw[1]) > 1e-6, acf_raw[1], np.nan)
    res["seasonal_null_share_lag1"] = median_ci(share)
    res["seasonal_null_share_lag4"] = median_ci(acf_null[4] / np.where(np.abs(acf_raw[4]) > 1e-6, acf_raw[4], np.nan))
    dop = np.abs(acf_res_op[1] - acf_res[1])
    res["operational_mask_abs_diff_lag1"] = dict(median=float(np.nanmedian(dop)), p90=float(np.nanpercentile(dop, 90)),
                                                 frac_gt_0p05=float(np.nanmean(dop > 0.05)))
    nD = int(M[a:b].sum(0).float().mean())
    from scipy.stats import norm
    pval = 2 * norm.sf(np.abs(acf_res[1]) * np.sqrt(nD))
    res["residual_lag1_significant_fdr5"] = float(np.mean(bh(pval)))

    # 2) block stability (each block uses its own reference; summary lags)
    blk = {}
    for nm, (p, q) in BLOCKS.items():
        mub = d.seasonal_ref(d.flows, (p, q))
        zb = _series(d.flows - mub[d.key])
        blk[nm] = to_np(acf(zb[p:q], M2[p:q], 96)[0])[[1, 4, 96]]
    sp = {}
    names = list(BLOCKS)
    for li, l in enumerate((1, 4, 96)):
        mat = np.array([[spearman(blk[i][li], blk[j][li])[0] for j in names] for i in names])
        sp[str(l)] = mat
    res["block_station_rank_spearman"] = {l: dict(mean_offdiag=float(m[~np.eye(4, dtype=bool)].mean()), matrix=m) for l, m in sp.items()}
    res["block_median_resid_acf"] = {nm: {str(l): float(np.median(v[i])) for i, l in enumerate((1, 4, 96))} for nm, v in blk.items()}

    # 3) spectra (discovery): station-median normalised PSD, raw vs residual; periodic share
    Tb = b - a
    def psd(Y, Mk):
        Mf = Mk.float()
        Yc = (Y - (Y * Mf).sum(0) / Mf.sum(0).clamp(min=1)) * Mf
        P = torch.fft.rfft(Yc, dim=0).abs() ** 2
        P[0] = 0
        return P / P.sum(0, keepdim=True).clamp(min=1e-12)
    Praw, Pres = psd(X[a:b], M2[a:b]), psd(Z[a:b], M2[a:b])
    fcpd = np.fft.rfftfreq(Tb, d=1 / 96)                                   # cycles per day
    base = Tb / (7 * DAY)
    harm = np.zeros(len(fcpd), bool)
    for kk in range(1, int(12 * 7) + 1):
        c = int(round(kk * base))
        harm[max(c - 1, 1):c + 2] = True
    hm = torch.as_tensor(harm, device=dev)
    per_raw, per_res = to_np(Praw[hm].sum(0)), to_np(Pres[hm].sum(0))
    tot = d.flows[a:b].sum((1, 2)) * d.fv[a:b]
    Pn = torch.fft.rfft(tot - tot[d.fv[a:b]].mean() * d.fv[a:b], dim=0).abs() ** 2; Pn[0] = 0; Pn = Pn / Pn.sum()
    res["periodic_variance_share"] = dict(raw=median_ci(per_raw), residual=median_ci(per_res),
                                          network_total=float(to_np(Pn)[harm].sum()))
    keep = fcpd <= 48
    np.savez_compressed(out / "spectra.npz", f=fcpd[keep], raw_med=np.median(to_np(Praw), 1)[keep], res_med=np.median(to_np(Pres), 1)[keep],
                        raw_q=np.percentile(to_np(Praw), [25, 75], 1)[:, keep], net=to_np(Pn)[keep])
    del Praw, Pres
    log(f"  A: spectra done {tm()} s")

    # 4) Morlet CWT, 3 documented representative stations, 4 weeks inside discovery
    opfrac = to_np(d.op_mask()[a:b].float().mean(0))
    elig = np.where(opfrac >= 0.95)[0]
    if len(elig) < 3:
        elig = np.arange(N)
    act = d.activity
    reps = []
    for q in (0.1, 0.5, 0.9):
        target = np.quantile(act[elig], q)
        cand = [i for i in elig[np.argsort(np.abs(act[elig] - target))] if i not in reps]
        reps.append(int(cand[0]))
    t0 = int((pd.Timestamp("2025-04-07T04:00:00Z") - pd.Timestamp("2024-11-01T00:00:00Z")).total_seconds() // 900)
    w = slice(t0, t0 + 28 * DAY)
    periods_h = np.geomspace(0.5, 24 * 8, 60)
    cw = {}
    for i in reps:
        xr = to_np(d.flows[w, i].sum(-1)); xz = to_np(z[w, i].sum(-1))
        cw[str(i)] = dict(raw=_cwt(xr, periods_h=periods_h), res=_cwt(xz, periods_h=periods_h), series=xr)
    np.savez_compressed(out / "wavelet.npz", periods_h=periods_h, stations=np.array(reps), node_index=d.st[reps], t0=t0,
                        **{f"{k}_{s}": v for s, dct in cw.items() for k, v in dct.items()})
    res["wavelet_stations"] = dict(criterion=">=95% operational in discovery; nearest to activity quantiles 0.1/0.5/0.9",
                                   node_index=d.st[reps].tolist(), activity=act[reps].tolist(), window_utc_start=str(step_time(t0)))

    # 5) conditional MI (discovery), strata = 12 two-hour groups x workday/off-day
    strata = (d.hour[a:b] // 2) * 2 + (d.daytype[a:b] > 0).long()
    xb = X[a:b].clamp(max=4).long()
    cmi = _cmi(xb, d.fv[a:b], strata, 2 * N, list(KEY_LAGS) + [2688])
    res["cmi_bits"] = {str(l): median_ci(v) for l, v in cmi.items()}
    res["cmi_excess_over_28d_null"] = {str(l): median_ci(cmi[l] - cmi[2688]) for l in KEY_LAGS}
    rho = acf_res[np.array(KEY_LAGS)]
    res["gaussian_mi_from_residual_acf"] = {str(l): float(np.median(-0.5 * np.log2(1 - np.clip(rho[i], -0.999, 0.999) ** 2))) for i, l in enumerate(KEY_LAGS)}
    log(f"  A: CMI done {tm()} s")

    # 6) multi-resolution residual ACF: hourly, daily
    H = Tb // 4
    Zh = Z[a:b].reshape(H, 4, -1).sum(1)
    hv = d.fv[a:b].reshape(H, 4).all(1)[:, None].expand(-1, Zh.shape[1])
    acf_h = to_np(acf(Zh, hv, 24 * 14)[0])
    ld = d.lday[a:b]; nd = int(ld.max()) + 1
    Zd = torch.zeros(nd, Z.shape[1], device=dev).index_add_(0, ld, Z[a:b] * d.fv[a:b, None])
    nvalid = torch.zeros(nd, device=dev).index_add_(0, ld, d.fv[a:b].float())
    nall = torch.zeros(nd, device=dev).index_add_(0, ld, torch.ones(Tb, device=dev))
    dv_ = (nvalid == nall) & (nall >= 92); dv_[0] = False; dv_[-1] = False
    acf_d = to_np(acf(Zd, dv_[:, None].expand(-1, Zd.shape[1]), 21)[0])
    res["hourly_residual_acf"] = {str(l): median_ci(acf_h[l]) for l in (1, 2, 3, 6, 24, 168)}
    res["daily_residual_acf"] = {str(l): median_ci(acf_d[l]) for l in (1, 2, 7, 14)}
    np.savez_compressed(out / "acf.npz", raw=np.median(acf_raw, 1), res=np.median(acf_res, 1), null=np.median(acf_null, 1),
                        raw_q=np.percentile(acf_raw, [25, 75], 1), res_q=np.percentile(acf_res, [25, 75], 1),
                        null_q=np.percentile(acf_null, [25, 75], 1), res_C=np.median(acf_res_C, 1), res_op=np.median(acf_res_op, 1),
                        heat_dep=acf_res[1:673, :N].T.astype(np.float16), heat_arr=acf_res[1:673, N:].T.astype(np.float16),
                        activity=d.activity, acf_h=np.median(acf_h, 1), acf_h_q=np.percentile(acf_h, [25, 75], 1),
                        acf_d=np.median(acf_d, 1), acf_d_q=np.percentile(acf_d, [25, 75], 1),
                        block_lag1=np.stack([blk[k][0] for k in names]), block_lag96=np.stack([blk[k][2] for k in names]),
                        cmi_lags=np.array(list(KEY_LAGS)), cmi_excess=np.stack([cmi[l] - cmi[2688] for l in KEY_LAGS]),
                        cmi_raw=np.stack([cmi[l] for l in KEY_LAGS]), cmi_null=cmi[2688])
    log(f"  A: multires done {tm()} s")

    # 7) linear information: horizon x lookback (raw family) + seasonal complementarity, sample stations
    smp = d.station_sample(240)
    cols = np.concatenate([smp, smp + N])
    gD = acov(Z[a:b][:, cols], M2[a:b][:, cols], 700, center=False, biased=True)[0].T
    gC = acov(Z[c0:c1][:, cols], M2[c0:c1][:, cols], 700, center=False, biased=True)[0].T
    bank, seas = representation_bank()
    r2 = {}
    for h in HORIZONS:
        reps_h = {f"raw_{L}": bank[f"raw_{L}"] for L in RAW_FAMILY}
        reps_h.update(seas[h])
        for nm, v in lin_info_multi(gD, gC, reps_h, h).items():
            r2[(h, nm)] = v
    reps_names = [f"raw_{L}" for L in RAW_FAMILY] + list(seas[1])
    R2f = np.array([[r2[(h, r)][0] for r in reps_names] for h in HORIZONS])   # (H, R, 2S)
    R2o = np.array([[r2[(h, r)][1] for r in reps_names] for h in HORIZONS])
    # chronological out-of-sample chain for knee stability: reference and predictor fitted on block i, evaluated on block i+1
    R2blk = {}
    bn = list(BLOCKS)
    for i in range(len(bn) - 1):
        (p, q), (p2, q2) = BLOCKS[bn[i]], BLOCKS[bn[i + 1]]
        mub = d.seasonal_ref(d.flows, (p, q))
        zb = _series(d.flows - mub[d.key])[:, cols]
        gf = acov(zb[p:q], M2[p:q][:, cols], 700, center=False, biased=True)[0].T
        ge = acov(zb[p2:q2], M2[p2:q2][:, cols], 700, center=False, biased=True)[0].T
        rr = [lin_info_multi(gf, ge, {f"raw_{L}": bank[f"raw_{L}"] for L in RAW_FAMILY}, h) for h in HORIZONS]
        R2blk[f"{bn[i]}->{bn[i + 1]}"] = np.array([[rr[k][f"raw_{L}"][1] for L in RAW_FAMILY] for k in range(len(HORIZONS))])
    def knee(R):  # R (H, L, S) -> (H, S): smallest L reaching 95% of the maximum over L (NaN when max skill <= 0.005)
        mx = R.max(1, keepdims=True)
        okk = R >= 0.95 * mx
        k = np.array(RAW_FAMILY, float)[okk.argmax(1)]
        return np.where(mx[:, 0] > 0.005, k, np.nan)
    nraw = len(RAW_FAMILY)
    kn_o = knee(R2o[:, :nraw]); kn_f = knee(R2f[:, :nraw])
    res["lookback_knee_oos"] = {str(h): dict(median=float(np.nanmedian(kn_o[i])), q25=float(np.nanpercentile(kn_o[i], 25)),
                                             q75=float(np.nanpercentile(kn_o[i], 75)), n_defined=int(np.isfinite(kn_o[i]).sum()))
                                for i, h in enumerate(HORIZONS)}
    res["lookback_knee_insample_D"] = {str(h): float(np.nanmedian(kn_f[i])) for i, h in enumerate(HORIZONS)}
    res["lookback_knee_blocks"] = {nm: {str(h): float(np.nanmedian(knee(R)[i])) for i, h in enumerate(HORIZONS)} for nm, R in R2blk.items()}
    res["r2_oos_blocks_median"] = {nm: {str(h): {f"raw_{L}": float(np.median(R[i, j])) for j, L in enumerate(RAW_FAMILY)}
                                        for i, h in enumerate(HORIZONS)} for nm, R in R2blk.items()}
    res["r2_oos_median"] = {str(h): {r: median_ci(R2o[i, j]) for j, r in enumerate(reps_names)} for i, h in enumerate(HORIZONS)}
    res["r2_insample_median"] = {str(h): {r: float(np.median(R2f[i, j])) for j, r in enumerate(reps_names)} for i, h in enumerate(HORIZONS)}
    j16, j16s = reps_names.index("raw_16"), reps_names.index("raw16+seasonal_7")
    gain_o = R2o[:, j16s] - R2o[:, j16]; gain_f = R2f[:, j16s] - R2f[:, j16]
    res["seasonal_complementarity_gain"] = {str(h): dict(oos=median_ci(gain_o[i]), insample=median_ci(gain_f[i])) for i, h in enumerate(HORIZONS)}
    np.savez_compressed(out / "lininfo.npz", reps=np.array(reps_names), horizons=np.array(HORIZONS), R2f=R2f, R2o=R2o,
                        Lfam=np.array(RAW_FAMILY), sample=d.st[smp], knee_o=kn_o,
                        **{f"blk_{k.replace('->', '_')}": v for k, v in R2blk.items()})
    log(f"  A: linear information done {tm()} s")

    # 8) horizon x lag relevance (median residual correlation between target bin and history lag j)
    rel = np.stack([np.median(acf_res[h:h + 672], 1) for h in HORIZONS])         # lag h-1+j, j = 1..672
    np.save(out / "horizon_lag_relevance.npy", rel)

    # 9) memory groups: features on discovery (fit) and confirmation (own reference)
    def feats(acf_s, acf_hh, acf_dd, per):
        f = [acf_s[l, :N] / 2 + acf_s[l, N:] / 2 for l in (1, 2, 4, 16, 96, 672)]
        f += [acf_dd[1, :N] / 2 + acf_dd[1, N:] / 2, acf_dd[7, :N] / 2 + acf_dd[7, N:] / 2, per[:N] / 2 + per[N:] / 2]
        return np.column_stack(f)
    FD = feats(acf_res, acf_h, acf_d, per_raw)
    muC = d.seasonal_ref(d.flows, (c0, c1)); ZC = _series(d.flows - muC[d.key])
    acf_C_own = to_np(acf(ZC[c0:c1], M2[c0:c1], 700)[0])
    ldC = d.lday[c0:c1] - d.lday[c0]; ndC = int(ldC.max()) + 1
    ZdC = torch.zeros(ndC, ZC.shape[1], device=dev).index_add_(0, ldC, ZC[c0:c1] * d.fv[c0:c1, None])
    nvC = torch.zeros(ndC, device=dev).index_add_(0, ldC, d.fv[c0:c1].float())
    naC = torch.zeros(ndC, device=dev).index_add_(0, ldC, torch.ones(c1 - c0, device=dev))
    dvC = (nvC == naC) & (naC >= 92); dvC[0] = False; dvC[-1] = False
    acf_dC = to_np(acf(ZdC, dvC[:, None].expand(-1, ZdC.shape[1]), 21)[0])
    PC = psd(X[c0:c1], M2[c0:c1]); fC = np.fft.rfftfreq(c1 - c0, d=1 / 96)
    harmC = np.zeros(len(fC), bool)
    baseC = (c1 - c0) / (7 * DAY)
    for kk in range(1, 85):
        c = int(round(kk * baseC)); harmC[max(c - 1, 1):c + 2] = True
    perC = to_np(PC[torch.as_tensor(harmC, device=dev)].sum(0)); del PC
    FC = feats(acf_C_own, None, acf_dC, perC)
    km, sc, k, sil = kmeans_select(FD)
    labD = km.labels_
    labC_assign = km.predict(sc.transform(FC))
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    kmC = KMeans(k, n_init=10, random_state=SEED).fit(sc.transform(FC))
    res["memory_groups"] = dict(k=k, silhouette=sil, consistency_D_centroids_on_C=float((labD == labC_assign).mean()),
                                ari_D_vs_C_own=float(adjusted_rand_score(labD, kmC.labels_)),
                                sizes=np.bincount(labD).tolist(),
                                centroids_raw=sc.inverse_transform(km.cluster_centers_).round(4).tolist(),
                                feature_names=["acf1", "acf2", "acf4", "acf16", "acf96", "acf672", "daily_acf1", "daily_acf7", "periodic_share"])
    np.savez_compressed(out / "memory_groups.npz", labels=labD, labels_C=labC_assign, FD=FD, FC=FC, lat=d.lat, lon=d.lon,
                        prof=np.stack([np.median(acf_res[1:673, :N][:, labD == c] / 2 + acf_res[1:673, N:][:, labD == c] / 2, 1) for c in range(k)]))
    log(f"  A: memory groups done {tm()} s")

    res["findings"] = findings(res)
    res["elapsed_s"] = tm()
    jdump(res, out / "result.json")
    return res


def findings(r):
    F = []
    ko = r["lookback_knee_oos"]
    k1, k12 = ko["1"]["median"], ko["12"]["median"]
    blk = r["lookback_knee_blocks"]
    same_dir = bool(k12 != k1 and all(np.sign(v["12"] - v["1"]) == np.sign(k12 - k1) for v in blk.values()))
    ratio = max(k1, k12) / max(min(k1, k12), 1)
    F.append(finding("D-A1", "Lookback knee differs by horizon", f"median OOS lookback knee h=1: {k1:g} steps, h=12: {k12:g} steps; blocks {blk}",
                     f"ratio {ratio:.2f}", "IQR across sample stations in result.json", f"block-consistent direction: {same_dir}",
                     "candidate" if ratio >= 2 and same_dir else "inconclusive" if ratio >= 1.5 else "rejected",
                     confounding="linear residual predictor only; nonlinear memory not captured",
                     intervention="horizon-specific lookback / multi-scale encoder", smallest_test="C5 matched lookback ablation per horizon",
                     priority="high", cost="low", hypothesis="H-A1"))
    mg = r["memory_groups"]
    ok = max(mg["silhouette"].values()) >= 0.25
    cons = mg["consistency_D_centroids_on_C"]
    F.append(finding("D-A2", "Station temporal-dependence groups", f"k={mg['k']}, sizes {mg['sizes']}, silhouette {max(mg['silhouette'].values()):.3f}, "
                     f"D-centroid consistency on C {cons:.2f}, ARI {mg['ari_D_vs_C_own']:.2f}", f"silhouette {max(mg['silhouette'].values()):.3f}",
                     "single fit (no bootstrap of clustering)", f"consistency {cons:.2f}",
                     "candidate" if ok and cons >= 0.7 else "inconclusive", confounding="activity level drives ACF magnitude",
                     intervention="station-group conditioning / embeddings", smallest_test="C5 station-embedding ablation", priority="medium",
                     cost="low", hypothesis="H-A2"))
    g = r["seasonal_complementarity_gain"]
    pos = [h for h in g if g[h]["oos"][1] > 0 and g[h]["oos"][0] >= 0.005 and g[h]["insample"][0] > 0]
    F.append(finding("D-A3", "Same-slot previous-day lags complement the short window",
                     "median OOS R2 gain raw16+seasonal7 vs raw16: " + ", ".join(f"h={h}: {g[h]['oos'][0]:.4f} [{g[h]['oos'][1]:.4f},{g[h]['oos'][2]:.4f}]" for h in g),
                     f"max median gain {max(v['oos'][0] for v in g.values()):.4f}", "station bootstrap 95% CI", "discovery in-sample and confirmation OOS",
                     "candidate" if pos else "rejected", confounding="residual weekly level shifts", intervention="explicit seasonal-lag channels",
                     smallest_test="C5 seasonal-lag channel ablation", priority="high", cost="low", hypothesis="H-A3"))
    s1 = r["seasonal_null_share_lag1"][0]
    F.append(finding("D-A4", "Raw dependence is largely seasonal", f"median seasonal-Poisson-null share of raw lag-1 ACF {s1:.2f}; "
                     f"raw lag-1 {r['acf_key_lags']['raw']['1'][0]:.3f} vs residual {r['acf_key_lags']['residual']['1'][0]:.3f}",
                     f"share {s1:.2f}", "station bootstrap CI in result.json", f"confirmation residual lag-1 {r['acf_key_lags']['residual_confirmation']['1'][0]:.3f}",
                     "candidate" if s1 >= 0.5 else "rejected", intervention="report deseasonalised diagnostics; seasonal reference as baseline input",
                     smallest_test="C3 seasonal-reference baseline", priority="high", cost="none", hypothesis="H-A4"))
    dm = r["operational_mask_abs_diff_lag1"]
    F.append(finding("D-A5", "Temporal dependence sensitivity to unreliable status periods", f"median |delta lag-1 ACF| operational-only vs all valid {dm['median']:.4f}; "
                     f"{100 * dm['frac_gt_0p05']:.1f}% stations > 0.05", f"{dm['median']:.4f}", "distribution over stations", "discovery only",
                     "candidate" if dm["frac_gt_0p05"] >= 0.1 else "rejected", intervention="reliability-masked temporal encoder",
                     smallest_test="C5 reliability-mask ablation", priority="medium", cost="low", hypothesis="H-A1/H5"))
    return F


# ---------------------------------------------------------------- figures (from saved arrays only)
def figures(root, figdir):
    import json
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from . import figs as G
    G.setup()
    o = root / EXP
    r = json.loads((o / "result.json").read_text(encoding="utf-8"))
    A = np.load(o / "acf.npz")
    made = []
    lag_h = np.arange(A["raw"].shape[0]) / 4

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    s = slice(1, None)
    G.band(ax, lag_h[s], A["raw"][s], A["raw_q"][:, s], G.CAT[0], "raw counts")
    G.band(ax, lag_h[s], A["null"][s], A["null_q"][:, s], "#8c8c8c", "seasonal-Poisson null (no short memory)", ls="--")
    G.band(ax, lag_h[s], A["res"][s], A["res_q"][:, s], G.CAT[1], "residual after discovery seasonal reference")
    ax.plot(lag_h[s], A["res_C"][s], color=G.CAT[1], ls=":", lw=1.2, label="residual, confirmation block (out-of-block reference)")
    ax.axhline(0, color="#666", lw=0.6)
    G.lag_axis(ax); ax.set_ylabel("Autocorrelation (median, IQR band)")
    ax.set_title("Station flow autocorrelation: raw, seasonal null and deseasonalised")
    ax.legend(loc="upper right", fontsize=7)
    made.append(G.save(fig, figdir, "c1a_01_acf_raw_null_residual",
                       G.NOTE + f" Departures and arrivals pooled over {len(A['activity'])} stations; discovery block."))

    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    order = np.argsort(-A["activity"])
    xe = np.arange(0.5, 673.5)
    for ax, key, ttl in ((axs[0], "heat_dep", "Departures"), (axs[1], "heat_arr", "Arrivals")):
        H = A[key].astype(float)[order]
        im = ax.pcolormesh(xe, np.arange(H.shape[0] + 1), H, cmap=G.DIV, norm=TwoSlopeNorm(0, -0.15, 0.4), shading="flat", rasterized=True)
        ax.set_xscale("log"); ax.set_xticks([1, 4, 24, 96, 672]); ax.set_xticklabels(["15m", "1h", "6h", "1d", "7d"])
        ax.set_title(ttl); ax.set_xlabel("Lag"); ax.grid(False)
    axs[0].set_ylabel("Station rank by training activity (busiest at top)"); axs[0].invert_yaxis()
    fig.colorbar(im, ax=axs, shrink=0.8, label="Residual autocorrelation")
    made.append(G.save(fig, figdir, "c1a_02_station_lag_heatmap", G.NOTE + " Residual = count minus discovery daytype x slot reference."))

    rel = np.load(o / "horizon_lag_relevance.npy")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    im = ax.pcolormesh(np.arange(0.5, 673.5), np.arange(5), rel, cmap=G.DIV, norm=TwoSlopeNorm(0, -0.05, max(0.06, rel.max())), shading="flat")
    ax.set_xscale("log"); ax.set_xticks([1, 4, 24, 96, 672]); ax.set_xticklabels(["15m", "1h", "6h", "1d", "7d"])
    ax.set_yticks(np.arange(4) + 0.5); ax.set_yticklabels([G.HLAB[h] for h in HORIZONS]); ax.grid(False)
    ax.set_xlabel("History lag before the origin"); ax.set_ylabel("Horizon")
    ax.set_title("Target-history residual correlation by horizon (median over station-channels)")
    fig.colorbar(im, ax=ax, label="Correlation")
    made.append(G.save(fig, figdir, "c1a_03_horizon_lag_relevance"))

    L = np.load(o / "lininfo.npz")
    Lf = L["Lfam"]; nraw = len(Lf)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for i, h in enumerate(HORIZONS):
        Ro = L["R2o"][i, :nraw]; Rf = L["R2f"][i, :nraw]
        axs[0].plot(Lf / 4, np.median(Ro, 1), color=G.HCOL[h], marker="o", ms=3, label=G.HLAB[h])
        axs[0].fill_between(Lf / 4, np.percentile(Ro, 25, 1), np.percentile(Ro, 75, 1), color=G.HCOL[h], alpha=0.12, lw=0)
        axs[1].plot(Lf / 4, np.median(Rf, 1), color=G.HCOL[h], marker="o", ms=3, label=G.HLAB[h])
    for ax, t in zip(axs, ("Confirmation block (out-of-block)", "Discovery block (in-sample)")):
        G.lag_axis(ax); ax.set_xlabel("Contiguous lookback length"); ax.set_title(t)
    axs[0].set_ylabel("Skill vs seasonal reference (1 - MSE/MSE_ref)")
    axs[0].legend(title="Horizon", fontsize=7)
    made.append(G.save(fig, figdir, "c1a_04_lookback_information",
                       G.NOTE + f" Closed-form linear predictor of the residual (Yule-Walker), {L['R2o'].shape[-1] // 2} sampled stations x 2 channels; median, IQR."))

    Sp = np.load(o / "spectra.npz")
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    f = Sp["f"]; k = f > 0
    ax.loglog(f[k], Sp["raw_med"][k], color=G.CAT[0], lw=0.8, label="raw (station median)")
    ax.loglog(f[k], Sp["res_med"][k], color=G.CAT[1], lw=0.8, label="residual (station median)")
    ax.loglog(f[k], Sp["net"][k], color="#666", lw=0.6, alpha=0.7, label="network total")
    for x, t in ((1 / 7, "1/wk"), (1, "1/d"), (2, "2/d"), (3, "3/d")):
        ax.axvline(x, color="#bbb", lw=0.5, ls=":"); ax.text(x, ax.get_ylim()[1], t, fontsize=6, ha="center", va="bottom")
    ax.set_xlabel("Frequency (cycles per day)"); ax.set_ylabel("Normalised power")
    ax.set_title("Periodogram of station flows (discovery block)"); ax.legend(fontsize=7)
    made.append(G.save(fig, figdir, "c1a_05_spectrum"))

    Wv = np.load(o / "wavelet.npz")
    st = Wv["stations"]; per = Wv["periods_h"]
    fig, axs = plt.subplots(len(st), 2, figsize=(9, 2.2 * len(st)), sharex=True, sharey=True)
    for i, s_ in enumerate(st):
        for j, kind in enumerate(("raw", "res")):
            P = Wv[f"{kind}_{s_}"]
            ax = axs[i, j]
            ax.pcolormesh(np.arange(P.shape[1]) / 96, per, np.log10(P + 1e-3), cmap=G.SEQ, shading="auto", rasterized=True)
            ax.set_yscale("log"); ax.set_yticks([1, 6, 24, 168]); ax.set_yticklabels(["1h", "6h", "1d", "7d"]); ax.grid(False)
            if i == 0:
                ax.set_title("Raw counts" if kind == "raw" else "Residual")
        axs[i, 0].set_ylabel(f"node {Wv['node_index'][i]}\nperiod")
    axs[-1, 0].set_xlabel("Days from 2025-04-07 (local midnight)"); axs[-1, 1].set_xlabel("Days from 2025-04-07 (local midnight)")
    fig.suptitle("Morlet wavelet power, stations nearest activity quantiles 0.1 / 0.5 / 0.9 (>=95% operational)", fontsize=9)
    made.append(G.save(fig, figdir, "c1a_06_wavelet_representative"))

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    lh = np.arange(len(A["acf_h"]))
    G.band(axs[0], lh[1:], A["acf_h"][1:], A["acf_h_q"][:, 1:], G.CAT[0], "hourly residual")
    axs[0].set_xscale("log"); axs[0].set_xlabel("Lag (hours)"); axs[0].set_ylabel("Residual autocorrelation"); axs[0].set_title("Hourly sums")
    ld = np.arange(len(A["acf_d"]))
    G.band(axs[1], ld[1:], A["acf_d"][1:], A["acf_d_q"][:, 1:], G.CAT[2], "daily residual")
    axs[1].set_xlabel("Lag (days)"); axs[1].set_title("Local-day sums")
    for ax in axs:
        ax.axhline(0, color="#666", lw=0.6)
    made.append(G.save(fig, figdir, "c1a_07_multiresolution_acf"))

    Mg = np.load(o / "memory_groups.npz")
    lab = Mg["labels"]; k = int(lab.max()) + 1
    fig = plt.figure(figsize=(10, 3.6))
    ax = fig.add_subplot(1, k + 1, 1)
    for g in range(k):
        ax.plot(np.arange(1, 673) / 4, Mg["prof"][g], color=G.CAT[g], label=f"group {g} (n={(lab == g).sum()})")
    G.lag_axis(ax); ax.axhline(0, color="#666", lw=0.6); ax.set_ylabel("Median residual ACF"); ax.legend(fontsize=6)
    ax.set_title("Temporal-dependence groups")
    axes = [fig.add_subplot(1, k + 1, g + 2) for g in range(k)]
    G.small_multiple_map(fig, axes, Mg["lat"], Mg["lon"], lab)
    made.append(G.save(fig, figdir, "c1a_08_memory_groups",
                       G.NOTE + f" k-means (k={k}, silhouette-selected) on discovery features; D-centroid consistency on confirmation = "
                       f"{r['memory_groups']['consistency_D_centroids_on_C']:.2f}."))

    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4))
    bl = A["block_lag1"]
    axs[0].scatter(bl[0], bl[-1], s=4, c=G.CAT[0], lw=0, alpha=0.6)
    lim = [min(bl.min(), -0.05), bl.max()]
    axs[0].plot(lim, lim, color="#999", lw=0.6)
    axs[0].set_xlabel("Residual lag-1 ACF, block B1"); axs[0].set_ylabel("Residual lag-1 ACF, block B4")
    axs[0].set_title("Station-channel memory, first vs last block")
    Mx = np.array(r["block_station_rank_spearman"]["1"]["matrix"], float)
    im = axs[1].imshow(Mx, cmap=G.SEQ, vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            axs[1].text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if Mx[i, j] > 0.6 else "#191919")
    axs[1].set_xticks(range(4)); axs[1].set_xticklabels(list(BLOCKS)); axs[1].set_yticks(range(4)); axs[1].set_yticklabels(list(BLOCKS)); axs[1].grid(False)
    axs[1].set_title("Spearman rank agreement, lag-1 ACF")
    made.append(G.save(fig, figdir, "c1a_09_block_stability", G.NOTE + " Blocks B1-B4 = 4 x 76 days; each block uses its own seasonal reference."))

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    lags = A["cmi_lags"]
    ex = A["cmi_excess"]
    ax.plot(lags / 4, np.median(ex, 1), color=G.CAT[0], marker="o", ms=3, label="CMI(lag) - CMI(28-day same-slot null)")
    ax.fill_between(lags / 4, np.percentile(ex, 25, 1), np.percentile(ex, 75, 1), color=G.CAT[0], alpha=0.15, lw=0)
    ax.axhline(0, color="#666", lw=0.6)
    G.lag_axis(ax); ax.set_ylabel("Excess conditional MI (bits)")
    ax.set_title("Nonlinear lagged dependence beyond the seasonal null"); ax.legend(fontsize=7)
    made.append(G.save(fig, figdir, "c1a_10_conditional_mi", G.NOTE + " Counts capped at 4; strata = 2-hour group x workday/off-day; Miller-Madow corrected."))
    return made
