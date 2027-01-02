"""UM-C1-D Regime intelligence: calendar regimes vs empirically discovered day regimes, regime-dependent temporal
dependence, permutation-calibrated change points on station activity shares, rolling dependence (training only)."""

import numpy as np
import torch

from .common import DAY, PERIODS, SEED, Timer, bh, finding, jdump, kmeans_select, median_ci, to_np

EXP = "UM-C1-D"
MIN_SEG = 14
N_PERM = 200

PREREG = dict(
    experiment_id=EXP, question="Are temporal/spatial mechanisms stable or do they change across identifiable conditions?",
    hypotheses={"H-D1": "short-term residual dependence differs across time-of-day/day-type regimes",
                "H-D2": "high- and low-activity periods have different temporal signatures",
                "H-D3": "some stations show structural changes not explained by calendar seasonality or reported closures"},
    variables="flows, discovery residuals, local calendar, reported-closure bit",
    population="training; complete local days (DST-change and partial days excluded) for day regimes and change points",
    measurements="pooled lag-1 residual autocorrelation by regime; k-means day-profile regimes (fit discovery, assign confirmation) vs "
                 "calendar labels (ARI); CUSUM single-change statistic on deseasonalised log activity share with week-block permutation p-values, BH-FDR",
    controls="calendar-defined regimes; week-block permutation null; closure-fraction change at the detected date",
    minimum_effects={"H-D1": "AM-peak minus night median lag-1 residual ACF |diff| >= 0.05 with CI excluding 0, same sign in confirmation",
                     "H-D2": "high minus low network-anomaly hours |diff| >= 0.05, CI excluding 0, same sign in confirmation",
                     "H-D3": ">= 5% of stations with an FDR-significant, abrupt (step SSE <= 0.8 x linear-trend SSE) level shift >= 0.25 log-share not coincident with a closure-fraction change"},
    uncertainty="station bootstrap for medians; permutation for change points",
    acceptance="candidate only if criteria hold; empirical regimes count as distinct only if ARI with calendar < 0.8 and assignment is stable",
    budget="< 4 min L4")


def _day_matrix(d, x):
    """Local-day x slot sums of x (T,) restricted to complete days with 96 slots and valid flows. Returns (days, mat)."""
    nd = int(d.lday.max()) + 1
    cnt = torch.zeros(nd, device=x.device).index_add_(0, d.lday, torch.ones_like(x))
    val = torch.zeros(nd, device=x.device).index_add_(0, d.lday, d.fv.float())
    ok = (cnt == 96) & (val == 96)
    ok[0] = False; ok[-1] = False
    M = torch.zeros(nd * 96, device=x.device).index_add_(0, d.lday * 96 + d.slot, x).reshape(nd, 96)
    days = torch.nonzero(ok).squeeze(1)
    return to_np(days), to_np(M[days])


def run(ctx):
    d, dev, log, tm = ctx.d, ctx.device, ctx.log, Timer()
    out = ctx.expdir(EXP)
    N, T = d.N, d.T
    mu, z = d.ref_D()
    m = d.flow_mask()
    res = {"n_stations": N}

    # 1) calendar structure: network day x slot matrix, weekday/off-day station profile similarity, monthly shapes
    tot = d.flows.sum((1, 2))
    days, M = _day_matrix(d, tot)
    first_step = np.array([int(np.argmax(d.np_lday == dd)) for dd in days])
    dtype_day = d.np_daytype[first_step + 48]
    month = d.np_month[first_step + 48]
    prof = mu.sum(-1)                                                           # (288, N)
    wk, off = prof[:96], prof[192:]
    def nz(p):
        p = p / p.sum(0, keepdim=True).clamp(min=1e-9)
        return (p - p.mean(0)) / p.std(0).clamp(min=1e-12)
    sim = to_np((nz(wk) * nz(off)).mean(0))
    res["weekday_offday_profile_corr"] = median_ci(sim)
    shapes = {}
    for mo in np.unique(month):
        s = (month == mo) & (dtype_day == 0)
        if s.sum() >= 5:
            shapes[int(mo)] = (M[s] / M[s].sum(1, keepdims=True)).mean(0)
    res["monthly_daily_volume"] = {int(mo): float(M[month == mo].sum(1).mean()) for mo in np.unique(month)}

    # 2) regime-dependent temporal dependence: pooled lag-1 residual autocorrelation within regimes (by station)
    zs = z.sum(-1)
    sd = torch.sqrt(((zs ** 2) * m).sum(0) / m.sum(0).clamp(min=1)).clamp(min=1e-6)
    zn = zs / sd                                                                  # used for rolling statistics only
    hr = d.hour[1:]; dt = d.daytype[1:]
    regs = {"am_peak_workday": (dt == 0) & (hr >= 7) & (hr < 10), "midday_workday": (dt == 0) & (hr >= 10) & (hr < 16),
            "pm_peak_workday": (dt == 0) & (hr >= 16) & (hr < 20), "evening": hr >= 20, "night": hr < 6,
            "offday_daytime": (dt > 0) & (hr >= 10) & (hr < 18)}
    reg_out = {}
    for per, (a, b) in PERIODS.items():
        mu_p = d.seasonal_ref(d.flows, (a, b))                                    # own-period calendar reference
        zp = (d.flows - mu_p[d.key]).sum(-1)
        x, y = zp[1:], zp[:-1]
        mm = m[1:] & m[:-1]
        netp = (zp * m).sum(1)[1:]
        q1, q2 = torch.quantile(netp[a:b - 1], torch.tensor([1 / 3, 2 / 3], device=dev))
        r_all = dict(regs, high_activity_anomaly=netp >= q2, low_activity_anomaly=netp <= q1)
        reg_out[per] = {}
        for nm, msk in r_all.items():
            w = msk.clone(); w[:a] = False; w[b - 1:] = False
            ww = (mm & w[:, None]).float()
            n_ = ww.sum(0).clamp(min=1)
            xm, ym = (x * ww).sum(0) / n_, (y * ww).sum(0) / n_
            xc, yc = (x - xm) * ww, (y - ym) * ww
            reg_out[per][nm] = to_np((xc * yc).sum(0) / torch.sqrt((xc ** 2).sum(0) * (yc ** 2).sum(0)).clamp(min=1e-9))
    res["lag1_resid_acf_by_regime"] = {per: {k: median_ci(v) for k, v in dct.items()} for per, dct in reg_out.items()}
    def dif(per, a_, b_):
        x = reg_out[per][a_] - reg_out[per][b_]
        return median_ci(x)
    res["regime_contrasts"] = {per: {"am_peak_minus_night": dif(per, "am_peak_workday", "night"),
                                     "high_minus_low_activity": dif(per, "high_activity_anomaly", "low_activity_anomaly"),
                                     "offday_minus_midday_workday": dif(per, "offday_daytime", "midday_workday")} for per in PERIODS}
    log(f"  D: regimes {tm()} s")

    # 3) empirical day regimes vs calendar
    shape = M / M.sum(1, keepdims=True)
    ok_day = np.array([d.np_lday[first_step[i]] for i in range(len(days))])
    inD = first_step < PERIODS["discovery"][1]
    km, sc, k, sil = kmeans_select(shape[inD])
    lab = np.empty(len(days), int); lab[inD] = km.labels_; lab[~inD] = km.predict(sc.transform(shape[~inD]))
    from sklearn.metrics import adjusted_rand_score
    cal = np.where(dtype_day == 0, 0, 1)
    runs = []
    cur = 1
    for i in range(1, len(lab)):
        if lab[i] == lab[i - 1] and ok_day[i] == ok_day[i - 1] + 1:
            cur += 1
        else:
            runs.append(cur); cur = 1
    runs.append(cur)
    trans = np.zeros((k, k))
    for i in range(1, len(lab)):
        if ok_day[i] == ok_day[i - 1] + 1:
            trans[lab[i - 1], lab[i]] += 1
    res["day_regimes"] = dict(k=k, silhouette=sil, n_days=int(len(days)), ari_vs_workday_offday=float(adjusted_rand_score(cal, lab)),
                              ari_discovery=float(adjusted_rand_score(cal[inD], lab[inD])), ari_confirmation=float(adjusted_rand_score(cal[~inD], lab[~inD])),
                              contingency=[[int(((lab == c) & (cal == j)).sum()) for j in (0, 1)] for c in range(k)],
                              by_month={int(mo): np.bincount(lab[month == mo], minlength=k).tolist() for mo in np.unique(month)},
                              run_length_mean=float(np.mean(runs)), transition=(trans / np.maximum(trans.sum(1, keepdims=True), 1)).round(3).tolist())

    # 4) change points on deseasonalised log activity share (complete days), week-block permutation, BH
    st_day = torch.zeros(int(d.lday.max()) + 1, N, device=dev).index_add_(0, d.lday, d.flows.sum(-1))[torch.as_tensor(days, device=dev)]
    netd = st_day.sum(1, keepdim=True)
    share = torch.log1p(st_day) - torch.log(netd.clamp(min=1))
    dtt = torch.as_tensor(np.where(dtype_day == 0, 0, 1), device=dev)
    for c in (0, 1):
        sel = dtt == c
        share[sel] -= share[sel].mean(0)
    X = share.T                                                               # (N, Dn)
    Dn = X.shape[1]
    def cusum(Y):
        Yc = Y - Y.mean(-1, keepdim=True)
        S = Yc.cumsum(-1)
        k_ = torch.arange(1, Dn + 1, device=Y.device, dtype=Y.dtype)
        w = torch.sqrt(k_ * (Dn - k_)).clamp(min=1e-9) / Dn
        sig = (Y[..., 1:] - Y[..., :-1]).abs().median(-1, keepdim=True).values / 0.6745 / np.sqrt(2) + 1e-6
        stat = (S.abs() / (sig * np.sqrt(Dn)) / w)
        stat[..., :MIN_SEG] = 0; stat[..., Dn - MIN_SEG:] = 0
        return stat.max(-1)
    obs, arg = cusum(X)
    nb = Dn // 7
    g = torch.Generator(device="cpu").manual_seed(SEED)
    null = []
    for _ in range(N_PERM):
        perm = torch.randperm(nb, generator=g)
        idx = torch.cat([(perm[:, None] * 7 + torch.arange(7)[None]).reshape(-1), torch.arange(nb * 7, Dn)]).to(dev)
        null.append(cusum(X[:, idx])[0])
    null = torch.stack(null)
    p = to_np(((null >= obs[None]).sum(0) + 1).float() / (N_PERM + 1))
    rej = bh(p, 0.05)
    kk = to_np(arg)
    Xn = to_np(X)
    shift = np.array([Xn[i, kk[i] + 1:].mean() - Xn[i, :kk[i] + 1].mean() for i in range(N)])
    closed = d.bit("reported_closed").float()
    cl_day = torch.zeros(int(d.lday.max()) + 1, N, device=dev).index_add_(0, d.lday, closed)[torch.as_tensor(days, device=dev)] / 96
    cln = to_np(cl_day.T)
    w14 = 14
    dclose = np.array([abs(cln[i, kk[i] + 1:kk[i] + 1 + w14].mean() - cln[i, max(0, kk[i] + 1 - w14):kk[i] + 1].mean()) for i in range(N)])
    big = np.abs(shift) >= 0.25
    tt_ = np.arange(Dn)
    abrupt = np.zeros(N, bool)
    for i in range(N):
        y_ = Xn[i]; k_ = kk[i] + 1
        sse_step = ((y_[:k_] - y_[:k_].mean()) ** 2).sum() + ((y_[k_:] - y_[k_:].mean()) ** 2).sum()
        cf = np.polyfit(tt_, y_, 1); sse_lin = ((y_ - np.polyval(cf, tt_)) ** 2).sum()
        abrupt[i] = sse_step <= 0.8 * sse_lin
    unexpl = rej & big & abrupt & (dclose < 0.2)
    res["change_points"] = dict(n_days=int(Dn), fdr_significant=int(rej.sum()), frac_significant=float(rej.mean()),
                                significant_and_shift_ge_0p25=int((rej & big).sum()), gradual_drift=int((rej & big & ~abrupt).sum()),
                                coincident_with_closure_change=int((rej & big & abrupt & (dclose >= 0.2)).sum()),
                                unexplained_frac=float(unexpl.mean()),
                                change_month_hist={int(mo): int(((month[kk] == mo) & unexpl).sum()) for mo in np.unique(month)})
    log(f"  D: change points {tm()} s")

    # 5) rolling 14-day windows (step 7 days): median lag-1 residual ACF, median geo-kNN hourly residual corr, network volume
    order = np.argsort(d.dist, 1)[:, 1:6]
    roll = []
    for s0 in range(0, T - 14 * DAY + 1, 7 * DAY):
        a, b = s0, s0 + 14 * DAY
        mm = (m[a + 1:b] & m[a:b - 1])
        ac = (zn[a + 1:b] * zn[a:b - 1] * mm).sum(0) / mm.sum(0).clamp(min=1)
        H = (b - a) // 4
        zh = zs[a:b].reshape(H, 4, N).sum(1)
        zh = (zh - zh.mean(0)) / zh.std(0).clamp(min=1e-6)
        c = (zh[:, torch.as_tensor(np.repeat(np.arange(N), 5), device=dev)] * zh[:, torch.as_tensor(order.ravel(), device=dev)]).mean(0)
        roll.append([a, float(ac.median()), float(c.median()), float(d.flows[a:b].sum() / 14)])
    res["rolling"] = dict(cols=["start_step", "median_lag1_resid_acf", "median_geo5_hourly_resid_corr", "network_trips_per_day"], rows=roll)
    np.savez_compressed(out / "regime.npz", days=days, M=M, dtype_day=dtype_day, month=month, lab=lab, sim=sim, lat=d.lat, lon=d.lon,
                        shapes=np.array([shapes[k_] for k_ in sorted(shapes)]), shape_months=np.array(sorted(shapes)),
                        cp_stat=to_np(obs), cp_p=p, cp_rej=rej, cp_arg=kk, cp_shift=shift, cp_unexpl=unexpl, X=Xn.astype(np.float32),
                        roll=np.array(roll), first_step=first_step,
                        **{f"reg_{per}_{nm}": v for per, dct in reg_out.items() for nm, v in dct.items()})
    res["findings"] = findings(res)
    res["elapsed_s"] = tm()
    jdump(res, out / "result.json")
    return res


def findings(r):
    F = []
    rc = r["regime_contrasts"]
    for fid, key, hyp, title in (("D-D1", "am_peak_minus_night", "H-D1", "Short-term dependence differs by time of day"),
                                 ("D-D2", "high_minus_low_activity", "H-D2", "Short-term dependence differs between high and low activity")):
        dD, dC = rc["discovery"][key], rc["confirmation"][key]
        ok = abs(dC[0]) >= 0.05 and (dC[1] > 0 or dC[2] < 0) and np.sign(dD[0]) == np.sign(dC[0])
        F.append(finding(fid, title, f"median station difference in pooled lag-1 residual ACF: discovery {dD}, confirmation {dC}",
                         f"{dC[0]:.3f}", "station bootstrap", "discovery vs confirmation", "candidate" if ok else "rejected",
                         confounding="regime noise level differs (count magnitude)", intervention="regime-conditioned temporal encoder (time-of-day embedding gating)",
                         smallest_test="C5 add calendar-conditioned gating vs plain calendar features", priority="medium", cost="low", hypothesis=hyp))
    cp = r["change_points"]
    F.append(finding("D-D3", "Station structural changes beyond calendar and closures",
                     f"{cp['fdr_significant']} stations FDR-significant ({100 * cp['frac_significant']:.1f}%); {cp['significant_and_shift_ge_0p25']} with shift >= 0.25 log-share; "
                     f"{cp['gradual_drift']} gradual drifts (step not better than linear trend); {cp['coincident_with_closure_change']} abrupt and coincident with closure-fraction change; abrupt unexplained {100 * cp['unexplained_frac']:.1f}%",
                     f"{100 * cp['unexplained_frac']:.1f}% of stations", "week-block permutation + BH 5%", "single change per station",
                     "candidate" if cp["unexplained_frac"] >= 0.05 else "rejected", confounding="nearby station openings, construction, docking changes (unobserved)",
                     intervention="time-varying station embeddings / recency-weighted references", smallest_test="C2 validation-fold design robust to station drift; C5 rolling vs static station profiles",
                     priority="medium", cost="low", hypothesis="H-D3"))
    dr = r["day_regimes"]
    F.append(finding("D-D4", "Empirical day regimes vs calendar regimes",
                     f"k={dr['k']} day-profile clusters; ARI vs workday/off-day {dr['ari_vs_workday_offday']:.3f} (discovery {dr['ari_discovery']:.3f}, confirmation {dr['ari_confirmation']:.3f}); "
                     f"contingency {dr['contingency']}", f"ARI {dr['ari_vs_workday_offday']:.3f}", "single clustering", "discovery fit, confirmation assignment",
                     "candidate" if dr["ari_vs_workday_offday"] < 0.8 and dr["k"] > 2 else "rejected",
                     confounding="holidays, weather days, school calendar", intervention="empirical regime label as an input (if available at origin) or mixture-of-experts",
                     smallest_test="C4 baseline error by empirical regime", priority="low", cost="low", hypothesis="H-D1"))
    return F


def figures(root, figdir):
    import json
    import matplotlib.pyplot as plt
    import pandas as pd
    from . import figs as G
    G.setup()
    o = root / EXP
    r = json.loads((o / "result.json").read_text(encoding="utf-8"))
    Z = np.load(o / "regime.npz")
    made = []
    fig, ax = plt.subplots(figsize=(8, 4.4))
    M = Z["M"]
    im = ax.imshow(M.T, aspect="auto", cmap=G.SEQ, origin="lower", interpolation="nearest")
    ax.set_yticks([0, 24, 48, 72, 95]); ax.set_yticklabels(["00:00", "06:00", "12:00", "18:00", "23:45"])
    dates = pd.Timestamp("2024-10-31") + pd.to_timedelta(Z["days"], unit="D")
    ticks = np.linspace(0, len(dates) - 1, 8).astype(int)
    ax.set_xticks(ticks); ax.set_xticklabels([dates[i].strftime("%Y-%m-%d") for i in ticks], rotation=30, ha="right")
    ax.set_ylabel("Local time of day"); ax.set_title("Network trips per 15 min (selected stations, complete local days)"); ax.grid(False)
    fig.colorbar(im, ax=ax, label="Trips (dep + arr)")
    made.append(G.save(fig, figdir, "c1d_01_calendar_heatmap"))

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
    sh, mo = Z["shapes"], Z["shape_months"]
    cm = plt.get_cmap("viridis")
    for i, m_ in enumerate(mo):
        axs[0].plot(np.arange(96) / 4, 100 * sh[i], color=cm(i / max(1, len(mo) - 1)), lw=1, label=pd.Timestamp(2025, int(m_), 1).strftime("%b"))
    axs[0].set_xlabel("Local hour"); axs[0].set_ylabel("% of daily trips"); axs[0].set_title("Workday profile by month"); axs[0].legend(fontsize=6, ncol=2)
    axs[1].hist(Z["sim"], bins=40, color=G.CAT[0])
    axs[1].set_xlabel("Station corr(workday profile, off-day profile)"); axs[1].set_ylabel("Stations"); axs[1].set_title("Weekday vs weekend shape similarity")
    made.append(G.save(fig, figdir, "c1d_02_profiles"))

    fig, ax = plt.subplots(figsize=(9, 2.6))
    lab = Z["lab"]; k = int(lab.max()) + 1
    for c in range(k):
        s = lab == c
        ax.scatter(dates[s], np.full(s.sum(), c), s=8, color=G.CAT[c], marker="s", label=f"regime {c}")
    off = Z["dtype_day"] > 0
    ax.scatter(dates[off], np.full(off.sum(), -0.6), s=4, color="#8c8c8c", marker="|", label="off-day (calendar)")
    ax.axvline(pd.Timestamp("2025-05-23"), color="#191919", lw=0.7, ls="--"); ax.text(pd.Timestamp("2025-05-24"), k - 0.6, "confirmation", fontsize=7)
    ax.set_yticks(range(k)); ax.set_ylabel("Empirical regime"); ax.legend(fontsize=6, ncol=k + 1, loc="upper left", bbox_to_anchor=(0, 1.3))
    ax.set_title("Empirical day regimes (k-means on daily profile shape) vs calendar", pad=22)
    made.append(G.save(fig, figdir, "c1d_03_day_regime_timeline", G.NOTE + f" ARI vs workday/off-day {r['day_regimes']['ari_vs_workday_offday']:.2f}."))

    names = list(r["lag1_resid_acf_by_regime"]["discovery"])
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = np.arange(len(names))
    for k_, (per, col) in enumerate((("discovery", G.CAT[0]), ("confirmation", G.CAT[1]))):
        v = np.array([r["lag1_resid_acf_by_regime"][per][n] for n in names], float)
        ax.errorbar(v[:, 0], y + (k_ - 0.5) * 0.25, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", ms=3, color=col, label=per, capsize=2)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlabel("Median station lag-1 residual autocorrelation (95% CI)")
    ax.set_title("Short-term dependence by regime"); ax.legend(fontsize=7)
    made.append(G.save(fig, figdir, "c1d_04_dependence_by_regime"))

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    rej, un = Z["cp_rej"], Z["cp_unexpl"]
    srt = np.argsort(Z["cp_stat"])
    reps = [srt[len(srt) // 2]] + ([np.where(un)[0][np.argsort(Z["cp_stat"][un])[len(np.where(un)[0]) // 2]]] if un.any() else [])
    for i, s_ in enumerate(reps):
        axs[0].plot(dates, Z["X"][s_], lw=0.6, color=G.CAT[i], label=f"node {s_} ({'median stat' if i == 0 else 'median unexplained change'})")
        if rej[s_]:
            axs[0].axvline(dates[Z["cp_arg"][s_]], color=G.CAT[i], ls="--", lw=0.8)
    axs[0].set_ylabel("Deseasonalised log activity share"); axs[0].legend(fontsize=6); axs[0].set_title("Change-point examples (documented selection)")
    axs[0].tick_params(axis="x", rotation=30)
    G.geo(axs[1], Z["lat"], Z["lon"], c="#e3e3e3", s=2)
    axs[1].scatter(Z["lon"][un], Z["lat"][un], c=np.sign(Z["cp_shift"][un]), cmap=G.DIV, vmin=-1.5, vmax=1.5, s=8, lw=0)
    axs[1].set_title(f"Unexplained significant changes (n={int(un.sum())}; red up, blue down)", fontsize=8)
    made.append(G.save(fig, figdir, "c1d_05_change_points", G.NOTE + " CUSUM single change, min segment 14 days, week-block permutation (200), BH 5%."))

    R = Z["roll"]
    t = pd.Timestamp("2024-11-01") + pd.to_timedelta(R[:, 0] * 15 + 7 * 1440, unit="min")
    fig, axs = plt.subplots(3, 1, figsize=(8, 5.4), sharex=True)
    for ax, j, lab_ in zip(axs, (1, 2, 3), ("median lag-1 residual ACF", "median geo-5 hourly residual corr", "network trips / day")):
        ax.plot(t, R[:, j], color=G.CAT[0], marker="o", ms=2.5); ax.set_ylabel(lab_, fontsize=7)
        ax.axvline(pd.Timestamp("2025-05-23"), color="#191919", lw=0.7, ls="--")
    axs[0].set_title("Rolling 14-day dependence statistics (step 7 days)")
    made.append(G.save(fig, figdir, "c1d_06_rolling"))
    return made
