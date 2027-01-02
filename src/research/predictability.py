"""UM-C1-G Predictability intelligence: empirical difficulty proxies (not irreducible-error bounds) for flows and
status by station, horizon, condition; station difficulty groups; recommended evaluation subgroups (training only)."""

import numpy as np
import torch

from .common import (HORIZONS, PERIODS, SEED, Timer, bh, cluster_boot_samples, ci_of, finding, jdump, kmeans_select, median_ci,
                     spearman, status_pairs, to_np)

EXP = "UM-C1-G"
PERSIST_H = (1, 2, 4, 8, 12, 24, 48, 96)

PREREG = dict(
    experiment_id=EXP, question="Which targets, stations, conditions and horizons appear easier or harder to predict?",
    hypotheses={"H-G1": "15-min station flows are dominated by Poisson-like sampling noise around the calendar reference",
                "H-G2": "counts are overdispersed relative to Poisson within calendar cells",
                "H-G3": "status persistence is high at short horizons and decays with horizon",
                "H-G4": "stale/unreliable origins carry less status information",
                "H-G5": "stations form stable difficulty groups"},
    variables="flows, discovery reference, status class with cls_valid, reliability bits",
    population="all stations; training; discovery fit, confirmation scoring where a fit is involved",
    measurements="zero fraction vs Poisson-expected; dispersion index; Poisson share of residual variance (difficulty proxy); persistence curves; "
                 "plug-in conditional cross-entropy; onset rates; k-means difficulty groups",
    controls="Poisson expectation from the same reference; fresh-origin comparison for stale origins; identical label masks",
    minimum_effects={"H-G1": "median Poisson share >= 0.7", "H-G2": "median dispersion >= 1.2", "H-G3": "P(same class) h=1 >= 0.9 and decreasing",
                     "H-G4": "stale-origin CE minus fresh-origin CE >= 0.05 bits with CI > 0", "H-G5": "D-centroid consistency on confirmation >= 0.7"},
    uncertainty="station bootstrap", acceptance="difficulty proxies are descriptive; no claim of intrinsic unpredictability",
    budget="< 3 min L4")


def run(ctx):
    d, dev, log, tm = ctx.d, ctx.device, ctx.log, Timer()
    out = ctx.expdir(EXP)
    N = d.N
    m = d.flow_mask()
    res = {"n_stations": N}
    met = {}
    for per, (a, b) in PERIODS.items():
        mu_p = d.seasonal_ref(d.flows, (a, b))                                   # in-block reference: proxy, not a forecast
        x, mu_ = d.flows[a:b], mu_p[d.key[a:b]]
        w = m[a:b][..., None].float()
        n = w.sum(0).clamp(min=1)
        zf = ((x == 0).float() * w).sum(0) / n
        zp = (torch.exp(-mu_) * w).sum(0) / n
        rv = (((x - mu_) ** 2) * w).sum(0)
        disp = rv / (mu_ * w).sum(0).clamp(min=1e-9)
        pshare = (mu_ * w).sum(0) / rv.clamp(min=1e-9)
        v = d.cv[a:b] & (d.cls[a:b] >= 0)
        er = ((d.cls[a:b] == 0) & v).sum(0) / v.sum(0).clamp(min=1); fr = ((d.cls[a:b] == 2) & v).sum(0) / v.sum(0).clamp(min=1)
        c = d.cls[a:b]
        on_e = ((c[1:] == 0) & (c[:-1] == 1)).sum(0) / ((b - a) / 96); on_f = ((c[1:] == 2) & (c[:-1] == 1)).sum(0) / ((b - a) / 96)
        met[per] = dict(zero_frac=to_np(zf.mean(-1)), zero_poisson=to_np(zp.mean(-1)), dispersion=to_np(disp.mean(-1)),
                        poisson_share=to_np(pshare.clamp(max=2).mean(-1)), empty_rate=to_np(er), full_rate=to_np(fr),
                        empty_onsets_per_day=to_np(on_e), full_onsets_per_day=to_np(on_f),
                        stale_frac=to_np(d.bit("stale")[a:b].float().mean(0)), missing_frac=to_np(d.bit("missing")[a:b].float().mean(0)))
    res["station_metrics_median"] = {per: {k: median_ci(v) for k, v in dct.items()} for per, dct in met.items()}
    res["excess_zero_frac_median"] = {per: median_ci(dct["zero_frac"] - dct["zero_poisson"]) for per, dct in met.items()}

    # status persistence and conditional cross-entropy by horizon (fit discovery, score confirmation)
    hk = d.hour * 2 + (d.daytype > 0).long()
    pers, ce = {}, {}
    for h in PERSIST_H:
        tt, nn, y0, y1 = status_pairs(d, h, PERIODS["discovery"], operational=False)
        pers[str(h)] = {nm: float((y1[y0 == c] == c).float().mean()) if (y0 == c).any() else None for c, nm in enumerate(("empty", "normal", "full"))}
        pers[str(h)]["all"] = float((y1 == y0).float().mean())
        tC, nC, y0C, y1C = status_pairs(d, h, PERIODS["confirmation"], operational=False)
        kD, kC = hk[tt] * 3 + y0, hk[tC] * 3 + y0C
        def fit(k, y, K):
            c_ = torch.bincount(k * 3 + y, minlength=K * 3).reshape(K, 3).double() + 0.5
            return torch.log2(c_ / c_.sum(1, keepdim=True))
        lp = fit(kD, y1, 144); lp0 = fit(hk[tt], y1, 48)
        ceC = -lp[kC, y1C]; ce0 = -lp0[hk[tC], y1C]
        lpD_in = fit(kD, y1, 144)
        ce[str(h)] = dict(cond_class_hour_conf=float(ceC.mean()), hour_only_conf=float(ce0.mean()),
                          in_sample_discovery=float((-lpD_in[kD, y1]).mean()))
        if h == 4:
            stC = (d.bit("stale") | d.bit("feed_inconsistent"))[tC, nC]
            sS = to_np(torch.zeros(N, dtype=torch.float64, device=dev).index_add_(0, nC[stC], ceC[stC].double()))
            cS = to_np(torch.zeros(N, dtype=torch.float64, device=dev).index_add_(0, nC[stC], torch.ones(int(stC.sum()), dtype=torch.float64, device=dev)))
            sF = to_np(torch.zeros(N, dtype=torch.float64, device=dev).index_add_(0, nC[~stC], ceC[~stC].double()))
            cF = to_np(torch.zeros(N, dtype=torch.float64, device=dev).index_add_(0, nC[~stC], torch.ones(int((~stC).sum()), dtype=torch.float64, device=dev)))
            keep = (cS > 0) & (cF > 0)
            if keep.sum() >= 5:
                est, reps = cluster_boot_samples(np.column_stack([sS, sF])[keep], np.column_stack([cS, cF])[keep])
                res["stale_vs_fresh_ce_h4"] = dict(stale=float(est[0]), fresh=float(est[1]), diff=[float(est[0] - est[1])] + ci_of(reps[:, 0] - reps[:, 1]),
                                                   n_stale=int(stC.sum()), n_fresh=int((~stC).sum()), stations=int(keep.sum()))
            st_ce = to_np(torch.zeros(N, dtype=torch.float64, device=dev).index_add_(0, nC, ceC.double()) /
                          torch.bincount(nC, minlength=N).clamp(min=1))
    res.setdefault("stale_vs_fresh_ce_h4", None)
    res["status_persistence_discovery"] = pers
    res["status_cross_entropy_bits"] = ce
    log(f"  G: metrics {tm()} s")

    # difficulty groups (fit discovery, consistency on confirmation)
    def feats(per):
        mt = met[per]
        return np.column_stack([np.log1p(d.activity), mt["zero_frac"], mt["dispersion"], mt["poisson_share"], mt["empty_rate"], mt["full_rate"],
                                mt["empty_onsets_per_day"] + mt["full_onsets_per_day"], mt["stale_frac"]])
    FD, FC = np.nan_to_num(feats("discovery")), np.nan_to_num(feats("confirmation"))
    km, sc, k, sil = kmeans_select(FD)
    labC = km.predict(sc.transform(FC))
    fn = ["log_activity", "zero_frac", "dispersion", "poisson_share", "empty_rate", "full_rate", "onsets_per_day", "stale_frac"]
    res["difficulty_groups"] = dict(k=k, silhouette=sil, sizes=np.bincount(km.labels_).tolist(), consistency_on_C=float((km.labels_ == labC).mean()),
                                    feature_names=fn, centroids=sc.inverse_transform(km.cluster_centers_).round(4).tolist())
    # associations of difficulty proxies with descriptors (BH)
    desc = {"log_activity": np.log1p(d.activity), "capacity": d.cap, "stale_frac": met["discovery"]["stale_frac"],
            "closed_frac": to_np(d.bit("reported_closed").float().mean(0)), "od_out_degree": (d.od > 0).sum(1).astype(float)}
    tg = {"poisson_share": met["discovery"]["poisson_share"], "status_ce_h4_conf": st_ce, "empty_rate": met["discovery"]["empty_rate"],
          "full_rate": met["discovery"]["full_rate"]}
    rows = [(t, dn, *spearman(dv, tv)) for t, tv in tg.items() for dn, dv in desc.items()]
    rej = bh(np.nan_to_num([r_[3] for r_ in rows], nan=1.0))
    res["associations"] = [dict(target=r_[0], descriptor=r_[1], spearman=r_[2], p=r_[3], bh5=bool(q)) for r_, q in zip(rows, rej)]
    # recommended evaluation subgroups (definitions fixed on discovery, counts reported)
    mt = met["discovery"]
    q = np.quantile(d.activity, [0.2, 0.4, 0.6, 0.8])
    res["recommended_subgroups"] = {"activity_quintile": np.bincount(np.digitize(d.activity, q), minlength=5).tolist(),
                                    "empty_prone_top_decile": int((mt["empty_rate"] >= np.quantile(mt["empty_rate"], 0.9)).sum()),
                                    "full_prone_top_decile": int((mt["full_rate"] >= np.quantile(mt["full_rate"], 0.9)).sum()),
                                    "high_staleness_gt_10pct": int((mt["stale_frac"] > 0.10).sum()),
                                    "high_excess_zeros_top_decile": int(((mt["zero_frac"] - mt["zero_poisson"]) >= np.quantile(mt["zero_frac"] - mt["zero_poisson"], 0.9)).sum()),
                                    "definitions": "thresholds fitted on discovery; to be frozen in C2"}
    np.savez_compressed(out / "predictability.npz", lat=d.lat, lon=d.lon, activity=d.activity, labels=km.labels_, st_ce_h4=st_ce,
                        **{f"{per}_{k_}": v for per, dct in met.items() for k_, v in dct.items()})
    res["findings"] = findings(res)
    res["elapsed_s"] = tm()
    jdump(res, out / "result.json")
    return res


def findings(r):
    F = []
    sm = r["station_metrics_median"]
    ps, ds = sm["confirmation"]["poisson_share"], sm["confirmation"]["dispersion"]
    F.append(finding("D-G1", "15-min station flows are noise-dominated around the calendar reference",
                     f"median Poisson share of residual variance: discovery {sm['discovery']['poisson_share']}, confirmation {ps}",
                     f"{ps[0]:.3f}", "station bootstrap", "both blocks", "candidate" if ps[0] >= 0.7 else "rejected",
                     confounding="in-block reference absorbs some signal; proxy, not an irreducible-error bound",
                     intervention="report flow gains by activity stratum; expect small 15-min MAE headroom", smallest_test="C3 baseline headroom analysis",
                     priority="high", cost="none", hypothesis="H-G1"))
    F.append(finding("D-G2", "Overdispersion relative to Poisson", f"median dispersion index: discovery {sm['discovery']['dispersion']}, confirmation {ds}; "
                     f"excess zero fraction {r['excess_zero_frac_median']}", f"{ds[0]:.3f}", "station bootstrap", "both blocks",
                     "candidate" if ds[0] >= 1.2 else "rejected", intervention="count likelihood (negative binomial / zero-inflated) as candidate loss",
                     smallest_test="C3/C5 Poisson vs NB loss at matched model", priority="medium", cost="low", hypothesis="H-G2"))
    p = r["status_persistence_discovery"]
    F.append(finding("D-G3", "Status persistence by horizon", "P(same class): " + ", ".join(f"h={h}: {v['all']:.3f}" for h, v in p.items()) +
                     "; CE (bits) class+hour vs hour-only on confirmation: " + ", ".join(f"h={h}: {v['cond_class_hour_conf']:.3f}/{v['hour_only_conf']:.3f}" for h, v in r["status_cross_entropy_bits"].items()),
                     f"h=1 {p['1']['all']:.3f}", "pooled", "discovery fit", "candidate" if p["1"]["all"] >= 0.9 else "rejected",
                     intervention="persistence baseline mandatory; evaluate transitions separately", smallest_test="C3 persistence baseline + transition subgroup",
                     priority="high", cost="none", hypothesis="H-G3"))
    sv = r.get("stale_vs_fresh_ce_h4")
    if sv:
        F.append(finding("D-G4", "Stale origins carry less status information", f"CE h=60 min stale {sv['stale']:.3f} vs fresh {sv['fresh']:.3f} bits; diff {sv['diff']}",
                         f"{sv['diff'][0]:.3f}", "joint station bootstrap", "confirmation", "candidate" if sv["diff"][0] >= 0.05 and sv["diff"][1] > 0 else "rejected",
                         confounding="stale stations differ in class mix", intervention="observation-age input and age-aware status head",
                         smallest_test="C5 age-feature ablation on stale-origin subgroup", priority="high", cost="low", hypothesis="H-G4/H5"))
    g = r["difficulty_groups"]
    F.append(finding("D-G5", "Station difficulty groups", f"k={g['k']}, sizes {g['sizes']}, silhouette {max(g['silhouette'].values()):.3f}, consistency {g['consistency_on_C']:.2f}",
                     f"{g['consistency_on_C']:.2f}", "single clustering", "discovery fit, confirmation assignment",
                     "candidate" if g["consistency_on_C"] >= 0.7 else "inconclusive", intervention="evaluation subgroups and per-group diagnostics",
                     smallest_test="C2 subgroup definitions frozen for validation", priority="medium", cost="none", hypothesis="H-G5"))
    return F


def figures(root, figdir):
    import json
    import matplotlib.pyplot as plt
    from . import figs as G
    G.setup()
    o = root / EXP
    r = json.loads((o / "result.json").read_text(encoding="utf-8"))
    Z = np.load(o / "predictability.npz")
    made = []
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, key, lab in ((axs[0], "discovery_poisson_share", "Poisson share of residual variance"), (axs[1], "discovery_dispersion", "Dispersion index"),
                         (axs[2], "discovery_empty_rate", "Empty-state rate")):
        G.geo(ax, Z["lat"], Z["lon"], c="#e3e3e3", s=2)
        v = Z[key]
        sc = ax.scatter(Z["lon"], Z["lat"], c=v, cmap=G.SEQ, s=4, lw=0, vmin=np.nanpercentile(v, 2), vmax=np.nanpercentile(v, 98))
        fig.colorbar(sc, ax=ax, shrink=0.6); ax.set_title(lab, fontsize=8); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    made.append(G.save(fig, figdir, "c1g_01_predictability_maps", G.NOTE + " Discovery block; empirical difficulty proxies, not error bounds."))

    p = r["status_persistence_discovery"]
    hs = [int(h) for h in p]
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.3))
    for nm, c in (("empty", G.CAT[1]), ("normal", G.CAT[0]), ("full", G.CAT[2])):
        axs[0].plot(np.array(hs) / 4, [p[str(h)][nm] for h in hs], marker="o", ms=3, color=c, label=nm)
    axs[0].set_xscale("log"); axs[0].set_xlabel("Horizon (hours)"); axs[0].set_ylabel("P(class at t+h = class at t)"); axs[0].legend(fontsize=7)
    axs[0].set_title("Status persistence")
    ce = r["status_cross_entropy_bits"]
    axs[1].plot(np.array(hs) / 4, [ce[str(h)]["hour_only_conf"] for h in hs], marker="o", ms=3, color="#8c8c8c", label="hour x day-type only")
    axs[1].plot(np.array(hs) / 4, [ce[str(h)]["cond_class_hour_conf"] for h in hs], marker="o", ms=3, color=G.CAT[0], label="+ current class")
    axs[1].set_xscale("log"); axs[1].set_xlabel("Horizon (hours)"); axs[1].set_ylabel("Cross-entropy (bits), confirmation"); axs[1].legend(fontsize=7)
    axs[1].set_title("Conditional entropy profile")
    made.append(G.save(fig, figdir, "c1g_02_status_persistence_entropy"))

    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.4))
    a = Z["activity"]
    axs[0].scatter(a, Z["discovery_poisson_share"], s=4, c=G.CAT[0], lw=0, alpha=0.7)
    axs[0].set_xscale("log"); axs[0].set_xlabel("Training activity (trips)"); axs[0].set_ylabel("Poisson share of residual variance")
    axs[0].set_title("Noise dominance vs activity")
    axs[1].scatter(Z["discovery_stale_frac"] + 1e-4, Z["st_ce_h4"], s=4, c=G.CAT[1], lw=0, alpha=0.7)
    axs[1].set_xscale("log"); axs[1].set_xlabel("Stale fraction (+1e-4)"); axs[1].set_ylabel("Status CE h=60 min (bits)")
    axs[1].set_title("Status difficulty vs reliability")
    made.append(G.save(fig, figdir, "c1g_03_difficulty_vs_activity_reliability"))

    lab = Z["labels"]; k = int(lab.max()) + 1
    g = r["difficulty_groups"]
    fig = plt.figure(figsize=(12, 3.4))
    axes = [fig.add_subplot(1, k + 1, i + 2) for i in range(k)]
    G.small_multiple_map(fig, axes, Z["lat"], Z["lon"], lab, "difficulty group {g} (n={n})")
    ax = fig.add_subplot(1, k + 1, 1)
    C = np.array(g["centroids"]); Cz = (C - C.mean(0)) / (C.std(0) + 1e-9)
    ax.imshow(Cz.T, cmap=G.DIV, vmin=-2, vmax=2, aspect="auto")
    ax.set_yticks(range(len(g["feature_names"]))); ax.set_yticklabels(g["feature_names"], fontsize=6); ax.set_xticks(range(k)); ax.set_xlabel("group"); ax.grid(False)
    ax.set_title("Centroids (z)", fontsize=8)
    made.append(G.save(fig, figdir, "c1g_04_difficulty_groups", G.NOTE + f" Consistency on confirmation {g['consistency_on_C']:.2f}."))
    return made
