"""UM-C1-F Representation intelligence: information retained by linear history representations (raw, patches,
multi-resolution pyramid = Haar-type approximation, Fourier, seasonal lags) under a closed-form fit-on-discovery /
score-on-confirmation protocol; robustness to a missing last hour; event-based status representations; station profile
embeddings; descriptor associations. No encoder is trained."""

import numpy as np
import torch

from .common import (HORIZONS, PERIODS, SEED, Timer, acov, bh, ci_of, cluster_boot_samples, cond_ce, finding, jdump, lin_info_multi,
                     median_ci, representation_bank, spearman, status_pairs, to_np)

EXP = "UM-C1-F"

PREREG = dict(
    experiment_id=EXP, question="Which representations preserve potentially relevant temporal and spatial information efficiently?",
    hypotheses={"H-F1": "a compact multi-resolution representation retains most linear information of a 7-day raw window",
                "H-F2": "low-order Fourier truncation loses short-horizon information",
                "H-F3": "event-based status features (time in state, time since closure, staleness) add information beyond class and fill",
                "H-F4": "a missing last hour removes a large share of short-horizon information",
                "H-F5": "station behavioural profiles are stable enough to serve as station embeddings"},
    variables="discovery-referenced residual flows; status class, fill, reliability bits; seasonal profiles; static/graph descriptors",
    population="linear information: 240 activity-stratified stations x 2 channels; status: all station-origins (fit discovery, score confirmation)",
    measurements="out-of-block skill vs seasonal reference; dimension and memory cost; plug-in conditional cross-entropy; PCA re-identification",
    controls="identical sample, masks and target for every representation; raw-window family as reference",
    minimum_effects={"H-F1": "multires_42 skill >= 95% of raw_672 at every horizon", "H-F2": "fourier96_8 skill < 80% of raw_96 at h=1",
                     "H-F3": ">= 0.005 bits gain with CI > 0", "H-F4": ">= 30% relative skill loss at h=1", "H-F5": "re-identification >= 0.8"},
    uncertainty="station bootstrap; joint station-cluster bootstrap for cross-entropy gains",
    acceptance="representations are shortlisted, not selected; any choice requires C5 model-based confirmation",
    budget="< 4 min L4")


def _since(event):
    """Steps since the last True of event (T, N) at or before t; large value when never."""
    T, N = event.shape
    ar = torch.arange(T, device=event.device)[:, None].expand(-1, N)
    last = torch.where(event, ar, torch.full_like(ar, -10 ** 7)).cummax(0).values
    return ar - last


def run(ctx):
    d, dev, log, tm = ctx.d, ctx.device, ctx.log, Timer()
    out = ctx.expdir(EXP)
    N = d.N
    mu, z = d.ref_D()
    m = d.flow_mask()
    res = {"n_stations": N}
    a, b = PERIODS["discovery"]; c0, c1 = PERIODS["confirmation"]

    # 1) linear information of representations, with and without the last hour
    smp = d.station_sample(240)
    Zs = z.permute(0, 2, 1).reshape(d.T, -1)
    M2 = torch.cat([m, m], 1)
    cols = np.concatenate([smp, smp + N])
    gD = acov(Zs[a:b][:, cols], M2[a:b][:, cols], 700, center=False, biased=True)[0].T
    gC = acov(Zs[c0:c1][:, cols], M2[c0:c1][:, cols], 700, center=False, biased=True)[0].T
    bank, seas = representation_bank()
    names = list(bank) + list(seas[1])
    R, Rmiss = {}, {}
    for h in HORIZONS:
        reps = dict(bank); reps.update(seas[h])
        miss = {}
        for k, W in reps.items():
            W2 = W.copy(); W2[:, :4] = 0
            if np.abs(W2).sum() > 0:
                miss[k] = W2
        R[h] = lin_info_multi(gD, gC, reps, h)
        Rmiss[h] = lin_info_multi(gD, gC, miss, h)
    tab = {}
    for k in names:
        W = bank[k] if k in bank else seas[1][k]
        tab[k] = dict(dims=int(W.shape[0]), bytes_per_station_window=int(W.shape[0] * 4),
                      linear_flops_rel_raw672=round(W.shape[0] / 672, 4),
                      skill_oos={str(h): median_ci(R[h][k][1]) for h in HORIZONS},
                      skill_oos_last_hour_missing={str(h): (median_ci(Rmiss[h][k][1]) if k in Rmiss[h] else None) for h in HORIZONS})
    res["representations"] = tab
    ratio = lambda k, ref, h: float(np.median(R[h][k][1]) / max(np.median(R[h][ref][1]), 1e-9))
    res["multires_vs_raw672"] = {str(h): ratio("multires_42", "raw_672", h) for h in HORIZONS}
    res["fourier96_8_vs_raw96"] = {str(h): ratio("fourier96_8", "raw_96", h) for h in HORIZONS}
    res["fourier672_29_vs_raw672"] = {str(h): ratio("fourier672_29", "raw_672", h) for h in HORIZONS}
    res["missing_last_hour_rel_loss"] = {str(h): {k: float(1 - np.median(Rmiss[h][k][1]) / max(np.median(R[h][k][1]), 1e-9))
                                                  for k in ("raw_16", "raw_96", "multires_42", "raw16+seasonal_7") if k in Rmiss[h]} for h in HORIZONS}
    np.savez_compressed(out / "rep_skill.npz", names=np.array(names), dims=np.array([tab[k]["dims"] for k in names]),
                        skill=np.array([[np.median(R[h][k][1]) for k in names] for h in HORIZONS]),
                        skill_q=np.array([[np.percentile(R[h][k][1], [25, 75]) for k in names] for h in HORIZONS]),
                        skill_miss=np.array([[np.median(Rmiss[h][k][1]) if k in Rmiss[h] else np.nan for k in names] for h in HORIZONS]),
                        station_skill_h1_raw16=R[1]["raw_16"][1][:len(smp)] / 2 + R[1]["raw_16"][1][len(smp):] / 2,
                        station_skill_h12_raw96=R[12]["raw_96"][1][:len(smp)] / 2 + R[12]["raw_96"][1][len(smp):] / 2, sample=smp)
    log(f"  F: linear representations {tm()} s")

    # 2) event-based status representations (cross-entropy, fit discovery / score confirmation)
    from .multitask import fill_bin
    fb = fill_bin(d).clamp(min=0)
    cls = d.cls.long()
    chg = torch.zeros_like(cls, dtype=torch.bool); chg[1:] = cls[1:] != cls[:-1]; chg[0] = True
    tis = _since(chg)
    tis_b = (tis >= 4).long() + (tis >= 12).long() + (tis >= 48).long()
    tsc = _since(d.bit("reported_closed"))
    tsc_b = torch.where(tsc < 4, 0, torch.where(tsc < 96, 1, torch.where(tsc < 672, 2, 3)))
    stale = (d.bit("stale") | d.bit("feed_inconsistent")).long()
    hk = d.hour * 2 + (d.daytype > 0).long()
    ce = {}
    for h in HORIZONS:
        P = {}
        for per in PERIODS:
            tt, nn, y0, y1 = status_pairs(d, h, PERIODS[per], operational=False)
            k1 = hk[tt] * 3 + y0
            k2 = k1 * 7 + fb[tt, nn]
            k3 = k2 * 4 + tis_b[tt, nn]
            k4 = k3 * 4 + tsc_b[tt, nn]
            k5 = k4 * 2 + stale[tt, nn]
            P[per] = (nn, y0, y1, [k1, k2, k3, k4, k5], stale[tt, nn])
        nk = [144, 1008, 4032, 16128, 32256]
        labs = ["class", "+fill", "+time_in_state", "+time_since_closure", "+stale_flag"]
        nnC, y0C, y1C, kC, stC = P["confirmation"]; _, _, y1D, kD, _ = P["discovery"]
        sums = []; cnt = None
        out_h = {}
        subsets = {"all": torch.ones_like(y1C, dtype=torch.bool), "transitions": y1C != y0C, "stale_origins": stC == 1}
        for i, nm in enumerate(labs):
            cnt_ = torch.bincount(kD[i] * 3 + y1D, minlength=nk[i] * 3).reshape(nk[i], 3).double() + 0.5
            lp = torch.log2(cnt_ / cnt_.sum(1, keepdim=True))
            cei = -lp[kC[i], y1C]
            out_h[nm] = {sname: float(cei[sm].mean()) if sm.any() else None for sname, sm in subsets.items()}
            sums.append(to_np(torch.zeros(N, dtype=torch.float64, device=dev).index_add_(0, nnC, cei.double())))
            cnt = to_np(torch.zeros(N, dtype=torch.float64, device=dev).index_add_(0, nnC, torch.ones_like(cei, dtype=torch.float64)))
        est, reps_ = cluster_boot_samples(np.column_stack(sums), np.column_stack([cnt] * len(labs)))
        out_h["gains_bits"] = {f"{labs[i + 1]} over {labs[i]}": [float(est[i] - est[i + 1])] + ci_of(reps_[:, i] - reps_[:, i + 1]) for i in range(len(labs) - 1)}
        out_h["n_eval"] = {k: int(v.sum()) for k, v in subsets.items()}
        ce[str(h)] = out_h
    res["status_event_representations"] = ce
    log(f"  F: status representations {tm()} s")

    # 3) station profile embeddings: PCA fit on discovery profiles; confirmation re-identification
    from sklearn.decomposition import PCA
    muC = d.seasonal_ref(d.flows, PERIODS["confirmation"])
    def prof(mu_):
        p = mu_.permute(1, 0, 2).reshape(N, -1)
        return to_np(p / p.sum(1, keepdim=True).clamp(min=1e-9))
    PD, PC = prof(mu), prof(muC)
    pca = PCA(n_components=min(20, N - 1), random_state=SEED).fit(PD)
    ED, EC = pca.transform(PD)[:, :10], pca.transform(PC)[:, :10]
    def reid(A, B):
        An = A / np.linalg.norm(A, axis=1, keepdims=True).clip(1e-12); Bn = B / np.linalg.norm(B, axis=1, keepdims=True).clip(1e-12)
        return float(np.mean(np.argmax(Bn @ An.T, 1) == np.arange(len(A))))
    res["profile_embedding"] = dict(explained_variance_ratio=pca.explained_variance_ratio_[:10].round(4).tolist(),
                                    reidentification_pca10=reid(ED, EC), reidentification_raw=reid(PD - PD.mean(0), PC - PD.mean(0)),
                                    median_cosine_D_C=float(np.median(np.sum(PD * PC, 1) / (np.linalg.norm(PD, axis=1) * np.linalg.norm(PC, axis=1)).clip(1e-12))))
    np.savez_compressed(out / "profiles.npz", ED=ED, EC=EC, activity=d.activity, evr=pca.explained_variance_ratio_)

    # 4) descriptor associations with station-level skill (sample) - exploratory, BH-corrected
    stale_frac = to_np(d.bit("stale").float().mean(0)); closed_frac = to_np(d.bit("reported_closed").float().mean(0))
    desc = {"log_activity": np.log1p(d.activity), "capacity": d.cap, "lat": d.lat, "lon": d.lon, "od_out_degree": (d.od > 0).sum(1).astype(float),
            "od_strength_log": np.log1p(d.od.sum(1) + d.od.sum(0)), "stale_frac": stale_frac, "closed_frac": closed_frac}
    tgt = {"skill_h1_raw16": R[1]["raw_16"][1][:len(smp)] / 2 + R[1]["raw_16"][1][len(smp):] / 2,
           "skill_h12_raw96": R[12]["raw_96"][1][:len(smp)] / 2 + R[12]["raw_96"][1][len(smp):] / 2}
    rows, ps = [], []
    for tn, tv in tgt.items():
        for dn, dv in desc.items():
            rho, p = spearman(dv[smp], tv); rows.append([tn, dn, rho, p]); ps.append(p)
    rej = bh(np.nan_to_num(ps, nan=1.0))
    res["descriptor_associations"] = [dict(target=r_[0], descriptor=r_[1], spearman=r_[2], p=r_[3], bh5=bool(q)) for r_, q in zip(rows, rej)]
    res["findings"] = findings(res)
    res["elapsed_s"] = tm()
    jdump(res, out / "result.json")
    return res


def findings(r):
    F = []
    mr = r["multires_vs_raw672"]
    F.append(finding("D-F1", "Compact multi-resolution pyramid retains linear history information",
                     "multires_42 / raw_672 median skill ratio: " + ", ".join(f"h={h}: {v:.3f}" for h, v in mr.items()),
                     f"min ratio {min(mr.values()):.3f} with 42 vs 672 dims", "station IQR in result.json", "fit discovery, score confirmation",
                     "candidate" if min(mr.values()) >= 0.95 else "inconclusive" if min(mr.values()) >= 0.85 else "rejected",
                     confounding="linear information only; nonlinear models may use detail differently",
                     intervention="multi-scale (raw recent + hourly + daily) input channels / patching",
                     smallest_test="C5 raw-672 vs multires-42 input at matched model", priority="high", cost="low", hypothesis="H-F1"))
    fr = r["fourier96_8_vs_raw96"]
    F.append(finding("D-F2", "Low-order Fourier truncation and short horizons",
                     "fourier96_8 / raw_96 skill ratio: " + ", ".join(f"h={h}: {v:.3f}" for h, v in fr.items()) +
                     "; fourier672_29 / raw_672: " + ", ".join(f"h={h}: {v:.3f}" for h, v in r["fourier672_29_vs_raw672"].items()),
                     f"h=1 ratio {fr['1']:.3f}", "station IQR", "out-of-block", "candidate" if fr["1"] < 0.8 else "rejected",
                     intervention="avoid pure low-pass frequency encoders for short horizons; keep raw recent lags",
                     smallest_test="C5 frequency-domain encoder ablation", priority="low", cost="low", hypothesis="H-F2"))
    g = {h: v["gains_bits"] for h, v in r["status_event_representations"].items()}
    best = {h: {k: v for k, v in gg.items() if v[0] >= 0.005 and v[1] > 0} for h, gg in g.items()}
    F.append(finding("D-F3", "Event-based status features add information",
                     "; ".join(f"h={h}: " + ", ".join(f"{k} {v[0]:.4f} [{v[1]:.4f},{v[2]:.4f}]" for k, v in gg.items()) for h, gg in g.items()),
                     "see evidence", "joint station bootstrap", "fit discovery, score confirmation",
                     "candidate" if any(best.values()) else "rejected", confounding="plug-in tables pooled over stations",
                     intervention="time-in-state, time-since-closure and staleness channels", smallest_test="C5 status head with/without event features",
                     priority="high", cost="low", hypothesis="H-F3"))
    ml = r["missing_last_hour_rel_loss"]["1"]
    F.append(finding("D-F4", "Sensitivity to a missing last hour", "relative skill loss at h=15 min when the last 4 bins are unavailable: " +
                     ", ".join(f"{k}: {v:.3f}" for k, v in ml.items()), f"raw_16 loss {ml.get('raw_16', float('nan')):.3f}", "median over stations",
                     "out-of-block", "candidate" if ml.get("raw_16", 0) >= 0.3 else "rejected",
                     intervention="missingness-aware inputs (masks + age) and gap-robust representation", smallest_test="C5 masked-input robustness test",
                     priority="medium", cost="low", hypothesis="H-F4/H5"))
    pe = r["profile_embedding"]
    F.append(finding("D-F5", "Stable station behavioural profiles", f"re-identification of confirmation profiles from discovery PCA-10: {pe['reidentification_pca10']:.3f}; "
                     f"raw {pe['reidentification_raw']:.3f}; median cosine {pe['median_cosine_D_C']:.3f}", f"{pe['reidentification_pca10']:.3f}", "single split",
                     "discovery vs confirmation", "candidate" if pe["reidentification_pca10"] >= 0.8 else "inconclusive",
                     intervention="profile-initialised station embeddings", smallest_test="C5 learned vs profile-initialised embeddings",
                     priority="medium", cost="low", hypothesis="H-F5"))
    return F


def figures(root, figdir):
    import json
    import matplotlib.pyplot as plt
    from . import figs as G
    G.setup()
    o = root / EXP
    r = json.loads((o / "result.json").read_text(encoding="utf-8"))
    Z = np.load(o / "rep_skill.npz")
    made = []
    names, dims, sk = Z["names"], Z["dims"], Z["skill"]
    fam = lambda n: "raw" if n.startswith("raw_") else "patch" if n.startswith("patch") else "multi-resolution" if n.startswith("multires") \
        else "Fourier" if n.startswith("fourier") else "seasonal lags"
    fc = {"raw": G.CAT[0], "patch": G.CAT[1], "multi-resolution": G.CAT[2], "Fourier": G.CAT[3], "seasonal lags": G.CAT[4]}
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 3.4), sharey=False)
    for ax, (i, h) in zip(axs, enumerate(HORIZONS)):
        for f_ in fc:
            sel = np.array([fam(n) == f_ for n in names])
            o_ = np.argsort(dims[sel])
            ax.plot(dims[sel][o_], sk[i, sel][o_], marker="o", ms=3.5, color=fc[f_], lw=1 if f_ == "raw" else 0, label=f_)
        ax.set_xscale("log"); ax.set_xlabel("Representation dimension"); ax.set_title(f"h = {G.HLAB[h]}")
    axs[0].set_ylabel("Median out-of-block skill"); axs[0].legend(fontsize=6.5)
    made.append(G.save(fig, figdir, "c1f_01_compression_information", G.NOTE + " Closed-form linear predictor; 240 stratified stations x 2 channels; fit discovery, score confirmation."))

    keep = ["raw_16", "raw_96", "raw_672", "patch_16", "multires_42", "fourier96_8", "fourier672_29", "raw16+seasonal_7"]
    idx = [list(names).index(k) for k in keep]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    x = np.arange(len(keep)); w = 0.2
    for i, h in enumerate(HORIZONS):
        ax.bar(x + (i - 1.5) * w, sk[i, idx], w * 0.92, color=G.HCOL[h], label=G.HLAB[h])
        ax.scatter(x + (i - 1.5) * w, Z["skill_miss"][i, idx], marker="_", s=40, color="#191919", zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(keep, rotation=30, ha="right"); ax.set_ylabel("Median out-of-block skill")
    ax.set_title("Representation comparison (black tick = last hour missing)"); ax.legend(title="Horizon", fontsize=7)
    made.append(G.save(fig, figdir, "c1f_02_representation_comparison"))

    ce = r["status_event_representations"]
    labs = ["class", "+fill", "+time_in_state", "+time_since_closure", "+stale_flag"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, sub in zip(axs, ("all", "transitions", "stale_origins")):
        for h in HORIZONS:
            v = [ce[str(h)][l][sub] for l in labs]
            ax.plot(labs, v, marker="o", color=G.HCOL[h], label=G.HLAB[h])
        ax.set_title(f"{sub} origins"); ax.tick_params(axis="x", rotation=35)
    axs[0].set_ylabel("Cross-entropy of status at t+h (bits)"); axs[0].legend(fontsize=7, title="Horizon")
    made.append(G.save(fig, figdir, "c1f_03_status_event_representations", G.NOTE + " Cumulative conditioning sets; plug-in tables fitted on discovery, scored on confirmation."))

    P = np.load(o / "profiles.npz")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    sc = axs[0].scatter(P["ED"][:, 0], P["ED"][:, 1], c=np.log10(P["activity"]), cmap=G.SEQ, s=5, lw=0)
    axs[0].set_xlabel("PC1"); axs[0].set_ylabel("PC2"); axs[0].set_title("Station profiles (discovery PCA)")
    fig.colorbar(sc, ax=axs[0], label="log10 training activity")
    axs[1].plot(np.arange(1, len(P["evr"]) + 1), np.cumsum(P["evr"]), marker="o", ms=3, color=G.CAT[0])
    axs[1].set_xlabel("Components"); axs[1].set_ylabel("Cumulative explained variance")
    axs[1].set_title(f"Re-identification on confirmation: {r['profile_embedding']['reidentification_pca10']:.2f}")
    made.append(G.save(fig, figdir, "c1f_04_profile_embedding"))
    return made
