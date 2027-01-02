"""UM-C1-B Spatial intelligence: candidate graph families, overlap, out-of-block edge strength vs distance-matched
controls, spatial autocorrelation, chronological and regime stability (training only)."""

import numpy as np
import torch

from .common import BLOCKS, DAY, PERIODS, SEED, Timer, cluster_boot, finding, jdump, to_np

EXP = "UM-C1-B"
K = 10
GRAPHS = ("geo", "od", "behavior", "raw_corr", "residual_corr", "factor_corr", "lagged_dir")

PREREG = dict(
    experiment_id=EXP, question="Which spatial relationships describe mobility dependence beyond proximity and shared seasonality?",
    hypotheses={"H-B1": "geographic and OD graphs are complementary (low overlap, OD edges carry out-of-block association beyond distance)",
                "H-B2": "some distant stations are more strongly associated than near ones",
                "H-B3": "raw correlations are inflated by common seasonality",
                "H-B4": "spatial relationships differ across mobility regimes beyond sampling noise"},
    variables="hourly residual flows (discovery daytype x slot reference), 15-min departure/arrival residuals, training OD counts, distances",
    population="all station pairs (exhaustive linear screening, 1,438,800 ordered pairs); nonlinear MI only on screened edges + matched controls",
    measurements="top-10 graphs; Jaccard overlap; reciprocity; components; Louvain communities; Moran's I; distance-dependence curves",
    controls="distance-matched non-neighbour pairs; out-degree-preserving random graphs; permutation null for Moran's I; "
             "split-half (odd/even day) within-regime graphs vs between-regime graphs; selection on discovery, strength on confirmation",
    minimum_effects={"H-B1": "Jaccard(geo, OD) < 0.5 and OD-edge confirmation factor-adjusted correlation exceeds distance-matched control by >= 0.02 (CI > 0)",
                     "H-B2": ">= 10% of residual-graph edges beyond 2 km and their confirmation correlation exceeds distance-matched controls by >= 0.02 (CI > 0)",
                     "H-B3": "median raw minus residual correlation >= 0.05 at <= 1 km",
                     "H-B4": "mean between-regime Jaccard < mean within-regime split-half Jaccard by >= 0.05"},
    uncertainty="cluster bootstrap over source stations (1,000); permutation null (199) for Moran's I",
    acceptance="candidate only if criterion met on confirmation (out-of-block) data and control does not explain it",
    limitations="OD counts are a training-period aggregate (start and end in training) and cannot be refit per block from the package",
    budget="< 6 min L4")


def _std(Y, v):
    Yv = Y[v]
    return (Yv - Yv.mean(0)) / Yv.std(0).clamp(min=1e-6)


def _corr(Ys):
    return (Ys.T @ Ys) / Ys.shape[0]


def _topk(M, k=K, positive=True):
    M = M.clone().float()
    M.fill_diagonal_(-float("inf"))
    w, j = torch.topk(M, k, dim=1)
    return to_np(j), to_np(w)


def _edges(nbr):
    N, k = nbr.shape
    return set(zip(np.repeat(np.arange(N), k).tolist(), nbr.ravel().tolist()))


def _graph_metrics(nbr, w, dist, lat, lon):
    import networkx as nx
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    N, k = nbr.shape
    rows = np.repeat(np.arange(N), k)
    A = csr_matrix((np.ones(N * k), (rows, nbr.ravel())), shape=(N, N))
    E = _edges(nbr)
    recip = np.mean([(j, i) in E for i, j in E])
    indeg = np.bincount(nbr.ravel(), minlength=N)
    srt = np.sort(indeg)
    gini = float((2 * np.arange(1, N + 1) - N - 1) @ srt / (N * srt.sum()))
    nw, _ = connected_components(A, directed=True, connection="weak")
    ns, _ = connected_components(A, directed=True, connection="strong")
    el = dist[rows, nbr.ravel()]
    Gs = nx.Graph()
    Gs.add_nodes_from(range(N))
    for i, j, ww in zip(rows, nbr.ravel(), np.abs(w.ravel())):
        if Gs.has_edge(i, j):
            Gs[i][j]["weight"] += float(ww)
        else:
            Gs.add_edge(int(i), int(j), weight=float(ww) + 1e-9)
    comms = nx.community.louvain_communities(Gs, weight="weight", seed=SEED)
    mod = nx.community.modularity(Gs, comms, weight="weight")
    lab = np.zeros(N, int)
    for c, members in enumerate(sorted(comms, key=len, reverse=True)):
        lab[list(members)] = c
    within = [np.median(dist[np.ix_(list(m), list(m))][np.triu_indices(len(m), 1)]) for m in comms if len(m) > 2]
    return dict(edge_km_median=float(np.median(el)), edge_km_p90=float(np.percentile(el, 90)), frac_edges_le_1km=float(np.mean(el <= 1)),
                reciprocity=float(recip), indegree_max=int(indeg.max()), indegree_gini=gini, weak_components=int(nw),
                strong_components=int(ns), communities=len(comms), modularity=float(mod),
                community_within_km_median=float(np.median(within)) if within else None,
                weight_quantiles=np.percentile(w, [10, 50, 90]).tolist()), lab


def _matched(nbr, dist, rng, tol=0.15):
    """For each edge (i, j) a distance-matched non-neighbour j' of i (None-filtered)."""
    N, k = nbr.shape
    src, dst, ctl = [], [], []
    for i in range(N):
        ex = set(nbr[i].tolist()) | {i}
        di = dist[i]
        for j in nbr[i]:
            dj = di[j]
            c = np.where(np.abs(di - dj) <= max(tol * dj, 0.1))[0]
            c = c[~np.isin(c, list(ex))]
            if len(c):
                src.append(i); dst.append(j); ctl.append(int(rng.choice(c)))
    return np.array(src), np.array(dst), np.array(ctl)


def _morans(Ys, Wn, n_perm=199, seed=SEED):
    """Mean over rows of Moran's I for row vectors of Ys (H, N) with row-normalised weights Wn (N, N); permutation null."""
    N = Ys.shape[1]
    def mean_I(Y):
        Yc = Y - Y.mean(1, keepdim=True)
        num = (Yc * (Yc @ Wn.T)).sum(1)
        den = (Yc ** 2).sum(1).clamp(min=1e-9)
        return float((num / den).mean() * N / Wn.sum())
    obs = mean_I(Ys)
    g = torch.Generator(device="cpu").manual_seed(seed)
    null = [mean_I(Ys[:, torch.randperm(N, generator=g).to(Ys.device)]) for _ in range(n_perm)]
    return dict(I=obs, null_mean=float(np.mean(null)), null_p95=float(np.percentile(null, 95)),
                p=float((1 + np.sum(np.array(null) >= obs)) / (n_perm + 1)))


def _mi_pairs(A, B, nb=8):
    """Plug-in MI (bits, Miller-Madow) between binned columns A[:, p] and B[:, p] (both (H, P) long in [0, nb))."""
    P = A.shape[1]
    idx = (torch.arange(P, device=A.device)[None, :] * nb * nb + A * nb + B).reshape(-1)
    c = torch.bincount(idx, minlength=P * nb * nb).reshape(P, nb, nb).double()
    n = c.sum((1, 2))
    def H(cc, dims):
        p = cc / n.reshape((-1,) + (1,) * (cc.dim() - 1)).clamp(min=1)
        h = -(p * torch.log2(p.clamp(min=1e-300))).sum(dims)
        return h + ((cc > 0).sum(dims).double() - 1).clamp(min=0) / (2 * n * np.log(2))
    return to_np(H(c.sum(2), (1,)) + H(c.sum(1), (1,)) - H(c, (1, 2)))


def run(ctx):
    d, dev, log, tm = ctx.d, ctx.device, ctx.log, Timer()
    out = ctx.expdir(EXP)
    N = d.N
    rng = np.random.default_rng(SEED)
    mu, z = d.ref_D()
    T = d.T; Hn = T // 4
    hD = PERIODS["discovery"][1] // 4
    zt = z.sum(-1).reshape(Hn, 4, N).sum(1)
    xt = d.flows.sum(-1).reshape(Hn, 4, N).sum(1)
    hv = d.fv.reshape(Hn, 4).all(1)
    vD = hv.clone(); vD[hD:] = False
    vC = hv.clone(); vC[:hD] = False
    YsD, YsC, XsD = _std(zt, vD), _std(zt, vC), _std(xt, vD)
    fD = YsD.mean(1); beta = (YsD * fD[:, None]).mean(0) / (fD ** 2).mean()
    fC = YsC.mean(1)
    YfD, YfC = YsD - fD[:, None] * beta[None], YsC - fC[:, None] * beta[None]
    R = {"raw_D": _corr(XsD), "res_D": _corr(YsD), "res_C": _corr(YsC), "fac_D": _corr(YfD), "fac_C": _corr(YfC)}
    res = {"n_stations": N, "k": K, "hours_discovery": int(vD.sum()), "hours_confirmation": int(vC.sum()),
           "network_factor_beta_median": float(beta.median())}
    log(f"  B: correlations {tm()} s")

    # lagged directional: corr(departures_i(t), arrivals_j(t+l)), l = 1..4, discovery 15-min residuals
    a, b = PERIODS["discovery"]
    m = d.fv[a:b]
    def std15(x):
        xv = x[a:b]
        s = (xv - xv[m].mean(0)) / xv[m].std(0).clamp(min=1e-6)
        return s * m[:, None]
    Dp, Ar = std15(z[..., 0]), std15(z[..., 1])
    lagm = torch.stack([(Dp[:-l].T @ Ar[l:]) / (b - a - l) for l in (1, 2, 3, 4)])     # (4, N, N)
    Lag = lagm.max(0).values
    res["lagged_dir_best_lag_share"] = np.bincount(to_np(lagm.argmax(0)).ravel(), minlength=4).tolist()
    def lag_C():
        c0, c1 = PERIODS["confirmation"]; mm = d.fv[c0:c1]
        def s_(x):
            xv = x[c0:c1]; s = (xv - xv[mm].mean(0)) / xv[mm].std(0).clamp(min=1e-6); return s * mm[:, None]
        Dc, Ac = s_(z[..., 0]), s_(z[..., 1])
        return torch.stack([(Dc[:-l].T @ Ac[l:]) / (c1 - c0 - l) for l in (1, 2, 3, 4)]).max(0).values
    LagC = lag_C()

    # behavioural profile similarity (discovery reference, shape-normalised)
    prof = mu.permute(1, 0, 2).reshape(N, -1)
    prof = prof / prof.sum(1, keepdim=True).clamp(min=1e-9)
    pz = (prof - prof.mean(1, keepdim=True)) / prof.std(1, keepdim=True).clamp(min=1e-12)
    Beh = (pz @ pz.T) / pz.shape[1]
    muC = d.seasonal_ref(d.flows, PERIODS["confirmation"])
    pC = muC.permute(1, 0, 2).reshape(N, -1); pC = pC / pC.sum(1, keepdim=True).clamp(min=1e-9)
    pCz = (pC - pC.mean(1, keepdim=True)) / pC.std(1, keepdim=True).clamp(min=1e-12)
    BehC = (pCz @ pCz.T) / pCz.shape[1]

    dist_t = torch.as_tensor(d.dist, device=dev)
    od_t = torch.as_tensor(d.od, device=dev)
    nb = {"geo": _topk(-dist_t), "od": _topk(od_t), "behavior": _topk(Beh), "raw_corr": _topk(R["raw_D"]),
          "residual_corr": _topk(R["res_D"]), "factor_corr": _topk(R["fac_D"]), "lagged_dir": _topk(Lag)}
    od_has = (d.od > 0).sum(1)
    res["od_stations_with_lt_k_destinations"] = int((od_has < K).sum())
    res["graph_metrics"], labs = {}, {}
    for g_ in GRAPHS:
        res["graph_metrics"][g_], labs[g_] = _graph_metrics(nb[g_][0], nb[g_][1], d.dist, d.lat, d.lon)
    E = {g_: _edges(nb[g_][0]) for g_ in GRAPHS}
    J = np.array([[len(E[x] & E[y]) / len(E[x] | E[y]) for y in GRAPHS] for x in GRAPHS])
    uniq = {x: len(E[x] - set().union(*[E[y] for y in GRAPHS if y != x])) / len(E[x]) for x in GRAPHS}
    res["overlap_jaccard"] = dict(graphs=GRAPHS, matrix=J, unique_edge_fraction=uniq, random_expectation=K / (N - 1))
    log(f"  B: graphs {tm()} s")

    # chronological stability (refit on confirmation; blocks for residual graph)
    refitC = {"behavior": _topk(BehC), "residual_corr": _topk(R["res_C"]), "factor_corr": _topk(R["fac_C"]), "lagged_dir": _topk(LagC)}
    def jac_station(n1, n2):
        return float(np.mean([len(set(a_) & set(b_)) / len(set(a_) | set(b_)) for a_, b_ in zip(n1, n2)]))
    res["stability_D_vs_C_jaccard"] = {g_: jac_station(nb[g_][0], refitC[g_][0]) for g_ in refitC}
    blkn = {}
    for nm, (p, q) in BLOCKS.items():
        vb = hv.clone(); vb[:p // 4] = False; vb[q // 4:] = False
        blkn[nm] = _topk(_corr(_std(zt, vb) - _std(zt, vb).mean(1, keepdim=True) * beta[None]))[0]
    bn = list(BLOCKS)
    res["stability_blocks_factor_corr_jaccard"] = {f"{x}-{y}": jac_station(blkn[x], blkn[y]) for i, x in enumerate(bn) for y in bn[i + 1:]}

    # out-of-block edge strength (confirmation factor-adjusted correlation) vs distance-matched controls
    RfC, RrC = to_np(R["fac_C"]), to_np(R["res_C"])
    ob = {}
    for g_ in GRAPHS:
        s, t, c = _matched(nb[g_][0], d.dist, rng)
        diff = RfC[s, t] - RfC[s, c]
        sums = np.bincount(s, diff, minlength=N); cnt = np.bincount(s, minlength=N).astype(float)
        keep = cnt > 0
        est, lo, hi = cluster_boot(sums[keep][:, None], cnt[keep][:, None])
        far = d.dist[s, t] > 2
        if far.sum() >= 20:
            fs = np.bincount(s[far], diff[far], minlength=N); fc = np.bincount(s[far], minlength=N).astype(float); kf = fc > 0
            fe, flo, fhi = cluster_boot(fs[kf][:, None], fc[kf][:, None])
            far_stat = dict(far_diff=float(fe[0]), far_ci=[float(flo[0]), float(fhi[0])])
        else:
            far_stat = dict(far_diff=None, far_ci=[None, None])
        ob[g_] = dict(edge_mean=float(RfC[s, t].mean()), control_mean=float(RfC[s, c].mean()), diff=float(est[0]), ci=[float(lo[0]), float(hi[0])],
                      n_edges=int(len(s)), frac_edges_gt2km=float(far.mean()),
                      frac_gt2km_edges_above_control=float(np.mean(diff[far] > 0)) if far.any() else None,
                      frac_all_edges_beyond2km_and_above_control=float(np.mean(far & (diff > 0))),
                      residual_corr_edge_mean_C=float(RrC[s, t].mean()), **far_stat)
    rnd = np.stack([rng.choice(np.delete(np.arange(N), i), K, replace=False) for i in range(N)])
    s, t, c = _matched(rnd, d.dist, rng)
    ob["random_outdegree_preserving"] = dict(edge_mean=float(RfC[s, t].mean()), control_mean=float(RfC[s, c].mean()),
                                             diff=float((RfC[s, t] - RfC[s, c]).mean()))
    res["out_of_block_edge_strength"] = ob
    log(f"  B: stability/controls {tm()} s")

    # distance vs dependence (all unordered pairs)
    iu = np.triu_indices(N, 1)
    dd = d.dist[iu]
    bins = np.array([0, 0.25, 0.5, 1, 2, 4, 8, 16, 60])
    bi = np.digitize(dd, bins) - 1
    odsym = (d.od + d.od.T)[iu]
    tot_out = d.od.sum(1) + d.od.sum(0)
    odshare = odsym / np.maximum(tot_out[iu[0]] + tot_out[iu[1]], 1)
    curves = {}
    for nm, Mx in (("raw", R["raw_D"]), ("residual", R["res_D"]), ("factor_adjusted", R["fac_D"]), ("factor_adjusted_C", R["fac_C"])):
        v = to_np(Mx)[iu]
        curves[nm] = [[float(np.median(v[bi == k])), float(np.percentile(v[bi == k], 25)), float(np.percentile(v[bi == k], 75))]
                      if (bi == k).any() else [None] * 3 for k in range(len(bins) - 1)]
    curves["od_share_mean"] = [float(odshare[bi == k].mean()) if (bi == k).any() else None for k in range(len(bins) - 1)]
    curves["n_pairs"] = [int((bi == k).sum()) for k in range(len(bins) - 1)]
    res["distance_dependence"] = dict(bins_km=bins.tolist(), **curves)
    near = bi <= 2
    res["seasonal_inflation_le1km"] = float(np.median(to_np(R["raw_D"])[iu][near] - to_np(R["res_D"])[iu][near]))
    res["seasonal_inflation_all"] = float(np.median(to_np(R["raw_D"])[iu] - to_np(R["res_D"])[iu]))
    # H-B2 descriptive: share of stations with >= 1 station beyond 2 km whose discovery factor corr exceeds the median of its 10 nearest
    Rf = to_np(R["fac_D"]); gnb = nb["geo"][0]
    near_med = np.array([np.median(Rf[i, gnb[i]]) for i in range(N)])
    farmask = d.dist > 2
    res["stations_with_far_stronger_than_near_median"] = float(np.mean(((Rf > near_med[:, None]) & farmask).any(1)))

    # spatial autocorrelation (Moran's I) by regime, raw / residual / factor-adjusted
    Wg = torch.zeros(N, N, device=dev)
    Wg.scatter_(1, torch.as_tensor(gnb, device=dev), 1.0)
    Wn = Wg / Wg.sum(1, keepdim=True)
    hrs = torch.arange(Hn, device=dev)[vD]
    hour_local = d.hour[hrs * 4]; dtype_ = d.daytype[hrs * 4]
    regimes = {"all": torch.ones_like(hour_local, dtype=torch.bool),
               "am_peak_workday": (dtype_ == 0) & (hour_local >= 7) & (hour_local < 10),
               "midday_workday": (dtype_ == 0) & (hour_local >= 10) & (hour_local < 16),
               "pm_peak_workday": (dtype_ == 0) & (hour_local >= 16) & (hour_local < 20),
               "night": (hour_local < 6),
               "offday_daytime": (dtype_ > 0) & (hour_local >= 10) & (hour_local < 18)}
    ntot = zt[vD].sum(1)
    q1, q2 = torch.quantile(ntot, torch.tensor([1 / 3, 2 / 3], device=dev))
    regimes["low_activity_anomaly"] = ntot <= q1
    regimes["high_activity_anomaly"] = ntot >= q2
    mor = {}
    for nm, msk in regimes.items():
        mor[nm] = {kind: _morans(Y[msk], Wn, 99 if nm != "all" else 199) for kind, Y in (("raw", XsD), ("residual", YsD), ("factor_adjusted", YfD))}
    res["morans_I"] = mor
    log(f"  B: Moran {tm()} s")

    # regime-specific graphs: within-regime split-half vs between-regime Jaccard (factor-adjusted correlation)
    ldh = d.lday[hrs * 4]
    reg_nb, within = {}, {}
    for nm in [r_ for r_ in regimes if r_ != "all"]:
        msk = regimes[nm]
        if msk.sum() < 50:
            continue
        Ysr = YfD[msk]
        reg_nb[nm] = _topk(_corr(Ysr))[0]
        odd = (ldh[msk] % 2 == 1)
        within[nm] = jac_station(_topk(_corr(Ysr[odd]))[0], _topk(_corr(Ysr[~odd]))[0])
    rn = list(reg_nb)
    between = np.array([[jac_station(reg_nb[x], reg_nb[y]) for y in rn] for x in rn])
    res["regime_graphs"] = dict(regimes=rn, between_jaccard=between, within_split_half_jaccard=within,
                                hours={nm: int(regimes[nm].sum()) for nm in regimes},
                                mean_between=float(between[~np.eye(len(rn), dtype=bool)].mean()) if len(rn) > 1 else None,
                                mean_within=float(np.mean(list(within.values()))) if within else None)

    # nonlinear MI on screened pairs (union of geo, OD, residual top-10) + distance-matched controls; confirmation hours
    scr = sorted(E["geo"] | E["od"] | E["residual_corr"])
    si = np.array([p[0] for p in scr]); sj = np.array([p[1] for p in scr])
    def _ctl(i, j):
        c = np.where(np.abs(d.dist[i] - d.dist[i, j]) <= max(0.15 * d.dist[i, j], 0.1))[0]
        c = c[(c != i) & (c != j)]
        return int(rng.choice(c)) if len(c) else -1
    cj = np.array([_ctl(i, j) for i, j in zip(si, sj)])
    okp = cj >= 0
    si, sj, cj = si[okp], sj[okp], cj[okp]
    edges = torch.quantile(YsD[torch.randperm(YsD.shape[0], generator=torch.Generator().manual_seed(0))[:4000].to(dev)],
                           torch.linspace(0, 1, 9, device=dev)[1:-1], dim=0)          # (7, N) discovery-fitted bin edges
    hC = torch.arange(Hn, device=dev)[vC]
    ZC = zt[hC]; ZCs = (ZC - zt[vD].mean(0)) / zt[vD].std(0).clamp(min=1e-6)
    Bc = (ZCs[:, None, :] > edges[None]).sum(1)                                        # (Hc, N) bins 0..7
    def mi_for(ii, jj, shift=0):
        o = []
        for s0 in range(0, len(ii), 4000):
            A_ = Bc[:, torch.as_tensor(ii[s0:s0 + 4000], device=dev)]
            B_ = torch.roll(Bc, shift, 0)[:, torch.as_tensor(jj[s0:s0 + 4000], device=dev)]
            o.append(_mi_pairs(A_, B_))
        return np.concatenate(o)
    mi_e, mi_c, mi_null = mi_for(si, sj), mi_for(si, cj), mi_for(si, sj, shift=24 * 28)
    rho = RfC[si, sj]
    gmi = -0.5 * np.log2(1 - np.clip(to_np(R["res_C"])[si, sj], -0.99, 0.99) ** 2)
    res["nonlinear_mi_screened"] = dict(n_pairs=int(len(si)), coverage_of_all_pairs=float(len(si) / (N * (N - 1))),
                                        mi_edge_median=float(np.median(mi_e - mi_null)), mi_control_median=float(np.median(mi_c - mi_null)),
                                        gaussian_mi_median=float(np.median(gmi)),
                                        frac_pairs_mi_excess_gt_2x_gaussian=float(np.mean((mi_e - mi_null) > 2 * gmi + 0.005)),
                                        median_mi_minus_gaussian=float(np.median(mi_e - mi_null - gmi)))
    log(f"  B: MI {tm()} s")

    np.savez_compressed(out / "graphs.npz", **{f"nbr_{g_}": nb[g_][0] for g_ in GRAPHS}, **{f"w_{g_}": nb[g_][1] for g_ in GRAPHS},
                        **{f"comm_{g_}": labs[g_] for g_ in GRAPHS}, lat=d.lat, lon=d.lon, node_index=d.st,
                        R_fac_D=to_np(R["fac_D"]).astype(np.float16), R_res_D=to_np(R["res_D"]).astype(np.float16),
                        lag_by_l=to_np(lagm).astype(np.float16), dist=d.dist.astype(np.float16), od=d.od.astype(np.float32))
    res["findings"] = findings(res)
    res["elapsed_s"] = tm()
    jdump(res, out / "result.json")
    return res


def findings(r):
    F = []
    J = dict(zip(r["overlap_jaccard"]["graphs"], r["overlap_jaccard"]["matrix"]))
    jgo = J["geo"][list(r["overlap_jaccard"]["graphs"]).index("od")]
    ob = r["out_of_block_edge_strength"]
    od, geo = ob["od"], ob["geo"]
    okB1 = jgo < 0.5 and od["diff"] >= 0.02 and od["ci"][0] > 0
    F.append(finding("D-B1", "OD graph complements geographic proximity",
                     f"Jaccard(geo,OD)={jgo:.3f}; confirmation factor-adjusted corr of OD edges {od['edge_mean']:.3f} vs distance-matched {od['control_mean']:.3f} "
                     f"(diff {od['diff']:.3f} [{od['ci'][0]:.3f},{od['ci'][1]:.3f}]); geo edges diff {geo['diff']:.3f}",
                     f"diff {od['diff']:.3f}", "cluster bootstrap over source stations", "selection on discovery, strength on confirmation",
                     "candidate" if okB1 else "inconclusive" if od["ci"][0] > 0 else "rejected",
                     confounding="OD aggregated over the full training period (includes confirmation) - not discovery-fitted",
                     intervention="multi-graph (distance + OD) message passing", smallest_test="C5 distance vs distance+OD graph ablation",
                     priority="high", cost="medium", hypothesis="H-B1"))
    rc = ob["residual_corr"]
    fr = rc["frac_all_edges_beyond2km_and_above_control"]
    fd, fci = rc["far_diff"], rc["far_ci"]
    okB2 = rc["frac_edges_gt2km"] >= 0.10 and fd is not None and fd >= 0.02 and fci[0] > 0
    F.append(finding("D-B2", "Distant behaviourally coupled station pairs",
                     f"{100 * rc['frac_edges_gt2km']:.1f}% of discovery residual-corr top-10 edges are > 2 km; {100 * fr:.1f}% of all such edges are > 2 km and exceed "
                     f"a distance-matched control on confirmation; stations with a far (>2 km) partner stronger than their 10-nearest median: "
                     f"{100 * r['stations_with_far_stronger_than_near_median']:.1f}%; far-edge confirmation diff vs matched {fd} CI {fci}",
                     f"far diff {fd}", "cluster bootstrap over source stations",
                     f"D->C Jaccard of residual graph {r['stability_D_vs_C_jaccard']['residual_corr']:.3f}",
                     "candidate" if okB2 else "rejected", confounding="shared land-use / commuter timing; not causal",
                     intervention="learned or correlation-based long-range edges", smallest_test="C5 add residual-corr graph to distance graph",
                     priority="medium", cost="medium", hypothesis="H-B2"))
    inf = r["seasonal_inflation_le1km"]
    F.append(finding("D-B3", "Raw spatial correlation is inflated by shared seasonality",
                     f"median raw minus residual hourly correlation within 1 km: {inf:.3f}; all pairs {r['seasonal_inflation_all']:.3f}",
                     f"{inf:.3f}", "distribution over pairs (descriptive)", "discovery; confirmation curve in result.json",
                     "candidate" if inf >= 0.05 else "rejected", intervention="build correlation graphs on deseasonalised residuals only",
                     smallest_test="C5 raw-corr vs residual-corr graph", priority="medium", cost="none", hypothesis="H-B3"))
    rg = r["regime_graphs"]
    if rg["mean_between"] is not None:
        gap = rg["mean_within"] - rg["mean_between"]
        F.append(finding("D-B4", "Regime-dependent spatial dependence",
                         f"mean within-regime split-half Jaccard {rg['mean_within']:.3f} vs between-regime {rg['mean_between']:.3f}",
                         f"gap {gap:.3f}", "split-half control per regime", "discovery only",
                         "candidate" if gap >= 0.05 else "rejected", confounding="regime hour counts differ (noise level differs)",
                         intervention="regime-conditioned or dynamic graph", smallest_test="C5 static vs time-of-day-conditioned adjacency",
                         priority="medium", cost="medium", hypothesis="H-B4/H-D1"))
    mi = r["nonlinear_mi_screened"]
    F.append(finding("D-B5", "Nonlinear pairwise dependence beyond linear correlation",
                     f"screened {mi['n_pairs']} pairs ({100 * mi['coverage_of_all_pairs']:.2f}% of ordered pairs); median null-corrected MI edges "
                     f"{mi['mi_edge_median']:.4f} vs matched controls {mi['mi_control_median']:.4f} bits; Gaussian-implied {mi['gaussian_mi_median']:.4f}; "
                     f"pairs with MI > 2x Gaussian: {100 * mi['frac_pairs_mi_excess_gt_2x_gaussian']:.1f}%",
                     f"{mi['mi_edge_median']:.4f} bits", "descriptive", "confirmation hours, discovery-fitted bins",
                     "candidate" if mi["frac_pairs_mi_excess_gt_2x_gaussian"] >= 0.2 and mi["median_mi_minus_gaussian"] > 0.01 else "rejected",
                     intervention="nonlinear edge functions", smallest_test="C5 linear vs MLP message function", priority="low", cost="low",
                     hypothesis="H-B1"))
    return F


# ---------------------------------------------------------------- figures
def figures(root, figdir):
    import json
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from . import figs as G
    G.setup()
    o = root / EXP
    r = json.loads((o / "result.json").read_text(encoding="utf-8"))
    Z = np.load(o / "graphs.npz")
    lat, lon = Z["lat"], Z["lon"]
    made = []

    def edges_lc(nbr, color, lw=0.3, alpha=0.5):
        N, k = nbr.shape
        i = np.repeat(np.arange(N), k); j = nbr.ravel()
        seg = np.stack([np.column_stack([lon[i], lat[i]]), np.column_stack([lon[j], lat[j]])], 1)
        return LineCollection(seg, colors=color, linewidths=lw, alpha=alpha)

    show = (("geo", "Geographic 10-NN"), ("od", "Training OD (top-10 destinations)"),
            ("factor_corr", "Residual corr. after network factor"), ("lagged_dir", "Lagged departure->arrival corr."))
    fig, axs = plt.subplots(1, 4, figsize=(12, 4.2))
    for ax, (g, t) in zip(axs, show):
        G.geo(ax, lat, lon, c="#bdbdbd", s=1.5)
        ax.add_collection(edges_lc(Z[f"nbr_{g}"], G.CAT[0]))
        m = r["graph_metrics"][g]
        ax.set_title(f"{t}\nmedian edge {m['edge_km_median']:.2f} km", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    made.append(G.save(fig, figdir, "c1b_01_graph_family_maps", G.NOTE + " Directed top-10 out-neighbour graphs; correlation graphs fitted on discovery hours."))

    od = Z["od"].astype(float)
    iu = np.argsort(od.ravel())[::-1][:1500]
    ii, jj = np.unravel_index(iu, od.shape)
    w = od.ravel()[iu]
    fig, ax = plt.subplots(figsize=(6, 6.5))
    G.geo(ax, lat, lon, c="#cfcfcf", s=1.5)
    seg = np.stack([np.column_stack([lon[ii], lat[ii]]), np.column_stack([lon[jj], lat[jj]])], 1)
    ax.add_collection(LineCollection(seg, colors=G.CAT[1], linewidths=0.2 + 2.0 * w / w.max(), alpha=0.35))
    ax.set_title("1,500 largest training OD flows between selected stations")
    made.append(G.save(fig, figdir, "c1b_02_od_flow_map", G.NOTE + " Line width proportional to trips (start and end in training)."))

    J = np.array(r["overlap_jaccard"]["matrix"], float); gn = r["overlap_jaccard"]["graphs"]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    im = ax.imshow(J, cmap=G.SEQ, vmin=0, vmax=1)
    for i in range(len(gn)):
        for j in range(len(gn)):
            ax.text(j, i, f"{J[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if J[i, j] > 0.6 else "#191919")
    ax.set_xticks(range(len(gn))); ax.set_xticklabels(gn, rotation=45, ha="right"); ax.set_yticks(range(len(gn))); ax.set_yticklabels(gn); ax.grid(False)
    ax.set_title("Edge overlap between candidate graphs (Jaccard)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    made.append(G.save(fig, figdir, "c1b_03_graph_overlap", G.NOTE + f" Random expectation {r['overlap_jaccard']['random_expectation']:.4f}."))

    dd = r["distance_dependence"]
    b = np.array(dd["bins_km"]); xm = np.sqrt(np.maximum(b[:-1], 0.1) * b[1:])
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for nm, c, lab in (("raw", G.CAT[0], "raw hourly counts"), ("residual", G.CAT[1], "deseasonalised residual"),
                       ("factor_adjusted", G.CAT[2], "residual minus network factor"), ("factor_adjusted_C", G.CAT[2], "  same, confirmation")):
        v = np.array([x if x[0] is not None else [np.nan] * 3 for x in dd[nm]], float)
        ax.plot(xm, v[:, 0], color=c, marker="o", ms=3, ls=":" if nm.endswith("_C") else "-", label=lab)
        if not nm.endswith("_C"):
            ax.fill_between(xm, v[:, 1], v[:, 2], color=c, alpha=0.12, lw=0)
    ax.set_xscale("log"); ax.set_xlabel("Pair distance (km)"); ax.set_ylabel("Pairwise correlation (median, IQR)")
    ax.axhline(0, color="#666", lw=0.6); ax.legend(fontsize=7)
    ax.set_title("Distance versus dependence")
    made.append(G.save(fig, figdir, "c1b_04_distance_dependence"))

    ob = r["out_of_block_edge_strength"]
    gl = [g for g in gn]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    y = np.arange(len(gl))
    est = np.array([ob[g]["diff"] for g in gl]); lo = np.array([ob[g]["ci"][0] for g in gl]); hi = np.array([ob[g]["ci"][1] for g in gl])
    ax.errorbar(est, y, xerr=[est - lo, hi - est], fmt="o", color=G.CAT[0], ms=4, capsize=2)
    ax.axvline(0, color="#666", lw=0.6)
    ax.axvline(ob["random_outdegree_preserving"]["diff"], color="#999", ls="--", lw=0.8, label="random out-degree-preserving graph")
    ax.set_yticks(y); ax.set_yticklabels(gl); ax.invert_yaxis()
    ax.set_xlabel("Confirmation corr. of edge minus distance-matched control (95% CI)")
    ax.set_title("Out-of-block edge strength beyond distance"); ax.legend(fontsize=7, loc="lower right")
    made.append(G.save(fig, figdir, "c1b_05_edge_strength_vs_matched", G.NOTE + " Edges selected on discovery; strength measured on confirmation; cluster bootstrap by source station."))

    rg = r["regime_graphs"]
    if rg["regimes"]:
        Bj = np.array(rg["between_jaccard"], float); rn = rg["regimes"]
        for i, nm in enumerate(rn):
            Bj[i, i] = rg["within_split_half_jaccard"][nm]
        fig, ax = plt.subplots(figsize=(6, 4.8))
        im = ax.imshow(Bj, cmap=G.SEQ, vmin=0, vmax=max(0.3, Bj.max()))
        for i in range(len(rn)):
            for j in range(len(rn)):
                ax.text(j, i, f"{Bj[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if Bj[i, j] > 0.6 * Bj.max() else "#191919")
        ax.set_xticks(range(len(rn))); ax.set_xticklabels(rn, rotation=45, ha="right"); ax.set_yticks(range(len(rn))); ax.set_yticklabels(rn); ax.grid(False)
        ax.set_title("Regime graph agreement (diagonal = split-half control)")
        fig.colorbar(im, ax=ax, shrink=0.8, label="Mean per-station Jaccard")
        made.append(G.save(fig, figdir, "c1b_06_regime_graph_stability"))

    mo = r["morans_I"]
    reg = list(mo)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(reg)); wd = 0.26
    for k, (kind, c) in enumerate((("raw", G.CAT[0]), ("residual", G.CAT[1]), ("factor_adjusted", G.CAT[2]))):
        ax.bar(x + (k - 1) * wd, [mo[g][kind]["I"] for g in reg], wd * 0.92, color=c, label=kind)
        ax.scatter(x + (k - 1) * wd, [mo[g][kind]["null_p95"] for g in reg], marker="_", color="#191919", s=60, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(reg, rotation=30, ha="right"); ax.set_ylabel("Mean Moran's I (geo 10-NN weights)")
    ax.set_title("Spatial autocorrelation of standardised hourly flows (black tick = permutation 95th pct)"); ax.legend(fontsize=7)
    made.append(G.save(fig, figdir, "c1b_07_morans_I_by_regime"))

    lb = Z["lag_by_l"].astype(float); dist = Z["dist"].astype(float)
    nod, ngeo = Z["nbr_od"], Z["nbr_geo"]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for nbm, lab, c in ((nod, "OD top-10 edges", G.CAT[1]), (ngeo, "geographic 10-NN edges", G.CAT[0])):
        i = np.repeat(np.arange(nbm.shape[0]), nbm.shape[1]); j = nbm.ravel()
        ax.plot([15, 30, 45, 60], [np.median(lb[l][i, j]) for l in range(4)], marker="o", color=c, label=f"{lab}: dep(i, t) -> arr(j, t+l)")
        ax.plot([15, 30, 45, 60], [np.median(lb[l][j, i]) for l in range(4)], marker="o", color=c, ls=":", label=f"{lab}: reverse direction")
    ax.set_xlabel("Lag l (minutes)"); ax.set_ylabel("Median lagged correlation"); ax.legend(fontsize=6.5)
    ax.set_title("Directional lagged dependence (discovery residuals)")
    made.append(G.save(fig, figdir, "c1b_08_lagged_directional"))

    lab = Z["comm_factor_corr"]
    big = np.argsort(-np.bincount(lab))[:6]
    fig, axs = plt.subplots(1, len(big), figsize=(12, 3.2))
    for ax, c, col in zip(axs, big, G.CAT):
        G.geo(ax, lat, lon, c="#e3e3e3", s=1.5)
        m = lab == c
        ax.scatter(lon[m], lat[m], s=3, c=col, lw=0)
        ax.set_title(f"community {c} (n={m.sum()})", fontsize=8); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    made.append(G.save(fig, figdir, "c1b_09_communities_factor_graph",
                       G.NOTE + f" Louvain on the factor-adjusted residual graph; {r['graph_metrics']['factor_corr']['communities']} communities, 6 largest shown."))
    try:
        import folium
        mlat, mlon = float(np.mean(lat)), float(np.mean(lon))
        fm = folium.Map(location=[mlat, mlon], zoom_start=12, tiles="cartodbpositron")
        for g, col in (("geo", "#257de0"), ("od", "#f47230"), ("factor_corr", "#00b894")):
            fg = folium.FeatureGroup(name=g, show=(g == "od"))
            nbm = Z[f"nbr_{g}"]
            for i in range(nbm.shape[0]):
                for j in nbm[i][:3]:
                    folium.PolyLine([[lat[i], lon[i]], [lat[j], lon[j]]], color=col, weight=1, opacity=0.5).add_to(fg)
            fg.add_to(fm)
        for i in range(len(lat)):
            folium.CircleMarker([lat[i], lon[i]], radius=1.5, color="#555", fill=True, tooltip=f"node {int(Z['node_index'][i])}").add_to(fm)
        folium.LayerControl().add_to(fm)
        fm.save(str(figdir / "c1b_10_interactive_graphs.html"))
        made.append("c1b_10_interactive_graphs.html")
    except ImportError:
        pass
    return made
