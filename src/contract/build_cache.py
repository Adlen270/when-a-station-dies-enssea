"""Build the UM-C0-003 derived contract cache (never modifies the package).

Writes to --cache (default work/UM-C0-003/cache, gitignored):
  inputs/   time-major memmaps (input-safe):
      flows.npy (T,N,2) int16, flow_time_valid.npy (T,), status.npy (T,N,6) int16, status_class.npy (T,N) int8,
      age_min.npy (T,N) int32 (-1 = never observed), trips_since_change.npy (T,N) int16,
      reliability.npy (T,N) uint8 (spec.REL_BITS), network_new_frac.npy (T,) float32, network_gap_len.npy (T,) int16,
      calendar.npy (T,11), weather.npy (T,10)
  labels/   cls_valid.npy (T,N) bool (= classification_valid_24h)
  static/   static_features.npy (N,S) + names, norm_stats.json, adjacency_distance.npy, adjacency_od.npy, distance_km.npy
  retro/    EVALUATION ONLY: service_oos_day.npy (N,D) bool (P1), service_oos_p2.npy, outage_intervals.csv
  manifest.json with source and output SHA-256 prefixes

    python -m src.contract.build_cache [--cache work/UM-C0-003/cache]
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import spec

N, T, TRAIN = spec.N_STATIONS, spec.T_STEPS, spec.SPLITS["train"][1]
D = T // 96
BLOCK = 2048


def sha(path, n=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def mm(path, shape, dtype):
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def haversine_km(lat, lon):
    la, lo = np.radians(lat)[:, None], np.radians(lon)[:, None]
    a = np.sin((la - la.T) / 2) ** 2 + np.cos(la) * np.cos(la.T) * np.sin((lo - lo.T) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def build(root, cache):
    t0 = time.time()
    months = sorted(p.stem.split("_")[1] for p in (root / "processed_flows").glob("flows_*.npy"))
    # ---- flows (already time-major) ----
    fl = mm(cache / "inputs/flows.npy", (T, N, 2), np.int16)
    k = 0
    for m in months:
        a = np.load(root / f"processed_flows/flows_{m}.npy", mmap_mode="r")
        assert int(a.max()) < 32767
        fl[k:k + len(a)] = a; k += len(a)
    assert k == T
    fl.flush()
    ftv = np.load(root / "processed_flows/flow_time_valid.npy")
    np.save(cache / "inputs/flow_time_valid.npy", ftv)
    cumf = np.zeros((T + 1, N), np.int32)               # cumulative trips (dep+arr) before bin k
    for a in range(0, T, BLOCK):
        cumf[a + 1:a + BLOCK + 1] = cumf[a] + np.cumsum(fl[a:a + BLOCK].sum(-1, dtype=np.int32), 0)

    # ---- status: transpose station-major -> time-major, derive age / reliability ----
    st = np.load(root / "processed_status/station_states.npy", mmap_mode="r")
    oa = np.load(root / "processed_status/observed_at.npy", mmap_mode="r")
    sc = np.load(root / "processed_status/status_class.npy", mmap_mode="r")
    cv = np.load(root / "processed_quality/classification_valid_24h.npy", mmap_mode="r")
    ts = np.load(root / "processed_external/timestamps_utc.npy")
    assert ts[0] == spec.START_EPOCH and np.all(np.diff(ts) == 900)
    unk_ts = np.iinfo(np.int32).min
    o_st = mm(cache / "inputs/status.npy", (T, N, 6), np.int16)
    o_sc = mm(cache / "inputs/status_class.npy", (T, N), np.int8)
    o_age = mm(cache / "inputs/age_min.npy", (T, N), np.int32)
    o_tsc = mm(cache / "inputs/trips_since_change.npy", (T, N), np.int16)
    o_rel = mm(cache / "inputs/reliability.npy", (T, N), np.uint8)
    o_cv = mm(cache / "labels/cls_valid.npy", (T, N), bool)
    new_obs = np.zeros(T, np.int32)
    future_obs = 0
    for a in range(0, T, BLOCK):
        b = min(T, a + BLOCK)
        s = np.ascontiguousarray(np.swapaxes(st[:, a:b], 0, 1)); o_st[a:b] = s
        o_sc[a:b] = np.asarray(sc[:, a:b]).T
        o_cv[a:b] = np.asarray(cv[:, a:b]).T
        obs = np.asarray(oa[:, a:b]).T.astype(np.int64)               # (b-a, N); stored as seconds since START_UTC
        known = obs != unk_ts
        obs = np.where(known, obs + spec.START_EPOCH, 0)              # -> Unix epoch seconds
        tcol = ts[a:b, None]
        future_obs += int((known & (obs > tcol)).sum())
        age = np.where(known, (tcol - obs) // 60, -1)
        o_age[a:b] = age.astype(np.int32)
        # trips in complete bins strictly after the bin containing the last observation and before t
        kobs = np.where(known, (obs - spec.START_EPOCH) // 900 + 1, 0)
        kobs = np.clip(kobs, 0, T)
        tt = np.arange(a, b)[:, None]
        kobs = np.minimum(kobs, tt)
        since = cumf[tt, np.arange(N)[None, :]] - cumf[kobs, np.arange(N)[None, :]]
        since = np.where(known, since, 0)
        o_tsc[a:b] = np.minimum(since, 32767).astype(np.int16)
        # new observation during step (k-1, k]
        prev = np.asarray(oa[:, a - 1:b - 1]).T if a > 0 else np.concatenate([np.full((1, N), unk_ts), np.asarray(oa[:, 0:b - 1]).T])
        prev = np.where(prev != unk_ts, prev.astype(np.int64) + spec.START_EPOCH, 0)
        new_obs[a:b] = ((obs != prev) & known).sum(1)
        bikes, free, rent, ret = s[..., 0], s[..., 1], s[..., 4], s[..., 5]
        rel = np.zeros((b - a, N), np.uint8)
        B = spec.REL_BITS
        rel |= (~known).astype(np.uint8) << B["missing"]
        rel |= (known & (age > spec.FRESHNESS_MINUTES)).astype(np.uint8) << B["stale"]
        rel |= (known & (rent == 0) & (ret == 0)).astype(np.uint8) << B["reported_closed"]
        rel |= (known & ((rent == 0) ^ (ret == 0))).astype(np.uint8) << B["reported_partial"]
        rel |= (known & (bikes == 0) & (free == 0)).astype(np.uint8) << B["zero_capacity"]
        rel |= (known & (since >= spec.FEED_INCONSISTENT_TRIPS)).astype(np.uint8) << B["feed_inconsistent"]
        rel |= (np.asarray(sc[:, a:b]).T < 0).astype(np.uint8) << B["unknown_state"]
        o_rel[a:b] = rel
    assert future_obs == 0, future_obs
    frac = new_obs / N
    low = frac < spec.NETWORK_GAP_FRACTION
    run = np.zeros(T, np.int16)
    for i in range(T):
        run[i] = (run[i - 1] + 1 if i else 1) if low[i] else 0
    gap = run >= spec.NETWORK_GAP_MIN_STEPS                         # causal: uses steps <= t only
    for a in range(0, T, BLOCK):
        b = min(T, a + BLOCK)
        o_rel[a:b] |= (gap[a:b, None].astype(np.uint8) << spec.REL_BITS["network_gap"])
    np.save(cache / "inputs/network_new_frac.npy", frac.astype(np.float32))
    np.save(cache / "inputs/network_gap_len.npy", run)
    for arr in (o_st, o_sc, o_age, o_tsc, o_rel, o_cv):
        arr.flush()
    np.save(cache / "inputs/calendar.npy", np.load(root / "processed_external/calendar.npy"))
    np.save(cache / "inputs/weather.npy", np.load(root / "processed_external/weather.npy"))
    np.save(cache / "inputs/timestamps_utc.npy", ts)

    # ---- static features, normalisation, graphs: training rows only ----
    sel = pd.read_csv(root / "selected_stations_1200.csv").sort_values("node_index").reset_index(drop=True)
    assert (sel.node_index.values == np.arange(N)).all()
    tr = slice(0, TRAIN)
    v = ftv[tr]
    ftr = np.asarray(fl[tr], np.float32)[v]                         # (n_valid_train, N, 2)
    mean, std = ftr.mean(0), ftr.std(0)
    del ftr
    slots = np.asarray(o_st[tr, :, 2], np.float32)
    slots[slots < 0] = np.nan
    cap = np.nanmedian(slots, 0); del slots
    cap = np.where(np.isfinite(cap) & (cap > 0), cap, np.nan)
    cap = np.where(np.isnan(cap), np.nanmedian(cap), cap)
    agev = np.asarray(o_age[tr], np.float32); agev = np.log1p(agev[agev >= 0])
    cls_tr = np.asarray(o_sc[tr]); cvt = np.asarray(o_cv[tr])
    n_valid = cvt.sum(0)
    empty_rate = ((cls_tr == 0) & cvt).sum(0) / np.maximum(n_valid, 1)
    full_rate = ((cls_tr == 2) & cvt).sum(0) / np.maximum(n_valid, 1)
    del cls_tr, cvt
    raw_static = np.column_stack([sel.latitude, sel.longitude, np.log1p(sel.total_activity), np.log1p(cap),
                                  empty_rate, full_rate, np.log1p(mean[:, 0]), np.log1p(mean[:, 1])]).astype(np.float64)
    names = ["lat", "lon", "log_train_activity", "log_capacity_ref", "train_empty_rate", "train_full_rate",
             "log_train_mean_departures", "log_train_mean_arrivals"]
    smu, ssd = raw_static.mean(0), raw_static.std(0)
    static = ((raw_static - smu) / np.where(ssd > 0, ssd, 1)).astype(np.float32)
    (cache / "static").mkdir(parents=True, exist_ok=True)
    np.save(cache / "static/static_features.npy", static)
    np.save(cache / "static/capacity_ref.npy", cap.astype(np.float32))
    dist = haversine_km(sel.latitude.values, sel.longitude.values)
    np.save(cache / "static/distance_km.npy", dist.astype(np.float32))
    # distance graph: k=10 nearest neighbours, Gaussian kernel with sigma = std of kNN distances (training-free, static)
    kn = 10
    idx = np.argsort(dist, 1)[:, 1:kn + 1]
    dk = np.take_along_axis(dist, idx, 1)
    sigma = float(dk.std())
    A = np.zeros((N, N), np.float32)
    np.put_along_axis(A, idx, np.exp(-(dk / sigma) ** 2).astype(np.float32), 1)
    A = np.maximum(A, A.T)
    np.save(cache / "static/adjacency_distance.npy", A)
    od = np.load(root / "processed_flows/OD_training_counts.npy").astype(np.float64)   # training-only (UM-C0-002)
    np.fill_diagonal(od, 0)
    rs = od.sum(1, keepdims=True)
    np.save(cache / "static/adjacency_od.npy", (od / np.where(rs > 0, rs, 1)).astype(np.float32))
    norm = dict(fit_split="train", fit_range=[0, TRAIN], flow_mean=mean.tolist(), flow_std=std.tolist(),
                log_age_mean=float(agev.mean()), log_age_std=float(agev.std()), static_names=names,
                static_raw_mean=smu.tolist(), static_raw_std=ssd.tolist(),
                distance_graph=dict(k=kn, sigma_km=sigma), od_graph="row-normalised OD_training_counts (train start and end)")
    (cache / "static/norm_stats.json").write_text(json.dumps(norm), encoding="utf-8")

    # ---- retrospective, evaluation-only ----
    day_trips = cumf[np.arange(1, D + 1) * 96] - cumf[np.arange(D) * 96]          # (D, N)
    op_day = np.zeros((D, N), bool)
    for a in range(0, T, BLOCK):
        b = min(T, a + BLOCK)
        r = o_rel[a:b]
        op = ((r & ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3))) == 0)          # known, fresh, renting & returning
        np.logical_or.at(op_day, np.arange(a, b) // 96, op)
    zero = day_trips == 0
    p1 = (zero & ~op_day).T
    zl = np.vstack([np.ones((1, N), bool), zero[:-1]]); zr = np.vstack([zero[1:], np.ones((1, N), bool)])
    p2 = (zero & zl & zr).T
    (cache / "retro").mkdir(parents=True, exist_ok=True)
    np.save(cache / "retro/service_oos_day.npy", p1)
    np.save(cache / "retro/service_oos_p2.npy", p2)
    ref = pd.read_csv(Path("evidence/UM-C0-002/service_mask_p1_station_days.csv"))
    ref_mask = np.zeros((N, D), bool)
    ref_mask[ref.node_index.values, ((pd.to_datetime(ref.utc_date) - pd.Timestamp("2024-11-01")).dt.days).values] = True
    p1_match = int((ref_mask != p1).sum())

    id2node = dict(zip(sel.id, sel.node_index))
    val = pd.read_csv(root / "validated_outages.csv", parse_dates=["start", "reopening"])
    cand = pd.read_csv(root / "candidate_outages.csv", parse_dates=["start", "reopening"])
    val["tier"] = np.where(val.validation_result == "strongly_supported", "confirmed",
                           np.where(val.validation_result == "trips_during_closure", "contradicted", "unverifiable"))
    key = ["station_id", "start"]
    cand = cand.merge(val[key + ["tier"]], on=key, how="left")
    extra = cand[cand.tier.isna()].assign(tier="candidate_only")
    iv = pd.concat([val[key + ["reopening", "tier", "validation_result", "duration_min"]],
                    extra[key + ["reopening", "tier", "duration_min"]]], ignore_index=True)
    iv = iv[iv.station_id.isin(id2node)].copy()
    iv["node_index"] = iv.station_id.map(id2node).astype(int)
    toi = lambda s: ((s - pd.Timestamp("2024-11-01")).dt.total_seconds() / 900.0).values
    iv["start_idx"], iv["end_idx"] = toi(iv.start), toi(iv.reopening)               # fractional grid positions
    iv = iv.sort_values(["tier", "node_index", "start"]).reset_index(drop=True)
    iv.to_csv(cache / "retro/outage_intervals.csv", index=False)

    out_hash = {str(p.relative_to(cache)).replace("\\", "/"): sha(p)[:16] for p in sorted(cache.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    src = ["processed_flows/OD_training_counts.npy", "processed_flows/flow_time_valid.npy", "processed_status/station_states.npy",
           "processed_status/observed_at.npy", "processed_status/status_class.npy", "processed_quality/classification_valid_24h.npy",
           "processed_external/calendar.npy", "processed_external/weather.npy", "selected_stations_1200.csv",
           "validated_outages.csv", "candidate_outages.csv"] + [f"processed_flows/flows_{m}.npy" for m in months]
    man = dict(experiment_id="UM-C0-003", builder="src/contract/build_cache.py", sources={s: sha(root / s)[:16] for s in src},
               outputs=out_hash, checks=dict(future_observations=future_obs, p1_cells_differing_from_UM_C0_002=p1_match,
                                             network_gap_steps=int(gap.sum()), outage_intervals_by_tier=iv.tier.value_counts().to_dict()),
               elapsed_seconds=round(time.time() - t0, 1))
    (cache / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man["checks"], indent=1), man["elapsed_seconds"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("URBAN_MOBILITY_DATA_ROOT"))
    ap.add_argument("--cache", default="work/UM-C0-003/cache")
    a = ap.parse_args()
    build(Path(a.root), Path(a.cache))


if __name__ == "__main__":
    main()
