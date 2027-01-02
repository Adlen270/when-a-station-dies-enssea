"""UM-C0-002: status observation timing, reliability, masks and status/trip temporal alignment.

Reads the processed package arrays (read-only, memory-mapped). Test-split *outcomes* are not
summarised beyond integrity counts (coverage/mask counts); no test distributions are plotted.

    python -m src.audit.status_audit --out evidence/UM-C0-002
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

N, T, TRAIN, VAL = 1200, 40896, 29184, 35040
SPLITS = {"train": (0, TRAIN), "validation": (TRAIN, VAL), "test": (VAL, T)}
MISSING = -2147483648
START = pd.Timestamp("2024-11-01T00:00:00Z")
AGE_EDGES_MIN = [0, 15, 60, 180, 360, 720, 1440, 2880, 10080, 1e12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("URBAN_MOBILITY_DATA_ROOT"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-lag", type=int, default=24)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    st = np.load(root / "processed_status/station_states.npy", mmap_mode="r")
    cl = np.load(root / "processed_status/status_class.npy", mmap_mode="r")
    obs = np.load(root / "processed_status/observed_at.npy", mmap_mode="r")
    rep = np.load(root / "processed_status/reported_at.npy", mmap_mode="r")
    cv = np.load(root / "processed_quality/classification_valid_24h.npy", mmap_mode="r")
    sv = np.load(root / "processed_quality/status_valid_24h.npy", mmap_mode="r")
    ov = np.load(root / "processed_quality/operational_valid_24h.npy", mmap_mode="r")
    capv = np.load(root / "processed_quality/capacity_valid_24h.npy", mmap_mode="r")
    fvalid = np.load(root / "processed_flows/flow_time_valid.npy")
    months = sorted(p.stem.split("_")[1] for p in (root / "processed_flows").glob("flows_*.npy"))
    flows = np.concatenate([np.load(root / f"processed_flows/flows_{m}.npy", mmap_mode="r") for m in months], axis=0)
    grid = np.arange(T, dtype=np.int64) * 900

    ts_known = np.zeros(T, np.int32); ts_cv = np.zeros(T, np.int32); ts_closed = np.zeros(T, np.int32)
    ts_new_obs = np.zeros(T, np.int32); ts_age_gt60 = np.zeros(T, np.int32)
    ts_empty = np.zeros(T, np.int32); ts_full = np.zeros(T, np.int32)
    first_known = np.full(N, -1, np.int64)
    reason = {s: dict(potential=0, never_observed_yet=0, stale_over_24h=0, closed_or_not_renting_returning=0,
                      zero_bikes_zero_docks=0, other=0, class_valid=0) for s in SPLITS}
    age_hist = {s: np.zeros(len(AGE_EDGES_MIN) - 1, np.int64) for s in ("train", "validation")}
    lag_hist_edges = [-1e9, 0, 60, 120, 300, 900, 3600, 86400, 1e12]
    lag_hist = np.zeros(len(lag_hist_edges) - 1, np.int64)
    mask_checks = dict(cv_implies_sv=0, cv_class_negative=0, sv_differs_from_known_and_age_le_24h=0,
                       operational_equals_status_valid=bool(True), cap_valid_outside_status_valid=0)
    lags = np.arange(-args.max_lag, args.max_lag + 1)
    xc_num = np.zeros(len(lags)); xc_n = np.zeros(len(lags))
    xc_station = np.zeros((N, len(lags)))
    tr_mask_flow = fvalid[:TRAIN].copy()

    for i in range(N):
        a = np.asarray(st[i]); c = np.asarray(cl[i]); o = np.asarray(obs[i]).astype(np.int64); r = np.asarray(rep[i]).astype(np.int64)
        known = o != MISSING
        age = np.where(known, grid - o, -1)
        b, f, slots, eb, rent, ret = a.T.astype(np.int32)
        closed = known & ((rent == 0) | (ret == 0))
        cvi = np.asarray(cv[i]); svi = np.asarray(sv[i])
        fk = np.flatnonzero(known); first_known[i] = fk[0] if fk.size else -1
        ts_known += known; ts_cv += cvi; ts_closed += closed
        ts_age_gt60 += known & (age > 3600)
        ts_empty += cvi & (c == 0); ts_full += cvi & (c == 2)
        newo = np.zeros(T, bool); newo[1:] = known[1:] & (o[1:] != o[:-1]); newo[0] = known[0]
        ts_new_obs += newo
        mask_checks["cv_implies_sv"] += int(np.count_nonzero(cvi & ~svi))
        mask_checks["cv_class_negative"] += int(np.count_nonzero(cvi & (c < 0)))
        mask_checks["sv_differs_from_known_and_age_le_24h"] += int(np.count_nonzero(svi != (known & (age <= 86400))))
        mask_checks["operational_equals_status_valid"] &= bool(np.array_equal(np.asarray(ov[i]), svi))
        mask_checks["cap_valid_outside_status_valid"] += int(np.count_nonzero(np.asarray(capv[i]) & ~svi))
        rk = known & (r != MISSING)
        lag_hist += np.histogram((o - r)[rk], bins=lag_hist_edges)[0]
        for s, (l, h) in SPLITS.items():
            z = reason[s]; k, ag, cc, cvs = known[l:h], age[l:h], closed[l:h], cvi[l:h]
            z["potential"] += h - l
            z["class_valid"] += int(cvs.sum())
            nv = ~cvs
            r0 = nv & ~k; z["never_observed_yet"] += int(r0.sum())
            r1 = nv & k & (ag > 86400); z["stale_over_24h"] += int(r1.sum())
            r2 = nv & k & (ag <= 86400) & cc[...]; z["closed_or_not_renting_returning"] += int(r2.sum())
            r3 = nv & k & (ag <= 86400) & ~cc & (b[l:h] == 0) & (f[l:h] == 0); z["zero_bikes_zero_docks"] += int(r3.sum())
            z["other"] += int((nv & ~r0 & ~r1 & ~r2 & ~r3).sum())
            if s in age_hist:
                age_hist[s] += np.histogram(ag[k] / 60, bins=AGE_EDGES_MIN)[0]
        # alignment (descriptive timing check, never a feature): change in as-of bikes over [t, t+1) vs net flow
        # (arr - dep) in bin t+lag. Strictly train-internal (UM-C0-002 review fix): both states t, t+1 and every
        # lagged flow bin lie in [0, TRAIN); the first validation state (index TRAIN) is never read.
        M = TRAIN - 1  # number of within-train one-step changes
        bt = b[:TRAIN].astype(np.float64)
        ok_b = known[:TRAIN] & (b[:TRAIN] >= 0) & ~closed[:TRAIN]
        db = bt[1:] - bt[:-1]; okd = ok_b[1:] & ok_b[:-1]
        net = (flows[:M, i, 1].astype(np.float64) - flows[:M, i, 0])
        fm = tr_mask_flow[:M]
        for j, L in enumerate(lags):
            if L >= 0:
                x, y, m = db[:M - L], net[L:], okd[:M - L] & fm[L:]
            else:
                x, y, m = db[-L:], net[:M + L], okd[-L:] & fm[:M + L]
            if m.sum() > 100:
                xx, yy = x[m] - x[m].mean(), y[m] - y[m].mean()
                den = np.sqrt((xx ** 2).sum() * (yy ** 2).sum())
                rr = (xx * yy).sum() / den if den > 0 else 0.0
                xc_station[i, j] = rr; xc_num[j] += rr; xc_n[j] += 1
        if i % 200 == 0:
            print(f"station {i} t={time.time() - t0:.0f}s", flush=True)

    # network-wide scraper gaps: runs of grid steps with < 1% stations getting a new observation
    low = ts_new_obs < 0.01 * N
    runs = []; k = 0
    while k < T:
        if low[k]:
            j = k
            while j < T and low[j]: j += 1
            if j - k >= 4: runs.append((k, j))
            k = j
        else:
            k += 1
    gaps = [dict(start_utc=str(START + pd.Timedelta(minutes=15 * a)), end_utc=str(START + pd.Timedelta(minutes=15 * b)),
                 steps=b - a, split=next(s for s, (l, h) in SPLITS.items() if l <= a < h)) for a, b in runs]

    # closure episodes from observable as-of state (input-safe signal): runs where renting==0 & returning==0
    ep = {s: 0 for s in SPLITS}; ep_steps = {s: 0 for s in SPLITS}
    for i in range(N):
        a = np.asarray(st[i, :, 4:6]); o = np.asarray(obs[i]) != MISSING
        cz = o & (a[:, 0] == 0) & (a[:, 1] == 0)
        d = np.diff(cz.astype(np.int8), prepend=0)
        for s0 in np.flatnonzero(d == 1):
            s = next(s for s, (l, h) in SPLITS.items() if l <= s0 < h); ep[s] += 1
        for s, (l, h) in SPLITS.items():
            ep_steps[s] += int(cz[l:h].sum())

    # absent station-months (from earlier audit): flows and status there
    pres = pd.read_csv(root / "audit_station_month_presence.csv")
    absent = pres[pres.observations == 0][["month", "node_index"]]
    mb = {}
    a0 = 0
    for m in months:
        n = np.load(root / f"processed_flows/flows_{m}.npy", mmap_mode="r").shape[0]; mb[m] = (a0, a0 + n); a0 += n
    absent_rows = []
    for _, rrow in absent.iterrows():
        l, h = mb[str(rrow.month)]; i = int(rrow.node_index)
        absent_rows.append(dict(month=int(rrow.month), node_index=i, flow_total=int(flows[l:h, i].sum()),
                                class_valid_steps=int(np.asarray(cv[i, l:h]).sum()), steps=h - l))
    absent_df = pd.DataFrame(absent_rows)

    # zero-flow station-months across all months (activity collapse / possible code changes), integrity only
    zero_month = []
    for m, (l, h) in mb.items():
        tot = flows[l:h].sum(axis=(0, 2))
        zero_month.append(dict(month=m, stations_zero_flow=int((tot == 0).sum()), stations_lt_10=int((tot < 10).sum())))

    xc = xc_num / np.maximum(xc_n, 1)
    res = dict(
        experiment_id="UM-C0-002", component="status_audit",
        first_known_step=dict(min=int(first_known.min()), max=int(first_known.max()),
                              median=int(np.median(first_known)),
                              min_utc=str(START + pd.Timedelta(minutes=15 * int(first_known.min())))),
        unknown_reasons_by_split=reason,
        observation_age_hist_minutes=dict(edges=AGE_EDGES_MIN[:-1] + ["inf"], **{k: v.tolist() for k, v in age_hist.items()}),
        observed_minus_reported_seconds_hist=dict(edges=lag_hist_edges, counts=lag_hist.tolist()),
        mask_checks=mask_checks,
        network_scraper_gaps=dict(rule="runs >= 4 steps (1 h) with < 1% stations receiving a new observation", n=len(gaps), gaps=gaps),
        closure_episodes_asof=dict(episodes=ep, closed_station_steps=ep_steps),
        absent_station_months=dict(n=len(absent_df), flow_total_sum=int(absent_df.flow_total.sum()) if len(absent_df) else 0,
                                   with_nonzero_flow=int((absent_df.flow_total > 0).sum()) if len(absent_df) else 0,
                                   class_valid_steps_sum=int(absent_df.class_valid_steps.sum()) if len(absent_df) else 0),
        zero_flow_station_months=zero_month,
        alignment=dict(definition="corr(bikes[t+1]-bikes[t], arrivals-departures in bin t+lag); t, t+1, t+lag all in train [0,29184); closed states excluded; per station then averaged (v2, boundary-fixed)",
                       lags=lags.tolist(), mean_corr=np.round(xc, 4).tolist(), argmax_lag=int(lags[np.argmax(xc)]),
                       stations_argmax_lag_counts=pd.Series(lags[np.argmax(xc_station, axis=1)]).value_counts().sort_index().to_dict()),
        elapsed_seconds=round(time.time() - t0, 1),
    )
    (out / "status_audit.json").write_text(json.dumps(res, indent=1, default=int))
    pd.DataFrame(dict(step=np.arange(T), utc=[str(START + pd.Timedelta(minutes=15 * k)) for k in range(T)],
                      known=ts_known, class_valid=ts_cv, closed=ts_closed, new_obs=ts_new_obs, age_gt_60min=ts_age_gt60,
                      empty=ts_empty, full=ts_full, flow_valid=fvalid.astype(int))).to_csv(out / "status_timeseries.csv.gz", index=False)
    absent_df.to_csv(out / "absent_station_months.csv", index=False)
    np.savetxt(out / "alignment_station_corr.csv.gz", xc_station, delimiter=",", fmt="%.4f", header=",".join(map(str, lags)))
    print(json.dumps({k: res[k] for k in ("first_known_step", "mask_checks", "alignment", "elapsed_seconds")}, default=int)[:3000])


if __name__ == "__main__":
    main()
