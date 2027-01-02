"""UM-C0-002 follow-up: stale closure flags, freshness sensitivity, feed-consistency probe.

Development analysis on train/validation only. For the test split only integrity counts of
cell categories are reported (no outcome-derived rates).

Cell categories at grid time t (as-of state, known observation):
  open          renting==1 & returning==1
  partial       exactly one of renting/returning == 0
  closed_fresh  renting==0 & returning==0 & observation age <= 24 h
  closed_stale  renting==0 & returning==0 & observation age  > 24 h
Feed-consistency probe (input-safe at t): trips (dep+arr) recorded at the station in complete bins
after the last status observation and before t. In a change-only archive any trip should create a
new observation, so many trips since an unchanged observation indicate a stuck/absent feed.

    python -m src.audit.status_followup --out evidence/UM-C0-002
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
DEV = ("train", "validation")
MISSING = -2147483648
START = pd.Timestamp("2024-11-01T00:00:00Z")
THRESH_H = [1, 3, 6, 12, 24, 48, 168]
AGE_BUCKETS_MIN = [0, 15, 60, 180, 360, 1440, 1e12]
CATS = ["open", "partial", "closed_fresh", "closed_stale"]


def runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("URBAN_MOBILITY_DATA_ROOT"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    t0 = time.time()
    st = np.load(root / "processed_status/station_states.npy", mmap_mode="r")
    cl = np.load(root / "processed_status/status_class.npy", mmap_mode="r")
    obs = np.load(root / "processed_status/observed_at.npy", mmap_mode="r")
    months = sorted(p.stem.split("_")[1] for p in (root / "processed_flows").glob("flows_*.npy"))
    flows = np.concatenate([np.load(root / f"processed_flows/flows_{m}.npy", mmap_mode="r") for m in months], axis=0)
    fvalid = np.load(root / "processed_flows/flow_time_valid.npy")
    grid = np.arange(T, dtype=np.int64) * 900
    vo = pd.read_csv(root / "validated_outages.csv", parse_dates=["start", "reopening"])
    sel = pd.read_csv(root / "selected_stations_1200.csv")
    id2node = dict(zip(sel["id"], sel.node_index))

    # outage intervals (evaluation-only file; used here solely to describe overlap with stale flags)
    vo = vo[vo.station_id.isin(id2node)]
    vo_cover = np.zeros((N, T), bool)
    for _, r in vo.iterrows():
        a = int(np.ceil((pd.Timestamp(r.start, tz="UTC") - START) / pd.Timedelta(minutes=15)))
        b = int(np.floor((pd.Timestamp(r.reopening, tz="UTC") - START) / pd.Timedelta(minutes=15)))
        vo_cover[id2node[r.station_id], max(a, 0):max(min(b + 1, T), 0)] = True

    cat_counts = {s: {c: 0 for c in CATS} for s in SPLITS}
    trips_by_cat = {s: {c: 0 for c in CATS} for s in DEV}
    active_by_cat = {s: {c: 0 for c in CATS} for s in DEV}
    flowcells_by_cat = {s: {c: 0 for c in CATS} for s in DEV}
    stale_vo = {s: 0 for s in DEV}; fresh_vo = {s: 0 for s in DEV}
    ep_len, ep_end = {s: [] for s in SPLITS}, {s: {"reopened": 0, "other_new_obs": 0, "censored_at_split_end": 0} for s in SPLITS}
    fresh = {s: {h: dict(labels=0, empty=0, full=0) for h in THRESH_H} for s in DEV}
    age_cls = {s: np.zeros((len(AGE_BUCKETS_MIN) - 1, 3), np.int64) for s in DEV}
    stuck = {s: {k: 0 for k in ("labels", "trips_since_ge1", "trips_since_ge3", "trips_since_ge10")} for s in DEV}
    stuck_age = {s: np.zeros((len(AGE_BUCKETS_MIN) - 1, 2), np.int64) for s in DEV}  # [labels, trips_since>=3]
    stale_trip_station = np.zeros(N, np.int64)

    for i in range(N):
        a = np.asarray(st[i]); c = np.asarray(cl[i]); o = np.asarray(obs[i]).astype(np.int64)
        known = o != MISSING
        age = np.where(known, grid - o, -1)
        rent, ret = a[:, 4], a[:, 5]
        both0 = known & (rent == 0) & (ret == 0)
        cats = {"open": known & (rent == 1) & (ret == 1),
                "partial": known & ((rent == 0) ^ (ret == 0)),
                "closed_fresh": both0 & (age <= 86400),
                "closed_stale": both0 & (age > 86400)}
        tr = flows[:, i, :].sum(axis=1).astype(np.int64)  # trips in bin [t, t+1)
        # trips in bin t-1 (the bin ending at t) -> activity "around" the state at t without using the future
        prev = np.concatenate([[0], tr[:-1]])
        pv = np.concatenate([[False], fvalid[:-1]])
        cum = np.concatenate([[0], np.cumsum(tr)])  # cum[k] = trips in bins < k
        first_bin_after_obs = np.where(known, np.ceil(np.maximum(o, 0) / 900).astype(np.int64), 0)
        since = np.where(known, cum[np.arange(T)] - cum[np.minimum(first_bin_after_obs, T)], 0)
        since = np.maximum(since, 0)
        for s, (l, h) in SPLITS.items():
            for k in CATS:
                cat_counts[s][k] += int(cats[k][l:h].sum())
            s0, e0 = runs(cats["closed_stale"][l:h])
            for x, y in zip(s0, e0):
                ep_len[s].append(int(y - x))
                if y + l >= h:
                    ep_end[s]["censored_at_split_end"] += 1
                elif cats["open"][y + l]:
                    ep_end[s]["reopened"] += 1
                else:
                    ep_end[s]["other_new_obs"] += 1
            if s not in DEV:
                continue
            for k in CATS:
                m = cats[k][l:h] & pv[l:h]
                flowcells_by_cat[s][k] += int(m.sum())
                trips_by_cat[s][k] += int(prev[l:h][m].sum())
                active_by_cat[s][k] += int((prev[l:h][m] > 0).sum())
            stale_vo[s] += int((cats["closed_stale"][l:h] & vo_cover[i, l:h]).sum())
            fresh_vo[s] += int((cats["closed_fresh"][l:h] & vo_cover[i, l:h]).sum())
            if s == "train":
                stale_trip_station[i] = int(prev[l:h][cats["closed_stale"][l:h] & pv[l:h]].sum())
            lab = (c[l:h] >= 0) & known[l:h]  # classifiable state irrespective of age
            ag = age[l:h]
            for hh in THRESH_H:
                m = lab & (ag <= hh * 3600)
                fresh[s][hh]["labels"] += int(m.sum()); fresh[s][hh]["empty"] += int((m & (c[l:h] == 0)).sum()); fresh[s][hh]["full"] += int((m & (c[l:h] == 2)).sum())
            bi = np.digitize(ag[lab] / 60, AGE_BUCKETS_MIN[1:-1])
            for j, cc in enumerate((0, 1, 2)):
                np.add.at(age_cls[s][:, j], bi[c[l:h][lab] == cc], 1)
            m24 = lab & (ag <= 86400)
            sn = since[l:h]
            stuck[s]["labels"] += int(m24.sum())
            for thr in (1, 3, 10):
                stuck[s][f"trips_since_ge{thr}"] += int((m24 & (sn >= thr)).sum())
            bi2 = np.digitize(ag[m24] / 60, AGE_BUCKETS_MIN[1:-1])
            np.add.at(stuck_age[s][:, 0], bi2, 1)
            np.add.at(stuck_age[s][:, 1], bi2[sn[m24] >= 3], 1)
        if i % 300 == 0:
            print(f"station {i} t={time.time() - t0:.0f}s", flush=True)

    def rate(num, den):
        return {s: {k: (round(num[s][k] / den[s][k], 4) if den[s][k] else None) for k in CATS} for s in DEV}

    res = dict(
        experiment_id="UM-C0-002", component="status_followup",
        definitions=__doc__.split("Cell categories")[1].split("python -m")[0].strip(),
        cell_counts_by_split=cat_counts,
        closed_both_flags_total=sum(cat_counts[s]["closed_fresh"] + cat_counts[s]["closed_stale"] for s in SPLITS),
        closed_stale_total=sum(cat_counts[s]["closed_stale"] for s in SPLITS),
        dev_trips_per_cell_in_bin_ending_at_t=rate(trips_by_cat, flowcells_by_cat),
        dev_share_cells_with_trip_in_bin_ending_at_t=rate(active_by_cat, flowcells_by_cat),
        dev_flow_valid_cells=flowcells_by_cat,
        closed_cells_inside_validated_outage_interval=dict(stale=stale_vo, fresh=fresh_vo,
                                                           note="validated_outages.csv is evaluation-only; overlap is descriptive"),
        stale_episodes=dict(count={s: len(v) for s, v in ep_len.items()},
                            median_steps={s: (float(np.median(v)) if v else None) for s, v in ep_len.items()},
                            p90_steps={s: (float(np.percentile(v, 90)) if v else None) for s, v in ep_len.items()},
                            end_type=ep_end),
        stale_closed_train_trips_top_stations=sorted([(int(k), int(v)) for k, v in enumerate(stale_trip_station) if v > 0], key=lambda x: -x[1])[:15],
        freshness_sensitivity_dev=fresh,
        class_by_age_bucket_dev=dict(edges_min=AGE_BUCKETS_MIN[:-1] + ["inf"], classes=["empty", "normal", "full"],
                                     **{s: v.tolist() for s, v in age_cls.items()}),
        feed_consistency_dev=stuck,
        feed_consistency_by_age_dev=dict(edges_min=AGE_BUCKETS_MIN[:-1] + ["inf"], cols=["labels_24h", "trips_since_ge3"],
                                         **{s: v.tolist() for s, v in stuck_age.items()}),
        elapsed_seconds=round(time.time() - t0, 1))
    (out / "status_followup.json").write_text(json.dumps(res, indent=1, default=int))
    print(json.dumps({k: res[k] for k in ("cell_counts_by_split", "closed_stale_total", "dev_trips_per_cell_in_bin_ending_at_t",
                                          "dev_share_cells_with_trip_in_bin_ending_at_t", "closed_cells_inside_validated_outage_interval",
                                          "stale_episodes", "feed_consistency_dev")}, indent=1, default=int))


if __name__ == "__main__":
    main()
