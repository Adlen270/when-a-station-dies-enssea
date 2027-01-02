"""UM-C0-002: reconstruct the 1,200-station selection from training-only artefacts.

The original selection script is not in the data root. This tests an inferred rule:
eligible pool (status present in all 10 training months, one native id, trip-code mapped) ->
activity floor -> the 1,200 stations nearest to an anchor station. It also checks that every
input of the rule is restricted to training months (2024-11 .. 2025-08).

    python -m src.audit.selection_check --out evidence/UM-C0-002/selection_check.json
"""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_MONTHS = {f"{y}{m:02d}" for y, m in [(2024, 11), (2024, 12)] + [(2025, m) for m in range(1, 9)]}


def haversine_km(lat0, lon0, lat, lon):
    la0, lo0, la, lo = map(np.radians, (lat0, lon0, lat, lon))
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.sin((la - la0) / 2) ** 2 + np.cos(la0) * np.cos(la) * np.sin((lo - lo0) / 2) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("URBAN_MOBILITY_DATA_ROOT"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    sel = pd.read_csv(root / "selected_stations_1200.csv", dtype={"trip_station_id": str})
    pool = pd.read_csv(root / "eligible_station_pool.csv", dtype={"trip_station_id": str})
    inv = pd.read_csv(root / "station_training_inventory.csv")
    hm = pd.read_csv(root / "historical_station_mapping.csv", dtype=str)
    mi = pd.read_csv(root / "station_monthly_inventory.csv", dtype={"month": str})
    cp = pd.concat([pd.read_csv(f, dtype={"code": str, "month": str}) for f in sorted(glob.glob(str(root / "station_profile_checkpoints_v2/*.csv")))])
    r = {"experiment_id": "UM-C0-002", "component": "selection_check"}

    # 1. inputs restricted to training months
    r["inputs_training_only"] = dict(
        monthly_inventory_months=sorted(mi.month.unique()), checkpoint_months=sorted(cp.month.unique()),
        monthly_inventory_only_train=set(mi.month.unique()) <= TRAIN_MONTHS,
        checkpoints_only_train=set(cp.month.unique()) <= TRAIN_MONTHS,
        pool_last_seen_max=pool.last_seen.max(), selected_last_seen_max=sel.last_seen.max())

    # 2. funnel
    mapped = inv.id.isin(hm.id)
    r["funnel"] = dict(
        status_stations_seen_in_training=int(len(inv)),
        present_all_10_training_months=int((inv.months_present == 10).sum()),
        and_single_native_id=int(((inv.months_present == 10) & (inv.native_id_count == 1)).sum()),
        and_trip_code_mapped=int(((inv.months_present == 10) & (inv.native_id_count == 1) & mapped).sum()),
        eligible_pool_file=int(len(pool)),
        selected=int(len(sel)))
    gap = ((inv.months_present == 10) & (inv.native_id_count == 1) & mapped).sum() - len(pool)
    r["funnel"]["unexplained_mapped_full_presence_not_in_pool"] = int(gap)
    if gap:
        x = inv[(inv.months_present == 10) & mapped & ~inv.id.isin(pool.id)]
        r["funnel"]["not_in_pool_examples"] = x[["id", "name", "observations", "first_seen", "last_seen"]].head(10).to_dict("records")
        r["funnel"]["not_in_pool_first_seen_after_2024-11-30"] = int((x.first_seen > "2024-11-30").sum())
        r["funnel"]["not_in_pool_last_seen_before_2025-08-01"] = int((x.last_seen < "2025-08-01").sum())

    # 3. activity reproduction from training-only trip checkpoints
    act = cp.pivot_table(index="code", columns="direction", values="count", aggfunc="sum").fillna(0).astype(int)
    m = pool.merge(act, left_on="trip_station_id", right_index=True, how="left", suffixes=("", "_cp"))
    r["activity_from_checkpoints_matches"] = dict(arrivals=bool((m.arrivals == m.arrivals_cp).all()),
                                                  departures=bool((m.departures == m.departures_cp).all()))

    # 4. inferred rule: activity floor + nearest-N to anchor
    pool["selected"] = pool.id.isin(sel.id)
    r["top1200_by_activity_overlap"] = int(pool.nlargest(1200, "total_activity").selected.sum())
    best = None
    for k, a in pool.iterrows():
        d = haversine_km(a.latitude, a.longitude, pool.latitude.values, pool.longitude.values)
        for thr in (2400,):
            dd = np.where(pool.total_activity.values >= thr, d, np.inf)
            idx = np.argsort(dd, kind="stable")[:1200]
            ov = int(pool.selected.values[idx].sum())
            if best is None or ov > best[0]:
                best = (ov, k, thr)
    ov, k, thr = best
    a = pool.loc[k]
    d = haversine_km(a.latitude, a.longitude, pool.latitude.values, pool.longitude.values)
    radius = float(d[pool.selected.values].max())
    inside = d <= radius
    r["inferred_rule"] = dict(
        description="selected = 1,200 eligible-pool stations nearest (haversine) to the anchor among stations with training activity >= floor",
        anchor_name=a["name"], anchor_id=a["id"], anchor_lat=float(a.latitude), anchor_lon=float(a.longitude),
        activity_floor_tested=thr, overlap_with_selected=ov, exact=ov == 1200,
        radius_km=round(radius, 4), pool_inside_radius=int(inside.sum()),
        excluded_inside_radius_max_activity=int(pool.total_activity[inside & ~pool.selected].max()),
        selected_min_activity=int(pool.total_activity[pool.selected].min()),
        floor_interval_consistent=[int(pool.total_activity[inside & ~pool.selected].max()) + 1, int(pool.total_activity[pool.selected].min())],
        uniqueness_note="The floor is identifiable only within the interval above; the anchor choice is a free design parameter whose rationale is undocumented.")
    # 5. selection bias descriptors (training-only)
    r["selection_bias"] = dict(
        pool_activity_median=float(pool.total_activity.median()), selected_activity_median=float(sel.total_activity.median()),
        pool_lat_range=[float(pool.latitude.min()), float(pool.latitude.max())], selected_lat_range=[float(sel.latitude.min()), float(sel.latitude.max())],
        share_of_pool_training_trips=float(sel.total_activity.sum() / pool.total_activity.sum()))
    Path(args.out).write_text(json.dumps(r, indent=1, default=str))
    print(json.dumps(r, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
