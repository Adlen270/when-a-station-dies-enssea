"""UM-C0-002 follow-up: station identity anomalies, absent status station-months and zero-flow station-months.

Targeted distinct-key scans only (no flow reconstruction): status parquet (id, nuid, name, lat, lon)
and trip archives (station code, name, coordinates) for the months where a selected station
disappears. Reuses work/UM-C0-002/month_station_counts.npz from the completed raw rebuild.

    python -m src.audit.identity_check --out evidence/UM-C0-002
"""

import argparse
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

MONTHS = [f"{y}{m:02d}" for y, m in [(2024, 11), (2024, 12)] + [(2025, m) for m in range(1, 13)]]
TRAIN_MONTHS = MONTHS[:10]


def dist_m(lat0, lon0, lat, lon):
    return np.hypot((lat - lat0) * 111195.0, (lon - lon0) * 111195.0 * np.cos(np.radians(40.73)))


def trip_pairs(root, m):
    """Distinct (code, name) with trip count and mean coordinates for start and end endpoints."""
    parts = []
    with zipfile.ZipFile(root / f"{m}-citibike-tripdata.zip") as z:
        for info in z.infolist():
            if not info.filename.lower().endswith(".csv") or "__MACOSX" in info.filename:
                continue
            cols = ["start_station_id", "start_station_name", "start_lat", "start_lng", "end_station_id", "end_station_name", "end_lat", "end_lng"]
            types = {c: (pa.float64() if c.endswith(("lat", "lng")) else pa.string()) for c in cols}
            rd = pacsv.open_csv(z.open(info), read_options=pacsv.ReadOptions(block_size=16 << 20),
                                convert_options=pacsv.ConvertOptions(include_columns=cols, column_types=types, strings_can_be_null=True))
            for b in rd:
                for p in ("start", "end"):
                    t = pa.table({"code": b.column(f"{p}_station_id"), "name": b.column(f"{p}_station_name"),
                                  "lat": b.column(f"{p}_lat"), "lon": b.column(f"{p}_lng")})
                    parts.append(t.group_by(["code", "name"]).aggregate([("lat", "sum"), ("lon", "sum"), ("lat", "count")]).to_pandas())
    d = pd.concat(parts).groupby(["code", "name"], dropna=False).sum().reset_index()
    d["lat"] = d.lat_sum / d.lat_count.clip(lower=1); d["lon"] = d.lon_sum / d.lat_count.clip(lower=1)
    return d.rename(columns={"lat_count": "endpoints"})[["code", "name", "lat", "lon", "endpoints"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("URBAN_MOBILITY_DATA_ROOT"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="work/UM-C0-002")
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    sel = pd.read_csv(root / "selected_stations_1200.csv", dtype={"trip_station_id": str}).sort_values("node_index").reset_index(drop=True)
    pres = pd.read_csv(root / "audit_station_month_presence.csv")
    ms = np.load(Path(args.work) / "month_station_counts.npz")  # archive(start-month) x station x (dep, arr), from raw rebuild
    res = {"experiment_id": "UM-C0-002", "component": "identity_check"}

    # station-month table: status presence vs trip activity (raw rebuild, by archive month)
    rows = []
    for m in MONTHS:
        p = pres[pres.month == int(m)].set_index("node_index").observations
        a = ms[m]
        for i in range(len(sel)):
            rows.append(dict(month=m, node_index=i, status_obs=int(p.get(i, 0)), trips=int(a[i].sum())))
    sm = pd.DataFrame(rows)
    sm["status_absent"] = sm.status_obs == 0
    sm["zero_trips"] = sm.trips == 0
    sm.to_csv(out / "station_month_presence_activity.csv", index=False)
    cross = sm.groupby("month").apply(lambda g: pd.Series(dict(
        status_absent=int(g.status_absent.sum()), zero_trips=int(g.zero_trips.sum()),
        both=int((g.status_absent & g.zero_trips).sum()), absent_with_trips=int((g.status_absent & ~g.zero_trips).sum()),
        present_zero_trips=int((~g.status_absent & g.zero_trips).sum())))).reset_index()
    res["station_month_cross"] = cross.to_dict("records")
    flagged = sorted(set(sm[(sm.status_absent | sm.zero_trips) & ~sm.month.isin(TRAIN_MONTHS[1:])].node_index))
    res["stations_with_any_absent_or_zero_month"] = len(flagged)

    # re-identification: does the selected native id / name / location appear under another status id or trip code?
    recs = []
    sel_by_node = sel.set_index("node_index")
    status_keys, trip_keys = {}, {}
    for m in ["202509", "202510", "202511", "202512"]:
        t = pq.read_table(root / f"{m}-citi-bike-nyc-stats.parquet", columns=["id", "nuid", "name", "latitude", "longitude"])
        g = t.group_by(["id", "nuid", "name"]).aggregate([("latitude", "mean"), ("longitude", "mean"), ("id", "count")]).to_pandas()
        status_keys[m] = g.rename(columns={"latitude_mean": "lat", "longitude_mean": "lon", "id_count": "obs"})
        trip_keys[m] = trip_pairs(root, m)
        print("scanned", m, flush=True)
    for i in flagged:
        s = sel_by_node.loc[i]
        months = sm[(sm.node_index == i) & (sm.status_absent | sm.zero_trips)].month.tolist()
        for m in [x for x in months if x in status_keys]:
            sk, tk = status_keys[m], trip_keys[m]
            sk_d = dist_m(s.latitude, s.longitude, sk.lat.values, sk.lon.values)
            near = sk[(sk_d < 75) & (sk.id != s["id"])]
            same_nuid = sk[(sk.nuid == s.nuid) & (sk.id != s["id"])]
            same_name = sk[(sk.name == s["name"]) & (sk.id != s["id"])]
            tk_d = dist_m(s.latitude, s.longitude, tk.lat.values, tk.lon.values)
            t_near = tk[(tk_d < 75) & (tk.code != s.trip_station_id) & (tk.endpoints >= 20)]
            t_name = tk[(tk.name == s["name"]) & (tk.code != s.trip_station_id)]
            row = sm[(sm.node_index == i) & (sm.month == m)].iloc[0]
            recs.append(dict(node_index=i, month=m, name=s["name"], trip_code=s.trip_station_id,
                             status_absent=bool(row.status_absent), trips=int(row.trips),
                             status_same_nuid_other_id=";".join(same_nuid.id.astype(str)),
                             status_same_name_other_id=";".join(same_name.id.astype(str)),
                             status_within_75m_other=";".join(f"{a}|{b}" for a, b in zip(near.name, near.nuid)),
                             trip_same_name_other_code=";".join(f"{a}({b})" for a, b in zip(t_name.code, t_name.endpoints)),
                             trip_within_75m_other_code=";".join(f"{a}|{b}({c})" for a, b, c in zip(t_near.code, t_near.name, t_near.endpoints))))
    rid = pd.DataFrame(recs)
    rid.to_csv(out / "reidentification_candidates.csv", index=False)

    def has(col):
        return int((rid[col].fillna("") != "").sum()) if len(rid) else 0
    res["reidentification"] = dict(station_months_checked=len(rid),
                                   status_same_nuid_other_id=has("status_same_nuid_other_id"),
                                   status_same_name_other_id=has("status_same_name_other_id"),
                                   status_other_within_75m=has("status_within_75m_other"),
                                   trip_same_name_other_code=has("trip_same_name_other_code"),
                                   trip_other_code_within_75m=has("trip_within_75m_other_code"))

    # earlier trip identity flags (21) — inspect names/coordinates in raw trips for those codes
    fl = pd.read_csv(root / "audit_station_identity_flags.csv", dtype=str)
    det = []
    for _, f in fl.iterrows():
        m = f.archive
        if m not in trip_keys:
            trip_keys[m] = trip_pairs(root, m)
            print("scanned", m, flush=True)
        tk = trip_keys[m]
        s = sel[sel.trip_station_id == f.trip_code_or_station_index].iloc[0]
        h = tk[tk.code == s.trip_station_id].copy()
        h["dist_m"] = dist_m(s.latitude, s.longitude, h.lat.values, h.lon.values).round(0)
        det.append(dict(archive=m, code=s.trip_station_id, node_index=int(s.node_index), finding=f.finding, selected_name=s["name"],
                        raw_variants="; ".join(f"{a} [{int(b)} endpoints, mean {c:.0f} m]" for a, b, c in zip(h.name, h.endpoints, h.dist_m))))
    pd.DataFrame(det).to_csv(out / "trip_identity_flags_reviewed.csv", index=False)
    res["trip_identity_flags_reviewed"] = len(det)
    (out / "identity_check.json").write_text(json.dumps(res, indent=1, default=int))
    print(json.dumps(res, indent=1, default=int))


if __name__ == "__main__":
    main()
