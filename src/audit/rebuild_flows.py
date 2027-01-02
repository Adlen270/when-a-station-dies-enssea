"""UM-C0-002: independent vectorised rebuild of flow tensors and training-only OD counts.

Independent of the earlier audit script: streaming pyarrow parse, numpy local->UTC conversion from
zoneinfo-derived DST rules with explicit ambiguous/nonexistent handling (no string-to-bin lookup table).
Reads raw Citi Bike monthly archives read-only; writes compact evidence only.

    python -m src.audit.rebuild_flows --out evidence/UM-C0-002/flow_rebuild.json
"""

import argparse
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

START = pd.Timestamp("2024-11-01T00:00:00Z")
N, T, TRAIN, VAL = 1200, 40896, 29184, 35040
ARCHIVES = ["202410"] + [f"{y}{m:02d}" for y, m in [(2024, 11), (2024, 12)] + [(2025, m) for m in range(1, 13)]]
COLS = ["started_at", "ended_at", "start_station_id", "end_station_id"]
TYPES = {"started_at": pa.timestamp("ms"), "ended_at": pa.timestamp("ms"), "start_station_id": pa.string(), "end_station_id": pa.string()}


def month_slices():
    out, a = {}, 0
    for m in ARCHIVES[1:]:
        d = pd.Timestamp(f"{m[:4]}-{m[4:]}-01", tz="UTC")
        b = int((d + pd.offsets.MonthBegin(1) - START) / pd.Timedelta(minutes=15))
        out[m] = (a, b)
        a = b
    return out


def dst_rules(years=(2024, 2025, 2026)):
    """Derive NYC DST transition dates from zoneinfo (no hard-coded dates)."""
    from datetime import date, datetime, timedelta
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("America/New_York"); spring, fall = [], []
    d = date(min(years), 1, 1)
    while d.year <= max(years):
        a = datetime(d.year, d.month, d.day, 0, 30, tzinfo=tz).utcoffset()
        b = datetime(d.year, d.month, d.day, 4, 0, tzinfo=tz).utcoffset()
        if a != b:
            (spring if b > a else fall).append(np.datetime64(d.isoformat(), "ms"))
        d += timedelta(days=1)
    return np.array(spring), np.array(fall)


SPRING, FALL = dst_rules()
H = np.timedelta64(3600000, "ms")
START64 = np.datetime64("2024-11-01T00:00:00", "ms")


def to_bin(ts):
    """Naive local NYC wall-clock timestamps (datetime64[ms], NaT allowed) -> UTC grid index.
    -2: ambiguous (fall-back 01:00-02:00) or nonexistent (spring-forward 02:00-03:00); -1: missing/out of grid."""
    bad = np.isnat(ts)
    w = np.where(bad, START64, ts)
    dst = np.zeros(len(w), bool); amb = np.zeros(len(w), bool)
    for sp, fa in zip(SPRING, FALL):  # same calendar year
        dst |= (w >= sp + 3 * H) & (w < fa + 1 * H)
        amb |= ((w >= sp + 2 * H) & (w < sp + 3 * H)) | ((w >= fa + 1 * H) & (w < fa + 2 * H))
    utc = w + 5 * H - dst * H
    idx = (utc - START64) // np.timedelta64(900000, "ms")
    out = idx.astype(np.int64)
    out[bad | (out < 0) | (out >= T)] = -1
    out[amb & ~bad] = -2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("URBAN_MOBILITY_DATA_ROOT"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--scratch", default=None, help="optional dir to save rebuilt monthly station counts (npz)")
    args = ap.parse_args()
    root = Path(args.root)
    t0 = time.time()
    sel = pd.read_csv(root / "selected_stations_1200.csv", dtype={"trip_station_id": str})
    global CODES
    sel = sel.sort_values("node_index")
    assert sel.node_index.tolist() == list(range(N))
    CODES = pa.array(sel.trip_station_id.str.strip().tolist())
    counts = np.zeros((T, N, 2), dtype=np.int32)
    od = np.zeros((N, N), dtype=np.int64)
    od_any_start_train = np.zeros((N, N), dtype=np.int64)  # start in train, end anywhere (boundary-leak probe)
    month_station = {}  # archive -> (N,2) counts by archive (start-month) for coverage diagnostics
    stats = {}
    dur_hist_edges = [-1e9, 0, 1, 5, 15, 30, 60, 180, 1440, 1e9]
    for m in ARCHIVES:
        s = dict(rows=0, start_selected=0, end_selected=0, missing_end_station=0, both_selected=0,
                 start_ambiguous_local=0, end_ambiguous_local=0, start_unparsable=0, end_unparsable=0,
                 start_out_of_grid=0, end_out_of_grid=0, negative_duration=0, duration_over_24h=0,
                 od_train_both=0, start_train_end_after_train=0, dur_hist=[0] * (len(dur_hist_edges) - 1))
        ms = np.zeros((N, 2), dtype=np.int64)
        with zipfile.ZipFile(root / f"{m}-citibike-tripdata.zip") as z:
            for info in z.infolist():
                if not info.filename.lower().endswith(".csv") or "__MACOSX" in info.filename:
                    continue
                # memory-frugal streaming parse (pandas object strings exhausted RAM / crashed on this machine)
                reader = pacsv.open_csv(z.open(info), read_options=pacsv.ReadOptions(block_size=16 << 20),
                                        convert_options=pacsv.ConvertOptions(include_columns=COLS, column_types=TYPES,
                                                                             strings_can_be_null=True))
                for batch in reader:
                    s["rows"] += batch.num_rows
                    si = pc.fill_null(pc.index_in(pc.utf8_trim_whitespace(batch.column("start_station_id")), value_set=CODES), -1).to_numpy().astype(np.int64)
                    ei = pc.fill_null(pc.index_in(pc.utf8_trim_whitespace(batch.column("end_station_id")), value_set=CODES), -1).to_numpy().astype(np.int64)
                    s["missing_end_station"] += batch.column("end_station_id").null_count
                    st = batch.column("started_at").to_numpy(zero_copy_only=False).astype("datetime64[ms]")
                    et = batch.column("ended_at").to_numpy(zero_copy_only=False).astype("datetime64[ms]")
                    s["start_unparsable"] += int(np.isnat(st).sum()); s["end_unparsable"] += int(np.isnat(et).sum())
                    sb, eb = to_bin(st), to_bin(et)
                    dur = (et - st).astype("float64") / 60000.0
                    dur = dur[~(np.isnat(st) | np.isnat(et))]
                    h, _ = np.histogram(dur, bins=dur_hist_edges)
                    s["dur_hist"] = [a + int(b) for a, b in zip(s["dur_hist"], h)]
                    s["negative_duration"] += int((dur < 0).sum())
                    s["duration_over_24h"] += int((dur > 1440).sum())
                    for prefix, nodes, bins in (("start", si, sb), ("end", ei, eb)):
                        msk = nodes >= 0
                        s[f"{prefix}_selected"] += int(msk.sum())
                        s[f"{prefix}_ambiguous_local"] += int((msk & (bins == -2)).sum())
                        s[f"{prefix}_out_of_grid"] += int((msk & (bins == -1)).sum())
                        ch = 0 if prefix == "start" else 1
                        ok = msk & (bins >= 0)
                        np.add.at(counts, (bins[ok], nodes[ok], ch), 1)
                        np.add.at(ms[:, ch], nodes[msk], 1)
                    both = (si >= 0) & (ei >= 0)
                    s["both_selected"] += int(both.sum())
                    tr = both & (sb >= 0) & (sb < TRAIN) & (eb >= 0) & (eb < TRAIN)
                    s["od_train_both"] += int(tr.sum())
                    np.add.at(od, (si[tr], ei[tr]), 1)
                    leak = both & (sb >= 0) & (sb < TRAIN) & ((eb >= TRAIN) | (eb < 0))
                    s["start_train_end_after_train"] += int(leak.sum())
                    anyend = both & (sb >= 0) & (sb < TRAIN)
                    np.add.at(od_any_start_train, (si[anyend], ei[anyend]), 1)
        stats[m] = s
        month_station[m] = ms
        print(f"{m} rows={s['rows']} t={time.time() - t0:.0f}s", flush=True)

    # compare with processed tensors
    valid = np.load(root / "processed_flows/flow_time_valid.npy")
    cmp = {}
    tot_diff_valid = tot_diff_masked = 0
    for m, (a, b) in month_slices().items():
        p = np.load(root / f"processed_flows/flows_{m}.npy")
        d = counts[a:b].astype(np.int64) - p
        v = valid[a:b]
        cmp[m] = dict(valid_cells_differ=int(np.count_nonzero(d[v])), abs_diff_valid=int(np.abs(d[v]).sum()),
                      masked_steps=int((~v).sum()), masked_cells_differ=int(np.count_nonzero(d[~v])))
        tot_diff_valid += cmp[m]["valid_cells_differ"]
        tot_diff_masked += cmp[m]["masked_cells_differ"]
    od_proc = np.load(root / "processed_flows/OD_training_counts.npy")
    invalid_steps = np.flatnonzero(~valid)
    res = dict(
        experiment_id="UM-C0-002", component="independent_flow_od_rebuild",
        method="pyarrow timestamp parse; zoneinfo-derived NYC DST offsets, ambiguous/nonexistent local times unassigned; UTC floor to 15 min; "
               "flow bin [t, t+15min); departures at started_at, arrivals at ended_at; OD = trips with start and end bins in train [0,29184)",
        archives=stats,
        processed_comparison=cmp,
        total_valid_cells_differ=tot_diff_valid,
        total_masked_cells_differ=tot_diff_masked,
        invalid_steps_utc=[str(START + pd.Timedelta(minutes=15 * int(i))) for i in invalid_steps],
        od=dict(rebuilt_sum=int(od.sum()), processed_sum=int(od_proc.sum()), cells_differ=int(np.count_nonzero(od != od_proc)),
                nonzero=int(np.count_nonzero(od)), start_train_any_end_sum=int(od_any_start_train.sum()),
                excluded_boundary_trips=int(od_any_start_train.sum() - od.sum())),
        totals_rebuilt=[int(x) for x in counts.sum(axis=(0, 1), dtype=np.int64)],
        elapsed_seconds=round(time.time() - t0, 1),
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    if args.scratch:
        Path(args.scratch).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(args.scratch) / "month_station_counts.npz", **{k: v for k, v in month_station.items()})
    print(json.dumps({k: res[k] for k in ("total_valid_cells_differ", "total_masked_cells_differ", "od", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
