"""UM-C2-B: fold-local OD matrices rebuilt from raw Citi Bike trips (read-only), so internal folds never use OD
information from after their training end.

OD_B[i, j] = trips from station i to station j whose start AND end 15-min bins are both in [0, B).
Boundaries B = internal fold training ends (UTC month starts) and the original training end 29184; the last matrix
must equal processed_flows/OD_training_counts.npy exactly (provenance check). Same parsing and DST rules as the
UM-C0-002 rebuild (src.audit.rebuild_flows), which reproduced the processed flows and OD exactly.

    python -m src.validation.fold_od --out experiments/UM-C2/fold_od.npz
"""

import argparse
import hashlib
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

from ..audit import rebuild_flows as R
from .folds import FOLD_TRAIN_ENDS

N = 1200
BOUNDS = np.array(list(FOLD_TRAIN_ENDS) + [29184], np.int64)       # cumulative OD for each boundary
ARCHIVES = ["202410"] + [f"{y}{m:02d}" for y, m in [(2024, 11), (2024, 12)] + [(2025, m) for m in range(1, 9)]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("URBAN_MOBILITY_DATA_ROOT"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root, t0 = Path(a.root), time.time()
    sel = pd.read_csv(root / "selected_stations_1200.csv", dtype={"trip_station_id": str}).sort_values("node_index")
    codes = pa.array(sel.trip_station_id.str.strip().tolist())
    buck = np.zeros((len(BOUNDS), N, N), np.int64)                   # bucket j: max(start, end) bin in [B_{j-1}, B_j)
    stats = {}
    for m in ARCHIVES:
        rows = kept = 0
        with zipfile.ZipFile(root / f"{m}-citibike-tripdata.zip") as z:
            for info in z.infolist():
                if not info.filename.lower().endswith(".csv") or "__MACOSX" in info.filename:
                    continue
                rd = pacsv.open_csv(z.open(info), read_options=pacsv.ReadOptions(block_size=16 << 20),
                                    convert_options=pacsv.ConvertOptions(include_columns=R.COLS, column_types=R.TYPES, strings_can_be_null=True))
                for b in rd:
                    rows += b.num_rows
                    si = pc.fill_null(pc.index_in(pc.utf8_trim_whitespace(b.column("start_station_id")), value_set=codes), -1).to_numpy().astype(np.int64)
                    ei = pc.fill_null(pc.index_in(pc.utf8_trim_whitespace(b.column("end_station_id")), value_set=codes), -1).to_numpy().astype(np.int64)
                    sb = R.to_bin(b.column("started_at").to_numpy(zero_copy_only=False).astype("datetime64[ms]"))
                    eb = R.to_bin(b.column("ended_at").to_numpy(zero_copy_only=False).astype("datetime64[ms]"))
                    ok = (si >= 0) & (ei >= 0) & (sb >= 0) & (eb >= 0)
                    mx = np.maximum(sb, eb)[ok]
                    j = np.searchsorted(BOUNDS, mx, side="right")
                    keep = j < len(BOUNDS)
                    np.add.at(buck, (j[keep], si[ok][keep], ei[ok][keep]), 1)
                    kept += int(keep.sum())
        stats[m] = dict(rows=rows, kept=kept)
        print(f"{m} rows={rows} kept={kept} t={time.time() - t0:.0f}s", flush=True)
    od = np.cumsum(buck, 0)
    proc = np.load(root / "processed_flows/OD_training_counts.npy")
    check = dict(final_equals_processed=bool(np.array_equal(od[-1], proc)), final_sum=int(od[-1].sum()), processed_sum=int(proc.sum()),
                 cells_differ=int(np.count_nonzero(od[-1] != proc)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, bounds=BOUNDS, od=od[:-1].astype(np.int32))
    meta = dict(experiment_id="UM-C2-B", component="fold_local_od", bounds=BOUNDS.tolist(), rule="start and end bins both in [0, B)",
                archives=stats, provenance_check=check, sums=[int(x.sum()) for x in od], nonzero=[int(np.count_nonzero(x)) for x in od],
                sha256_16=hashlib.sha256(Path(a.out).read_bytes()).hexdigest()[:16], elapsed_s=round(time.time() - t0, 1))
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(check))


if __name__ == "__main__":
    main()
