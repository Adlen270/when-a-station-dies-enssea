"""UM-C0-002 follow-up: quantify a candidate station-day out-of-service rule for flow targets (proposal only).

Rule P1 (retrospective, label-side only, never a model input): a station-UTC-day is OUT_OF_SERVICE when
it has zero trips (departures+arrivals) in that day AND no station-time cell of the day is an
operational status observation (status_valid_24h & renting==1 & returning==1).
Rule P2 (stricter): zero trips for the day AND zero trips on both neighbouring days.
Counts by split; the test split reports counts only. Writes the station-day flag list.

    python -m src.audit.service_mask --out evidence/UM-C0-002
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

N, T, TRAIN, VAL = 1200, 40896, 29184, 35040
D = T // 96
SPLIT_OF_DAY = np.where(np.arange(D) < TRAIN // 96, "train", np.where(np.arange(D) < VAL // 96, "validation", "test"))
START = pd.Timestamp("2024-11-01", tz="UTC")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("URBAN_MOBILITY_DATA_ROOT"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    months = sorted(p.stem.split("_")[1] for p in (root / "processed_flows").glob("flows_*.npy"))
    day_trips = np.concatenate([np.load(root / f"processed_flows/flows_{m}.npy", mmap_mode="r").reshape(-1, 96, N, 2).sum(axis=(1, 3))
                                for m in months], axis=0).T  # (N, D)
    st = np.load(root / "processed_status/station_states.npy", mmap_mode="r")
    sv = np.load(root / "processed_quality/status_valid_24h.npy", mmap_mode="r")
    op_day = np.zeros((N, D), bool)
    for i in range(N):
        a = np.asarray(st[i, :, 4:6]); v = np.asarray(sv[i])
        op = v & (a[:, 0] == 1) & (a[:, 1] == 1)
        op_day[i] = op.reshape(D, 96).any(1)
    zero = day_trips == 0
    p1 = zero & ~op_day
    zl = np.concatenate([np.ones((N, 1), bool), zero[:, :-1]], 1); zr = np.concatenate([zero[:, 1:], np.ones((N, 1), bool)], 1)
    p2 = zero & zl & zr
    res = {"experiment_id": "UM-C0-002", "component": "service_mask_proposal", "rules": __doc__.split("Counts by split")[0].strip()}
    for s in ("train", "validation", "test"):
        m = SPLIT_OF_DAY == s
        res[s] = dict(station_days=int(N * m.sum()), zero_trip_days=int(zero[:, m].sum()),
                      p1_out_of_service=int(p1[:, m].sum()), p2_three_zero_days=int(p2[:, m].sum()),
                      p1_and_p2=int((p1 & p2)[:, m].sum()),
                      zero_trip_but_operational=int((zero & op_day)[:, m].sum()),
                      stations_with_p1=int(p1[:, m].any(1).sum()))
    ii, dd = np.nonzero(p1)
    pd.DataFrame(dict(node_index=ii, utc_date=(START + pd.to_timedelta(dd, unit="D")).strftime("%Y-%m-%d"), split=SPLIT_OF_DAY[dd],
                      p2=p2[ii, dd])).to_csv(out / "service_mask_p1_station_days.csv", index=False)
    (out / "service_mask_proposal.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
