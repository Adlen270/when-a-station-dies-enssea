"""Audit the processed archive without extracting it or using test data for tuning."""

import argparse
import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def audit(archive_path):
    checks = []

    def check(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    with ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("dataset_manifest.json"))
        members = archive.namelist()
        expected = set(manifest["files"]) | {"dataset_manifest.json"}
        check("archive_members", len(members) == len(set(members)) and set(members) == expected,
              {"entries": len(members), "expected": len(expected)})
        mismatches = []
        for name, entry in manifest["files"].items():
            digest = hashlib.sha256()
            size = 0
            with archive.open(name) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
                    size += len(block)
            if digest.hexdigest() != entry["sha256"] or size != entry["size_bytes"]:
                mismatches.append(name)
        check("manifest_sha256_and_sizes", not mismatches, {"verified": len(manifest["files"]), "mismatches": mismatches})

        def load(name):
            with archive.open(name) as stream:
                return np.load(stream, allow_pickle=False)

        stations, steps = manifest["stations"], manifest["time_steps"]
        splits = manifest["splits"]
        train, validation, test = (splits[key] for key in ("train", "validation", "test"))
        check("contiguous_chronological_splits", 0 == train[0] < train[1] == validation[0] < validation[1] == test[0] < test[1] == steps,
              splits)
        timestamps = load("processed_external/timestamps_utc.npy")
        start = int(datetime.fromisoformat(manifest["start_utc"].replace("Z", "+00:00")).timestamp())
        end = int(datetime.fromisoformat(manifest["last_grid_utc"].replace("Z", "+00:00")).timestamp())
        check("utc_grid", timestamps.shape == (steps,) and timestamps[0] == start and timestamps[-1] == end and np.all(np.diff(timestamps) == 900),
              {"time_steps": len(timestamps), "interval_seconds": 900})
        boundaries = {key: {"start": datetime.fromtimestamp(int(timestamps[a]), timezone.utc).isoformat(),
                            "last": datetime.fromtimestamp(int(timestamps[b - 1]), timezone.utc).isoformat()}
                      for key, (a, b) in splits.items()}

        with archive.open("selected_stations_1200.csv") as stream:
            rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")))
        check("station_indices", len(rows) == stations and [int(row["node_index"]) for row in rows] == list(range(stations)), len(rows))
        for field in ("id", "nuid", "trip_station_id"):
            ids = [row[field] for row in rows]
            check("unique_" + field, all(ids) and len(set(ids)) == stations, len(set(ids)))
        last_seen = max(row["last_seen"] for row in rows)
        check("selection_last_seen_before_validation", datetime.fromisoformat(last_seen).date() < datetime.fromtimestamp(int(timestamps[validation[0]]), timezone.utc).date(),
              {"latest_selection_record": last_seen, "validation_start": boundaries["validation"]["start"], "note": "Date check only; selection provenance still requires independent review."})

        flow_files = sorted(name for name in members if name.startswith("processed_flows/flows_") and name.endswith(".npy"))
        total_steps = 0
        flow_totals = np.zeros(2, dtype=np.int64)
        for name in flow_files:
            flow = load(name)
            total_steps += flow.shape[0]
            check("flow_array:" + name, flow.ndim == 3 and flow.shape[1:] == (stations, 2) and np.issubdtype(flow.dtype, np.integer) and np.all(flow >= 0), list(flow.shape))
            flow_totals += flow.sum(axis=(0, 1), dtype=np.int64)
        check("flow_time_coverage", total_steps == steps, total_steps)
        flow_valid = load("processed_flows/flow_time_valid.npy")
        check("flow_mask", flow_valid.shape == (steps,) and flow_valid.dtype == np.bool_, {"valid": int(flow_valid.sum())})
        od = load("processed_flows/OD_training_counts.npy")
        check("od_array", od.shape == (stations, stations) and np.all(od >= 0), {"edges_with_trips": int(np.count_nonzero(od)), "note": "Training-only provenance not independently verified by shape and integrity checks."})

        labels = load("processed_status/status_class.npy")
        valid = load("processed_quality/classification_valid_24h.npy")
        check("classification_arrays", labels.shape == valid.shape == (stations, steps) and valid.dtype == np.bool_ and np.isin(labels, [-1, 0, 1, 2]).all(), list(labels.shape))
        check("classification_mask_excludes_unknown", not np.any(valid & (labels == -1)), int(np.count_nonzero(valid & (labels == -1))))
        class_counts = {}
        for key, (a, b) in splits.items():
            eligible = labels[:, a:b][valid[:, a:b]]
            class_counts[key] = {str(label): int(np.count_nonzero(eligible == label)) for label in (0, 1, 2)}
        # The complete class counts are recorded only as data quality evidence.
        # Do not use the test counts to choose class weights or models.

        metadata = json.loads(archive.read("processed_quality/quality_metadata.json"))
        for key, (a, b) in splits.items():
            check("classification_count:" + key, int(valid[:, a:b].sum()) == metadata["statistics"][key]["classification_valid"],
                  {"observed": int(valid[:, a:b].sum()), "reported": metadata["statistics"][key]["classification_valid"]})

    return {"experiment_id": "UM-D0-001", "archive": archive_path.name,
            "dataset_version": manifest["version"], "station_time_cells": stations * steps,
            "split_boundaries_utc": boundaries, "flow_totals": flow_totals.tolist(),
            "class_counts": class_counts, "checks": checks,
            "decision": "PASS_PACKAGE_CHECKS" if all(item["passed"] for item in checks) else "REVIEW_REQUIRED",
            "limitations": ["Package checks do not independently reconstruct source records.", "Station selection, OD training-only provenance, split-aware target loader, weather availability, and outage handling still need review."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["decision"], f"({sum(item['passed'] for item in report['checks'])}/{len(report['checks'])} checks passed)")
    if not all(item["passed"] for item in report["checks"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
