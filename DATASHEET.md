# Data sheet

*Reading order. The section [Final data sheet additions](#final-data-sheet-additions-um-closeout-01-2026-12-27) gives the final description. The
first paragraphs are the initial inventory; where a later section completes them, a note in italics says so.*

## Initial inventory (24 December 2026)

NYC Citi Bike trip records, historical station availability, station metadata, historical weather and calendar. Actual processed package v1.0 covers 1 November 2024 through 31 December 2025 UTC, with 1,200 selected stations and 49,075,200 potential station-time cells at 15-minute resolution. Raw trips from earlier years exist separately and are not part of this processed package.

Flow tensors are time × station × target (departures, arrivals). Status tensors are station × time × variable (bikes, free, slots, ebikes, renting, returning). Status class: -1 unknown or nonoperational, 0 empty, 1 normal, 2 full. Quality masks and observation/report timestamps accompany status tensors. Forecast labels and chronological splits are documented in VALIDATION.md.

Known issues disclosed in the dataset manifest: provisional 24-hour freshness cutoff, capacity inconsistencies, station-month absence and identity anomalies, weather publication latency, and observational evidence of disruptions. Source URLs, licenses, detailed selection method, preprocessing reproducibility and independently verified statistics must be completed before submission. *(Completed since, in the sections
below, except the exact licence terms, which the team still has to quote.)*

Independent package audit (UM-D0-001): 41 manifest payload hash/size matches; 31/31 checks passed. There are 40,784 valid and 112 invalid flow timesteps, and the classification-valid mask excludes all unknown labels. This is an internal package check; raw-data provenance and the forecast loader remain pending. *(Both done since: see the provenance audit and the forecasting contract below.)*

## Provenance audit (UM-C0-002, 2026-12-24; see evidence/UM-C0-002.md)

- Raw sources: 15 Citi Bike monthly trip archives 202410–202512 (56,942,461 rows; local NYC wall-clock timestamps) and 14 CityBikes monthly status parquet files (change-only log, scraper cadence ~3 min, naive-UTC timestamps). Weather: Open-Meteo-style hourly JSON retrieved retrospectively (provider/model unrecorded). Licences and download URLs still to be documented.
- Independent flow and training-only OD rebuild from raw trips matches the package exactly (0 differing cells; OD sum 24,307,206).
- Station selection (original script absent) reproduces exactly as: 1,200 stations nearest (7.04 km) to Driggs Ave & N Henry St among the 1,976-station pool (present all 10 training months, mapped, NJ JC/HB codes excluded) with training activity ≥2,400 trips. Inputs are training-only. Bias: compact Manhattan/NW-Brooklyn/W-Queens core, survivorship, high-activity stations.
- Known data issues: out-of-service stations produce zero-flow periods (station-day rule P1: 0.47% train, 2.4% validation, 3.0% test); 4 stations changed CityBikes id (same native id) in Nov–Dec 2025; 1 station replaced; 2 stations whose inventory does not track trips; 4 network-wide status-feed gaps; status coverage declines in validation/test; the 2025-12-31 UTC flow mask is conservative.

## Forecasting contract derivatives (UM-C0-003, 2026-12-24)

- Derived cache `work/UM-C0-003/cache` (not in Git, 1.2 GB) is rebuilt by `python -m src.contract.build_cache`. It contains time-major inputs, reliability bits, training-only statistics and graphs, and retrospective evaluation-only masks. The package is unchanged (33/33 loose files match manifest SHA-256).
- `observed_at`/`reported_at` are seconds since 2024-11-01T00:00Z (manifest `status_timestamp_encoding`).
- Disruption evidence: reported-closure episodes 11,837 / 2,194 / 2,974 (train/validation/test); validated confirmed intervals at selected stations 51 / 28 / 9, outcome-conditioned (no trips during closure). Affected-station status labels are undefined during closures. The operational mask removes 71% of confirmed-affected flow targets.

## Final data sheet additions (UM-CLOSEOUT-01, 2026-12-27)

- **Title / scope:** "When a Station Dies: Evidence-Driven Multi-Horizon Bike-Sharing Forecasting" — 1,200 NYC Citi Bike stations,
  15-minute grid, 40,896 rows (2024-11-01 to 2025-12-31 UTC). Splits: development [0, 29184) with expanding folds F1–F4
  (validation months May–Aug 2025), official validation [29184, 35040) (Sep–Oct 2025), official test [35040, 40896)
  (Nov–Dec 2025, opened once after the frozen selection).
- **Sources (public provider pages; exact licence terms to be confirmed and quoted by Amine before submission):**
  Citi Bike System Data (trip histories) — https://citibikenyc.com/system-data, governed by the Citi Bike data licence linked there;
  CityBikes station-status snapshots — https://citybik.es (API terms on the provider site); hourly weather retrieved
  retrospectively from an Open-Meteo-style service whose exact provider/model was not recorded (weather is excluded from the
  final model). Calendar features are deterministic. No personal data: trip records are aggregated to station × 15-minute counts.
- **Distribution:** raw and processed data, the contract cache, predictions and checkpoints are **not** in Git. The application
  uses an authorised local copy (`python -m app.prepare --source ...`) or a bundle exported from the project Drive; the bundle
  contains only August 2025 development rows (replay window), station identities and model outputs. No trained weights are in this public copy.
- **Station identities:** `selected_stations_1200.csv` (node_index 0–1199 = frozen model order; name, latitude, longitude,
  provider ids). The application verifies this order before showing anything.
- **Known biases (unchanged):** compact active core (survivorship, high-activity stations), stale/change-only status labels,
  declining status coverage in validation/test, outcome-conditioned outage tier, network-wide feed gaps.
