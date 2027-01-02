# Historical-replay application

**What it is:** a Streamlit application that replays August 2025 (the F4 development month) with the frozen **A3 RASP-Net**
checkpoints run on **CPU**. It is labelled *historical replay* throughout: real-time trip observations are not available, so it
is not a live forecasting service.

## Run

```sh
python -m pip install -r requirements.txt
python -m app.prepare --source /path/to/authorised/artifacts    # writes app/assets/ (gitignored)
streamlit run app/app.py                                        # opens http://localhost:8501
```

`--source` layout (any one of):

| Option | Contents | What `prepare` does |
|---|---|---|
| A (recommended) | `app_bundle.zip` from `notebooks/UM-CLOSEOUT_drive_export_cell.py` (Colab CPU runtime, project Drive account) | verifies CRC + SHA-256 of every member and the recorded validation, installs it |
| B | `cache/` (or `urban_mobility_1200.zip`), `selected_stations_1200.csv` (optional), `checkpoints/A3/{departures,arrivals,status}/F4_s0/{final_model.pt,config.json}`, `reference/predictions/A3/F4_<task>_s0.npz`, optional `freeze_manifest.json` | runs the frozen pipeline on CPU (≈ 4 GB free RAM needed), validates against the saved development predictions, checks checkpoint hashes against the C7 freeze manifest |
| C | data only (no checkpoints) | observations-only assets; forecasts are shown as unavailable |

Options: `--days N` (replay length, default 7, within August 2025), `--start ROW` (default 26208 = 2025-08-01 00:00 UTC),
`--bundle-out app_bundle.zip`, `--allow-unvalidated` (installs forecasts labelled "not validated"; not recommended).

## What it shows

- Interactive map of all **1,200 station identities**, coloured by predicted departures/arrivals, P(empty), P(full), actual
  flows or the status at the origin (grey = unavailable).
- Origin (15-minute steps, New York time) and horizon (15 / 30 / 60 / 180 min) selectors; station selector.
- Station panel: departures and arrivals forecasts (expected trips in the target 15-minute bin), status probabilities for
  normal / empty / full with the actual class, actual counts.
- Actual-versus-predicted traces over the replay window (flows; status probabilities with actual empty/full ticks).
- Availability and missing-input indicators at the origin: network flow feed over the last 4 h (`q`, network-wide), the last
  flow bin, station status observed, stale, reported closure/partial, minutes since the last status report.
- Model information (checkpoint SHA-256, parameters, CPU-vs-saved validation table, tolerance) and known limitations.

## Integrity rules

- Only the frozen research code is used (`src/architectures`, `src/baselines`, `src/contract`, `src/validation`); station order
  and causal preprocessing are those of training; the profile state is frozen at the F4 fit end (row 26208).
- Replay origins are restricted to [26208, 29184 − 12]; rows ≥ 29184 (official validation and test) are never loaded.
- Tolerance (declared before comparison): counts |cpu − saved| ≤ 0.02 + 0.02·|saved|, probabilities ≤ 0.02, on ≥ 99.9% of cells
  (the saved predictions came from CUDA fp16 autocast and float16 storage).
- No checkpoint → no forecast. Synthetic or substitute predictions are never displayed.

Screenshot (observations-only mode, real data, checkpoints not installed on this PC): `report/figures/app/app_observations_only.png`.
