# When a Station Dies · Citi Bike Forecast Explorer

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

## Explore the dashboard

- **Network map.** All 1,200 stations are plotted at their real NYC coordinates. Zoom or pan, click a station, or use the station
  search. Color markers by arrivals, departures, empty/full probability, observed status, or report quality. The
  **NYC streets** basemap uses OpenStreetMap. Choose **Borough outlines** for the bundled geographic view without
  street tiles. Change the date, forecast issue time, and 15 / 30 / 60 / 180-minute lead time in the shared controls.
- **Map replay.** Choose Departures or Arrivals, then play the selected day or scrub through its 15-minute forecast times.
  Switch among Forecast, Actual, and Error. Error is the unrounded forecast minus the matched count at the target time.
  The daily chart shows network totals (teal forecast, charcoal observed). Click the chart to jump to a frame. Pausing or
  clicking a station synchronizes the station panel and CSV with the replay time.
- **Station trends.** Compare expected or whole-trip forecasts with observed 15-minute trips. The date view and replay-week
  view give matched MAEs for both count formats. Status lines show the model's empty and full probabilities. Ticks show
  actual events. The map's station panel also shows report freshness and the network feed's four-hour availability.
- **Model evidence.** Inspect the archived official C7 test by task and horizon using RASP-Net, GRU, persistence, and the
  seasonal profile. The interactive replay uses the F4 development period. The evaluation view draws on the official test.
- **Network snapshot.** Export a CSV with the selected issue time, target end, station locations, matched observations,
  expected and rounded counts, and status indicators.

The station card displays approximate whole trips. The underlying model forecasts are expected counts. Network totals
sum the unrounded expectations before formatting the result. Status probabilities are descriptive, and persistence beat
RASP-Net on the final test macro-F1 at every horizon.

## Integrity rules

- Only the frozen research code is used (`src/architectures`, `src/baselines`, `src/contract`, `src/validation`); station order
  and causal preprocessing are those of training; the profile state is frozen at the F4 fit end (row 26208).
- Replay origins are restricted to [26208, 29184 − 12]; rows ≥ 29184 (official validation and test) are never loaded.
- Tolerance (declared before comparison): counts |cpu − saved| ≤ 0.02 + 0.02·|saved|, probabilities ≤ 0.02, on ≥ 99.9% of cells
  (the saved predictions came from CUDA fp16 autocast and float16 storage).
- No checkpoint → no forecast. Synthetic or substitute predictions are never displayed.

