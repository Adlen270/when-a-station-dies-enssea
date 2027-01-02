# When a Station Dies: the explorer

A local page that puts the frozen **A3 RASP-Net** forecasts beside what was recorded at 1,200 Citi Bike stations, for one week:
Thursday 31 July 2025, 20:00 to Thursday 7 August, 22:45 (New York time). It is a **historical replay** taken from the F4
development month. It is not live, and it is not the official test.

![The explorer opened on Saturday 2 August 2025, 12:00 to 14:00](../report/figures/app/explorer_city.png)

*Screenshot of 28 December 2026. The line of credits at the bottom of the map now also names Citi Bike and CityBikes.*

## Which version is this?

| Version | Where | Start it with |
|---|---|---|
| **Explorer, 28 December 2026 (current; "version 1" in the report)** | this folder | `Open dashboard.cmd` or `python app/app.py` |
| Streamlit app with an animated map, 28 December 2026 | [previous_versions/streamlit_map_2026-12-28](previous_versions/streamlit_map_2026-12-28/) | see [previous_versions](previous_versions/README.md) |
| First Streamlit app, 27 December 2026 | [previous_versions/streamlit_2026-12-27](previous_versions/streamlit_2026-12-27/) | see [previous_versions](previous_versions/README.md) |

All three show the same replay file and the same frozen forecasts. Only the presentation differs.

## Install it once

You need Windows, Python 3.12 and the replay file `app_bundle.zip` (28,598,146 bytes). The file is not in the repository, because Citi Bike
does not allow its data to be offered as a stand-alone dataset and the right to redistribute the derived file has not been confirmed. Ask the
two authors named on the cover of the report; they send it to you directly. Save it in a folder, for example `C:\replay`, without unzipping it.
Its SHA-256 is `069444620d399ca0655a7043eed9947915de3a5961ad3c4fcec2ef087f992345`. To check it: `certutil -hashfile C:\replay\app_bundle.zip SHA256`.

In a terminal, from the project folder:

```bat
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m app.prepare --source "C:\replay"
```

`--source` is the **folder** that contains `app_bundle.zip`, not the file itself. The last command checks the file and installs it in
`app/assets/`, which Git ignores. The installation is large because `app.prepare` loads the research code and therefore PyTorch.

On Linux or macOS, use `.venv/bin/python` instead of `.venv\Scripts\python`, then `.venv/bin/python app/app.py`. This was only tested on Windows.

## Open it

Double-click **`Open dashboard.cmd`** in the project folder. It starts a small server on this computer only (`127.0.0.1`) and
opens the page in Edge. Keep the black window open while you use the explorer; closing it stops the explorer. Double-clicking
again reopens the one that is already running. If Windows ends the server because memory ran out, the window starts it again and the
open page keeps working.

From a terminal: `.venv\Scripts\python app/app.py`. Options: `--port N`, `--no-browser`, `--assets FOLDER`. The explorer
itself, once the replay is installed, needs only Python 3.12, `numpy` and `tzdata`.

The page exists only on your own computer, at an address such as `http://127.0.0.1:8765`. It is not an online demo.

## Read it

One drawing is used at every scale. The **ring** is what the model expected, the **disc** is what was recorded, and both areas are
movements per hour.

| You see | It means |
|---|---|
| orange gap | fewer than expected; the error (forecast minus recorded) is positive |
| blue rim | more than expected; the error is negative |
| empty orange ring | movements were expected and none was recorded |
| pale colour | the gap is small enough to be counting noise |

- **Map.** Wide zoom shows 67 neighbourhoods; zooming in splits each circle into its stations. Silent stations stay marked at
  every zoom. Click anything to open it, or use the search field, which finds every station and neighbourhood.
- **Week.** Drag across it to choose a window, drag the window to move it, drag its edges to resize it, or press play. The map and
  the panel always follow the same window.
- **Panel.** Expected, recorded and error for the selected place; the same hours on the other days (is the miss repeated or
  isolated?); the same window forecast 15 minutes to 3 hours ahead; and, for a station, the last 15-minute bin with its issue
  time, target time, exact counts and status forecast.
- **Follow a station that went silent** replays one of the 20 stations that recorded nothing for 2 hours or more while forecasts
  made one hour ahead still expected at least 20 movements.
- **Official test** shows the archived November to December 2025 results. Persistence scored higher than RASP-Net on station
  status at all four leads, and the gains over the GRU on movements were inconclusive.
- **Keyboard.** Space plays or pauses. Arrow keys move the focused time window (Shift: one hour, Page Up/Down: one day). Escape
  goes back up from a station to its neighbourhood to the network. The page address stores the current view.

"1 hour ahead" is the distance from the issue time to the end of **one 15-minute bin**. It is never a one-hour total.

## Two highlighting rules

Both are defined in `app/explorer.py`, computed from the replay arrays, and tested.

- **Clear miss:** the signed Poisson deviance residual of recorded against expected movements is at least 3 in absolute value. In
  2-hour windows, chance alone would flag 0.2% of stations and the record flags 3.1%. It is a screening rule, not a confidence interval.
- **Silent station:** no departure and no arrival for at least 8 consecutive bins while the 60-minute forecasts for those bins
  expected at least 20 movements. It looks back over the whole week, so it describes the past and is not an alarm.

## Replay data

`app/assets/` (not in Git) holds `replay.npz`, `stations.csv` and `model_info.json`. The explorer checks their SHA-256 at every
start and refuses to run without validated forecasts; it never shows substitutes. To install or rebuild them:

```sh
python -m app.prepare --source "C:/path/to/folder"
```

`--source` is a folder with one of these contents:

| Option | Contents | What `prepare` does |
|---|---|---|
| A (recommended) | `app_bundle.zip` from `notebooks/UM-CLOSEOUT_drive_export_cell.py` | verifies CRC and SHA-256 of every member and the recorded validation, then installs it |
| B | `cache/` (see [data/README.md](../data/README.md)), `selected_stations_1200.csv`, `checkpoints/A3/{departures,arrivals,status}/F4_s0/{final_model.pt,config.json}`, `reference/predictions/A3/F4_<task>_s0.npz`, optional `freeze_manifest.json` | runs the frozen pipeline on CPU (about 4 GB of free memory), validates against the saved development predictions, checks checkpoint hashes against the C7 freeze manifest |

Options: `--days N` (default 7, within August 2025), `--start ROW` (default 26208 = 2025-08-01 00:00 UTC), `--bundle-out app_bundle.zip`.

## Integrity rules

- Only the frozen research code is used to produce the replay (`src/architectures`, `src/baselines`, `src/contract`,
  `src/validation`); station order and causal preprocessing are those of training; the profile state is frozen at row 26208.
- Replay origins are restricted to [26208, 29184 - 12]; rows from 29184 on (official validation and test) are never loaded.
- Tolerance, declared before comparison: counts |cpu - saved| at most 0.02 + 0.02 |saved|, probabilities at most 0.02, on at least
  99.9% of cells (the saved predictions came from CUDA fp16 autocast and float16 storage).
- Sums use unrounded expectations. An unavailable count is left out and shown as unavailable, never as zero.
- The page cannot say why a station went silent, which route a bike took, or how many bikes to move.

## Data credits

Trips: [Citi Bike](https://citibikenyc.com/system-data). Station status: collected by [CityBikes](https://citybik.es). Boundaries: NYC Department
of City Planning and US Census Bureau. Streets: OpenStreetMap contributors. The page shows these credits on the map and in "How to read this".

## Files

| File | Role |
|---|---|
| `app.py` | server on `127.0.0.1` (standard library), opens Edge |
| `explorer.py` | read-only data layer: checks, target-bin alignment, silent stations, exports |
| `static/` | the page: `index.html`, `style.css` and plain JavaScript modules, no build step |
| `geo/` | bundled neighbourhoods, coastline and Leaflet, see [geo/README.md](geo/README.md) |
| `prepare.py`, `replay.py` | produce and validate the replay with the frozen model |
| `previous_versions/` | the two earlier applications, kept unchanged |

The page works without internet: only the OpenStreetMap street background, used when zoomed in, needs a connection.
Tests: `python -m pytest tests/test_app_explorer.py tests/test_app_replay.py`.
