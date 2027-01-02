# Data

Raw trip archives, the processed package `urban_mobility_1200.zip`, the contract cache, predictions and checkpoints are **not** in
Git (licence and size). Sources and terms: `DATASHEET.md`.

For the application, create an authorised local folder and pass it to `python -m app.prepare --source <DIR>` (layouts in
`app/README.md`). Either copy `app_bundle.zip` exported by `notebooks/UM-CLOSEOUT_drive_export_cell.py` (smallest; August 2025
replay window only), or the processed package plus the frozen checkpoints and saved development predictions from the project
Drive (`MyDrive/UM-C5/jobs/A3/<task>/F4_s0/`, `MyDrive/UM-C5/predictions/A3/`). The contract cache is rebuilt from the package by
`src/contract/build_cache.py` (done automatically by `app.prepare` into `data/cache/`, which stays gitignored).
