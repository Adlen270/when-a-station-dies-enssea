# UM-FINAL run configuration

- Package: `outputs/UM-FINAL_upload/UM-FINAL_package.zip` (version `UM-FINAL-package-1`), notebook `UM-FINAL_Master_Research.ipynb`.
- Entry point: `src/campaign/master.main(MODE, DRIVE_IN, DRIVE_OUT, settings)`; MODE ∈ preflight | campaign | final_test | report.
- Inputs (read only): verified cache `MyDrive/UM-C1-001/` (no re-upload), C3 `MyDrive/UM-C1-001/UM-C3` or `MyDrive/UM-C3`,
  C5 `MyDrive/UM-C5` (or `MyDrive/UM-C1-001/UM-C5`), fold OD in the package.
- Output: `MyDrive/UM-FINAL/` — `budget_ledger.json`, `preflight/`, `profile/`, `units/<stage>/<uid>/` (done.json, stats.npz,
  predictions, curves, branch/model weights), `jobs/` + `predictions/` + `targets/` (C3-protocol C6 jobs), `decisions/`, `graphs/`,
  `c7/` (freeze manifest, validation, selection manifest, refit, test), `report/` (tables, figures PNG+PDF, synthesis, review ZIP),
  `logs/run_log.txt`, `code/<hash>/` snapshot.
- Hardware: NVIDIA L4 only (asserted); one runtime at a time; no CPU or accelerator substitution.
- Budget: stage caps C5G 6 / C5R 6 / C6 10 / C7 6 CU; reserve 7.39 CU; 2.73 CU/h; margin 1.25; set `UNITS_BEFORE` from
  `colab usage` at every session start and `UNITS_AFTER` at the end.
- Gates: `APPROVED_CAMPAIGN` (campaign), `APPROVED_FINAL_TEST` + `FROZEN_MANIFEST_SHA256` (final test).
- Sequence: preflight → review of `PREFLIGHT_REPORT.md` / `schedule_summary.csv` → campaign (resumable; stops at the test gate)
  → review of `c7/SELECTION_REPORT.md` → final_test → report.
