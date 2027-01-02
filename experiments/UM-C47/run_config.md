# UM-C47 run configuration — Empirical validation of single-fold architecture screening

- **Task:** `tasks/UM-C47.md`. **Code:** `src/screening_audit/` (version `UM-C47-screening-v1`; hash recorded in `PACKAGE.json` and each session file).
- **Hardware:** Google Colab, NVIDIA L4 only (`colab new -s mobility --gpu L4`), one runtime. The GPU is used only to hold the
  development rows for C47-F; every other step is CPU table work. No training of any model.
- **Budget:** hard cap 2.0 CU including setup, analysis and report (`units_budget=2.0`, `units_per_hour=2.73`, 6 min reserve).
  Expected 10-20 min wall clock (~0.5-0.9 CU), dominated by `setup.prepare` (cache restore for C47-F). Local CPU run of
  INV-E on the real evidence: ~30 s.
- **Inputs (read only):**
  - evidence snapshot inside the package (hashes in `PACKAGE.json`): C3 `metrics.csv`, `eval_extras.npz` (day-level C2
    sufficient statistics), `done.json` for B01-B06, B09 x {departures, arrivals, status} x F1-F4 seed 0;
    `results/UM-C3/tables/costs_by_job.csv`; six C4 investigation tables; C4.6 A/B/C `population_metrics.csv`;
  - optional `MyDrive/UM-C45/investigations/C/probe_metrics.csv`;
  - `MyDrive/UM-C1-001/` verified cache (C47-F only; rows [0, 29184); asserted).
- **Outputs:** `MyDrive/UM-C47/` — `tables/` (12 required tables + `gain_transfer_units.csv`, `inventory_provenance.json`,
  `profile.json`), `figures/` (PNG + PDF), `report/UM-C47_REPORT.md`, `report/UM-C47_HANDOFF.md`, `UM-C47_review.zip`,
  `progress.json`, `ledger.json`, `config/session_*.json`.
- **Statistics:** C2 paired day-block bootstrap (L = 7 flows / 3 status, B = 1000) where day statistics exist (C3), Holm within
  family x task x horizon; Wilson intervals and a cluster bootstrap over (family x task) clusters (2000 draws) for screening
  proportions; leave-one-family-out ranges. No IID resampling of station-time cells.
- **Registered criteria:** `C.PREREG` in `src/screening_audit/config.py`; disclosed amendments in `C.AMENDMENTS`.
- **Modes:** `default` (all steps, resumable), `report` (rebuild from saved tables).
