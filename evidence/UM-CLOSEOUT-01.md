# UM-CLOSEOUT-01 — reproducibility, scientific corrections and application (27 December 2026)

Implementation by Claude under Amine's supervision; awaiting Amine's and ChatGPT's approval. No GPU, no training, no tuning, no
test evaluation, no change to frozen research code, checkpoints, manifests or original results. No push or merge.

## 1. Artifacts and repository

- **Located locally (SHA-256 + CRC):** `artifacts/closeout/ARTIFACT_INVENTORY.csv`, `artifacts/closeout/SHA256SUMS.txt`. C5 review ZIP
  `73ca78aa…` (329 entries), C5R follow-up ZIP `8bde6a6d…` (326, incl. unit checkpoints, kept local), UM-FINAL package 2
  `8518b604…`, notebook `d7f73a27…`, processed package `894dd6cf…`, contract cache manifest `983602cb…`. All CRC ok.
- **Consolidated local backup:** `C:/Users/USER/Documents/Codex/2026-12-22/UM-CLOSEOUT_backup/UM-CLOSEOUT_local_backup_20261227.zip`
  (734 files, 58 MB, SHA-256 `de109e2340c7e82785499a8e85b3799f1ac074df86e62f08ae91ad304421788f`, CRC ok).
- **Missing from this PC (not reconstructable without the Drive account that ran C4–C7):** A3 F4 frozen checkpoints, A3 saved
  development predictions, all C5 per-job checkpoints/predictions/targets, UM-FINAL outputs (C5G, C5R, C6, C7 units, decisions,
  reports), C7 freeze and selection manifests, the UM-FINAL final review ZIP. Google Drive for Desktop on this PC (one signed-in
  account) showed only `UM-C1` and `UM-C1-001` (C1–C3), then exited; `MyDrive/UM-FINAL` and `MyDrive/UM-C5` were not present.
- **Recovery path (v2, corrected 27 Dec after Amine's instruction: Drive must stay read-only, My Drive almost full):**
  `notebooks/UM-CLOSEOUT_drive_export_cell.py` (built by `experiments/UM-CLOSEOUT/build_export_cell.py`). Colab **CPU** runtime on
  the owning account; Drive mounted read-only where supported and never written. Verifies the selection seal and the freeze
  manifest; SHA-256 inventory of every file in UM-FINAL (C5G, C5R, C6, C7 units, decisions, reports, c7 manifests), UM-C5 and
  the C3 B09 F4 checkpoints; builds in `/content/closeout_export/<ts>/`: (a) frozen manifests + every checkpoint named by the
  C7 freeze manifest + A3 checkpoints/configs, (b) the validated app bundle, (c) backup ZIP parts ≤ 1 GB per root ("essential"
  scope by default), `inventory.csv`, `CLOSEOUT_EXPORT.json`, `SHA256SUMS.txt`. Every ZIP is CRC-tested and every member's
  SHA-256 compared with the inventory before download; `/content` free space is checked; small critical files download first.
  On the PC, `experiments/UM-CLOSEOUT/verify_download.py <folder>` re-checks file SHA-256, ZIP CRC, member SHA-256 and part
  completeness. Smoke test v2 on a simulated Drive (real package-2 ZIP, real 16-station cache, real C3 checkpoint, random A3
  fixtures, fake C5G/C6 units): passed; the simulated Drive tree was byte-identical before and after, no `UM-CLOSEOUT` folder
  was created, 8 archives verified, 11 downloads issued; the verifier passed on the export and failed on a copy missing a part.
  The first smoke attempt hit a `MemoryError` on this PC (≈ 0.9 GB free RAM) and passed on retry.
- **Git:** branch `closeout/UM-CLOSEOUT-01` in `C:/Users/USER/Documents/Codex/2026-12-22/when-a-station-dies-git` (clone of
  `Adlen270/when-a-station-dies`, base `1620186`). Not pushed. Excluded: raw data, caches, `*.npz/*.npy/*.pt`, the C5R follow-up
  ZIP (unit checkpoints), the 6.7 MB C1 interactive HTML and the 9.7 MB C4.7 screening_decisions.csv (inside the committed C4.7 ZIP).

## 2. Scientific corrections (verified)

| Statement | Evidence |
|---|---|
| Persistence beats RASP-Net on final-test status macro-F1 at all four horizons | UM-FINAL-result-review table (.8492/.7894/.7210/.5871 vs .8457/.7845/.7160/.5847) |
| RASP-Net meaningfully harmful vs GRU at 15 min (status) | UM-FINAL-result-review |
| Development flow MAE gains vs GRU 2.09–4.07%; final-test 0.37–1.84%, inconclusive | recomputed from results/UM-C5/final/report/comparisons.csv (A3 vs B09 mae_rel 0.02085–0.04067); review |
| q network-wide; independent benefit unverified | src/architectures/features.py: q from `flow_time_valid` (time-only) expanded over stations; no isolated ablation |
| Final RASP-Net has no graph | A3 job config `"graph": "none"`; src/architectures/models.py |
| Three architectures closely comparable; feature dominance a hypothesis | comparisons.csv (A3 vs A1/A2 status inconclusive; flow gains 2–4% each) |
| A3 best official-validation score and tie rule | reviewed C7 record (UM-FINAL-result-review: both arms A3); rule in src/campaign/official.py `select`; **manifest not on this PC** — re-checked by the export cell |
| Seasonal drift possible, not demonstrated, for the B05 gap | wording only |
| XGBoost no verified completed full evaluation | results/UM-C3/README.md (run stopped during B08; no B07 result) |
| C5G restricted negative | UM-FINAL-result-review |
| STGCN better than A3 on F1, ~37× parameters, unmatched protocol | C3B headline (dep. MAE h1 0.6346) vs A3 F1 metrics (0.6778); n_params 1,247,940 vs 33,746 = 36.98× |
| Station-specific outage forecasting unresolved | wording; q network-wide; C6 corruption harms |

Updated: README.md (new title), MODEL_CARD.md, DATASHEET.md, STATE.md, NEXT.md, EXPERIMENTS.csv, data/README.md.

## 3. Reproducible installation

- `requirements.txt` completed (core + app pins tested here); LICENSE: MIT **proposed** for original code only.
- Three commands: install → `python -m app.prepare --source <DIR>` → `streamlit run app/app.py`.
- Clean-environment results: see section 6.

## 4. Application

`app/replay.py` (frozen CPU inference path), `app/prepare.py`, `app/app.py`, `app/README.md`. Tests `tests/test_app_replay.py`:
8/8 passed locally (real 16-station subset): CPU replay equals the frozen `architectures.train.predict` and target function;
missing/mismatched checkpoints refused; origins outside [26208, 29172] refused; failed validation withholds forecasts; bundle
tamper refused; observations-only mode. Real A3 F4 job configs (local copies) pass the registered-architecture check
(33,746 / 33,746 / 33,990 parameters). **Forecast mode not run on real checkpoints** (unavailable here). Observations-only mode
run on the real full cache (7 days, 1,200 stations); AppTest: no exceptions; screenshot `report/figures/app/app_observations_only.png`.

## 5. Report

`report/REPORT.md` (all outline sections, 10 references, 7 from 2020+, C5R in Appendix A, AI declaration, blank contribution table),
`report/JURY_QA.md` (15 questions). Pending: Amine's edits, member table, forecast screenshots, licence terms quoted in DATASHEET.

## 6. Clean-environment tests

Clean clone of branch `closeout/UM-CLOSEOUT-01` (commit `89c1cd2`) into a scratch folder; fresh venv from `requirements.txt`
(Python 3.12.6, torch 2.16.0+cpu, streamlit 1.69.0; the first install attempt found a real pin conflict — streamlit 1.69 needs
pyarrow < 27 — fixed by pinning pyarrow 26.0.1; `pip check` clean). `UM_SUBSET_CACHE` set to the 16-station real subset;
`C4_SUBSET_CACHE` not set. One pytest process per file, run sequentially on this PC (7.7 GB RAM, 0.9–1.8 GB free).

| File | Sequential run | Isolated rerun | Notes |
|---|---|---|---|
| test_app_replay | 8 passed | — | real-subset tests ran |
| test_architecture_discovery | 22 passed, 3 skipped | — | skips need `$C4_SUBSET_CACHE` |
| test_architectures | **1 failed**, 22 passed | the failing test passed alone (13 s); whole-file rerun aborted with pytest INTERNALERROR `MemoryError` after 10 passed | failing assertion: `boundary_checks()["all_passed"]` in `test_real_cache_checks_on_f1_and_final_f4_boundary`; cause of the first failure not captured by the filtered log; memory pressure is the likely but **unproven** cause |
| test_baselines | 26 passed | — | |
| test_campaign | 11 passed (22 min) | — | |
| test_campaign_corrections | **8 errors** (fixture setup) | **1 error** again | fixture job failed with `MemoryError()` inside `store.sha256` (4 MB read buffer) — environment RAM exhaustion, not an assertion on the code; 8/8 passed earlier in the project venv (package 2) |
| test_conditional | pytest INTERNALERROR (`SystemError` in `ast.parse`) after 27 passed | 36 passed, 2 skipped | transient interpreter error under memory pressure |
| test_contract | 15 passed, 2 skipped | — | skips need the full real cache in `work/` (not in the clone) |
| test_diagnostics | exit 1, no summary in filtered log | 22 passed, 2 skipped | skips: `$C4_SUBSET_CACHE`, `C4_E2E=1` |
| test_gpu_loader | 7 passed, 1 skipped | — | skip needs the full real cache |
| test_research | exit 1, no summary in filtered log | 6 passed, 1 skipped | skip needs cache/data |
| test_screening_audit | 17 passed | — | |
| test_stgnn | 20 passed | — | |
| test_validation | 28 passed | — | |

Verified totals: 241 passed and 11 skipped (154 in clean sequential file runs, 64 in isolated reruns of test_conditional,
test_diagnostics and test_research, 22 + 1 for test_architectures — 22 in the sequential run, the failing test alone); **not verified in this clean environment:** `test_campaign_corrections` (8 tests, blocked by MemoryError)
and a complete uninterrupted run of `test_architectures` (23 tests). No frozen code was modified; no failure was hidden. GPU-only
paths (L4 parity, AMP training) and full-data tests are not exercised on CPU and are not claimed. A rerun on a machine with
≥ 4 GB free RAM (or in Colab CPU) is needed to certify the two files.

## 7. Export received and synchronized (2026-12-27)

Amine ran the v2 export cell (Colab CPU, Drive read-only; export `20261227T121221Z`, 2,050 s, `drive_written: false`,
`gpu_used: false`; Drive inventory 2,120 files, 8.96 GB; stage files C5G 544, C5R 140, C6 258, C7 171; no required artifact
missing; the A3 checkpoints match the C7 freeze manifest). Downloaded: `UM-FINAL_compact.zip`, `UM-C5_essential_…part01of01.zip`,
`UM-C3_essential_…part01of01.zip`, `UM-CLOSEOUT_frozen_manifests_checkpoints_….zip`, `app_bundle.zip`, `inventory.csv`,
`CLOSEOUT_EXPORT.json` (+ `SHA256SUMS.txt`). ChatGPT verified their integrity independently.

- **Local check:** six files match `SHA256SUMS.txt`. `UM-FINAL_compact.zip` (SHA-256 `bf7cd3e5…a9a5d`) is not in that list: it
  replaces the five `UM-FINAL_essential` parts (≈ 4.8 GB), which were not downloaded. Its CRC test passed, and all 1,374
  members match the Drive inventory SHA-256 (0 mismatches, 0 unknown). The duplicate `(1)` downloads are byte-identical.
- **Compact, not full:** 109 UM-FINAL files (5.48 GB) are absent, listed with SHA-256 in
  `results/UM-FINAL/export_records/UM-FINAL_not_in_compact.csv`. They include all 40 C7 official validation/test `pred.npz`
  arrays, some per-unit prediction/target arrays, intermediate `ckpt/` files and package-ZIP copies.
- **Preserved locally:** `..\UM-CLOSEOUT_backup\export_20261227T121221Z\archives\` holds the downloads, unchanged;
  `extracted\` holds the compact tree and the frozen manifests/checkpoints archive. Downloads were copied, not moved.
- **Into the project and branch:** `results/UM-FINAL/` gets 580 non-array files (7.6 MB): the synthesis report, C5G/C5R/C6/C7
  tables, 8 figures (PNG + PDF), decisions, configs, ledgers, preflight/corrections records, per-unit JSON/CSV summaries,
  frozen `c7/` manifests and the selection report, plus a README declaring the compact scope and `SHA256SUMS_repo_copy.txt`.
  No `.npz`, `.pt`, `.zip` or raw data. No credentials (pattern scan). The executed-code snapshot `code/28ed78a8cd35b7d2/`
  equals the repository's `src/` + `tests/` apart from CRLF line endings, so it is not duplicated.
- **Not done (out of scope for this step):** `app_bundle.zip` has not been installed into `app/assets/` and no forecast
  screenshot was taken. Nothing was written to Drive, nothing was trained and nothing was pushed.
- **Superseded:** the "missing from this PC" list in section 1 is resolved for C5G–C7 records, manifests and checkpoints
  (local backup). It still applies to the full prediction arrays above.
