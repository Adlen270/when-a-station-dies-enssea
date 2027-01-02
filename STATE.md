# Research state — 2026-12-24

## Current state

**Research is closed.** C0-C7 and UM-POST-01 through 05 completed. POST-06 omitted; POST-07/08 not executed. UM-POST estimates: 8.41 CU; frozen test and selection untouched; actual post results, checkpoints and full predictions verified in PC backup. Compact evidence: `results/UM-POST/`; independent review: `evidence/UM-POST-completed-review.md`. The application was rebuilt on 2026-12-28 as a local explorer, verified with the installed replay (`evidence/APP-REDESIGN-01.md`); screenshots are in `report/figures/app/`. The repository was reorganised for the defence on 2026-12-28 on branch `docs/soutenance-enssea` (`evidence/UM-DEFENCE-REPO-01.md`); start from `README.md`. The final report and team contribution table remain. No new GPU run required.

## Historical checkpoints (status recorded at the time)

- 2026-12-27: **UM-CLOSEOUT-01 export synchronized (compact backup).** The read-only Colab CPU export was downloaded and verified
  (`UM-FINAL_compact.zip`: 1,374/1,374 members match the Drive inventory SHA-256). The C5G/C5R/C6/C7 non-array records went into
  `results/UM-FINAL/` (580 files). Compact, not full: 109 files / 5.48 GB are absent, including the C7 validation/test
  prediction arrays (`results/UM-FINAL/export_records/UM-FINAL_not_in_compact.csv`). Checkpoints, arrays and app bundle are in
  the local backup only. See `evidence/UM-CLOSEOUT-01.md` section 7. Branch not pushed.
- 2026-12-27: **UM-CLOSEOUT-01 implemented; awaiting Amine's and ChatGPT's approval (no GPU, no training, no test evaluation).**
  Research protocol C0–C7 closed; A3 RASP-Net selected (seal `c535dad3…`). Corrected public claims (README, MODEL_CARD, DATASHEET):
  persistence beats A3 on final-test status macro-F1 at all horizons; A3 harmful vs GRU at 15-min status; flow gains vs GRU
  2.09–4.07% (development) vs 0.37–1.84% inconclusive (test); q network-wide, unverified; no graph; restricted C5G negative;
  STGCN F1 lead at ~37× parameters, unmatched; no verified XGBoost evaluation; outage forecasting unresolved.
  Historical-replay app (`app/`, CPU, validated against saved development predictions) implemented and tested (8/8); forecast
  mode blocked locally because the A3 checkpoints, saved predictions and all UM-FINAL/UM-C5 Drive outputs are not reachable from
  this PC — recovery via `notebooks/UM-CLOSEOUT_drive_export_cell.py` (CPU). Git branch `closeout/UM-CLOSEOUT-01` prepared, not
  pushed. Report draft + 15 jury answers. See `evidence/UM-CLOSEOUT-01.md`.
- 2026-12-27: **UM-FINAL package 2 (review corrections) built and tested; NOT executed.** ChatGPT's review of package 1 (`evidence/UM-FINAL-independent-review.md`) required 7 blocking corrections; all implemented (`evidence/UM-FINAL-corrections.md`): C7 bound graph/threshold state, hash-verified resume (BLEND, authoritative selection manifest), gates before data load, per-arm test gating, declared schedule + C7 plan, in-loop budget guards, measured-balance reconciliation, storage gates, status random_deg + network-required graph rule, F1-inner C5R screening, research + operational selection arms, verified C3 location first. Campaign code `3e6ea48b5c472bea`; ZIP `8518b604169a042b`; notebook `d7f73a27100f4f4b`. Tests: corrections 8/8 (also from the clean ZIP), existing 11/11. No GPU, no official/test access. Package 1 superseded.
- 2026-12-27 (package 1, superseded): **UM-FINAL integrated campaign (C5G → C5R → C6 → C7) implemented, tested and packaged; NOT executed.** Code `src/campaign/` (campaign hash `21d2e5a40d011766`; all frozen C3–C5 hashes asserted). One master notebook with modes preflight / campaign / final_test / report, a persistent stage-capped ledger (C5G 6, C5R 6, C6 10, C7 6 CU; reserve 7.39 CU), resumable units, a freeze manifest, one-time official validation with pre-registered selection, and a final-test gate (`APPROVED_FINAL_TEST` + selection-manifest SHA-256 + checkpoint hashes). Tests 11/11 (synthetic end-to-end production path; real 16-station development subset at F1/F4). Package `cc9ed5bf…`. No GPU launch; official validation/test never accessed. See `evidence/UM-FINAL.md`, `tasks/UM-FINAL.md`. Awaiting ChatGPT review and Amine's decision on the C7 refit arm.

- 2026-12-27: **UM-C5 full training completed, 36/36 principal jobs (L4; F1–F4; three tasks; seed 0).** Final review ZIP downloaded and CRC checked (329 entries) at `results/UM-C5/UM-C5_review.zip`; extracted `results/UM-C5/final/`. A1/A3 pass 8/8 registered flow comparisons vs B09; A2 7/8. No status model passes persistence or flow model passes the blend under the co-primary rule. A3 is faster but not established superior on accuracy. 8.419 cumulative GPU-hours; actual balance pending. See `evidence/UM-C5-completed-run-review.md`. Proposed next stages C5G and C5R require budget/design approval; official validation/test stay locked.

- 2026-12-26: **UM-C5 full-training package v3 prepared; not launched.** Configuration: reduced capacity, 4 epochs, patience 2, all 36 jobs, 12 GPU-h including setup and report. It is enforced exactly. The L4 profile is reused (cost-affecting code unchanged, perf hash `84585afbeaf8bceb`). Recalculated schedule: 11.05 h upper (× 1.25), 8.84 h typical; 11.58 h with earlier spending and the reserve. Gates: C3 key/target/mask identity, blend source validation, configuration, profile, storage and whole-schedule budget. Convergence and uncertainty reporting added. Tests 23/23. Package `6a8915cb…`. Awaiting ChatGPT's final review and Amine's approval; official validation and test are protected.

- 2026-12-26: **UM-C5 L4 profiling completed and independently reviewed.** 14/14 contract, 192 boundary rows, 23/23 architecture checks, 18/18 profile units. 8-epoch conservative estimates standard 26.48 h/reduced 21.50 h exceed the 12 h cap. Proposed reduced capacity and fixed 4-epoch cap across all 36 jobs (11.05 h projected plus setup/report; pending Amine approval). No principal training. Archive saved locally at results/UM-C5/UM-C5_profile_review.zip; review evidence/UM-C5-independent-profile-review.md.


- 2026-12-26: **UM-C5 implemented, tested and packaged; not run on the L4.** A1 SeasonGRU, A2 MS-ID Mixer, A3 RASP-Net (local core) in `src/architectures/` (code `693fe9da63793970`), 60–63k parameters each (±10%). Tests 15/15, including from the clean ZIP: causal profile, planted leak, real-cache F1/F4 boundaries, resume, budget gate, approval gate. Real-subset CPU rehearsal of the profile and full modes is mechanical only. Package `bbd0b47a…` (v2, review corrections). Graph/RASP controls, NB, sharing and corruption are prepared but not launched. No architecture result exists; no C6; official validation/test untouched. See `evidence/UM-C5.md`.

- 2026-12-26: **UM-C5 three-architecture portfolio proposed, not implemented or run.** `tasks/UM-C5-architecture-proposal.md` synthesizes C0–C4.7 evidence and nine research references: SeasonGRU, MS-ID Mixer, and original RASP-Net (local seasonal residual core, controlled sparse spatial extension). All principal architectures and claimed contribution ablations require F1–F4. Preliminary budget 12 GPU-h C5 / 6 GPU-h C6, pending actual balance and L4 measurements. Important evidence correction: C4-G4's headline contradicts numeric Brier gains for B09 relative to B02; B09 improves Brier at all horizons but persistence is stronger on long-horizon macro-F1. Preserve original artifact; use corrected interpretation in C5. No official validation/test opened. Await Amine approval of design, then Claude implementation and profiling only.

- 2026-12-26: **UM-C4.7 executed on L4; independent report review complete.** 7/7 steps, 113.6 s, 0.086 estimated CU. Archive and all 47 extracted entries in `results/UM-C47/`; `evidence/UM-C47-independent-review.md`. 564 comparable four-fold units; strict non-baseline S1/S2/S3 preservation 71.25/98.21/98.35%, false rejection 22.45/36.05/29.59%. Decision: all four folds for principal C5 candidates/ablations, no decisive single-fold promotion. Amendments post-rehearsal disclosed; exploratory only.


- 2026-12-26: **UM-C4.7 (empirical validation of single-fold screening) implemented and tested; NOT executed on the L4.**
  - **Code:** `src/screening_audit/`, hash fb0604a0d6c0ef84. A retrospective audit of existing C3, C4 and C4.6 per-fold
    evidence (756 units) covering:
    - ranking stability;
    - gain preservation;
    - false promotions and rejections;
    - selection regret;
    - the S1/S2/S3 strategies;
    - fold heterogeneity.
  - **Tests:** 17/17 from the clean ZIP.
  - **Package:** `outputs/UM-C47_upload/`, SHA-256 18009705….
  - **Local CPU rehearsal on the same evidence:**
    - S1 strict preservation 0.71 (non-baseline units);
    - S2 preservation 0.98 but false rejection 0.36;
    - registered recommendation: full four-fold evaluation for principal candidates.
  - **Disclosed:** the decision rule was tightened after the first local run (`evidence/UM-C47.md`).
  - **Next:** Amine runs it on the L4 (≤ 2 CU); ChatGPT reviews the results before any C5 screening policy.

- 2026-12-26: **UM-C4.6 executed on L4 and independently reviewed.** A/B/C done; 52/52 checks, 36/36 required OOF sets; 876.8 s, 0.665 estimated CU. Archive and all extracted results: `results/UM-C46/`; independent review: `evidence/UM-C46-independent-review.md`. Multi-scale seasonal/profile probe supported candidate; conditional gating and residual graph corrections not accepted. C5 awaits Amine approval.


- 2026-12-26: **UM-C4.6 (final targeted architecture discovery) implemented and tested; NOT executed.**
  - **Code:** `src/architecture_discovery/`, code hash ed4ca33f5b8cd7a5. Three investigations, in priority order:
    - A: efficient conditional expert fusion of existing OOF (100k-cell stratified earlier-fold fits, ≤ 100 steps);
    - B: matured-residual spatial learning on frozen B09, against own, network and matched random controls;
    - C: increments of daily / weekly / seasonal sources over recent history.
  - **Report:** a consolidated C1–C4.6 evidence-to-architecture matrix.
  - **Budget:** 3.0 CU cap; each investigation profiles itself and stops on its projection.
  - **Frozen code:** C3, C3B, C4 and C4.5 hashes asserted unchanged.
  - **Tests:** 25/25 from the clean ZIP, including real-cache maturity, fold-boundary and chronology checks.
  - **Package:** `outputs/UM-C46_upload/`, SHA-256 8707eec4….
  - **Next:** Amine runs it on the L4. C5 stays blocked until ChatGPT reviews the C4.6 results and Amine approves the
    architecture.

- 2026-12-26: **UM-C4.5 executed on the L4 and independently reviewed** (`evidence/UM-C45-independent-review.md`).
  - **Coverage:** 52/52 preflight checks; 92/132 prediction coverage.
  - **Status:** B, C, D and E done; A `skipped_budget` (364.9 min planned vs 53.9 min left).
  - **Cost:** 1,579 s, 1.197 estimated CU; actual ending balance not recorded.
  - **Results:**
    - B: 0/60 global comparisons passed; gating negligible;
    - C: no structured target accepted;
    - D: 0/4 horizons;
    - E: flow sharing improved NLL, but not MAE / macro-F1 consistently.
  - Exploratory only.

- 2026-12-26: **UM-C4.5 package 2: ChatGPT review corrections applied; still NOT executed.**
  - **Corrections:** B accepts a graph only against own-only and EVERY matched control (MAE+RMSE, CI, Holm, folds,
    support; missing comparison = not accepted); separate exploratory gated-vs-ungated comparison (C45-B3);
    calendar-day, fold-stratified block bootstrap with an informative-block minimum; NaN-safe sums; per-horizon and
    per-25-step budget checks with `partial_budget_stop`.
  - **Code and package:** code hash 9f88be5886900412; package SHA-256 54d75b70…; C3/C3B/C4 hashes unchanged.
  - **Tests:** 38/38 C4.5 tests from a clean extraction (plus 23 C4 and 28 validation tests).
  - **Next:** Amine runs it on the L4.

- 2026-12-26: **UM-C4.5 implemented and tested, NOT executed.**
  - **Code:** `src/conditional/`, code hash 67095cd9c1000059. Five pre-registered investigations in priority order B
    (conditional spatial/reliability), C (target representation), A (conditional specialization), D (inventory
    transitions), E (selective sharing). Resumable, with a 3.5 CU hard gate.
  - **Frozen code unchanged:** C3, C3B and C4 hashes verified.
  - **Tests:** 32/32 C4.5 tests from the clean ZIP, including real-cache future invariance.
  - **Smoke:** all five investigations ran on a 16-station fixture; these are code checks, not findings.
  - **Package:** `outputs/UM-C45_upload/`, SHA-256 3289821b….
  - No GPU used, no C5, no full training, no validation/test use.
  - **Next:** ChatGPT reviews the implementation; Amine runs it on the L4.

- 2026-12-26: **C4 execution COMPLETE and independently reviewed.** 11/11 investigations, 39 exploratory entries (5 supported candidates, 9 requires confirmation, 12 inconclusive, 12 descriptive, 1 rejected), 22 figures; 72/72 preflight checks; 92/132 prediction coverage. 4.035 estimated CU recorded session; actual ending balance absent. Original review and independent review in results/UM-C4/. C5 proposal prioritizes temporal/seasonal fusion, masks/robustness, separate status, count calibration; graph-specific effect weak and full MTL pilot underperformed. No new training or test use. Await Amine approval of C5 schedule.

- 2026-12-26: **C3B completed, independently verified original Drive review archive.** Actual schedule F1 only, seed 0, <=3 inner epochs, no refit, 6 graph jobs + 2 GRU inference controls, all done; 3.4698 GPU-h, 9.4726 estimated CU. Results, figures and configurations in `results/UM-C3B/`. Model differences are diagnostic, not confirmatory (epoch selection mismatch and capacity confound). C4 package 2 has been launched on L4; completion and scientific findings not yet independently verified. C5 remains blocked. See `report/submission_checklist.md` for deliverable and scientific audit. Earlier checkpoints below remain historical.

- 2026-12-26: **C4 package 2: first L4 preflight boundary crash fixed locally.** Verified 22 cache outputs in the user log; device assertion in target lookup before investigations. C4 now checks eligibility before gathering F4 targets, and protects downstream calendar and probe indexing. 22 tests passed, 2 skipped; new package `5f0c758e...`, C4 code `36ce623c685b2b22`. C3/C3B hashes and notebook unchanged. Retry only on a fresh L4 runtime after replacing the ZIP. The failed run produced no C4 scientific result; GPU execution of this repair has not yet been verified.

- 2026-12-26: **ChatGPT accepted the UM-C4 implementation with three corrections, now applied.**
  - **Corrections:** retrospective evidence classed and capped; non-C2 uncertainty labelled exploratory; budget gates based on calibrated measured estimates.
  - **Code and package:** C4 code hash 34245724c7c9721a; package e5620909….
  - **Tests:** 18/18 targeted tests from the clean ZIP.
  - **Status:** not run on the L4, and C5 is prohibited until the actual C4 results are reviewed.

- 2026-12-26: **UM-C4 implemented and tested, not run.**
  - **Code:** `src/diagnostics/`, code hash 1413f1d791ae98b1. It implements the residual-intelligence investigations A–H, a resumable runner with a budget gate (≤ 7 CU, 12 min reserve) and the Architecture Discovery Register/report.
  - **C3 and C3B code unchanged:** hashes 28ed78a8cd35b7d2 and 61b29299a4ca0988.
  - **Local C3 audit:** 84 done jobs (B01–B06, B09 × 4 folds × 3 tasks) and B08 departures F1 started, never completed; consistent C3 code hash. The OOF arrays are on Drive only.
  - **C3B:** no artifacts locally; the C4 preflight verifies the claim of F1, flow tasks, 3-epoch cap, 6 graph jobs and 2 controls.
  - **Tests:** 15/15 from the clean ZIP, including an end-to-end run on a 16-station real-cache fixture.
  - **Package:** `outputs/UM-C4_upload/`.
  - No GPU used, no C4 result, CUDA not verified.
  - **Next:** Amine runs MODE="default" on the L4; then ChatGPT reviews. C5 not started.

- 2026-12-25: **UM-C3B implemented, not run.** B13 STGCN, B14 Graph WaveNet and B15 AGCRN are in `src/stgnn/`, with the C3 code unchanged (C3 code hash 28ed78a8cd35b7d2), plus the B09NR no-refit control from the C3 B09 inner checkpoints. Local CPU tests and a real-data smoke check (16-station copy of the real cache, all 40,896 time steps) passed. Package `outputs/UM-C3B_upload/` with a profile-default notebook. No GPU used and no C3B result. The full C3 run state (B09 12/12, B01–B05 F4, B07, B08 interrupted) is not verifiable from this PC: profiling audits it read-only on Drive. Budget: ≤ 20 CU for C3B (balance 75.49), profiling ≤ 30 min / 1.5 CU. Next: after the C3 session ends, Amine runs MODE="profile"; diagnostic training only after approval.

- 2026-12-25: C3 package 3 L4 pilot completed on all 1,200 stations; report retrieved from Drive at `results/UM-C3/PILOT_REPORT.md`. Zero reported failed checks, XGBoost CUDA confirmed; real GRU F4 epoch 140.3 s. Amine chose to defer B10/B11 for compute cost. Full mode started for 132 seed-0 jobs across B01–B09, B12, B12N with 16 GPU-hour cap (including pilot), 8-hour session cap and float32 OOF. Logs show B01 F1/F2 departures completed; no claim of full completion. Official validation and test stay locked. Drive output: `MyDrive/UM-C1-001/UM-C3/`.

- 2026-12-25: package 2 failed on its first Colab run (IndexError 29184: `Populations` used the cache length while C3 data are truncated; fold F4 ends at the boundary). The bug was reproduced on the real cache and fixed in UM-C3-package-3, with boundary checks and regression tests. Real-data end-to-end run from the clean ZIP: pilot, 84 non-neural jobs on all folds, 72 neural boundary smoke tests, report. Next: Amine runs the pilot on the L4 with package 3.

- 2026-12-25: ChatGPT conditionally approved the UM-C3 implementation (no full training authorised). Package UM-C3-package-2 implements the requirements: float32 OOF storage, float16 audit (float16 shifts deterministic status log loss by 1.09%, so it is not acceptable for status probabilities), numerical guards, convergence/stop-reason records, effective sample counts, L4 accumulation and XGBoost CUDA checks, bootstrap block counts, and an extended pilot report. Locally: 23/23 C3 tests; 13/13 contract checks on real data. Still no L4 run and no C3 result. Next: Amine runs the updated pilot.

- 2026-12-24: UM-C3 baseline portfolio implemented (B01-B12 + B12N control) and locally tested (16/16 C3 tests; synthetic 156-job pilot/full/report rehearsal incl. kill/resume; 120-station real-data subset). Not yet run on the L4; no C3 result. Delivery `outputs/UM-C3_upload/`; evidence `evidence/UM-C3.md`. Next: Amine runs MODE="pilot", records CU balance/rate, approves the GPU-hour cap; ChatGPT reviews.

- C0 closed; C1 exploratory campaign complete; C2 A/B/D/E/P all executed successfully after the P correction. Original failed P archive retained. See `evidence/UM-C2-P-review.md` for the verified corrected execution.
- C3 baseline portfolio proposed, not yet trained. Official validation confirmation and final test scores remain locked. Training loss and compute-budget decisions pending Amine's approval.
- Complete C1 and C2 archives and executed notebook were recovered locally; see `results/README.md`. Older status entries below describe previous checkpoints and are retained for provenance.

- Project: When a Station Dies — Reliability-Aware Multi-Graph Spatio-Temporal Learning for Urban Bike-Sharing Networks.
- User decisions: 1,200 stations; Colab Pro+; 100 compute units total available for the project (owner-reported starting balance); L4-only GPU training; no existing GitHub repository.
- Dataset archive: `urban_mobility_1200.zip` (v1.0), 40,896 15-minute steps and 49,075,200 potential station-time cells. Set `URBAN_MOBILITY_DATA_ROOT` to the local dataset directory; keep machine-specific raw-data paths outside Git.
- Tasks: arrivals and departures in the 15-minute bin ending at t+h, empty/normal/full operational status at t+h. Horizons: 15, 30, 60, 180 minutes. Unknown/nonoperational labels excluded using valid masks.
- Central research question: can a reliability-aware spatio-temporal model improve forecasts during station disruptions and generalize to unseen outages? Redistribution is a hypothesis, not causal evidence.
- Architecture: open; graph, temporal, multi-task and reliability modules require empirical justification.
- C2 status (2026-12-24): validation strategy implemented in `src/validation/` (folds F1-F4, fold-local preprocessing incl. raw-trip fold OD, adversarial audit, paired block/event/spatial bootstrap, keyed prediction store, strata, corruption protocols) and three C5 programs registered (`tasks/UM-C2.md`); local tests 34 pass; package `4a3a27847ebfa22e` awaiting L4 execution; 0 units used by C2 so far. C1 executed on L4 (33 findings: 17 candidate / 4 inconclusive / 12 rejected; ChatGPT preliminary review accepted as exploratory).
- C1 status (2026-12-24): UM-C1 campaign A-G implemented as `src/research/` + master notebook `Urban_Mobility_Research.ipynb`; package `outputs/UM-C1_upload/c1_package.zip`; pre-registered in `tasks/UM-C1.md`; local CPU code tests only; awaiting Amine's browser execution on the L4 (<= 10 units, ~3.5 h). No C1 result yet. UM-C1-001 CLI pilot superseded (browser pilot results not available locally).
- Current stage: C1 (deep model-independent investigation), opened 2026-12-24 after ChatGPT verified UM-C0-003 (15 artifact hashes, 17/17 tests rerun) and Amine approved C0 exit under the conditions in DECISIONS.md. First task: UM-C1-001 L4 environment and data-loading pilot (cap 2 compute units). Revised roadmap: C1 model-independent investigation, C2 advanced validation strategy, C3 baseline portfolio, C4 model-dependent investigation, C5 architecture discovery, C6 scientific confirmation, C7 application and report. From C1 every experiment runs on Colab L4. Previously: C0 closed. UM-C0-003 (Claude) completed 2026-12-24 and awaits ChatGPT review and Amine's C0-exit approval: leakage-safe lazy loader, 8 fixed evaluation populations, pre-registered metrics and paired rule, 17/17 tests, CPU smoke test passed, critic conditions addressed, 0 GPU units. UM-C0-002 (Claude) completed 2026-12-24 and awaits ChatGPT review: flows/OD reproduce exactly from raw trips, selection rule reconstructed exactly from training-only inputs, status timing verified, feature availability table written, proposals D1–D5 recorded; local CPU only, no GPU units used. Earlier: D0 provenance and forecasting-loader review. UM-D0-001 passed 31/31 internal package checks on 2026-12-24; all 41 manifest payload hashes and sizes matched. This confirms package integrity, not raw-data provenance. No model performance established.
- Local Python environment: `.venv` (Python 3.12.6; requirements.txt). C0 figures: report/figures/c0 (src/viz/c0_figures.py).
- Local Git initialization was attempted but the workspace denied creation of `.git`; project files are present and publication remains pending.
- Professor requirements: AGENTS.md is mandatory; final delivery includes report, reproducible code, trained weights or reproducible training, and a functioning application.
- Workflow: Research Lab V2.5.2, lightweight human-triggered mode, upstream lab revision 82d145b (observed 2026-12-24). C0 active, with Claude assigned UM-C0-002 and ChatGPT responsible for independent review and evaluation-contract work. C0 used no GPU. From C1 all experiments run on Colab L4. Colab CLI is installed locally; verify authentication, actual balance and runtime usage rate before GPU training. Use only L4 for GPU runs; log compute units and keep enough budget for final confirmation.
- Presentation: teacher values figures; produce clear, reproducible visual evidence throughout the work. Colab should be concise: minimal unnecessary Markdown, inline comments and printed noise; substantive documentation stays in the repository and final report.
- Colab CLI verified by Claude 2026-12-24: version 0.8.1, balance 100.00 compute units, rate 0.00/hr, 0 active assignments (authentication works).
- Colab CLI 0.8.1 installation detected. In the ChatGPT workspace, `colab version` exited 1 because writing the CLI log under the user's home directory was denied. Claude should verify `colab version` and `colab usage` in its own permitted terminal before training; authentication, balance and runtime access are not yet independently verified.
- All 13 Research Lab Claude skills and the selective research critic were copied into the project and checked by SHA-256 against the upstream local files; the workflow reference documents are present in `docs/`.
