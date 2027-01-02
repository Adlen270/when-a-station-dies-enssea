# Next research tasks - 27 December 2026

## CURRENT TASK - final submission

Research C0-C7 and UM-POST GPU experiments are closed. Do not reopen the official test, train again or execute historical instructions. CPU POST-07/08 not executed and are not required for the reported conclusions.

1. Preserve the verified local backups and compact Git evidence. Review [project guide](docs/PROJECT_GUIDE.md) and [submission checklist](report/submission_checklist.md).
2. App: done 2026-12-28 (`Open dashboard.cmd`, `evidence/APP-REDESIGN-01.md`, screenshots in `report/figures/app/`). Section 8 of the report describes it; the former text is in `report/section_8_application.md`.
3. Complete member contributions, final references and report review; confirm licence and artifact sharing permissions.
4. Check reproducibility with CPU tests and repository audit. Do not upload raw data, large prediction arrays, or credentials.
5. Review branch `docs/soutenance-enssea` (`evidence/UM-DEFENCE-REPO-01.md`), then decide on its publication and merge into `main`.

---

## HISTORICAL RECORD (completed or superseded — do not execute)

**[HISTORICAL — superseded] (2026-12-27): L4 preflight passed but its schedule was unsuitable (cold graph timing).** Run `notebooks/UM-FINAL_correction_1_cell.py` as one cell in the existing runtime (set `UNITS_NOW`), review `preflight/PREFLIGHT_CORRECTION_1.md`, then set `STAGE_CU` to the amended caps before `MODE="campaign"`.

**[HISTORICAL — superseded] (2026-12-27): UM-FINAL package 2 (review corrections) ready — awaiting Amine's approval / ChatGPT check of the corrections.**
1. Optional: ChatGPT checks `evidence/UM-FINAL-corrections.md` against the review. Package `outputs/UM-FINAL_upload/` (ZIP `8518b604169a042b…`, notebook `d7f73a27100f4f4b…`).
2. Upload ZIP + notebook to `MyDrive/UM-FINAL/` (replacing package 1); `UNITS_BEFORE` from `colab usage` is now mandatory for campaign/final_test.
3. L4: `MODE="preflight"` (with `UNITS_BEFORE`), review `preflight/PREFLIGHT_REPORT.md` + `schedule_summary.csv`.
4. `MODE="campaign"`, `APPROVED_CAMPAIGN=True` → stops at the test gate; review `c7/SELECTION_REPORT.md`.
5. `MODE="final_test"` only with Amine's approval and the printed selection-manifest hash. Then `MODE="report"`.

**[HISTORICAL — superseded] (2026-12-27): C5 training completed, final archive verified locally.** Record actual remaining CU and release the L4. Review C5 findings and approve a budget-gated C5G (matched graph necessity investigation) and C5R (alternative temporal representations), followed by C6 and C7. Do not rerun completed C5 jobs or open official validation/test prematurely. See `evidence/UM-C5-completed-run-review.md`. Earlier checkpoints below are retained for provenance.

**[HISTORICAL — superseded] (2026-12-26): UM-C5 full training — awaiting the final review.**
1. ChatGPT reviews package v3 (`6a8915cb…`) and `evidence/UM-C5.md`.
2. If approved: upload the ZIP to `MyDrive/UM-C5/`, keeping `profile/` and `ledger.json`.
3. Set APPROVED_FULL=True on the L4 and *Run all*. Rerun *Run all* after any disconnect.
4. Record `colab usage` before and after.
5. Send `UM-C5_review.zip`.

**[HISTORICAL — superseded] UM-C5 profile complete.** Before full mode, confirm CU balance and approve reduced capacity/four-epoch budget schedule (or revised budget); apply outstanding review safeguards and recalculate costs from saved timings. Do not restart profile unnecessarily. All four folds, all three tasks, seed 0 remain required; no official validation/test. See evidence/UM-C5-independent-profile-review.md.


**[HISTORICAL — superseded] (2026-12-26): UM-C5 profile on the L4.**
1. Upload `outputs/UM-C5_upload/UM-C5_package.zip` (SHA-256 `bbd0b47a…` (v2, review corrections)) to `MyDrive/UM-C5/`.
2. Run `UM-C5_Architectures.ipynb` on the L4 with MODE="profile" and APPROVED_FULL=False. It takes ≤ 30 min of profiling plus about 10 min of setup.
3. Record `colab usage` before and after, then release the runtime.
4. Send `MyDrive/UM-C5/UM-C5_review.zip` to ChatGPT.
5. Approve the capacity (standard or reduced), BUDGET_GPU_HOURS and the 36-job schedule before MODE="full". No controls, C6 or validation/test.

**[HISTORICAL — superseded] (approved architecture families, 2026-12-26):** Amine approved SeasonGRU, MS-ID Mixer and RASP-Net across F1–F4, seed 0. Claude implements the three families and necessary controls using `tasks/UM-C5-architecture-proposal.md`, runs focused clean-extract tests, and prepares an L4 profile-only notebook. Review real four-fold cost projection and approve a feasible fixed schedule before training. Do not repeat C4 investigations, do not select on F1, and keep official validation/test locked. Correct C4-G4 Brier interpretation in future reports. Preserve earlier checkpoint records below.

**[HISTORICAL — superseded]** C4.7 completed and reviewed. Approve small fixed C5 candidate portfolio and four-fold ablations; preserve official validation/test. See `evidence/UM-C47-independent-review.md`. No further screening audit rerun needed. Synchronize remaining C4–C4.7 artifacts.


**[HISTORICAL — superseded] (2026-12-26):** UM-C4.7 implemented and tested; awaiting the L4 run. Steps:
1. Upload `outputs/UM-C47_upload/UM-C47_package.zip` (SHA-256 `18009705…`) to `MyDrive/UM-C47/`.
2. Open `UM-C47_Screening_Reliability.ipynb` on the L4, with one runtime and a 2.0 CU cap.
3. Set `UNITS_BEFORE`, then *Run all*.
4. Set `UNITS_AFTER`, then release the runtime.
5. Send `MyDrive/UM-C47/UM-C47_review.zip` to ChatGPT for independent review.

The C5 screening policy waits for that review and for Amine's decision. Until then, principal C5 comparisons and
ablations use all four folds.

**[HISTORICAL — superseded]** C4.6 completed, archive saved and independently reviewed. See `evidence/UM-C46-independent-review.md`. Approve a budgeted C5 temporal/seasonal architecture and matched controls; no C5 training until approval; keep official validation/test protected. Earlier run instructions below are historical.


### [HISTORICAL] Batch C4.6 — final targeted architecture discovery (implemented; awaiting L4)

- **Run (Amine, one L4 runtime, hard cap 3.0 CU including setup and report):**
  1. Upload `outputs/UM-C46_upload/UM-C46_package.zip` (SHA-256 `8707eec40b022fd4…`) to `MyDrive/UM-C46/`.
  2. Open `UM-C46_Architecture_Discovery.ipynb` on the L4 and set `UNITS_BEFORE` from `colab usage`.
  3. *Run all* with `MODE="default"`. This runs the preflight, then A → B → C; each investigation profiles its first
     unit and stops on its projection.
  4. Set `UNITS_AFTER` and run the last cell, then release the runtime.
  5. Send `MyDrive/UM-C46/UM-C46_review.zip`.
- **Then:** ChatGPT independently reviews `report/UM-C46_REPORT.md`, `report/finding_register.csv` and
  `report/evidence_to_architecture_matrix.csv`. Amine then approves the C5 architecture. **C5 is not started.**
- **C4.5:** executed and reviewed (see STATE). Its A was skipped for budget and is replaced by C46-A; it is not rerun.

### [HISTORICAL] Batch C4.5 — conditional predictive intelligence (implemented; awaiting review and L4)

- **Review:** ChatGPT approved the design; the package 2 corrections are applied (`tasks/UM-C45.md`). Ready for L4 execution.
- **Run (Amine, one L4 runtime, hard cap 3.5 CU including setup):**
  1. Upload `outputs/UM-C45_upload/UM-C45_package.zip` (package 2, SHA-256 `54d75b707eb909c8…`; replaces package 1) to `MyDrive/UM-C45/`.
  2. Open `UM-C45_Conditional_Intelligence.ipynb` on the L4 and set `UNITS_BEFORE` from `colab usage`.
  3. *Run all* with `MODE="default"`.
  4. Set `UNITS_AFTER` and run the last cell, then release the runtime.
  5. Send `MyDrive/UM-C45/UM-C45_review.zip`.
- **Then:** ChatGPT reviews `report/finding_register.csv` and `report/evidence_to_architecture_matrix.csv`; Amine
  decides the C5 component set. **C5 is not started.**

**[HISTORICAL — superseded] Priority (26 December):** C4 completed and independently reviewed. See [C4 review](results/UM-C4/INDEPENDENT_REVIEW.md). Obtain actual remaining CU balance, approve limited C5 schedule, then run matched temporal/seasonal/reliability/status candidates and optional graph control. Do not automatically rerun C3B or launch C5 before approval. Complete final confirmation, application, report and clean-machine reproducibility. Historical instructions below describe earlier checkpoints.

### [HISTORICAL] Batch C4 — residual intelligence and architecture discovery (implemented; awaiting L4)

- First attempt stopped at preflight (F4 masked horizon indexing). Use corrected package 2, SHA-256 prefix `5f0c758e19fd700d`; same notebook. Disconnect/delete the failed GPU runtime before reconnecting; record the actual current unit balance and preserve the original 7 CU total budget including the failed attempt.

- **UM-C4 (Amine, one L4 runtime, at most 7 CU, total budget about 154 min including setup):**
  1. Upload `outputs/UM-C4_upload/UM-C4_package.zip` to `MyDrive/UM-C4/`.
  2. Open `UM-C4_Residual_Intelligence.ipynb` on the L4 and set `UNITS_BEFORE` from `colab usage`.
  3. Run all with the default `MODE="default"`. The run is resumable and gated by the budget.
  4. Set `UNITS_AFTER` and run the last cell, then release the runtime.
  5. Send `MyDrive/UM-C4/UM-C4_review.zip`.
- **Check first:** `preflight/preflight.json` and `preflight/artifact_audit.csv`. They verify the C3B claim (6 graph jobs and 2 B09NR controls) and whether every checkpoint reproduces its stored predictions.
- **Then:**
  - ChatGPT independently reviews the actual register (`report/architecture_discovery_register.csv`) and the figures.
  - Amine and ChatGPT decide which C5 components to pursue.
  - **C5 is not started.**

### [HISTORICAL] Batch C3B — diagnostic spatio-temporal benchmark (implemented; awaiting L4 profiling)

- **UM-C3B-PROFILE (Amine, L4, ≤ 30 min / 1.5 CU), after the C3 session has ended:**
  1. Upload `outputs/UM-C3B_upload/UM-C3B_package.zip` to `MyDrive/UM-C3B/`.
  2. Open `UM-C3B_STGNN.ipynb` on the L4 and enter `UNITS_PER_HOUR` and `UNITS_BEFORE`.
  3. Run all with `MODE="profile"`.
  4. Send `MyDrive/UM-C3B/UM-C3B_review.zip`. It contains `profile/PROFILING_REPORT.md` and the read-only C3 ledger audit.
- **Decision (Amine):** schedule and CU cap for the 12 diagnostic jobs (or a reduced option from the report), and the `STGCN_PROP` / `GWN_PROP` backends. Then `MODE="diagnostic"` (resumable) and `MODE="report"`, followed by a ChatGPT review of `UM-C3B_HANDOFF.md`. C4 interpretation only after that.

### [HISTORICAL] Checkpoint — C3 full run in progress (2026-12-25)

- Package 3 pilot completed; `results/UM-C3/PILOT_REPORT.md` contains GPU evidence. Amine deferred B10 and B11, leaving 132 screening jobs, 16 GPU-hour cap. Preserve all completed outputs; do not restart. Once current session finishes, retrieve and verify C3 artifacts, synchronize repository and PC, review convergence and coverage, then proceed to C4 only after Amine's approval. No official validation/test access.

### [HISTORICAL] Batch C3 — baseline portfolio (implemented; awaiting L4 pilot)

- **2026-12-25:** use **UM-C3-package-3** (fixes the package-2 IndexError). Replace `MyDrive/UM-C3/c3_package.zip` and rerun `MODE="pilot"`. The notebook is unchanged. Earlier failed package-2 job folders are re-run automatically because job keys include the code hash.

- **2026-12-25:** conditional approval received; package **UM-C3-package-2** replaces package 1. Upload the new `c3_package.zip` (overwrite the old one in `MyDrive/UM-C3/`) and use the updated notebook. The pilot now also writes `pilot/PILOT_REPORT.md` (GPU, peak GPU and host RAM, throughput, all-156-job runtime, 3-seed cost, storage, failed checks, numerical warnings, float16 audit). Full training is **not** authorised until the pilot report has been reviewed.

- **UM-C3-PILOT (Amine, L4):** upload `outputs/UM-C3_upload/c3_package.zip` to `MyDrive/UM-C3/`, open `UM-C3_Baselines.ipynb` on the L4, enter compute-unit balance and rate, `MODE="pilot"`, Run all. Returns `MyDrive/UM-C3/UM-C3_review.zip` with contract checks, F4 naive results, real-loss timings and `pilot/cost_summary.csv`.
- **Review (ChatGPT):** implementation + pilot (`evidence/UM-C3.md`, `evidence/UM-C3-handoff.md`). **Decision (Amine):** approve `BUDGET_GPU_HOURS` and model order; then `MODE="full"` (resumable) and a final ChatGPT review of `C3_HANDOFF.md`. No C4/C5, no official validation/test.

### [HISTORICAL] Previous checkpoint — C2 execution complete, C3 proposed

- C2 A/B/D/E/P complete; 31/31 leakage checks and 36/36 corrected L4 profiler rows passed. Results and code preserved; see `evidence/UM-C2-P-review.md`.
- Before C3: approve full baseline proposal and loss contract; confirm remaining compute units and L4 rate; validate availability mask and inner-fold training isolation; profile one genuine training epoch. No access to final test outcomes.
- Prior plans below retained as historical records.

### [HISTORICAL] Batch C2 — validation strategy (prepared; awaiting L4 run by Amine, then ChatGPT review)

- **UM-C2-A/B/D/E/P (Claude, prepared):** replace `MyDrive/UM-C1-001/c1_package.zip` with `outputs/UM-C1_upload/c1_package.zip` (one code update; notebook and data unchanged), record the compute-unit balance, Run all. C1 is skipped (done); C2 writes `MyDrive/UM-C2/UM-C2_review.zip`. Then Claude completes `evidence/UM-C2/` and the ChatGPT handoff and stops. No C3 before review and approval; open decisions listed in `tasks/UM-C2.md`.
- **Registered for C5 (not run):** UM-MTL, UM-GRAPH, UM-REGIME.

### [HISTORICAL] Closed batch C1 — deep model-independent investigation (Colab L4 only)

- **UM-C1 A-G (Claude, prepared — awaiting L4 execution by Amine):** upload `outputs/UM-C1_upload/c1_package.zip` to `MyDrive/UM-C1-001/`; open `Urban_Mobility_Research.ipynb` on the existing L4 runtime; record the compute-unit balance; Run all (resumable); return `MyDrive/UM-C1/UM-C1_review.zip`. Then Claude writes the results into `evidence/UM-C1.md` and one ChatGPT handoff, and stops (no C2).
- **UM-C1-001 (superseded; was blocked — L4 allocation HTTP 503; see evidence/UM-C1-001.md):** L4 environment and data-loading pilot, cap 2 compute units. Open session, verify accelerator and balance, transfer and hash-verify the cache, GPU-side window construction compared with the validated CPU loader, sanitised targets, throughput / memory / utilisation / unit consumption, synthetic-loss model timing only. No scientific training; no test-set analysis. Stop after the handoff.

### [HISTORICAL] Closed batch C0 — foundations (exit approved 2026-12-24)

- **UM-C0-002 (Claude, completed, awaiting ChatGPT review):** `evidence/UM-C0-002.md`, `evidence/UM-C0-002/`, figures `report/figures/c0/`. Proposals D1–D5 in DECISIONS.md need review/approval; D1 (flow-target service mask) must be resolved in UM-C0-003 before C1. No GPU used.
- **UM-C0-003 (Claude, completed, awaiting ChatGPT review):** contract, loader, populations, metrics, uncertainty and tests in `src/contract/`, `tests/`; evidence `evidence/UM-C0-003.md`; figures fig12–fig16; review ZIP `outputs/UM-C0-003_review.zip`. After ChatGPT review and Amine's C0-exit approval: C1 reference baselines on CPU, then one L4 profiling pilot. No Colab usage before approval.
- **C0 exit:** Amine approves the jointly reviewed data and evaluation contract, remaining limitations, and feasible allocation of the 100-compute-unit L4-only budget before C1. No claim of C0 completion on package integrity alone.

### [HISTORICAL] Completed and downstream work

1. **UM-D0-001 — Package integrity and consistency (completed).** Question: is the supplied package internally consistent? Hypothesis: hashes, array shapes, UTC grid, station IDs, and label masks agree with the manifest. Required data: processed archive. Protocol: independent streaming hash verification and array/mask checks; compare against manifest and quality metadata. Control: declared manifest and independently derived counts. Metric: failed checks. Acceptance: all package checks pass; rejection: any unexplained failure. Budget: local CPU, no GPU. Artifact: `evidence/UM-D0-001.json`. Result: 31/31 passed; advance to preprocessing provenance and loader review.
2. **C1 — Deep model-independent investigation** (L4): data mechanisms, temporal/spatial dependence, disruption and reliability signals without fitted forecasting models.
3. **C2 — Advanced validation strategy:** refine and freeze validation folds, populations and uncertainty procedures for later stages.
4. **C3 — Baseline portfolio:** reproducible naive, seasonal, non-neural and per-station temporal references with keyed predictions.
5. **C4 — Model-dependent investigation:** residual and failure analysis of baselines.
6. **C5 — Architecture discovery:** matched tests of temporal, spatial, cross-task and reliability components; architecture only where evidence justifies it.
7. **C6 — Scientific confirmation:** frozen candidates confirmed once on the held-out test split; ablations and robustness.
8. **C7 — Application and report:** professor deliverables (report, application, weights, reproducibility).
