# UM-C3 — Baseline portfolio: implementation evidence (2026-12-24)

**Status:** all 12 baselines (plus the B12N non-spatial control) are implemented and locally tested. **No C3 result exists yet.** Nothing has run on the L4: the pilot and full training await Amine's execution and approval. Every number below comes from local CPU code tests, on synthetic data or a 120-station real-data subset, and none is a scientific result.
**Git:** no repository, so artifacts are identified by hash.
- C3 code hash: `0674f28cfc46724f`.
- `c3_package.zip` (`UM-C3-package-1`, 62 files, 4.93 MB), SHA-256 `dd0c74f36289d49566de833f297c0cc17f2981f62c328841ac3801b713a02630`.
- `UM-C3_Baselines.ipynb`, SHA-256 `d2cb8005116bfc1a06f34957269a2a7fe49b48a4e92a7c27de5a89dc98f568d2`.
- The package passes 16/16 C3 tests from a clean extraction.

## What was built
- **Code.**
  - `src/baselines/`: config, data, naive, glm, trees, nets, train, evaluate, store, checks, runner, report.
  - Tests in `tests/test_baselines.py`. Frozen settings in `experiments/UM-C3/run_config.md`.
- **Device data.** Only rows [0, 29184) are loaded. The base device contract carries NaN statistics, so every use must go through a fold- or inner-local view (fail closed).
- **Models.** Two flow models and one status model per baseline, each with direct four-horizon outputs and no shared parameters across tasks. Only B12 passes messages between stations (static kNN distance graph, no OD).
- **Early stopping.** Inner early stopping on the purged 14-day holdout, with fold-inner preprocessing fitted on [0, E−1344). The model is then refit on [0, E) with fresh fold preprocessing at the selected epoch or round count. B01–B06 are fitted once on the full fold, without artificial early stopping.
- **Losses.**
  - Counts: masked Poisson NLL with softplus + 1e-6, computed in float32.
  - Status: unweighted masked cross-entropy.
  - Normalisation: per horizon by the valid cells of the 16-origin effective batch, so gradients don't depend on the micro-batch size (tested); then averaged over horizons that have valid cells.
  - No class weights, sampling, focal loss or MSE.
- **Evaluation.** Registered C0 metrics on all 8 C0 populations plus transition / no-transition slices:
  - flows: MAE, RMSE, WAPE, station-macro nMAE with fold-train denominators, Poisson deviance;
  - status: macro-F1, per-class P/R/F1, balanced accuracy, exact AP for empty/full, log loss, Brier, one-vs-rest ECE.
  - Diagnostic strata cover activity quintile, difficulty, hour block, day type, freshness, condition, closure phase and distance ring.
  - Per-station and per-community sufficient statistics are saved, as are per-day sufficient statistics for the paired bootstraps.
- **Coverage gate.** Each job asserts that its target mask equals the C0 `full` population (fail closed).
- **Comparisons.** Predeclared pairs in `config.COMPARISONS`, using the UM-C2 rule:
  - 7-day flow / 3-day status blocks, 1,000 draws, seed 0;
  - ≥ 1% gain, CI excluding 0, MAE and RMSE agreeing;
  - same direction in ≥ 3/4 folds;
  - Holm correction over the four horizons.
  - Inconclusive and mixed outcomes are reported, never read as equivalence.
- **Storage.**
  - Full keyed out-of-fold predictions: `predictions/<model>/<fold>_<task>_s<seed>.npz`, float16.
  - Labels and packed population masks: `targets/<fold>_<task>.npz`.
  - SHA-256 manifest, and a loader `store.load_oof` for C4.
- **Runner.**
  - Per-job resume key = config + code + data + split + task/fold/seed. Neural jobs resume at epoch granularity.
  - Out-of-memory errors are isolated per job: the run retries at half the micro-batch with the effective batch unchanged.
  - A ledger records GPU seconds, and an approved GPU-hour cap is enforced before and during jobs.
  - Failed and stopped jobs are preserved.
- **Pilot mode.** Preflight (L4, VRAM, Drive space, cache verification, hashes) and 11 contract checks on the real training path for a real-data subset, plus a CPU/GPU parity check on the L4. Then:
  - B01–B05 on F4;
  - real-loss timing for every neural model and task;
  - one genuine full-origin epoch (B09 departures, F4) with holdout loss and checkpoint save/load;
  - GLM pass timing, and XGBoost matrix-build and per-round timing;
  - a measured per-job cost model for the full portfolio (upper bound and labelled typical scenario; units only if the L4 rate is entered).
- **Report.** Consolidated tables, coverage reconciliation, costs, failures, 9 figures, `dashboard.md`, an auto-generated `C3_HANDOFF.md` and `UM-C3_review.zip`. The review archive excludes the large out-of-fold predictions and checkpoints, which stay on Drive with checksums.

## Local verification (code tests only)
- `tests/test_baselines.py`: 16/16 passed. Coverage:
  - the contract checks;
  - a **planted leak** in the feature path, which the checks catch;
  - negative-index wrap protection;
  - loss micro-batch invariance and the zero-valid case;
  - naive indexing and fallbacks;
  - profile fallback;
  - GLM monotone objective;
  - node independence (B08–B11, B12N) versus graph messages (B12), with B12 and B12N parameter-identical;
  - coverage gate, exact AP against the reference implementation with ties, and the storage round-trip;
  - resume equivalence and micro-batch equivalence of training;
  - budget stop with persisted progress;
  - Holm correction and bootstrap behaviour;
  - registry completeness.
- Whole suite: 73 passed, 1 skipped, 2 failed.
  - The 2 failures are local `MemoryError`s in older real-data tests. `test_fold_od_provenance` passes when run alone. `test_gpu_loader::test_real_equivalence_cpu_device` needs more free RAM than this machine has.
- **Synthetic end-to-end rehearsal** (CPU, 8 stations): pilot → full (156 jobs: 13 IDs × 3 tasks × 4 folds) → report.
  - All 156 jobs were completed.
  - The first attempt hit local RAM exhaustion: 15 jobs failed, and the run was killed mid-job. Resume skipped the 81 completed jobs, retried the failed ones, and continued interrupted jobs from their epoch checkpoints.
  - Coverage was identical across models in 12/12 fold-task groups.
  - Learned-versus-learned comparisons were inconclusive on i.i.d. data. This is one realisation and a smoke test of the decision pipeline, not evidence of error-rate control.
- **Real-data subset** (120 stations, F1, CPU): contract checks 11/11.
  - B01–B06 ran end to end with real populations, strata and the coverage gate.
  - Persistence degrades with horizon while the seasonal predictors stay flat, as expected.
  - Evaluation took about 1.5–5 s per job, so roughly 15–50 s at 1,200 stations.
  - The neural path ran end to end on real data with 1 epoch: B12 status (real distance graph) and B09 departures, covering inner phase, holdout, refit, prediction, evaluation and storage. B09's first attempt failed with local RAM exhaustion; the resume path retried it successfully and skipped the completed B12.

## Implementation choices (proposed; for review)
1. **Flow-availability channel.** Implemented as the C2-proposed contract extension (decision 4): an input channel equal to flow time-validity on clean data, with optional station masks for C6 robustness. Tested.
2. **B06/B07 seasonal features.** These use *causal anchors* (target slot 1 day earlier, 1 week earlier, and the mean over 1–4 weeks) instead of the fitted B05 profile. A fitted profile would leak each training row's own target into its feature (in-sample target encoding).
3. **B12N control.** A parameter-identical non-spatial control was added, as required by tasks/UM-C3.md ("parameter/compute-aware non-spatial control"). It counts within the ≤ 8-trial family budget.
4. **Fixed a-priori hyperparameters**, with no tuning:
   - neural: hidden 64 (MLP 256), lr 1e-3, max 8 epochs, patience 2;
   - XGBoost: depth 8, lr 0.1, ≤ 1,000 rounds;
   - GLM: ridge 1e-4·n.
5. **B11's representation differs.** It uses a native one-week window, while B08–B10 and B12 use 24 h. This is documented as a native-representation difference, not matched inputs.
6. **Out-of-fold predictions are stored in float16** (relative error ≤ 4.9e-4). Metrics are computed in float32 before storage.
7. **Pilot naive jobs are real jobs.** The pilot executes B01–B05 on F4 as real, deterministic jobs; full mode reuses them.

## Open items before full training (Amine)
- Run `MODE="pilot"` once on the L4 and record the compute-unit balance and the L4 rate.
- Review `pilot/cost_summary.csv` and approve `BUDGET_GPU_HOURS`, plus the order or subset of models if the cap does not cover the whole portfolio.
- Make sure there is about 5 GB of free Drive space for the out-of-fold archive (the preflight prints an estimate).
- GPU-only paths are untested until the pilot: CUDA XGBoost with cupy, fp16, autotune and CPU/GPU parity. The pilot fails closed if any of them breaks.

---

## Revision 2 (2026-12-25): response to ChatGPT's conditional approval (package UM-C3-package-2)

**Status:** still no L4 run and no C3 result. No full training, C4 or C5. The point-by-point response is in `evidence/UM-C3-handoff.md`, and the decisions are recorded in `DECISIONS.md`. Earlier evidence above is kept unchanged; package 1 is superseded.

**Artifacts** (no Git repository, so hashes identify them):
- C3 code hash: `d925ca2968c49e23`.
- `c3_package.zip` (UM-C3-package-2, 64 files, 4.98 MB), SHA-256 `ea104060878204416533bb76b074763e89d7251978d01da43dc5f3567e7662ff`.
- `UM-C3_Baselines.ipynb`, SHA-256 `a88313e149d3d0219f94bfe6cf17f6d135dc74f5325fe20c16832cd266e5a2a1`.

**Changes:**
- New modules:
  - `monitor.py`: resource sampler and numerical guards.
  - `quant.py`: float16 audit.
- Training:
  - `train.accumulate` is the single accumulation path, shared by training and the L4 check.
  - The float32 loss is asserted.
  - Each epoch records AMP-skipped steps and gradient-norm diagnostics.
- Checks:
  - 6b: availability is invariant to future target validity.
  - 6c: seasonal-anchor offsets and the anchor guard.
  - Total: 13 checks.
- Per-job records:
  - prediction guards;
  - sample counts;
  - convergence and stop reason;
  - float16 audit;
  - XGBoost booster device verification.
- Pilot:
  - accumulation equivalence on the L4;
  - XGBoost CUDA and full-scale memory;
  - float16 audit;
  - measured storage;
  - cost of all 156 jobs and of 3-seed confirmation;
  - `PILOT_REPORT.md`.
- Reports:
  - `convergence.csv`, `effective_samples.csv`, `bootstrap_blocks.csv`, `numerical_warnings.csv`;
  - `quant_*_full.csv`, `trainable_params.csv`;
  - figure c3_10.
- Default out-of-fold storage: **compressed float32**.

**Local verification (code tests only, not results):**
- Test suites: C3 23/23 (also from a clean package extraction), C2 28/28, C1 6/6 (1 skipped), C0 contract 17/17.
- Synthetic rehearsal (8 stations, CPU):
  - pilot and full: 156/156 jobs, 0 failed;
  - report with 10 figures;
  - accumulation: float32 relative gradient difference ≤ 1.3e-7 across micro-batches {1, 4, 16} for B09, B12 and B11 on all tasks.
- Synthetic convergence (2-epoch cap, rehearsal only): neural jobs either reached the cap still improving (48) or exhausted patience at the cap (24); GLM converged in 48/48 fits; XGBoost early-stopped in 48/48.
- Synthetic effective samples: 624 rows; evaluation cells identical across models; 96/96 GLM/XGBoost row counts match the target cells.
- B12 and B12N trainable parameters are identical per task (41,540 flows; 42,572 status at the synthetic size).
- Real 120-station subset (F1, CPU): 13/13 contract checks. B01, B02 and B06 give the same metrics as package 1, so the contract and model behaviour are unchanged. B06 row counts equal the refit target cells for all horizons. No numerical warnings. Host RSS peaked at about 1.6 GB.
- One defect found and fixed: the first prediction guard rejected zero point forecasts from B01/B02 (17 synthetic pilot jobs failed closed). The rule now requires rates > 0 only for Poisson-rate heads (GLM, XGBoost, neural) and ≥ 0 for naive point forecasts.

**Float16 finding (real subset and synthetic; not a model result):**
- Float16 storage changes the **status log loss of deterministic one-hot baselines by 1.09%** (B01, B02 status on the real subset; B02–B04 in the synthetic run). The probability floor 1e-7 is not representable in float16 (it becomes about 1.19e-7), so every confidently wrong cell moves. 1.09% exceeds the 1% minimum meaningful difference.
- For the probabilistic GLM and the flow models, metric differences are ≤ 1e-4 relative.
- In the synthetic full audit, float16 flipped 2 of 80 model rankings (adjacent near-ties in RMSE), while every paired-comparison decision was unchanged (maximum CI shift 5.7e-5).
- Implication: float16 is **not** acceptable for status probabilities as stored. Predictions stay in compressed float32, for which the synthetic data measured about twice the storage of float16. The L4 pilot measures the real ratio and total.

---

## Revision 3 (2026-12-25): package UM-C3-package-3, fix for the first Colab failure

**Failure:** on the first real Colab run of package 2, `IndexError: index 29184 is out of bounds for axis 0 with size 29184`.

**Root cause (reproduced exactly on the real cache):**
- `src/contract/populations.py` `Populations.__init__` set `T = oos_days × 96 = 40896` from the cache. The C3 Runner passes data truncated to the development rows (`T = 29184`).
- `masks()` clamps target indices with `np.minimum(t + h, self.T - 1)`, which is therefore 40895, not 29183.
- Fold F4's outer month is [26208, 29184), and its targets t+h (status) or t+h−1 (flows) reach 29195. Reading `d.status_class[29184]` (line 123) or `d.flow_time_valid[29184]` (line 131) raises the IndexError.
- Call chain: `EvalContext.__init__` (evaluate.py:44) ← `Runner.eval_ctx`. In the pilot, all F4 naive jobs failed this way and were recorded as failed jobs. The uncaught raise came later, at `_quant_pilot → eval_ctx("F4")`, after the GPU profiling steps.
- Folds F1–F3 were unaffected. Synthetic tests and earlier real-data checks missed it: they used `Populations.from_arrays`, which already uses `min(T, data.T)`, synthetic folds that never end at the array end, and real-data checks on F1 only.

**Fix (no scientific change):**
- `Populations.__init__` uses `T = min(cache length, data.T)` and asserts matching station counts, the same rule as `from_arrays`. Cells at or beyond a window end are excluded by `inside` in any case, so no eligible cell changes. A regression test checks that the truncated and full populations are identical for every population and task.
- C0/C1/C2 call sites pass full-length data, where `min` is a no-op. Their test suites pass: contract 17, validation 28, research 6 + 1 skipped.

**Prevention:**
- The Runner refuses a population whose time or station axis differs from the loaded data.
- New fail-fast `Runner.boundary_checks()` runs after the contract checks and before any training. For every fold × task × window (inner, holdout, refit, eval) × horizon, it compares the training-path target masks at the first and last origins with an independent computation from the raw arrays. It checks that the eval mask equals the C0 `full` population over the whole outer month and that no eligible origin lies beyond its horizon bound. Results go to `preflight/boundary_checks.csv`.
- The pilot stops (before any GPU profiling) if any naive F4 job fails.
- `runner.main` is split into the Colab-only part (L4 gate, Drive cache) and `execute()`, so local verification runs the notebook's exact code.

**Modified files:**
- `src/contract/populations.py`
- `src/baselines/runner.py`
- `tests/test_baselines.py` (3 regression tests)
- `experiments/UM-C3/build_package.py` (version)
- Upload folder: `c3_package.zip` and `SHA256SUMS.txt`. The notebook is unchanged (same SHA-256).

**Artifacts:**
- `c3_package.zip`: UM-C3-package-3, 64 files, 5.00 MB, code hash `28ed78a8cd35b7d2`, SHA-256 `21358770a0411db04f6f4a4823085ecad9808d0a1075ce5d91e3bc44e495f392`.
- Notebook: SHA-256 `a88313e149d3d0219f94bfe6cf17f6d135dc74f5325fe20c16832cd266e5a2a1`.

**Regression tests:**
- With the fix removed, the new test fails with `IndexError: index 2112 is out of bounds for axis 0 with size 2112`, the same error at test scale.
- With the fix: C3 26/26, also passing from the clean ZIP extraction.

**Real-data end-to-end verification (CPU, code from the clean ZIP extraction, real cache subset of 16 stations with all 40,896 time rows):**
- Run through `runner.execute`.
- **Reproduction before the fix:** `Runner(...).eval_ctx` failed for F4 × {departures, arrivals, status}, with F1–F3 ok, and the unfixed pilot's six naive F4 jobs failed with the exact message.
- **Pilot mode:**
  - preflight;
  - 13/13 contract checks;
  - 192/192 boundary rows (4 folds × 3 tasks × 4 windows × 4 horizons);
  - 15 naive F4 jobs;
  - real-loss timing of all 6 neural models × 3 tasks;
  - one full F4 inner epoch of B09 (24,864 origins);
  - GLM timing, and XGBoost timing on CPU;
  - accumulation equivalence (float32 relative gradient difference ≤ 2e-7);
  - float16 audit, cost, storage, `PILOT_REPORT.md` and the archive.
- **Full mode:** B01–B07 on all 4 folds × 3 tasks × 4 horizons, 84/84 jobs, 0 failed. One complete real neural job was also finished: B09 departures on F4, 1 epoch.
- **Neural smoke** (by instruction, no full CPU epochs): B08–B12 and B12N × 3 tasks × 4 folds, 72/72 ok:
  - 4 optimizer steps on the last origins before the inner and refit ends, with finite losses and gradients;
  - inference on the last 8 origins of every outer month (F4 ending at 29184), with masks equal to the C0 `full` population and no invalid predictions.
- **Report mode** (85 jobs): 17 tables, 10 figures, `C3_HANDOFF.md`, 10 MB review archive. Coverage identical in 12/12 fold-task groups. 340 effective-sample rows, evaluation cells identical across models, 0 tabular row mismatches.
- The full CPU chain was stopped at Amine's instruction. Completed artifacts are kept in the session scratchpad (`e2e_zip/`).

**Not verifiable locally (GPU-only):**
- CUDA device arrays, fp16 autocast with GradScaler, and micro-batch autotuning against 80% VRAM;
- the CPU/GPU parity check;
- XGBoost on CUDA with cupy, device-memory sampling, and the full 1,200-station memory footprint;
- the L4 gate and Drive setup (`require_l4`, `setup.prepare`);
- real L4 timings and costs. All local timings are CPU and 16-station figures, not estimates.
- B07 ran locally only through an explicit CPU XGBoost substitution in the verification driver. Production refuses CPU XGBoost.
