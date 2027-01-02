# UM-C3 handoff to ChatGPT — response to the conditional approval (package UM-C3-package-2)

**Status:** the updated L4 pilot is ready. **No full training has run, and none is launched by this package.** C4 and C5 are not started. Every number in this file comes from local CPU code tests (synthetic data or a 120-station real subset) and none is a model-performance result. The first real numbers will come from `pilot/PILOT_REPORT.md` after Amine runs `MODE="pilot"` on the L4.

The first handoff (implementation review, package 1) is kept as `evidence/UM-C3-handoff-1-implementation.md`.

## Point-by-point response

| # | Review requirement | Implementation | Verification |
|---|---|---|---|
| 1 | B12N approved; report actual trainable parameters | `nets.n_params` counts only `requires_grad` parameters. The count is recorded per job (`n_params`) and per pilot model×task. | Unit test: B12 and B12N have identical parameter counts (synthetic). `PILOT_REPORT.md` → "Trainable parameters B12 vs B12N", at real dimensions. |
| 2 | Causal seasonal features: explicit timestamp / origin assertions | `data.tab_source_offsets(h)` declares every source offset. `assert_tab_causal` checks flow offsets ≤ −1 and status offsets ≤ 0. Runtime assertions inside every anchor read check `k ≤ t−1` (flow) and `k ≤ t` (status). | New contract check 6c: offsets for every horizon, plus proof that the guard rejects a violating anchor (h = 97). Existing future-perturbation and planted-leak checks still pass. Test: `test_tab_anchor_guard_and_offsets`. |
| 3 | B11 seven-day window; record the confound; factorial reserved for C5 | Recorded in `DECISIONS.md` (2026-12-24 review entry) and in the auto-generated handoff limitations. | — |
| 4 | 8 epochs and patience 2 only as screening; record best epoch, stop reason, curves, cap-while-improving; no automatic extension | Each neural job records:<br>• `best_epoch`, `stop_reason` (early stop by patience / patience exhausted at cap / epoch cap / **epoch cap still improving**);<br>• the last-epoch relative holdout gain;<br>• curves.<br>XGBoost records rounds-cap-reached per horizon; the GLM records iteration cap versus convergence. Outputs: `tables/convergence.csv` and figure `c3_10_convergence`. Nothing extends training. | Synthetic rehearsal produces the table and figure. |
| 5 | Float16 audit before accepting float16 storage | **Default storage is now compressed float32.** `quant.py` measures:<br>• per job: MAE, RMSE, deviance, WAPE, macro-F1, log loss, Brier, argmax changes, and max rate/probability error per horizon;<br>• across models: rankings, residual correlations, and paired block-bootstrap comparisons (difference, CI, p, decision);<br>• storage: compressed float16 versus compressed float32 bytes.<br>It runs in the pilot (F4: naive jobs plus a B09 diagnostic trained for 40 updates) and in every report over all completed jobs and predeclared pairs. | Unit test and synthetic pilot. Decision on float16 for C4+: reviewer and Amine, after the L4 audit. |
| 6 | Availability channel: strictly causal, no future target availability | The channel reads only `m_flow_in`, the validity of input bins ≤ t−1. | New contract check 6b: flipping **only** the flow-validity of bins ≥ t leaves every neural (24 h and 7 d) and tabular input unchanged, while the target masks do change, which proves the perturbation reaches target availability. Test: `test_availability_ignores_future_target_validity`. |
| a | Poisson rate and loss reductions in float32 under AMP | `masked_loss` casts to float32 before softplus and asserts float32 NLL. Holdout loss and prediction transforms are also computed in float32. | `test_masked_loss_float32_under_half_inputs`. |
| b | NaN / Inf / invalid rates / probabilities | `monitor.check_predictions` before evaluation fails closed inside the evaluation population on:<br>• NaN or Inf;<br>• negative counts;<br>• non-positive Poisson rates for GLM, XGBoost and neural heads (naive point forecasts may legitimately be 0);<br>• probabilities outside [0, 1] or rows summing ≠ 1 ± 1e-3.<br>Outside the mask, these are counted. During training it records AMP-skipped steps, non-finite and clipped gradient norms per epoch. All warnings go to `done.json` and `logs/numerical_warnings.csv`, and are summarised in the pilot report and handoff. | `test_numerical_guards_fail_closed`. The synthetic rehearsal exposed and corrected an over-strict first rule that rejected B01/B02 zero forecasts. |
| c | Effective sample count per model, task, horizon, fold | `Runner.sample_counts` counts valid target cells per horizon for the inner / holdout / refit / evaluation windows. Every job stores the windows it used; evaluation cells are asserted equal to the fold count. GLM and XGBoost row counts are reconciled with target cells in `tables/effective_samples.csv`. | Synthetic rehearsal table (see `evidence/UM-C3.md`). |
| d | Micro-batching and accumulation preserve the masked reduction | Training uses one function, `train.accumulate`, with counts taken from the whole effective batch. | Unit test against a single pass: relative gradient difference < 1e-5 for micro-batches 1, 3 and 8. The **L4 pilot check** on real data covers B09, B12 and B11 on all tasks with micro-batches {1, autotuned, 16}:<br>• float32 relative gradient difference ≤ 1e-4 (fail closed);<br>• the fp16-versus-fp32 difference is reported. |
| e | XGBoost CUDA execution and full-scale memory | `trees.fit` records the booster's actual device from `save_config`, and full jobs fail if it isn't CUDA. The pilot builds the **full F4 inner and holdout QuantileDMatrix** (h = 1) and trains 40 rounds while sampling device-wide memory every 0.25 s (including non-PyTorch allocations). It reports the device-memory increment, a refit-scale estimate, host RSS and booster bytes per round. | Fails closed if the booster isn't on CUDA. |
| f | Effective temporal bootstrap block counts and limitations | `report.bootstrap_blocks` writes `tables/bootstrap_blocks.csv`, also shown in the handoff. | 123 pooled days ⇒ 18 seven-day flow blocks (last block 4 days) and 41 three-day status blocks. A single fold of 30–31 days gives only 5 flow blocks, so per-fold CIs are not used; fold-level estimates serve only the ≥ 3/4 rule. Non-overlapping blocks ignore dependence across block borders; cross-station dependence is preserved only because whole days are resampled. |
| g | The synthetic i.i.d. check is not proof of error-rate control | Wording changed in the evidence and the generated handoff: it is one realisation, a smoke test of the decision pipeline only. | — |
| h | C2 contract, losses, metrics preserved | Unchanged: folds, purge, Poisson NLL / CE, no weighting, metric definitions, decision rule. Storage precision and diagnostics are the only changes. | All earlier tests still pass. |

## Artifacts and local findings
- Package: `outputs/UM-C3_upload/c3_package.zip` (UM-C3-package-2), SHA-256 `ea104060878204416533bb76b074763e89d7251978d01da43dc5f3567e7662ff`; code hash `d925ca2968c49e23`.
- Notebook: `UM-C3_Baselines.ipynb`, SHA-256 `a88313e149d3d0219f94bfe6cf17f6d135dc74f5325fe20c16832cd266e5a2a1`.
- Run configuration: `experiments/UM-C3/run_config.md`. Evidence: `evidence/UM-C3.md` (revision 2).
- **Float16 audit (local):**
  - Float16 changes the status log loss of deterministic one-hot baselines by **1.09%** (B01 and B02 on the real 120-station subset), because the 1e-7 probability floor is not representable in float16. This exceeds the 1% threshold.
  - Flow metrics and probabilistic models change by ≤ 1e-4 relative.
  - In the synthetic data, float16 flipped 2/80 near-tie rankings and changed 0 decisions.
  - Recommendation: keep compressed float32 storage. Float16 should not be accepted for status probabilities.
- Real-subset regression: package 2 reproduces package-1 metrics exactly for B01, B02 and B06. 13/13 checks pass on real data.

## What the pilot reports (`MyDrive/UM-C3/pilot/PILOT_REPORT.md`, inside `UM-C3_review.zip`)
- Actual GPU model and VRAM, plus versions and hashes.
- Peak device-wide GPU memory and peak host RSS: per session, per job and per XGBoost build.
- Throughput (origins/s train and inference) and peak memory per neural model×task.
- One genuine full-origin epoch.
- GLM pass timing, and XGBoost build and round timing.
- Estimated runtime for **all 156 screening jobs** (measured for completed jobs, estimated for pending ones; upper and typical scenarios).
- **Extra cost of 3-seed confirmation** per learned baseline, and the total if all were promoted.
- Storage (measured compressed float32 versus float16 out-of-fold predictions, checkpoints, targets, confirmation) against free Drive space.
- All 13 contract checks, accumulation equivalence and the XGBoost CUDA check. Failed checks are listed, and any failure stops the run.
- Numerical warnings.
- Float16 audit summary and detail tables.

## Remaining limitations and open decisions
- No L4 execution yet. Measured costs, memory and the float16 audit on real predictions arrive with the pilot.
- The pilot's float16 audit for learned models uses a B09 trained for only 40 updates (diagnostic only). The decisive audit runs on all completed jobs in every report.
- Typical-scenario cost assumptions: 5 inner + 3 refit epochs, 300 XGBoost rounds, 10 Newton passes. The upper bound assumes the caps everywhere.
- Two older C1/C2 tests still fail locally for lack of RAM; this is unchanged and unrelated to C3.
- Amine decides: run the pilot, record the compute-unit balance and rate, approve `BUDGET_GPU_HOURS` and a model subset or order after the pilot review, and decide whether float16 storage is acceptable for later stages.
