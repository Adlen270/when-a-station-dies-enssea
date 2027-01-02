# UM-C3 baseline portfolio — handoff for independent review

Generated 2026-12-25 01:34 UTC from the saved tables in MyDrive/UM-C3 (no hand-entered numbers).

## Scope and status
- Selected jobs: 156; completed: 15; failed/stopped (preserved): 0. Measured GPU-hours in ledger: 0.32.
- Settings: {"models": "all", "tasks": ["departures", "arrivals", "status"], "folds": ["F1", "F2", "F3", "F4"], "seeds": [0], "max_epochs": 8, "patience": 2, "budget_gpu_hours": null, "gate": "upper", "oof_dtype": "float32"}.
- Folds UM-C2 F1-F4 (outer months May-Aug 2025); official validation (Sep-Oct) and test (Nov-Dec) rows never loaded (device data stops at step 29184).
- One seed (0) screening only; nothing is promoted or selected here. Promotion (3 seeds) requires review and Amine's approval.

## Provenance
- code hash 28ed78a8cd35b7d2, data hash c79e7e280bdf32ae, split manifest c831b1ae5345fe16, package SHA-256 21358770a0411db04f6f4a4823085ecad9808d0a1075ce5d91e3bc44e495f392.
- GPU NVIDIA L4; cache verification: [] manifest mismatches.

## Contract checks on the actual training path (fail closed)
- [ok] protected rows absent (T <= DEV_END)
- [ok] base statistics fail closed (NaN without fold view)
- [ok] inputs/features/naive predictions invariant to future rows
- [ok] planted leaky feature is detected by the perturbation test
- [ok] target indexes (flow t+h-1, status t+h) and parity with DeviceContract.batch
- [ok] targets beyond the training end are masked and sanitised
- [ok] fold/inner-local preprocessing, profile and GLM standardisation use rows < fit end only
- [ok] training gradients invariant to inner-holdout outcomes
- [ok] flow-availability channel = time validity; station masking zeroes only that station's flow history
- [ok] flow-availability inputs invariant to future target availability (target masks do change)
- [ok] seasonal anchors: max source offset flow <= -1, status <= 0 for every horizon; guard rejects a violating anchor
- [ok] masked Poisson NLL and cross-entropy equal hand computations (zero-valid horizons excluded)
- [ok] TCN receptive field covers the lookback; patch anchors causal
- [ok] CPU/GPU parity of C3 inputs, features, targets and naive predictions (max abs diff <= 1e-5)

## Coverage reconciliation
- 3/3 fold-task groups: every model evaluated on identical cells (each job also asserts its mask equals the C0 'full' population).

## Pilot (real loss, F4, 1,200 stations)
- Full epoch B09/departures: {"phase": "inner", "epoch": 1, "train_loss": 0.4019201173131837, "steps": 1554, "origins": 24864, "micro_batch": 16, "seconds": 137.14, "amp_skipped_steps": 0, "nonfinite_grad_steps": 0, "clipped_steps": 1, "grad_norm_median": 0.19363993406295776, "grad_norm_max": 1.0501083135604858, "holdout_loss": 0.2266420265146836, "holdout_seconds": 3.14, "peak_alloc_gb": 11.064882755279541, "peak_reserved_gb": 20.34375, "checkpoint_seconds": 0.01, "load_seconds": 0.01, "total_seconds": 140.3, "ckpt_bytes": 409950, "host_rss_peak_gb": 4.951, "device_used_peak_gb": 20.596, "host_available_min_gb": 47.56}
- XGBoost: {"departures": {"status": "ok", "rows_inner": 29827200, "rows_holdout": 1612800, "build_s": 6.2, "s_per_round": 0.2479089915752411, "rounds_timed": 40, "device_used_gb_after": 5.626953125, "device": "cuda", "booster_device": "cuda:0", "cuda_verified": true, "device_used_peak_gb": 6.816, "device_used_baseline_gb": 3.168, "xgb_device_increment_gb": 3.6479999999999997, "refit_increment_estimate_gb": 3.8451891891891887, "host_rss_peak_gb": 5.313, "booster_bytes_per_round": 18045.625}, "status": {"status": "ok", "rows_inner": 29522678, "rows_holdout": 1601831, "build_s": 6.0, "s_per_round": 0.61890
- GLM: {"departures": {"standardiser_s": 6.9, "one_pass_one_horizon_s": 2.0, "rows_h1": 31440000}, "status": {"standardiser_s": 6.9, "one_pass_one_horizon_s": 2.2, "rows_h1": 31125699}}

## Measured cost per model (seed 0)

| model | jobs | GPU-h | peak reserved GB | params | median selected epoch |
|---|---|---|---|---|---|
| B01 | 3 | 0.028 | 1.166015625 |  |  |
| B02 | 3 | 0.028 | 1.16796875 |  |  |
| B03 | 3 | 0.029 | 1.166015625 |  |  |
| B04 | 3 | 0.029 | 1.166015625 |  |  |
| B05 | 3 | 0.032 | 1.166015625 |  |  |

### departures mae (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 1.1086 | 1.1086 | 1.1087 | 1.1101 |
| B02 | 0.9268 | 0.951 | 0.9914 | 1.1758 |
| B03 | 1.0063 | 1.0062 | 1.0061 | 1.006 |
| B04 | 0.9606 | 0.9604 | 0.9601 | 0.9597 |
| B05 | 0.7818 | 0.7818 | 0.7818 | 0.7823 |

### departures rmse (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 2.3267 | 2.3268 | 2.3271 | 2.3294 |
| B02 | 1.7002 | 1.7586 | 1.8528 | 2.205 |
| B03 | 1.9312 | 1.9311 | 1.931 | 1.9314 |
| B04 | 1.7972 | 1.7969 | 1.7964 | 1.7959 |
| B05 | 1.4881 | 1.4882 | 1.4884 | 1.4897 |

### arrivals mae (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 1.106 | 1.106 | 1.106 | 1.1073 |
| B02 | 0.9091 | 0.9377 | 0.98 | 1.1695 |
| B03 | 0.9914 | 0.9913 | 0.9911 | 0.991 |
| B04 | 0.9445 | 0.9444 | 0.9441 | 0.9435 |
| B05 | 0.7734 | 0.7734 | 0.7734 | 0.7738 |

### arrivals rmse (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 2.3371 | 2.3372 | 2.3375 | 2.3397 |
| B02 | 1.6713 | 1.7394 | 1.8417 | 2.2126 |
| B03 | 1.9118 | 1.9117 | 1.9117 | 1.9122 |
| B04 | 1.7656 | 1.7654 | 1.765 | 1.7647 |
| B05 | 1.4781 | 1.4782 | 1.4784 | 1.4796 |

### status macro_f1 (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 0.3173 | 0.3173 | 0.3173 | 0.3173 |
| B02 | 0.8059 | 0.7408 | 0.6704 | 0.5379 |
| B03 | 0.4782 | 0.4782 | 0.4782 | 0.4782 |
| B04 | 0.4669 | 0.4669 | 0.4669 | 0.467 |
| B05 | 0.3546 | 0.3545 | 0.3545 | 0.3544 |

### status ap_empty (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 0.035 | 0.035 | 0.0351 | 0.0351 |
| B02 | 0.4983 | 0.3688 | 0.2556 | 0.1146 |
| B03 | 0.0754 | 0.0754 | 0.0754 | 0.0754 |
| B04 | 0.0751 | 0.0751 | 0.0751 | 0.0752 |
| B05 | 0.251 | 0.251 | 0.251 | 0.251 |

### status ap_full (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 0.0566 | 0.0566 | 0.0566 | 0.0566 |
| B02 | 0.5729 | 0.46 | 0.3503 | 0.1794 |
| B03 | 0.125 | 0.125 | 0.125 | 0.1251 |
| B04 | 0.1101 | 0.1101 | 0.1101 | 0.1102 |
| B05 | 0.2686 | 0.2686 | 0.2687 | 0.2688 |

### status log_loss (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 1.4767 | 1.4768 | 1.4771 | 1.4776 |
| B02 | 0.8012 | 1.069 | 1.3603 | 1.9166 |
| B03 | 2.1743 | 2.1744 | 2.1744 | 2.1741 |
| B04 | 2.2092 | 2.2091 | 2.2088 | 2.2077 |
| B05 | 0.2913 | 0.2913 | 0.2913 | 0.2914 |

## Effective sample counts
- 60 (model, task, fold, horizon) rows in tables/effective_samples.csv; evaluation cells identical across models: True; tabular row counts matching target-cell counts: 60 rows checked, 0 mismatches.

## Numerics and storage
- Numerical warnings: 0 (tables/numerical_warnings.csv). NaN/Inf/invalid predictions inside the evaluation population fail the job.
- Float16 audit on completed jobs (predictions stored in compressed float32): {"rankings_identical": true, "decisions_identical": true, "max_ci_shift": 2.185062847770425e-06, "max_resid_corr_absdiff": 2.4032151845210237e-06}; per job: tables/quant_audit_jobs.csv.

## Bootstrap blocks (limitation)
| task | scope | days | block_days | n_blocks | last_block_days | distinct_resamples_bound | note |
|---|---|---|---|---|---|---|---|
| departures | F1 | 31 | 7 | 5 | 3 | 5^5 | nan |
| departures | F2 | 30 | 7 | 5 | 2 | 5^5 | nan |
| departures | F3 | 31 | 7 | 5 | 3 | 5^5 | nan |
| departures | F4 | 31 | 7 | 5 | 3 | 5^5 | nan |
| departures | pooled F1+F2+F3+F4 | 123 | 7 | 18 | 4 | 18^18 | CIs pooled over folds; per-fold estimates only for the >=3/4 rule |
| arrivals | F1 | 31 | 7 | 5 | 3 | 5^5 | nan |
| arrivals | F2 | 30 | 7 | 5 | 2 | 5^5 | nan |
| arrivals | F3 | 31 | 7 | 5 | 3 | 5^5 | nan |
| arrivals | F4 | 31 | 7 | 5 | 3 | 5^5 | nan |
| arrivals | pooled F1+F2+F3+F4 | 123 | 7 | 18 | 4 | 18^18 | CIs pooled over folds; per-fold estimates only for the >=3/4 rule |
| status | F1 | 31 | 3 | 11 | 1 | 11^11 | nan |
| status | F2 | 30 | 3 | 10 | 3 | 10^10 | nan |
| status | F3 | 31 | 3 | 11 | 1 | 11^11 | nan |
| status | F4 | 31 | 3 | 11 | 1 | 11^11 | nan |
| status | pooled F1+F2+F3+F4 | 123 | 3 | 41 | 3 | 41^41 | CIs pooled over folds; per-fold estimates only for the >=3/4 rule |

- Pooled CIs rest on ~18 seven-day flow blocks and ~41 three-day status blocks; single-fold CIs (4-5 flow blocks) are not interpretable and are not used. Non-overlapping blocks ignore dependence across block borders and across stations is handled only by resampling whole days. The synthetic i.i.d. rehearsal showed no false positives in one realisation; it is not evidence of error-rate control.

## Failed, stopped and negative results (preserved)
- none
- Negative/inconclusive comparisons are listed in tables/comparisons.csv alongside positive ones.

## Known limitations (declared before results)
- Development folds share the station universe selected on Nov-Aug data and were explored in C1; not independent confirmation.
- Neural epochs are capped (max_epochs) with patience-2 early stopping on a 14-day holdout; hyperparameters fixed a priori, no tuning.
- B06/B07 use causal seasonal anchors (1 day, 1-4 weeks) rather than fitted target encodings; B11's native one-week window differs from the 24 h window of B08-B10/B12 (documented representation difference).
- Strata AP is not reported (only exact AP on main populations). Retrospective confirmed-outage strata are sensitivity only.
- OOF predictions are stored in compressed float32; float16 storage is only audited (not adopted).
- B11's seven-day window confounds window length with patching (approved as a competitive baseline; factorial test reserved for C5).

## Files
- Compact archive: MyDrive/UM-C3/UM-C3_review.zip (code, configs, tables, figures, logs, job metadata, manifests).
- Full OOF predictions: MyDrive/UM-C3/predictions/<model>/<fold>_<task>_s<seed>.npz + targets/<fold>_<task>.npz; SHA-256 in predictions/MANIFEST.csv; loader src/baselines/store.py:load_oof.
- Checkpoints: MyDrive/UM-C3/jobs/<model>/<task>/<fold>_s<seed>/ (final_model.pt, ckpt/, boosters/, glm_model.pt).

## Questions for the reviewer
- Do the coverage reconciliation and contract checks support accepting the completed IDs as valid references?
- Which comparator(s) should C4 residual analysis treat as the strongest reference per task/horizon, given the decision table?
- Any configuration that failed or hit the budget cap: rerun, revise or record as infeasible?
