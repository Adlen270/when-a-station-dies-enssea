# UM-C3 L4 pilot report

Generated 2026-12-25 01:31 UTC from MyDrive/UM-C3/pilot (no hand-entered numbers). No baseline is trained to completion or selected in the pilot.

## Hardware and provenance
- GPU: **NVIDIA L4**, VRAM 22.0 GB; torch 2.14.1+cu130, CUDA 13.0, xgboost 3.4.1, cupy True.
- Code hash 28ed78a8cd35b7d2, data hash c79e7e280bdf32ae, split c831b1ae5345fe16, package SHA-256 21358770a0411db04f6f4a4823085ecad9808d0a1075ce5d91e3bc44e495f392.
- Session peaks: {"host_rss_peak_gb": 7.361, "device_used_peak_gb": 20.596, "host_available_min_gb": 45.211} (host RSS = this Python process; device used = whole GPU incl. XGBoost/cupy).

## Checks (fail closed)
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

### Micro-batch accumulation (effective batch 16 origins, real F4 data)
| model | task | micro_batches | reference_mb | fp32_rel_grad_diff | fp32_max | loss_diff_fp32 | fp16_vs_fp32_rel_grad_diff | fp16_vs_fp32_loss_diff | passed |
|---|---|---|---|---|---|---|---|---|---|
| B09 | departures | [1, 16] | 1 | {} | 0 | 0 | 0.02434 | 2.682e-06 | True |
| B09 | arrivals | [1, 16] | 1 | {} | 0 | 0 | 0.02462 | 2.682e-06 | True |
| B09 | status | [1, 16] | 1 | {} | 0 | 0 | 0.01324 | 1.001e-05 | True |
| B12 | departures | [1, 16] | 1 | {} | 0 | 0 | 0.02159 | 1.55e-06 | True |
| B12 | arrivals | [1, 16] | 1 | {} | 0 | 0 | 0.02202 | 1.967e-06 | True |
| B12 | status | [1, 16] | 1 | {} | 0 | 0 | 0.01437 | 2.503e-06 | True |
| B11 | departures | [1, 16] | 16 | {'mb1_vs_mb16': 1.6155940448890174e-05} | 1.616e-05 | 0 | 0.06918 | 1.371e-06 | True |
| B11 | arrivals | [1, 16] | 16 | {'mb1_vs_mb16': 1.6782269850908894e-05} | 1.678e-05 | 0 | 0.07005 | 1.431e-06 | True |
| B11 | status | [1, 16] | 16 | {'mb1_vs_mb16': 4.106410328432957e-05} | 4.106e-05 | 0 | 0.03802 | 2.027e-05 | True |

### XGBoost CUDA execution and full-scale memory (F4 inner matrix, h=1)
| task | status | rows_inner | rows_holdout | build_s | s_per_round | rounds_timed | device_used_gb_after | device | booster_device | cuda_verified | device_used_peak_gb | device_used_baseline_gb | xgb_device_increment_gb | refit_increment_estimate_gb | host_rss_peak_gb | booster_bytes_per_round |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| departures | ok | 29827200 | 1612800 | 6.2 | 0.2479 | 40 | 5.627 | cuda | cuda:0 | True | 6.816 | 3.168 | 3.648 | 3.845 | 5.313 | 1.805e+04 |
| status | ok | 29522678 | 1601831 | 6 | 0.6189 | 40 | 6.496 | cuda | cuda:0 | True | 8.6 | 3.17 | 5.43 | 5.724 | 5.765 | 5.201e+04 |

**Failed checks: 0**

## Throughput and memory per model (real loss, 1,200 stations)
| model | task | status | micro_batch | train_s_per_origin | infer_s_per_origin | params | steps | host_rss_peak_gb | device_used_peak_gb | host_available_min_gb | peak_alloc_gb | peak_reserved_gb | train_origins_per_s | infer_origins_per_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B09 | departures | ok | 16 | 0.005398 | 0.002365 | 33284 | 12 | 4.672 | 19.13 | 47.79 | 9.742 | 18.88 | 185.3 | 422.8 |
| B09 | arrivals | ok | 16 | 0.005398 | 0.002343 | 33284 | 12 | 4.672 | 19.13 | 47.79 | 9.742 | 18.88 | 185.3 | 426.8 |
| B09 | status | ok | 16 | 0.005459 | 0.002434 | 34316 | 12 | 4.709 | 19.13 | 47.74 | 9.745 | 18.88 | 183.2 | 410.9 |
| B08 | departures | ok | 16 | 0.001583 | 0.001516 | 842244 | 12 | 4.712 | 3.453 | 47.76 | 2.791 | 3.203 | 631.5 | 659.4 |
| B08 | arrivals | ok | 16 | 0.001492 | 0.001458 | 842244 | 12 | 4.712 | 3.457 | 47.76 | 2.792 | 3.207 | 670.1 | 685.8 |
| B08 | status | ok | 16 | 0.001516 | 0.001548 | 843276 | 12 | 4.719 | 3.457 | 47.75 | 2.795 | 3.207 | 659.5 | 645.9 |
| B10 | departures | ok | 16 | 0.01693 | 0.008108 | 90692 | 12 | 4.862 | 13.4 | 47.65 | 5.331 | 13.15 | 59.06 | 123.3 |
| B10 | arrivals | ok | 16 | 0.01695 | 0.008072 | 90692 | 12 | 4.862 | 13.42 | 47.67 | 5.331 | 13.17 | 59 | 123.9 |
| B10 | status | ok | 16 | 0.01695 | 0.008158 | 91724 | 12 | 4.869 | 13.42 | 47.66 | 5.332 | 13.17 | 59 | 122.6 |
| B12 | departures | ok | 16 | 0.005582 | 0.002424 | 41540 | 12 | 4.944 | 19.15 | 47.59 | 9.742 | 18.89 | 179.2 | 412.6 |
| B12 | arrivals | ok | 16 | 0.005627 | 0.002395 | 41540 | 12 | 4.944 | 19.15 | 47.58 | 9.742 | 18.89 | 177.7 | 417.6 |
| B12 | status | ok | 16 | 0.005599 | 0.002455 | 42572 | 12 | 4.951 | 19.15 | 47.58 | 9.745 | 18.9 | 178.6 | 407.3 |
| B12N | departures | ok | 16 | 0.00545 | 0.002347 | 41540 | 12 | 4.951 | 19.15 | 47.59 | 9.742 | 18.9 | 183.5 | 426 |
| B12N | arrivals | ok | 16 | 0.005515 | 0.002346 | 41540 | 12 | 4.951 | 19.15 | 47.58 | 9.742 | 18.89 | 181.3 | 426.2 |
| B12N | status | ok | 16 | 0.005467 | 0.002379 | 42572 | 12 | 4.951 | 19.15 | 47.58 | 9.745 | 18.9 | 182.9 | 420.4 |
| B11 | departures | ok | 16 | 0.01281 | 0.01456 | 125636 | 12 | 4.951 | 19.88 | 47.58 | 13.97 | 19.63 | 78.08 | 68.66 |
| B11 | arrivals | ok | 16 | 0.01283 | 0.01433 | 125636 | 12 | 4.951 | 19.17 | 47.56 | 13.97 | 18.92 | 77.97 | 69.8 |
| B11 | status | ok | 16 | 0.01285 | 0.01437 | 126668 | 12 | 4.951 | 19.17 | 47.59 | 13.97 | 18.92 | 77.81 | 69.59 |

### Trainable parameters B12 vs B12N
| model | task | params |
|---|---|---|
| B12 | departures | 41540 |
| B12 | arrivals | 41540 |
| B12 | status | 42572 |
| B12N | departures | 41540 |
| B12N | arrivals | 41540 |
| B12N | status | 42572 |
- Identical per task: True

## Full-origin epoch (B09 departures, F4 inner, with holdout and checkpoint I/O)
```
{
 "phase": "inner",
 "epoch": 1,
 "train_loss": 0.4019201173131837,
 "steps": 1554,
 "origins": 24864,
 "micro_batch": 16,
 "seconds": 137.14,
 "amp_skipped_steps": 0,
 "nonfinite_grad_steps": 0,
 "clipped_steps": 1,
 "grad_norm_median": 0.19363993406295776,
 "grad_norm_max": 1.0501083135604858,
 "holdout_loss": 0.2266420265146836,
 "holdout_seconds": 3.14,
 "peak_alloc_gb": 11.064882755279541,
 "peak_reserved_gb": 20.34375,
 "checkpoint_seconds": 0.01,
 "load_seconds": 0.01,
 "total_seconds": 140.3,
 "ckpt_bytes": 409950,
 "host_rss_peak_gb": 4.951,
 "device_used_peak_gb": 20.596,
 "host_available_min_gb": 47.56
}
```
- GLM timing: `{"departures": {"standardiser_s": 6.9, "one_pass_one_horizon_s": 2.0, "rows_h1": 31440000}, "status": {"standardiser_s": 6.9, "one_pass_one_horizon_s": 2.2, "rows_h1": 31125699}}`

## Estimated runtime
### All 156 screening jobs (done = measured, pending = estimate; GPU-hours)
| model | upper_gpu_hours | typical_gpu_hours | jobs |
|---|---|---|---|
| B01 | 0.1107 | 0.1107 | 12 |
| B02 | 0.1121 | 0.1121 | 12 |
| B03 | 0.1151 | 0.1151 | 12 |
| B04 | 0.1157 | 0.1157 | 12 |
| B05 | 0.1274 | 0.1274 | 12 |
| B06 | 0.6551 | 0.3114 | 12 |
| B07 | 8.438 | 2.671 | 12 |
| B08 | 2.161 | 1.119 | 12 |
| B09 | 6.675 | 3.367 | 12 |
| B10 | 20.2 | 10.13 | 12 |
| B11 | 15.75 | 7.985 | 12 |
| B12 | 6.889 | 3.473 | 12 |
| B12N | 6.742 | 3.4 | 12 |
| TOTAL | 68.1 | 33.04 | 156 |

### Additional cost of 3-seed confirmation (seeds 1-2) per learned baseline, if promoted
| model | extra_upper_gpu_hours_2_seeds | extra_typical_gpu_hours_2_seeds |
|---|---|---|
| B06 | 1.31 | 0.6228 |
| B07 | 16.88 | 5.342 |
| B08 | 4.321 | 2.238 |
| B09 | 13.35 | 6.733 |
| B10 | 40.41 | 20.26 |
| B11 | 31.51 | 15.97 |
| B12 | 13.78 | 6.947 |
| B12N | 13.48 | 6.799 |
| TOTAL_if_all_learned_promoted | 135 | 64.92 |

- `upper` = every neural job runs max_epochs in both phases, XGBoost max_rounds, GLM max_iter; `typical` = 5 inner + 3 refit epochs, 300 rounds, 10 Newton passes (labelled assumptions). Evaluation time per job from the measured naive F4 jobs.

## Storage requirements (Drive)
```
{
 "screening_oof_float32_gb": 7.419242470675419,
 "screening_oof_float16_gb": 3.7627888426124576,
 "checkpoints_gb": 0.4860427518913686,
 "targets_gb": 0.043548345565795905,
 "confirmation_extra_two_seeds_float32_gb_if_all_learned_promoted": 14.45482800226132,
 "drive_free_gb": 11.301212310791016
}
```

## Float16 storage audit (F4; naive jobs + B09 after 40 updates, diagnostic only)
- Summary: `{"max_metric_reldiff": 0.010901366022070353, "max_argmax_changed_share": 0.0, "rankings_identical": true, "decisions_identical": true, "max_ci_shift": 2.610821604021041e-06, "max_resid_corr_absdiff": 2.403215184632046e-06, "storage_ratio_f16_over_f32": 0.4719776108828823}`
- Details: quant_audit_per_job.csv, quant_rankings.csv, quant_residual_corr.csv, quant_comparisons.csv, quant_storage.csv. Predictions are stored in compressed float32 regardless; float16 is not adopted without review.

## Numerical warnings
none recorded

## Not covered by the pilot
- Convergence behaviour of full trainings (recorded per job in full mode: tables/convergence.csv, figure c3_10).
- No result in this report is evidence about model performance.

