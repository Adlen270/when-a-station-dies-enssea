# UM-C3B profiling report

Generated 2026-12-25T18:16:51Z on NVIDIA L4. C3B code 61b29299a4ca0988; C3 code 28ed78a8cd35b7d2; data c79e7e280bdf32ae; split c831b1ae5345fe16. No diagnostic training was launched.

## C3 ledger audit (read-only)
```
{
 "accessible": true,
 "c3_dir": "/content/drive/MyDrive/UM-C3",
 "utc": "2026-12-25T18:12:48Z",
 "jobs": 15,
 "by_state": {
  "failed": 15
 },
 "by_model": {
  "B01": {
   "failed": 3
  },
  "B02": {
   "failed": 3
  },
  "B03": {
   "failed": 3
  },
  "B04": {
   "failed": 3
  },
  "B05": {
   "failed": 3
  }
 },
 "B09_done": 0,
 "B01_B05_F4": {
  "failed": 15
 },
 "B07": {},
 "B08": {},
 "c3_measured_gpu_hours": 0.091
}
```

## Matched control: C3 B09 inner checkpoints (no refit)
| task | fold | compatible | reasons |
|---|---|---|---|
| arrivals | F1 | False | C3 B09 job not completed; ckpt/inner_best.pt missing; config.json missing |
| arrivals | F3 | False | C3 B09 job not completed; ckpt/inner_best.pt missing; config.json missing |
| departures | F1 | False | C3 B09 job not completed; ckpt/inner_best.pt missing; config.json missing |
| departures | F3 | False | C3 B09 job not completed; ckpt/inner_best.pt missing; config.json missing |

## Throughput and memory (F3 inner training window, real loss, all stations)
| model | task | fold | prop | params | micro_batch | effective_batch | data_s_per_origin | forward_s_per_origin | backward_s_per_origin | optimizer_s_per_step | train_s_per_origin | train_origins_per_s | phase_sum_s_per_origin | infer_s_per_origin | infer_origins_per_s | graph_prop_share | nonfinite_grad_steps | amp_skipped_steps | loss_first | loss_last | losses_finite | seconds | host_rss_peak_gb | device_used_peak_gb | host_available_min_gb | peak_alloc_gb | peak_reserved_gb | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B13 | arrivals | F3 | dense | 1247940 | 16 | 16 | 0.001251 | 0.01411 | 0.02648 | 0.00238 | 0.0419 | 23.86 | 0.04198 | 0.01564 | 63.96 | 0.04989 | 0 | 0 | 0.8719 | 0.7018 | True | 21.7 | 3.854 | 14.7 | 48.66 | 8.404 | 14.44 | ok |
| B13 | departures | F3 | dense | 1247940 | 16 | 16 | 0.001272 | 0.01413 | 0.02655 | 0.002679 | 0.04198 | 23.82 | 0.04212 | 0.01562 | 64.01 | 0.05056 | 0 | 0 | 0.8722 | 0.7491 | True | 15.2 | 3.872 | 14.7 | 48.64 | 8.404 | 14.44 | ok |
| B14 | arrivals | F3 | dense | 131236 | 16 | 16 | 0.001278 | 0.01981 | 0.02608 | 0.00399 | 0.04735 | 21.12 | 0.04742 | 0.02165 | 46.19 | 0.1357 | 0 | 0 | 0.9183 | 0.8676 | True | 17.9 | 3.946 | 14.05 | 48.59 | 9.551 | 13.79 | ok |
| B14 | departures | F3 | dense | 131236 | 16 | 16 | 0.001279 | 0.01988 | 0.0261 | 0.00413 | 0.04752 | 21.05 | 0.04752 | 0.02162 | 46.25 | 0.1379 | 0 | 0 | 0.9139 | 0.8729 | True | 17.9 | 3.963 | 14.05 | 48.56 | 9.551 | 13.79 | ok |
| B15 | arrivals | F3 | dense | 146212 | 16 | 16 | 0.001246 | 0.007168 | 0.01913 | 0.002499 | 0.02748 | 36.39 | 0.0277 | 0.004462 | 224.1 | 0.0723 | 0 | 0 | 0.9292 | 0.9049 | True | 19 | 4.231 | 6.338 | 48.34 | 4.581 | 6.072 | ok |
| B15 | departures | F3 | dense | 146212 | 16 | 16 | 0.001247 | 0.007262 | 0.01916 | 0.002489 | 0.02778 | 36 | 0.02782 | 0.004457 | 224.4 | 0.07189 | 0 | 0 | 0.923 | 0.9087 | True | 15.7 | 4.392 | 6.338 | 48.18 | 4.581 | 6.072 | ok |
| B13 | arrivals | F3 | sparse | 1247940 | 16 | 16 | 0.001275 | 0.0666 | 0.09925 | 0.003248 | 0.1673 | 5.977 | 0.1673 | 0.0682 | 14.66 | 0.2782 | 0 | 0 | 0.8719 | 0.7018 | True | 59.7 | 4.448 | 15.16 | 48.1 | 8.816 | 14.89 | ok |
| B14 | arrivals | F3 | sparse | 131236 | 16 | 16 | 0.001267 | 0.04858 | 0.07601 | 0.004673 | 0.1262 | 7.927 | 0.1262 | 0.05062 | 19.76 | 0.247 | 0 | 0 | 0.9183 | 0.8676 | True | 45.6 | 4.445 | 14.05 | 48.12 | 9.519 | 13.79 | ok |

`train_s_per_origin` is the fused rate (no per-phase synchronisation); the per-phase columns are measured with synchronisation and add up to `phase_sum_s_per_origin`. `graph_prop_share` = device time inside graph propagation / total device time of one effective batch (torch profiler).

## Runtime estimates per job (conservative = all epochs run, x margin)
| model | task | fold | inner_origins | epoch_s | holdout_s | predict_s | fixed_s | conservative_job_s | best_case_job_s | conservative_units |
|---|---|---|---|---|---|---|---|---|---|---|
| B13 | arrivals | F1 | 16032 | 671.8 | 21.01 | 46.53 | 210 | 4663 | 2341 | None |
| B13 | arrivals | F3 | 21888 | 917.2 | 21.01 | 46.53 | 210 | 6197 | 3077 | None |
| B13 | departures | F1 | 16032 | 673.1 | 21 | 46.5 | 210 | 4671 | 2345 | None |
| B13 | departures | F3 | 21888 | 919 | 21 | 46.5 | 210 | 6208 | 3082 | None |
| B14 | arrivals | F1 | 16032 | 759.2 | 29.1 | 64.43 | 210 | 5282 | 2645 | None |
| B14 | arrivals | F3 | 21888 | 1036 | 29.1 | 64.43 | 210 | 7015 | 3477 | None |
| B14 | departures | F1 | 16032 | 761.8 | 29.06 | 64.35 | 210 | 5298 | 2653 | None |
| B14 | departures | F3 | 21888 | 1040 | 29.06 | 64.35 | 210 | 7037 | 3488 | None |
| B15 | arrivals | F1 | 16032 | 440.5 | 5.998 | 13.28 | 210 | 3082 | 1569 | None |
| B15 | arrivals | F3 | 21888 | 601.4 | 5.998 | 13.28 | 210 | 4088 | 2051 | None |
| B15 | departures | F1 | 16032 | 445.3 | 5.99 | 13.26 | 210 | 3112 | 1583 | None |
| B15 | departures | F3 | 21888 | 607.9 | 5.99 | 13.26 | 210 | 4129 | 2071 | None |

- 12 jobs: conservative 16.88433348991166 GPU-h, best case 8.439669525492096 GPU-h; rate None CU/h; C3B units spent so far None; remaining batch budget None of 20.0 CU.

## Schedule options
(none)

**Recommended schedule** (first option, in the order listed, that fits the remaining budget; keeps all architectures and both folds when possible): None.

## Storage (upper bound, Drive)
```
{
 "predictions_gb": 0.8514404296875,
 "targets_gb": 0.127716064453125,
 "adjacency_gb": 0.04291534423828125,
 "representations_gb": 0.06866455078125,
 "checkpoints_gb": 0.6000000000000001,
 "total_upper_gb": 1.6907363891601563,
 "drive_free_gb": 8.900184631347656
}
```

Diagnostic training is NOT started automatically. Amine approves the schedule, then sets MODE='diagnostic'.
