# UM-C2 dashboard (validation strategy checks; no model trained or selected)

Generated 2026-12-24 17:05 UTC.

| check | state | elapsed s |
|---|---|---|
| UM-C2-B Leakage and preprocessing adversarial audit | done | 152.0 |
| UM-C2-A Temporal validation design: folds, purging, coverage, shift | done | 44.1 |
| UM-C2-E Evaluation strata and robustness protocol coverage | done | 126.2 |
| UM-C2-D Metric and uncertainty framework diagnostics | done | 148.1 |
| UM-C2-P Synthetic-loss L4 profiling for cost estimates | done | 23.1 |

## Leakage audit: 31/31 checks passed; training blocked: **False**
- PASS isolation_train_F1_L96: changed keys: []
- PASS isolation_train_F1_L672: changed keys: []
- PASS isolation_train_F2_L96: changed keys: []
- PASS isolation_train_F2_L672: changed keys: []
- PASS isolation_train_F3_L96: changed keys: []
- PASS isolation_train_F3_L672: changed keys: []
- PASS isolation_train_F4_L96: changed keys: []
- PASS isolation_train_F4_L672: changed keys: []
- PASS isolation_train_official_L96: changed keys: []
- PASS isolation_train_official_L672: changed keys: []
- PASS isolation_official_validation_vs_test: changed keys: []
- PASS target_boundary_F1_train: {'departures': 0, 'arrivals': 0, 'status': 0}
- PASS target_boundary_F1_validation: {'departures': 0, 'arrivals': 0, 'status': 0}
- PASS target_boundary_F2_train: {'departures': 0, 'arrivals': 0, 'status': 0}
- PASS target_boundary_F2_validation: {'departures': 0, 'arrivals': 0, 'status': 0}
- PASS target_boundary_F3_train: {'departures': 0, 'arrivals': 0, 'status': 0}
- PASS target_boundary_F3_validation: {'departures': 0, 'arrivals': 0, 'status': 0}
- PASS target_boundary_F4_train: {'departures': 0, 'arrivals': 0, 'status': 0}
- PASS target_boundary_F4_validation: {'departures': 0, 'arrivals': 0, 'status': 0}
- PASS planted_boundary_error_detected: keys flagged: ['y_departures', 'm_departures', 'y_arrivals', 'm_arrivals', 'y_status', 'm_status']
- PASS invalid_split_rejected_17400: {'train': (0, 17400), 'validation': (17376, 20352)}
- PASS invalid_split_rejected_29184: {'train': (0, 29184), 'validation': (29184, 29500)}
- PASS causal_probe_loader_inputs: origins with future dependence: []
- PASS planted_future_feature_detected: flagged [17056, 12393]
- PASS fold_local_preprocessing_isolated_F1: changed: []
- PASS planted_full_data_normalisation_detected: flagged: ['flow_mean', 'flow_std', 'static']
- PASS seasonal_reference_isolated_F1: changed: []
- PASS fold_od_rebuild_reproduces_processed_training_od: {"final_equals_processed": true, "final_sum": 24307206, "processed_sum": 24307206, "cells_differ": 0}
- PASS cache_od_adjacency_is_full_training_only: static/adjacency_od.npy uses OD_training_counts (Nov-Aug): permitted only for the confirmation protocol (official validation); internal folds must use fold_od.npz via FoldState (loader raises PermissionError when no fold OD is supplied)
- PASS no_retrospective_input_keys: []
- PASS cpu_gpu_equivalence_fold_F1_fold_local_stats: max abs diff 9.54e-07 on cuda

## Folds: manifest c831b1ae5345fe16; zero-coverage (period, task, h, population) cells: 40

| period | start | end | days | flow_time_valid | status_missing | status_stale | reported_closed | cls_valid | empty_share | normal_share | full_share | trips_per_station_day | departures_zero_share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_train | 2024-11-01T00:00:00Z | 2025-05-01T00:00:00Z | 181.0 | 0.9995 | 0.0045 | 0.004 | 0.0042 | 0.9886 | 0.0272 | 0.9168 | 0.056 | 122.6564 | 0.6933 |
| F1_validation | 2025-05-01T00:00:00Z | 2025-06-01T00:00:00Z | 31.0 | 1.0 | 0.0 | 0.0054 | 0.0041 | 0.9916 | 0.0345 | 0.907 | 0.0585 | 180.1442 | 0.6179 |
| F2_train | 2024-11-01T00:00:00Z | 2025-06-01T00:00:00Z | 212.0 | 0.9996 | 0.0038 | 0.0042 | 0.0042 | 0.989 | 0.0283 | 0.9153 | 0.0564 | 131.0659 | 0.6823 |
| F2_validation | 2025-06-01T00:00:00Z | 2025-07-01T00:00:00Z | 30.0 | 1.0 | 0.0 | 0.0048 | 0.0058 | 0.9909 | 0.0284 | 0.9018 | 0.0698 | 204.4052 | 0.584 |
| F3_train | 2024-11-01T00:00:00Z | 2025-07-01T00:00:00Z | 242.0 | 0.9997 | 0.0033 | 0.0043 | 0.0044 | 0.9892 | 0.0283 | 0.9137 | 0.058 | 140.1607 | 0.6701 |
| F3_validation | 2025-07-01T00:00:00Z | 2025-08-01T00:00:00Z | 31.0 | 1.0 | 0.0 | 0.0038 | 0.0041 | 0.9934 | 0.031 | 0.913 | 0.0561 | 208.6494 | 0.5767 |
| F4_train | 2024-11-01T00:00:00Z | 2025-08-01T00:00:00Z | 273.0 | 0.9997 | 0.003 | 0.0042 | 0.0044 | 0.9897 | 0.0286 | 0.9136 | 0.0578 | 147.9402 | 0.6595 |
| F4_validation | 2025-08-01T00:00:00Z | 2025-09-01T00:00:00Z | 31.0 | 1.0 | 0.0 | 0.01 | 0.0039 | 0.9876 | 0.035 | 0.9084 | 0.0566 | 212.6055 | 0.5772 |
| official_train | 2024-11-01T00:00:00Z | 2025-09-01T00:00:00Z | 304.0 | 0.9997 | 0.0027 | 0.0048 | 0.0043 | 0.9895 | 0.0293 | 0.9131 | 0.0577 | 154.5361 | 0.6511 |
| official_validation | 2025-09-01T00:00:00Z | 2025-11-01T00:00:00Z | 61.0 | 1.0 | 0.0 | 0.024 | 0.0081 | 0.9702 | 0.0418 | 0.9008 | 0.0574 | 212.4713 | 0.5896 |

## Block-length recommendation (registered rule)

```
{
 "departures": {
  "per_horizon": {
   "1": 7,
   "2": 7,
   "4": 3,
   "12": 3
  },
  "recommended": 7
 },
 "arrivals": {
  "per_horizon": {
   "1": 7,
   "2": 7,
   "4": 3,
   "12": 3
  },
  "recommended": 7
 },
 "status": {
  "per_horizon": {
   "1": 3,
   "2": 3,
   "4": 3,
   "12": 3
  },
  "recommended": 3
 }
}
```

## Cost model (GPU hours; synthetic loss; upper bound without early stopping)

| config | lookback | micro_batch | h_per_epoch_F4 |
|---|---|---|---|
| gru_L96_G0_heads3 | 96 | 16 | 0.032 |
| gru_L96_G1_heads3 | 96 | 16 | 0.032 |
| gru_L96_G0_head1 | 96 | 8 | 0.032 |
| gru_L96_G4_heads3 | 96 | 8 | 0.033 |
| patch16_L672_G0_heads3 | 672 | 2 | 0.04 |
| patch16_L672_G4_heads3 | 672 | 4 | 0.043 |
| gru_L192_G0_heads3 | 192 | 8 | 0.062 |