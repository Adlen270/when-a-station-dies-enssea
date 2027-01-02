# UM-C3 baseline portfolio — dashboard (2026-12-25 01:34 UTC)

Jobs done: 15; failed/stopped: 0; measured GPU-hours (ledger): 0.32; settings: max_epochs=8, patience=2, seeds=(0,), cap=None h.

Contract checks on the real training path: 14/14 passed.

Coverage: 3/3 fold-task groups have identical evaluated cells across models.

## departures — mae (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 1.1086 | 1.1086 | 1.1087 | 1.1101 |
| B02 | 0.9268 | 0.951 | 0.9914 | 1.1758 |
| B03 | 1.0063 | 1.0062 | 1.0061 | 1.006 |
| B04 | 0.9606 | 0.9604 | 0.9601 | 0.9597 |
| B05 | 0.7818 | 0.7818 | 0.7818 | 0.7823 |

## departures — rmse (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 2.3267 | 2.3268 | 2.3271 | 2.3294 |
| B02 | 1.7002 | 1.7586 | 1.8528 | 2.205 |
| B03 | 1.9312 | 1.9311 | 1.931 | 1.9314 |
| B04 | 1.7972 | 1.7969 | 1.7964 | 1.7959 |
| B05 | 1.4881 | 1.4882 | 1.4884 | 1.4897 |

## arrivals — mae (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 1.106 | 1.106 | 1.106 | 1.1073 |
| B02 | 0.9091 | 0.9377 | 0.98 | 1.1695 |
| B03 | 0.9914 | 0.9913 | 0.9911 | 0.991 |
| B04 | 0.9445 | 0.9444 | 0.9441 | 0.9435 |
| B05 | 0.7734 | 0.7734 | 0.7734 | 0.7738 |

## arrivals — rmse (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 2.3371 | 2.3372 | 2.3375 | 2.3397 |
| B02 | 1.6713 | 1.7394 | 1.8417 | 2.2126 |
| B03 | 1.9118 | 1.9117 | 1.9117 | 1.9122 |
| B04 | 1.7656 | 1.7654 | 1.765 | 1.7647 |
| B05 | 1.4781 | 1.4782 | 1.4784 | 1.4796 |

## status — macro_f1 (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 0.3173 | 0.3173 | 0.3173 | 0.3173 |
| B02 | 0.8059 | 0.7408 | 0.6704 | 0.5379 |
| B03 | 0.4782 | 0.4782 | 0.4782 | 0.4782 |
| B04 | 0.4669 | 0.4669 | 0.4669 | 0.467 |
| B05 | 0.3546 | 0.3545 | 0.3545 | 0.3544 |

## status — log_loss (full population, mean over completed folds)

| model | h1 | h2 | h4 | h12 |
|---|---|---|---|---|
| B01 | 1.4767 | 1.4768 | 1.4771 | 1.4776 |
| B02 | 0.8012 | 1.069 | 1.3603 | 1.9166 |
| B03 | 2.1743 | 2.1744 | 2.1744 | 2.1741 |
| B04 | 2.2092 | 2.2091 | 2.2088 | 2.2077 |
| B05 | 0.2913 | 0.2913 | 0.2913 | 0.2914 |

## Figures

- figures/c3_01_baselines_by_task_horizon.png
- figures/c3_03_fold_stability_vs_B05.png
- figures/c3_04_station_error_distribution.png
- figures/c3_05_status_confusion_60min.png
- figures/c3_06_status_calibration_pr.png
- figures/c3_09_status_transitions.png
- figures/c3_07_disruption_activity_subgroups.png
- figures/c3_08_accuracy_cost.png
