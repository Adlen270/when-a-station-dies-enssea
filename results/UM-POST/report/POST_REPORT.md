# UM-POST — post-test supplementary analysis

**Status:** generated from stored results only. The C0–C7 campaign is closed; A3 RASP-Net remains the selected architecture. Nothing here reopens model selection. Development folds only (rows < 29184); no official validation or test rows were loaded by any GPU experiment. Simulated gaps are labelled as such.

## Compute ledger

- Spent (wall-clock, all sessions): **8.41 CU** at 2.73 CU/h; effective cap 12.00 CU (12 CU hard maximum, ≥ 3 CU protected).
- Plan: included POST-01, POST-02, POST-03, POST-04, POST-05; dropped to fit: POST-06.

## Experiments

| ID | experiment | state | note |
|---|---|---|---|
| POST-01 | Reliability ablation: normal q vs forced q = 1 (frozen A3 flow checkpoints, no retraining) | done | departures/F1; departures/F2; departures/F3; departures/F4; arrivals/F1; arrivals/F2; arrivals/F3; arrivals/F4 |
| POST-02 | A3-direct: explicit profile anchor replaced by a learned intercept | done | F1:done; F2:done; F3:done; F4:done |
| POST-03 | A3 initialisation sensitivity (seed 1) | done | F1:done; F2:done; F3:done; F4:done |
| POST-04 | B09 GRU initialisation sensitivity (seed 1) | done | F1:done; F4:done |
| POST-05 | STGCN graph ablation: diagonal self-only Chebyshev support | done | F1:done |
| POST-06 | Optional STGCN temporal replication (geographic graph, F4) | omitted (plan did not fit on upper estimates; POST-06 dropped first) |  |

## Checks

```json
{
 "label": "post-test supplementary analysis",
 "version": "UM-POST-v1",
 "mode": "run",
 "package_sha256": "cd671ea173cdec15a5ef82d8f3442f6ab83b538276eb27fe81b56daeaee8ad57",
 "torch": "2.14.1+cu130",
 "gpu": "NVIDIA L4",
 "drive_mount": {
  "proc_mounts_ro": true,
  "mounted_readonly_by_notebook": true,
  "options": [
   "ro",
   "nosuid",
   "nodev",
   "relatime",
   "user_id=0",
   "group_id=0"
  ]
 },
 "code_hashes": {
  "got": {
   "C3": "28ed78a8cd35b7d2",
   "C5": "6316f82526e35134",
   "C3B": "61b29299a4ca0988"
  },
  "expected": {
   "C3": "28ed78a8cd35b7d2",
   "C5": "6316f82526e35134",
   "C3B": "61b29299a4ca0988"
  },
  "ok": true
 },
 "reference": {
  "files": 38,
  "mismatched": [],
  "ok": true
 },
 "roots": {
  "C5": "/content/drive/MyDrive/UM-C5",
  "C3": "/content/drive/MyDrive/UM-C1-001/UM-C3",
  "C3B": "/content/drive/MyDrive/UM-C3B"
 },
 "preflight": {
  "folds": {
   "F1": {
    "train": [
     0,
     17376
    ],
    "validation": [
     17376,
     20352
    ]
   },
   "F2": {
    "train": [
     0,
     20352
    ],
    "validation": [
     20352,
     23232
    ]
   },
   "F3": {
    "train": [
     0,
     23232
    ],
    "validation": [
     23232,
     26208
    ]
   },
   "F4": {
    "train": [
     0,
     26208
    ],
    "validation": [
     26208,
     29184
    ]
   }
  },
  "fold_boundaries_ok": true,
  "boundary_checks": true,
  "c3_key_identity": {
   "verified": 8,
   "total": 8
  },
  "c5_checks": true,
  "data_identity": {
   "run": "c79e7e280bdf32ae",
   "reference": "c79e7e280bdf32ae",
   "ok": true,
   "split_ok": true
  },
  "key_parity": {
   "got": {
    "A3/departures/F1/s0": "96f7b21cdc9eb5d2",
    "B09/departures/F1/s0": "b8a8b4bc0723bf22",
    "B13/departures/F1/s0": "730d4ff75a5baf59"
   },
   "expected": {
    "A3/departures/F1/s0": "96f7b21cdc9eb5d2",
    "B09/departures/F1/s0": "b8a8b4bc0723bf22",
    "B13/departures/F1/s0": "730d4ff75a5baf59"
   },
   "ok": true
  },
  "a3_checkpoints": {
   "departures/F1": "ok",
   "departures/F2": "ok",
   "departures/F3": "ok",
   "departures/F4": "ok",
   "arrivals/F1": "ok",
   "arrivals/F2": "ok",
   "arrivals/F3": "ok",
   "arrivals/F4": "ok"
  },
  "q_intervention": {
   "clean": {
    "q": [
     1.0,
     1.0,
     1.0,
     1.0,
     1.0,
     1.0,
     1.0,
     1.0
    ],
    "max_diff_q_eq_1": 0.0,
    "max_diff_q_lt_1": null
   },
   "contiguous_gap_6h": {
    "q": [
     0.0,
     0.0,
     0.0,
     0.0,
     0.0,
     0.0,
     0.0,
     0.0
    ],
    "max_diff_q_eq_1": null,
    "max_diff_q_lt_1": 1.85419499874115
   },
   "ok": true
  },
  "stgcn_diagonal_support": {
   "n_params_B13": 1247940,
   "n_params_B13S": 1247940,
   "same_tensors": true,
   "node_layer_norms": 3,
   "ks": 3,
   "chebyshev_terms_x_minus_x_x": true,
   "expected_params_n1200": 1247940,
   "ok": true
  },
  "failures": [],
  "ok": true
 },
 "drive_unchanged": {
  "watched": [
   "/content/drive/MyDrive/UM-C5/jobs/A3",
   "/content/drive/MyDrive/UM-C5/config",
   "/content/drive/MyDrive/UM-C1-001/UM-C3/jobs/B09",
   "/content/drive/MyDrive/UM-C1-001/UM-C3/targets",
   "/content/drive/MyDrive/UM-C1-001/UM-C3/config",
   "/content/drive/MyDrive/UM-C3B/jobs"
  ],
  "files": 385,
  "changed": [],
  "ok": true
 }
}
```

## POST-01 — Reliability ablation: normal q vs forced q = 1 (frozen A3 flow checkpoints, no retraining)

Protocol: Same frozen checkpoint, same corrupted inputs and clean targets for both arms; only q in the local-route gate changes (model.att = False sets q = 1). Inference only.

| comparison (A vs B) | horizon | folds | MAE rel (95% CI) | RMSE rel (95% CI) | deviance rel (95% CI) | class |
|---|---|---|---|---|---|---|
| departures | clean: forced q=1 vs normal q | pooled | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| departures | clean: forced q=1 vs normal q | 1 | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| departures | clean: forced q=1 vs normal q | 2 | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| departures | clean: forced q=1 vs normal q | 4 | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| departures | clean: forced q=1 vs normal q | 12 | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| departures | network_gap_1h: forced q=1 vs normal q | pooled | 4 | +0.03% [-0.03%, +0.09%] | +0.41% [+0.33%, +0.49%] | +0.71% [+0.59%, +0.84%] | practically_equivalent — four-fold |
| departures | network_gap_1h: forced q=1 vs normal q | 1 | 4 | +0.12% [+0.03%, +0.19%] | +0.59% [+0.49%, +0.69%] | +1.03% [+0.86%, +1.21%] | practically_equivalent — four-fold |
| departures | network_gap_1h: forced q=1 vs normal q | 2 | 4 | +0.05% [-0.02%, +0.11%] | +0.46% [+0.37%, +0.54%] | +0.78% [+0.64%, +0.93%] | practically_equivalent — four-fold |
| departures | network_gap_1h: forced q=1 vs normal q | 4 | 4 | -0.00% [-0.06%, +0.05%] | +0.39% [+0.32%, +0.47%] | +0.69% [+0.57%, +0.82%] | practically_equivalent — four-fold |
| departures | network_gap_1h: forced q=1 vs normal q | 12 | 4 | -0.03% [-0.08%, +0.01%] | +0.19% [+0.14%, +0.23%] | +0.33% [+0.27%, +0.39%] | practically_equivalent — four-fold |
| departures | contiguous_gap_6h: forced q=1 vs normal q | pooled | 4 | -1.08% [-1.37%, -0.74%] | -1.15% [-1.59%, -0.56%] | -2.00% [-3.05%, -0.48%] | meaningfully_harmful — four-fold |
| departures | contiguous_gap_6h: forced q=1 vs normal q | 1 | 4 | -2.05% [-2.50%, -1.45%] | -2.19% [-2.82%, -1.35%] | -3.86% [-5.38%, -1.64%] | meaningfully_harmful — four-fold |
| departures | contiguous_gap_6h: forced q=1 vs normal q | 2 | 4 | -1.41% [-1.76%, -0.96%] | -1.56% [-2.09%, -0.85%] | -2.74% [-3.97%, -0.95%] | meaningfully_harmful — four-fold |
| departures | contiguous_gap_6h: forced q=1 vs normal q | 4 | 4 | -0.90% [-1.18%, -0.60%] | -0.84% [-1.26%, -0.28%] | -1.25% [-2.22%, +0.15%] | inconclusive — four-fold |
| departures | contiguous_gap_6h: forced q=1 vs normal q | 12 | 4 | +0.01% [-0.26%, +0.26%] | +0.05% [-0.17%, +0.30%] | +0.04% [-0.39%, +0.64%] | practically_equivalent — four-fold |
| arrivals | clean: forced q=1 vs normal q | pooled | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| arrivals | clean: forced q=1 vs normal q | 1 | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| arrivals | clean: forced q=1 vs normal q | 2 | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| arrivals | clean: forced q=1 vs normal q | 4 | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| arrivals | clean: forced q=1 vs normal q | 12 | 4 | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | +0.00% [+0.00%, +0.00%] | practically_equivalent — four-fold |
| arrivals | network_gap_1h: forced q=1 vs normal q | pooled | 4 | +0.17% [+0.14%, +0.20%] | +0.36% [+0.33%, +0.39%] | +0.47% [+0.40%, +0.53%] | practically_equivalent — four-fold |
| arrivals | network_gap_1h: forced q=1 vs normal q | 1 | 4 | +0.21% [+0.17%, +0.24%] | +0.42% [+0.37%, +0.47%] | +0.52% [+0.43%, +0.62%] | practically_equivalent — four-fold |
| arrivals | network_gap_1h: forced q=1 vs normal q | 2 | 4 | +0.20% [+0.17%, +0.23%] | +0.41% [+0.37%, +0.44%] | +0.52% [+0.44%, +0.59%] | practically_equivalent — four-fold |
| arrivals | network_gap_1h: forced q=1 vs normal q | 4 | 4 | +0.17% [+0.13%, +0.20%] | +0.37% [+0.34%, +0.40%] | +0.50% [+0.43%, +0.56%] | practically_equivalent — four-fold |
| arrivals | network_gap_1h: forced q=1 vs normal q | 12 | 4 | +0.10% [+0.05%, +0.14%] | +0.23% [+0.21%, +0.26%] | +0.35% [+0.30%, +0.39%] | practically_equivalent — four-fold |
| arrivals | contiguous_gap_6h: forced q=1 vs normal q | pooled | 4 | -0.51% [-0.72%, -0.25%] | -0.58% [-0.85%, -0.21%] | -1.65% [-2.31%, -0.65%] | practically_equivalent — four-fold |
| arrivals | contiguous_gap_6h: forced q=1 vs normal q | 1 | 4 | -1.17% [-1.43%, -0.84%] | -1.36% [-1.72%, -0.87%] | -3.68% [-4.64%, -2.24%] | inconclusive — four-fold |
| arrivals | contiguous_gap_6h: forced q=1 vs normal q | 2 | 4 | -0.70% [-0.93%, -0.41%] | -0.82% [-1.15%, -0.37%] | -2.27% [-3.08%, -1.04%] | inconclusive — four-fold |
| arrivals | contiguous_gap_6h: forced q=1 vs normal q | 4 | 4 | -0.28% [-0.48%, -0.04%] | -0.26% [-0.54%, +0.10%] | -0.92% [-1.54%, -0.01%] | practically_equivalent — four-fold |
| arrivals | contiguous_gap_6h: forced q=1 vs normal q | 12 | 4 | +0.11% [-0.15%, +0.35%] | +0.25% [+0.07%, +0.45%] | +0.53% [+0.22%, +0.92%] | practically_equivalent — four-fold |

Per-fold relative MAE (pooled horizons): departures | clean: forced q=1 vs normal q: F1 +0.00%, F2 +0.00%, F3 +0.00%, F4 +0.00%; departures | network_gap_1h: forced q=1 vs normal q: F1 +0.25%, F2 -0.02%, F3 +0.01%, F4 -0.09%; departures | contiguous_gap_6h: forced q=1 vs normal q: F1 +0.27%, F2 -3.33%, F3 -0.51%, F4 -0.93%; arrivals | clean: forced q=1 vs normal q: F1 +0.00%, F2 +0.00%, F3 +0.00%, F4 +0.00%; arrivals | network_gap_1h: forced q=1 vs normal q: F1 +0.42%, F2 +0.25%, F3 +0.11%, F4 -0.08%; arrivals | contiguous_gap_6h: forced q=1 vs normal q: F1 +1.08%, F2 -1.91%, F3 +0.03%, F4 -1.23%

## POST-02 — A3-direct: explicit profile anchor replaced by a learned intercept

Protocol: C5 reduced capacity, 4-epoch cap, patience 2, refit, seed 0: identical to the A3 control (C5 job keys).

| comparison (A vs B) | horizon | folds | MAE rel (95% CI) | RMSE rel (95% CI) | deviance rel (95% CI) | class |
|---|---|---|---|---|---|---|
| A3-direct vs A3 | pooled | 4 | -0.97% [-1.21%, -0.70%] | -0.84% [-1.11%, -0.53%] | -0.25% [-0.53%, +0.05%] | inconclusive — four-fold |
| A3-direct vs A3 | 1 | 4 | -1.14% [-1.41%, -0.84%] | -1.11% [-1.37%, -0.82%] | -0.44% [-0.71%, -0.16%] | meaningfully_harmful — four-fold |
| A3-direct vs A3 | 2 | 4 | -0.94% [-1.19%, -0.65%] | -0.79% [-1.05%, -0.49%] | -0.12% [-0.39%, +0.16%] | inconclusive — four-fold |
| A3-direct vs A3 | 4 | 4 | -0.93% [-1.17%, -0.66%] | -0.69% [-0.98%, -0.38%] | -0.10% [-0.38%, +0.20%] | inconclusive — four-fold |
| A3-direct vs A3 | 12 | 4 | -0.88% [-1.13%, -0.62%] | -0.77% [-1.06%, -0.45%] | -0.33% [-0.64%, +0.01%] | inconclusive — four-fold |
| A3-direct vs B09 | pooled | 4 | +1.33% [+1.06%, +1.58%] | +1.39% [+1.20%, +1.59%] | +2.10% [+1.90%, +2.31%] | meaningfully_beneficial — four-fold |

Per-fold relative MAE (pooled horizons): A3-direct vs A3: F1 +0.06%, F2 -3.36%, F3 -0.33%, F4 -0.35%; A3-direct vs B09: F1 +0.58%, F2 -0.23%, F3 +2.62%, F4 +2.20%

## POST-03 — A3 initialisation sensitivity (seed 1)

Protocol: Identical to C5 A3 except seed 1 (seed sets initialisation and mini-batch order).

| comparison (A vs B) | horizon | folds | MAE rel (95% CI) | RMSE rel (95% CI) | deviance rel (95% CI) | class |
|---|---|---|---|---|---|---|
| A3 seed 1 vs A3 seed 0 | pooled | 4 | +1.06% [+0.80%, +1.33%] | +0.06% [-0.15%, +0.30%] | -0.07% [-0.30%, +0.17%] | inconclusive — four-fold |
| A3 seed 1 vs A3 seed 0 | 1 | 4 | +1.05% [+0.79%, +1.31%] | -0.04% [-0.23%, +0.15%] | -0.20% [-0.43%, +0.02%] | inconclusive — four-fold |
| A3 seed 1 vs A3 seed 0 | 2 | 4 | +1.02% [+0.77%, +1.28%] | +0.08% [-0.10%, +0.28%] | -0.04% [-0.26%, +0.17%] | inconclusive — four-fold |
| A3 seed 1 vs A3 seed 0 | 4 | 4 | +0.97% [+0.72%, +1.21%] | +0.13% [-0.07%, +0.35%] | -0.00% [-0.21%, +0.21%] | inconclusive — four-fold |
| A3 seed 1 vs A3 seed 0 | 12 | 4 | +1.21% [+0.87%, +1.57%] | +0.07% [-0.23%, +0.42%] | -0.03% [-0.36%, +0.33%] | inconclusive — four-fold |
| A3 seed 1 vs B09 seed 0 | pooled | 4 | +3.31% [+3.10%, +3.54%] | +2.27% [+2.07%, +2.50%] | +2.27% [+2.05%, +2.54%] | meaningfully_beneficial — four-fold |
| A3 seed 1 vs B09 seed 0 | 1 | 4 | +3.15% [+2.90%, +3.43%] | +1.28% [+1.04%, +1.56%] | +1.38% [+1.11%, +1.71%] | meaningfully_beneficial — four-fold |
| A3 seed 1 vs B09 seed 0 | 2 | 4 | +3.15% [+2.94%, +3.37%] | +1.70% [+1.48%, +1.96%] | +1.83% [+1.58%, +2.12%] | meaningfully_beneficial — four-fold |
| A3 seed 1 vs B09 seed 0 | 4 | 4 | +3.03% [+2.85%, +3.23%] | +2.24% [+2.04%, +2.47%] | +2.25% [+2.01%, +2.51%] | meaningfully_beneficial — four-fold |
| A3 seed 1 vs B09 seed 0 | 12 | 4 | +3.90% [+3.59%, +4.19%] | +3.64% [+3.31%, +3.89%] | +3.52% [+3.27%, +3.79%] | meaningfully_beneficial — four-fold |
| A3 seed 0 vs B09 seed 0 (reference) | pooled | 4 | +2.28% [+1.98%, +2.56%] | +2.21% [+1.91%, +2.50%] | +2.34% [+2.00%, +2.68%] | meaningfully_beneficial — four-fold |

Per-fold relative MAE (pooled horizons): A3 seed 1 vs A3 seed 0: F1 +3.89%, F2 -0.19%, F3 +0.36%, F4 +0.26%; A3 seed 1 vs B09 seed 0: F1 +4.39%, F2 +2.84%, F3 +3.29%, F4 +2.79%; A3 seed 0 vs B09 seed 0 (reference): F1 +0.52%, F2 +3.02%, F3 +2.94%, F4 +2.53%

## POST-04 — B09 GRU initialisation sensitivity (seed 1)

Protocol: Original C3 B09 protocol (8-epoch cap, patience 2, refit), seed 1; two folds only: descriptive, not four-fold.

| comparison (A vs B) | horizon | folds | MAE rel (95% CI) | RMSE rel (95% CI) | deviance rel (95% CI) | class |
|---|---|---|---|---|---|---|
| B09 seed 1 vs B09 seed 0 | pooled | 2 | -0.77% [-1.11%, -0.49%] | -0.22% [-0.49%, +0.06%] | -0.45% [-0.71%, -0.19%] | inconclusive — descriptive (2/4 folds; not four-fold confirmation) |
| B09 seed 1 vs B09 seed 0 | 1 | 2 | +0.56% [+0.27%, +0.82%] | +0.02% [-0.21%, +0.26%] | -0.04% [-0.31%, +0.22%] | practically_equivalent — descriptive (2/4 folds; not four-fold confirmation) |
| B09 seed 1 vs B09 seed 0 | 2 | 2 | +0.10% [-0.23%, +0.38%] | -0.02% [-0.27%, +0.24%] | -0.15% [-0.43%, +0.10%] | practically_equivalent — descriptive (2/4 folds; not four-fold confirmation) |
| B09 seed 1 vs B09 seed 0 | 4 | 2 | -1.00% [-1.38%, -0.69%] | -0.51% [-0.73%, -0.27%] | -0.59% [-0.82%, -0.37%] | inconclusive — descriptive (2/4 folds; not four-fold confirmation) |
| B09 seed 1 vs B09 seed 0 | 12 | 2 | -2.62% [-3.09%, -2.21%] | -0.35% [-0.78%, +0.08%] | -0.98% [-1.37%, -0.57%] | meaningfully_harmful — descriptive (2/4 folds; not four-fold confirmation) |
| A3 seed 0 vs B09 seed 1 | pooled | 2 | +2.32% [+1.66%, +2.90%] | +2.02% [+1.34%, +2.59%] | +2.56% [+1.99%, +3.12%] | inconclusive — descriptive (2/4 folds; not four-fold confirmation) |
| A3 seed 0 vs B09 seed 1 | 1 | 2 | +0.68% [+0.00%, +1.23%] | +0.64% [-0.09%, +1.24%] | +1.19% [+0.58%, +1.81%] | inconclusive — descriptive (2/4 folds; not four-fold confirmation) |
| A3 seed 0 vs B09 seed 1 | 2 | 2 | +1.38% [+0.69%, +1.96%] | +1.09% [+0.38%, +1.68%] | +1.72% [+1.12%, +2.29%] | inconclusive — descriptive (2/4 folds; not four-fold confirmation) |
| A3 seed 0 vs B09 seed 1 | 4 | 2 | +2.43% [+1.69%, +3.09%] | +2.17% [+1.47%, +2.71%] | +2.60% [+2.01%, +3.15%] | inconclusive — descriptive (2/4 folds; not four-fold confirmation) |
| A3 seed 0 vs B09 seed 1 | 12 | 2 | +4.55% [+3.99%, +5.16%] | +3.86% [+3.11%, +4.49%] | +4.51% [+3.97%, +5.06%] | meaningfully_beneficial — descriptive (2/4 folds; not four-fold confirmation) |
| A3 seed 0 vs B09 seed 0 (same folds, reference) | pooled | 2 | +1.56% [+1.08%, +1.93%] | +1.80% [+1.35%, +2.15%] | +2.12% [+1.66%, +2.49%] | meaningfully_beneficial — descriptive (2/4 folds; not four-fold confirmation) |

Per-fold relative MAE (pooled horizons): B09 seed 1 vs B09 seed 0: F1 +0.83%, F4 -2.27%; A3 seed 0 vs B09 seed 1: F1 -0.32%, F4 +4.69%; A3 seed 0 vs B09 seed 0 (same folds, reference): F1 +0.52%, F4 +2.53%

## POST-05 — STGCN graph ablation: diagonal self-only Chebyshev support

Protocol: C3B diagnostic protocol (3-epoch cap, no refit, inner-holdout checkpoint). Control B13 (geographic) and B09NR (B09 inner checkpoint, no refit) are matched; A3 (4 epochs + refit) is not matched. One fold: descriptive.

| comparison (A vs B) | horizon | folds | MAE rel (95% CI) | RMSE rel (95% CI) | deviance rel (95% CI) | class |
|---|---|---|---|---|---|---|
| geographic STGCN vs diagonal STGCN | pooled | 1 | +0.25% [+0.19%, +0.31%] | +0.34% [+0.28%, +0.39%] | +0.48% [+0.42%, +0.56%] | practically_equivalent — descriptive (1/4 folds; not four-fold confirmation) |
| geographic STGCN vs diagonal STGCN | 1 | 1 | +0.37% [+0.24%, +0.54%] | +0.74% [+0.67%, +0.85%] | +1.19% [+1.12%, +1.23%] | practically_equivalent — descriptive (1/4 folds; not four-fold confirmation) |
| geographic STGCN vs diagonal STGCN | 2 | 1 | +0.07% [-0.11%, +0.27%] | +0.47% [+0.28%, +0.64%] | +0.62% [+0.49%, +0.73%] | practically_equivalent — descriptive (1/4 folds; not four-fold confirmation) |
| geographic STGCN vs diagonal STGCN | 4 | 1 | +0.34% [+0.25%, +0.46%] | +0.35% [+0.16%, +0.52%] | +0.33% [+0.30%, +0.39%] | practically_equivalent — descriptive (1/4 folds; not four-fold confirmation) |
| geographic STGCN vs diagonal STGCN | 12 | 1 | +0.23% [-0.04%, +0.52%] | -0.12% [-0.40%, +0.16%] | -0.13% [-0.39%, +0.19%] | practically_equivalent — descriptive (1/4 folds; not four-fold confirmation) |
| diagonal STGCN vs B09NR (matched no-refit GRU) | pooled | 1 | +1.64% [+0.99%, +2.22%] | +3.27% [+2.74%, +4.07%] | +4.76% [+4.26%, +5.46%] | meaningfully_beneficial — descriptive (1/4 folds; not four-fold confirmation) |
| diagonal STGCN vs B09NR (matched no-refit GRU) | 1 | 1 | +1.89% [+1.21%, +2.47%] | +2.82% [+2.32%, +3.46%] | +4.25% [+3.91%, +4.63%] | meaningfully_beneficial — descriptive (1/4 folds; not four-fold confirmation) |
| diagonal STGCN vs B09NR (matched no-refit GRU) | 2 | 1 | +1.86% [+1.10%, +2.57%] | +3.02% [+2.37%, +3.97%] | +4.76% [+4.22%, +5.47%] | meaningfully_beneficial — descriptive (1/4 folds; not four-fold confirmation) |
| diagonal STGCN vs B09NR (matched no-refit GRU) | 4 | 1 | +1.60% [+0.76%, +2.33%] | +3.36% [+2.61%, +4.45%] | +5.09% [+4.34%, +6.11%] | meaningfully_beneficial — descriptive (1/4 folds; not four-fold confirmation) |
| diagonal STGCN vs B09NR (matched no-refit GRU) | 12 | 1 | +1.25% [+0.79%, +1.63%] | +3.80% [+3.38%, +4.44%] | +4.91% [+4.20%, +5.80%] | meaningfully_beneficial — descriptive (1/4 folds; not four-fold confirmation) |
| geographic STGCN vs B09NR (historical) | pooled | 1 | +1.89% [+1.21%, +2.50%] | +3.61% [+3.10%, +4.38%] | +5.22% [+4.69%, +5.97%] | meaningfully_beneficial — descriptive (1/4 folds; not four-fold confirmation) |
| diagonal STGCN vs A3 (unmatched: A3 4 epochs + refit) | pooled | 1 | +5.38% [+3.54%, +7.45%] | +1.58% [-0.34%, +3.86%] | +2.34% [+0.60%, +4.16%] | inconclusive — descriptive (1/4 folds; not four-fold confirmation) |

Per-fold relative MAE (pooled horizons): geographic STGCN vs diagonal STGCN: F1 +0.25%; diagonal STGCN vs B09NR (matched no-refit GRU): F1 +1.64%; geographic STGCN vs B09NR (historical): F1 +1.89%; diagonal STGCN vs A3 (unmatched: A3 4 epochs + refit): F1 +5.38%

## Reading rules

- Relative difference (B − A)/B: positive means A is better. Classes follow the frozen campaign rule (day-block bootstrap L = 7, B = 1000; ±1% margin; Bonferroni m = 1 pooled, m = 4 per horizon within each comparison).
- Fewer than four folds: descriptive only, never four-fold confirmation. Negative, equivalent and inconclusive results are reported as found.
- POST-05 measures the benefit of explicit graph propagation in this STGCN configuration; it is not proof that capacity alone explains the STGCN F1 result (the diagonal support leaves the parameter count unchanged but makes the three Chebyshev weight blocks act as one per-station channel mixing).
