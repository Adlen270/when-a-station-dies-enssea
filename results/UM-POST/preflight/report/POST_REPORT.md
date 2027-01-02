# UM-POST — post-test supplementary analysis

**Status:** generated from stored results only. The C0–C7 campaign is closed; A3 RASP-Net remains the selected architecture. Nothing here reopens model selection. Development folds only (rows < 29184); no official validation or test rows were loaded by any GPU experiment. Simulated gaps are labelled as such.

## Compute ledger

- Spent (wall-clock, all sessions): **0.43 CU** at 2.73 CU/h; effective cap 12.00 CU (12 CU hard maximum, ≥ 3 CU protected).
- Plan: included POST-01, POST-02, POST-03, POST-04, POST-05; dropped to fit: POST-06.

## Experiments

| ID | experiment | state | note |
|---|---|---|---|
| POST-01 | Reliability ablation: normal q vs forced q = 1 (frozen A3 flow checkpoints, no retraining) | not run |  |
| POST-02 | A3-direct: explicit profile anchor replaced by a learned intercept | not run |  |
| POST-03 | A3 initialisation sensitivity (seed 1) | not run |  |
| POST-04 | B09 GRU initialisation sensitivity (seed 1) | not run |  |
| POST-05 | STGCN graph ablation: diagonal self-only Chebyshev support | not run |  |
| POST-06 | Optional STGCN temporal replication (geographic graph, F4) | not run |  |

## Checks

```json
{
 "label": "post-test supplementary analysis",
 "version": "UM-POST-v1",
 "mode": "preflight",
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

## Reading rules

- Relative difference (B − A)/B: positive means A is better. Classes follow the frozen campaign rule (day-block bootstrap L = 7, B = 1000; ±1% margin; Bonferroni m = 1 pooled, m = 4 per horizon within each comparison).
- Fewer than four folds: descriptive only, never four-fold confirmation. Negative, equivalent and inconclusive results are reported as found.
- POST-05 measures the benefit of explicit graph propagation in this STGCN configuration; it is not proof that capacity alone explains the STGCN F1 result (the diagonal support leaves the parameter count unchanged but makes the three Chebyshev weight blocks act as one per-station channel mixing).
