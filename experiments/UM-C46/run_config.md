# UM-C4.6 run configuration (registered 2026-12-26, before execution)

**Experiment:** UM-C4.6, Final Targeted Architecture Discovery.
- **Code:** `src/architecture_discovery/`, version `UM-C46-discovery-v1`. It reuses, unchanged, the verified C4 loaders,
  features and graphs (`src/diagnostics/`, 36ce623c685b2b22) and the C4.5 statistics, cells and GLM
  (`src/conditional/`, 9f88be5886900412).
- **Entry point:** `UM-C46_Architecture_Discovery.ipynb` → `src.architecture_discovery.runner.main`.
- **Pre-registration:** `tasks/UM-C46.md` and `src/architecture_discovery/config.py::PREREG`.

## Inputs (read only)
- **Cache:** the verified UM-C0-003 cache restored from `MyDrive/UM-C1-001/`. Only rows [0, 29184) are used.
- **C3 OOF predictions and targets:** B02, B05 and B09 only; F1–F4; three tasks; seed 0. Read from
  `MyDrive/UM-C1-001/UM-C3/`, falling back to `MyDrive/UM-C3/`. Each array is verified (SHA-256, shape, values,
  metrics) and mirrored to `/content/c46_local`.
- **UM-C2 fold-local OD:** `experiments/UM-C2/fold_od.npz` (packaged).
- C3B and earlier C4/C4.5 results are **not** inputs. Their findings enter only the consolidated matrix, as text
  (`config.COMPONENTS`).

## Settings
| setting | value | meaning |
|---|---|---|
| units_budget / units_per_hour | 3.0 CU / 2.73 CU/h | hard cap ≈ 66 min wall-clock across all C4.6 sessions, setup and report included |
| reserve_minutes / estimate_margin / min_start_minutes | 6 / 1.25 / 3 | report reserve; margin on profiled projections; minimum to start an investigation |
| gate_fit_cells / gate_steps / gate_lr / gate_ridge | 100,000 / 100 / 0.05 / 1e-3 | A: deterministic stratified sample per fit (identical cells for every fitted method); Adam steps |
| resid_fit_cells / resid_windows / graph_k | 200,000 / (1, 4, 12) / 10 | B: fit cells per task × horizon from earlier months; residual windows (bins); graph top-k |
| fit_days / fit_stride / newton_iters / ridge | 56 / 3 / 12 / 1e-3 | C: probe fit window [E − 56 d, E), every 3rd origin, penalised Newton |
| boot | 1000 | paired day-block bootstrap (L = 7 flows, 3 status), calendar days, fold-stratified; < 5 informative blocks → inconclusive |

## Order, profiling and budget
- **Preflight:**
  - audit of C3 artifacts;
  - fold boundaries: train [0, E_k), consecutive outer months, all rows < 29,184;
  - stored targets equal cache targets (Critical on any mismatch);
  - coverage of B02/B05/B09 × F1–F4 × 3 tasks;
  - missing items are listed, never filled.
- **Investigations** run in the order A → B → C. Each starts only if at least 3 minutes remain beyond the 6-minute
  reserve. Each investigation times its first complete unit:
  - A: one fit + full evaluation;
  - B: one outer month;
  - C: one fold.

  It then projects the remainder × 1.25. If the projection exceeds the available budget, the investigation stops as
  `partial_budget_stop` and keeps its completed tables. A budget check also runs before every fold and horizon.
- **No automatic increase** of sample size, steps or model size.

## Planning estimate (not measured on the L4)
`preflight/preflight.json` and each investigation's profile (in `progress.json`) are authoritative. The estimate below
is anchored on C4.5's measured L4 unit costs:
- prediction load: 345 s for 11 models;
- gate on 500k cells: 29.3 s for 300 steps;
- representation fit: 0.31 s.

| part | minutes |
|---|---|
| setup and preflight (3 models only) | 6–10 |
| A (36 fits of 100k cells × 100 steps, full-month inference, condition codes) | 5–10 |
| B (8 outer months, 7 correctors × 4 horizons) | 3–8 |
| C (384 GLM probes + full-month evaluation) | 5–10 |
| report | 1–2 |

**Total ≈ 20–40 min ≈ 0.9–1.8 CU**, under the 3.0 CU cap.

## Integrity rules (enforced in code and tests)
- **Stop on contract violations.** A fold-boundary violation, a target or row misalignment, or an eligible target
  outside its period stops the run (Critical).
- **Strict chronology in A.**
  - The strongest-model choice, blend weights, gate parameters and disagreement terciles use only folds that precede
    the evaluated fold. F1 is never evaluated.
  - Every condition code is origin-observable, computed with the cell's own fold features.
- **Residual maturity in B.** A residual from bin b is usable at origin t only if b ≤ t − 1, and only within the same
  outer month (same B09 model).
  - Origins with fewer than 12 bins of history are excluded uniformly from every comparator and counted.
  - So are cells without matured own or neighbourhood residuals. Nothing is imputed.
- **Causal features in C.** Every C feature uses flow bins ≤ o − 1 (asserted). The profile and station level use
  only [0, E).
- **Identical cells for every comparison.** Evaluation uses the entire eligible population; masked NaN/Inf never reach
  the statistics.
- **Acceptance (C2 rule).** A comparison passes only if all of the following hold:
  - verdict "A better" with ≥ 1% gain and a relative-gain CI above 0. For flows this applies to MAE **and** RMSE; for
    status, to macro-F1, with no deterioration in log loss or Brier;
  - Holm-adjusted pass within its declared family;
  - favourable in ≥ 3 folds out of 3 (A, B) or 4 (C);
  - ≥ 3 evaluated folds and ≥ 5 informative blocks.

  Families are small enough to be passable at B = 1000 (≤ 50 comparisons; tested).
- **Evidence classes.** A and B are `chronological_stacking_limited`, capped at `requires_C5_confirmation`; C is
  `chronological_probe`. Nothing is confirmatory.
