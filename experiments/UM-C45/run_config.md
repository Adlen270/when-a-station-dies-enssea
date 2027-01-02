# UM-C4.5 run configuration (registered before execution)

**Experiment:** UM-C4.5, Conditional Predictive Intelligence and Architecture Discovery.
- **Code:** `src/conditional/`, version `UM-C45-conditional-v2` (package 2: review corrections, see `tasks/UM-C45.md`). It reuses verified C4 loaders, features and graphs from
  `src/diagnostics/`, unchanged.
- **Entry point:** `UM-C45_Conditional_Intelligence.ipynb` → `src.conditional.runner.main`.
- **Pre-registration:** `tasks/UM-C45.md` and `src/conditional/config.py::PREREG`.

## Inputs (read only)
- **Cache:** the verified UM-C0-003 cache restored from `MyDrive/UM-C1-001/`. Only rows [0, 29184) are used.
- **C3 OOF predictions and targets** (B01–B06, B09; F1–F4; three tasks; seed 0): `MyDrive/UM-C1-001/UM-C3/`, with
  fallback `MyDrive/UM-C3/`.
- **C3B** (B13, B14, B15 and B09NR; F1 flows): `MyDrive/UM-C3B/`. Used only by A's descriptive C3B comparison.
- **UM-C2 fold-local OD:** `experiments/UM-C2/fold_od.npz` (packaged).
- C4 results are **not** inputs.

## Settings (`SETTINGS`)
| setting | value | meaning |
|---|---|---|
| units_budget / units_per_hour | 3.5 CU / 2.73 CU/h | hard cap ≈ 77 min wall-clock across all C4.5 sessions, setup included |
| reserve_minutes / estimate_margin | 6 / 1.25 | report reserve; margin on measured estimates |
| folds | F1–F4 | C2 folds; train [0, E_k), outer month [E_k, E_k+1) |
| fit_days / fit_stride / newton_iters / ridge | 56 / 3 / 12 / 1e-3 | probe fit window [E − 56 d, E), every 3rd origin, penalised Newton |
| boot | 1000 | paired day-block bootstrap (L = 7 flows, 3 status) on calendar days, stratified by fold; < 5 informative blocks → inconclusive |
| spatial_h / corrupt_frac / corrupt_bins / graph_k | (1, 4, 12) / 0.10 / 12 / 10 | B horizons, simulated corruption, graph top-k |
| gate_fit_cells / gate_steps / gate_lr / gate_ridge | 4,000,000 / 300 / 0.05 / 1e-3 | A gate: uniform subsample of earlier-fold cells (recorded) |
| pilot_steps / pilot_seeds / pilot_batch / pilot_holdout | 300 / (0, 1) / 8 / 96 | C and E pilots on the F1 inner window |
| pilot_probe_every / pilot_affinity_every / param_tol | 10 / 50 / 0.05 | gradient statistics cadence; parameter matching ±5% |

## Order and gate
- **Preflight:**
  - audit of C3 and C3B artifacts;
  - fold-boundary checks against the frozen folds;
  - target and row alignment (Critical on mismatch);
  - coverage;
  - measured unit costs (B graph build, fit set, evaluation chunk with subgroup statistics; C representation fit;
    D per-state fit; A gate on 500k cells; a 3-encoder pilot step);
  - per-investigation estimates, each including a 1.5 min post-processing allowance.
- **Investigations:** run in priority order **B → C → A → D → E**. Each starts only if
  `estimate × max(1, observed/estimated) × 1.25 ≤ remaining − reserve`; otherwise it is recorded as `skipped_budget`
  and cheaper investigations may still run.

## Planning estimate (not measured on the L4)
The preflight's `preflight/preflight.json` is authoritative. The planning range below is anchored on C4's measured L4
costs (setup and preflight about 9 min; a 1,200-station GLM probe fit about 6.5 s; C4 spatial probes 3 min):

| part | minutes |
|---|---|
| setup and preflight | 8–12 |
| B | 15–25 |
| C | 5–10 |
| A | 5–10 |
| D | 4–8 |
| E | 4–8 |
| report | 1–2 |

**Total ≈ 45–75 min ≈ 2.0–3.4 CU.**

## Integrity rules (enforced in code)
- **STOP (Critical):**
  - stored targets differ from cache targets;
  - eligible targets fall outside the outer month;
  - C targets of departures and arrivals have different origins;
  - prediction origins differ from target origins.
- **Excluded and recorded:** missing or interrupted jobs, a SHA-256 mismatch, wrong shape, non-finite values in the
  population.
- **Fitted strictly before the evaluated period:** fit windows (`cells.fit_origins`), graphs, profiles, thresholds,
  transition rates and discrepancy history; stacking weights use earlier folds only.
- **Origin features use only data observed by the origin.** Future-invariance is tested on the real cache.
