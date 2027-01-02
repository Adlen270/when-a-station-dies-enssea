# UM-C4 run configuration (registered before execution)

Experiment: UM-C4 — Residual Intelligence and Evidence-Based Architecture Discovery. Code: `src/diagnostics/` (version
`UM-C4-diagnostics-v1`). Entry: `UM-C4_Residual_Intelligence.ipynb` → `src.diagnostics.runner.main`.

## Inputs (read only)
- Cache: verified UM-C0-003 cache restored from `MyDrive/UM-C1-001/` (`setup.prepare`), training rows `[0, 29184)` only.
- C3 (refit models B01–B06, B09; all folds, 3 tasks, seed 0): `MyDrive/UM-C1-001/UM-C3/` (fallback `MyDrive/UM-C3/`).
- C3B (no-refit B13/B14/B15 + B09NR; expected F1, arrivals/departures, seed 0, 3-epoch cap): `MyDrive/UM-C3B/`.
- UM-C2 fold-local OD (`experiments/UM-C2/fold_od.npz`, packaged).

## Settings (defaults, `src/diagnostics/config.py::SETTINGS`)
| setting | value | meaning |
|---|---|---|
| units_budget / units_per_hour | 7.0 CU / 2.73 CU/h | C4 cap ≈ 154 min wall-clock (all C4 sessions, setup included) |
| reserve_minutes | 12 | kept for report + saving; no investigation starts inside it |
| folds / discovery_fold | F1–F4 / F1 | replication across the frozen UM-C2 folds |
| fit_days, probe_stride, probe_iters | 56 days, 3, 60 | direct probes: last 56 days of the fold training window, every 3rd origin, L-BFGS 60 iterations |
| boot | 500 | paired day-block bootstrap replicates |
| graph_k | 10 | top-k for OD / residual / functional / random graphs |
| infer_stride | 2 | frozen-checkpoint interventions use every 2nd outer-month origin (all stations, all horizons) |
| occlusion_folds / corruption_folds | F1, F3 / F1 | frozen B09 (C3 refit); C3B models on F1 |
| pilot_steps / pilot_probe_every / pilot_batch | 150 / 50 / 8 | shared-encoder gradient pilot (F1 inner window) |
| threshold | 0.01 | registered practical threshold (C2) |

## Execution order and preflight estimate
A → G → E → H_obs → B → C → F → D → B_occlusion → C_replacement → H_corruption (existing predictions first). The preflight
writes measured unit costs (`preflight/preflight.json`: probe seconds, B09 inference origins/s) and per-investigation
minute estimates. Each investigation is gated on the remaining budget minus the reserve.

## Integrity rules (enforced in code)
- STOP (Critical): stored targets differ from cache targets; eligible targets outside the outer month; C3 vs C3B target or
  population mask mismatch; prediction origins differ from target origins; hooked inputs differ from C3 inputs.
- Excluded and recorded: missing/interrupted jobs, SHA-256 mismatch with MANIFEST, wrong shape, non-finite/invalid values in
  the population, recorded full-population metric not reproduced, checkpoint that does not reproduce its stored OOF.
- Residual corrections are cross-fitted by alternating weeks inside the outer month; direct probes are fitted in the fold
  training window; graphs, profiles and thresholds use only `[0, E)`; no graph uses outer-month residuals.
- Oracle selection is labelled non-deployable; the deployable ensemble uses weights from the previous fold's outer month.

## Outputs
`MyDrive/UM-C4/`: `preflight/`, `investigations/<inv>/` (CSV/JSON tables, `figures/*.png|pdf`, `partial/`), `progress.json`,
`ledger.json`, `report/` (register CSV/JSON, prioritisation, paper map, figure index, `UM-C4_REPORT.md`, decision diagram),
`UM-C4_review.zip` (no predictions, checkpoints or arrays).

## Corrections after ChatGPT implementation review (2026-12-26)
1. **Evidence classes.**
   - **`retrospective_exploratory`:** alternating-week cross-fitted corrections and regime gating, i.e. B5, B6, C-graph, E2–E4,
     F1 and F-gate. Later weeks correct earlier ones, so these are NOT chronological forecasting gains. Their status is
     capped at `requires_C5_confirmation` (`config.cap_status`), and they rank below chronological evidence.
   - **`chronological_exploratory`:** A2, B2–B4 and G2, fitted strictly before the evaluated period.
   - **`frozen_intervention_exploratory`** and **`descriptive_exploratory`:** everything else.
   - No C4 finding is confirmatory (`confirmatory = False`). A deployable gain must be shown with strictly chronological
     training and evaluation in C5.
2. **Uncertainty.** C4 intervals are paired day-block bootstraps per fold and horizon only (no Holm, no C2 station-community or
   event sensitivity). They are labelled `uncertainty_protocol = exploratory: ...` in the register and the report.
3. **Budget gate.** Before each investigation starts, the runner compares the time it will need with the time available:
   - **time needed** = the measured preflight estimate × max(1, observed/estimated runtime ratio of the completed
     investigations) × 1.25 (`estimate_margin`);
   - **time available** = the remaining C4 budget minus the 12 min report reserve.

   If it does not fit, the investigation is not started, is recorded as `skipped_budget`, and the runner tries the next
   (possibly cheaper) one. `preflight.json` records which estimates are measured and which are assumed (`estimate_basis`).
   The budget checks that run inside each investigation are unchanged.

## Package 2: F4 masked horizon boundary repair (2026-12-26)

The first Colab preflight reported a CUDA device-side assertion after successful cache
verification. C4's development tensors end at row 29184. Stored origins include the
whole outer month, including origins whose longer-horizon targets are masked out.
Preflight had gathered these indices before masking. Package 2 validates eligibility
and index bounds on the host and gathers only eligible target rows. Residual calendar
lookups and temporal/correction probes also exclude the entirely masked target rows
before indexing, with placeholders for unscored rows only. No valid target, mask,
split, baseline code, model checkpoint, or recorded prediction is changed. Failed
preflight time is saved to the ledger when possible. Reset the CUDA runtime before
restarting. No C4 scientific result has been produced by the failed preflight.
