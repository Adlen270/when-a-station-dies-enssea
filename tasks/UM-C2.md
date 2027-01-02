# UM-C2 — Advanced validation strategy and architecture experiment design (task file)

Owner: Claude (implementation; Colab L4 execution by Amine). Reviewer: ChatGPT. Decision: Amine. Status: **prepared, proposed for review**.
No forecasting model is trained in C2. C3 does not start before ChatGPT review and Amine's approval.
Code: `src/validation/` (folds, preprocess, audit, compare, predstore, robustness, strata, c2, c2_figures, run_c2, fold_od); tests `tests/test_validation.py`.

## UM-C2-A Temporal validation design (proposed, frozen pending approval)

- Outer splits (UM-C0-003, unchanged; UTC, end exclusive): train `[0, 29184)` 2024-11-01 to 2025-09-01; official validation `[29184, 35040)` Sep-Oct 2025; official test `[35040, 40896)` Nov-Dec 2025 (locked).
- Internal expanding walk-forward folds (UTC month starts), manifest `UM-C2-splits-v1` (`src/validation/folds.py`, written to `split_manifest.json` with a content hash):

| fold | train | validate |
|---|---|---|
| F1 | [0, 17376) Nov-Apr (181 d) | [17376, 20352) May (31 d) |
| F2 | [0, 20352) Nov-May | [20352, 23232) Jun (30 d) |
| F3 | [0, 23232) Nov-Jun | [23232, 26208) Jul (31 d) |
| F4 | [0, 26208) Nov-Jul | [26208, 29184) Aug (31 d) |

- The folds are fixed before any model result; they are not changed because of model performance. Feasibility: every fold trains on >= 181 days; each validation month has ~2,976 origins x 1,200 stations. Representativeness caveat: validation months are late spring and summer while the official validation is Sep-Oct and the test is Nov-Dec. The shift is quantified in UM-C2-A (`shift.csv`, `period_stats.csv`, figures c2_04 and c2_05) and is reported, not designed away.
- Purging: a target belongs to a period only if the origin and every target index are inside it (flow bin t+h-1, status instant t+h). Training origins therefore stop h steps (flow) or h+1 steps (status) before the boundary (`purging_table.csv`, figure c2_02). Validation origins may read earlier history (causally available input overlap, not target leakage). The same rule holds at the official train/validation and validation/test boundaries.
- Roles: F1-F4 = development. Official validation = confirmation of a limited number of pre-registered contenders. It has already been partly characterised in C0 audits and trivial-predictor smoke tests, so it is not completely unseen. Official test = final, frozen candidates only.
- Outputs: exact boundaries, valid origins and station-target cells by task x period x horizon x population (`coverage.csv`), missingness/class balance/activity per period, disruption event coverage, fold-local preprocessing drift, OD fold overlap; automated boundary tests (`tests/test_validation.py`, `UM-C2-B`).

## UM-C2-B Leakage and preprocessing adversarial audit

- Isolation: random perturbation of every row at or after a boundary must leave all batches bit-identical. This is checked for training batches of F1-F4 and the official train (L = 96 and 672), and for official-validation batches against the perturbed test.
- Checks:
  - target-boundary audit on every fold period;
  - planted boundary error must be detected;
  - malformed or protected-period splits are rejected;
  - causal probe of every loader input (future flow bins >= t and instants >= t+1 perturbed);
  - planted future feature must be detected;
  - fold-local preprocessing isolated, and a planted full-data normaliser must be detected;
  - seasonal reference isolated;
  - no retrospective input keys;
  - CPU/GPU equivalence with fold splits and fold-local statistics.
- Fold-local preprocessing (`FoldState`): flow mean/std, capacity reference, log-age scaling, static station features, activity strata, seasonal reference and OD graph are fitted on `[0, E)`. The cache versions (fitted on Nov-Aug) are permitted only in the confirmation protocol.
- OD graph: option 1 implemented. Fold-local OD matrices were rebuilt from raw trips; a trip counts only if both its start and end bins are inside `[0, E)` (`experiments/UM-C2/fold_od.npz`, sha256/16 `6df3f420742ab5fc`). The full-period matrix reproduces `OD_training_counts.npy` exactly (24,307,206 trips, 0 cells differ). Without a fold OD, `FoldState.apply(...).adjacency("od")` raises `PermissionError`. The geographic graph is training-free and stays static.
- Critical failures block C3 (`UM-C2-B/result.json: training_blocked`).
- Residual, non-removable dependencies are documented in `residual_dependencies.csv`:
  - fixed station universe selected with Nov-Aug activity;
  - C1 discovery used all training months, including the fold validation months, so selection bias is possible for C1-motivated components;
  - the official validation period has been partly characterised;
  - weather is excluded.

## UM-C2-C Selection-bias and overfitting control (proposed rules)

1. **Phases.**
   - Discovery = C1 (closed).
   - Development = F1-F4: baselines, features, components, hyperparameters, early stopping.
   - Confirmation = official validation, for at most **6 pre-registered contenders plus the required baseline comparators**. Each is evaluated once; no redesign after inspection. Any post-hoc change is a new exploratory configuration, counted and reported.
   - Final test = frozen candidates plus pre-registered comparators, once.
2. **Early stopping and selection data.** Early stopping uses an inner purged hold-out: the last 14 days of each fold's training window. The fold validation month is used only for scoring.
3. **Registry.** Every attempted configuration (including failures and negatives) gets a row in EXPERIMENTS.csv and `experiments/<id>/config.json` (with config and code hash), flagged planned or exploratory. Hyperparameter trials have a fixed budget per family (<= 8 trials per component family), and all trials are counted.
4. **Selection criterion.** For each task, the C0 primary metric (MAE and RMSE co-primary for flows; macro-F1 for status) is paired against the designated control on the pooled fold-validation days, using the block bootstrap with the block length chosen in UM-C2-D. Promotion requires:
   - the C0 decision rule (CI excludes 0 and relative gain >= 1%);
   - flows: MAE and RMSE both agree;
   - the same sign in >= 3 of 4 folds;
   - all four horizons reported (no horizon, station or seed selection).
5. **Multiplicity.**
   - Holm correction within each planned comparison family (program x task, across 4 horizons).
   - BH-FDR for exploratory subgroup screens, which never establish a claim.
   - Practical effect size (>= 1%) is always required.
6. **Seeds.** Screening uses 1 seed. Promoted configurations use 3 seeds; the decision is made on the seed mean, with the seed spread reported. An effect smaller than the seed spread is not claimed.
7. **Inconclusive results.** An inconclusive result is not equivalence. The simpler configuration is retained by default.
8. **Limits.** These rules reduce, but do not eliminate, overfitting and selection bias.

## UM-C2-D Metric and uncertainty framework

- C0 metrics preserved. Flows: MAE and RMSE co-primary, per task and horizon; secondary WAPE, station-macro nMAE, Poisson deviance, activity and disruption strata. Status: macro-F1 primary; secondary per-class precision/recall, balanced accuracy, average precision, log loss, Brier score, ECE, transitions.
- Paired methods (`src/validation/compare.py`) use sufficient statistics per resampling unit and paired resampling with identical units:
  - paired MAE, RMSE, WAPE, deviance, macro-F1, log loss and Brier;
  - non-overlapping or moving day-blocks;
  - event-cluster units for disruption populations;
  - station-community units for spatial sensitivity;
  - fold-level and pooled results.
- Zero reference values are marked `not evaluable`. Different coverage raises an error.
- Block length: chosen by the registered rule. Pick the smallest L in {1, 3, 7} days whose pooled CI width is >= 90% of the 7-day width, reported with the ACF and effective sample size of daily paired differences. These are measured with two trivial reference predictors that are not baselines. A single 31-day month gives only ~4 seven-day blocks, so development decisions use the 123 pooled fold days.
- Prediction storage: `PredictionSet` is keyed by origin x horizon x station, with metadata model, seed, fold and task. It rejects duplicated, missing or misordered keys, non-finite values and unnormalised probabilities. `assert_comparable` requires identical keys and target-mask fingerprints. Long-format export is available (station_id, origin, horizon, task, fold, model, seed).

## UM-C2-E Robustness and evaluation populations

- C0 populations preserved. Diagnostic strata:
  - input-safe: time of day, workday/weekend, freshness, condition, closure onset vs ongoing, distance ring to the nearest reported-closed station;
  - fold-local station groups: activity quintile, difficulty group (low-activity, empty-prone, full-prone), geographic Louvain community;
  - retrospective, used only for slicing: closure duration class, status transitions.
- Each stratum reports cells, days and event counts (`strata_coverage.csv`). Strata with fewer than 1,000 cells or 10 days are flagged.
- Corruption protocols (`src/validation/robustness.py`) act on historical inputs only. Targets are unchanged (tested). Scenarios are deterministic in (scenario, seed, origin), so every model sees identical corrupted cells:
  - random missing 5/10/20%;
  - contiguous 1/3/6 h gaps;
  - single or 12-station 24 h interruptions;
  - spatial clusters (0.5/1 km);
  - network gaps of 1/3 h.
- Simulated missingness is labelled `simulated` and is never mixed with real closures.
- Limitation: per-station flow history cannot be removed without a per-station flow-availability input channel. Proposed contract extension for C3: Amine's decision.

## Registered architecture research programs (executed only after C2 approval and C3 baselines)

Common rules:
- the frozen C2 protocol;
- same temporal encoder (chosen in C3 from the baseline portfolio), heads, optimiser, epochs and early-stopping rule within a comparison;
- parameter budgets matched within ±10% by width adjustment;
- identical populations;
- progressive fidelity: profiling, matched screening on F1-F4 (1 seed), full eligible population for promoted configurations, 3 seeds for confirmation;
- subset screening results are never presented as full-data benchmarks.

### UM-MTL — multi-task parameter sharing
- H-MTL1: arrivals and departures benefit from a shared temporal representation.
- H-MTL2: status needs task-specific processing of inventory information.
- H-MTL3: complete sharing may cause negative transfer.
- H-MTL4: selective sharing beats both complete sharing and independent models.
- C1 evidence: residual dep/arr correlation ~0.25; inventory constrains flow; fill and time-in-state are informative for status. Positive transfer has not been established.
- Portfolio:
  - M0 independent; M1 shared dep/arr encoder plus an independent status model; M2 fully shared encoder with 3 heads.
  - M3 partial sharing and M4 gated sharing run only if M0-M2 show a trade-off that justifies them.
- Diagnostics, only after trained references exist: per-task gradient cosine and magnitude imbalance by layer, horizon and condition; pairwise task experiments; HOA only if computationally valuable; fixed vs adaptive loss weighting only if imbalance is observed. Not adopted without evidence: PCGrad, GradNorm, MoE.
- Acceptance: a meaningful, stable improvement on designated tasks under the C2-C rule without unacceptable deterioration elsewhere. Unacceptable deterioration = a significant >= 1% loss on any task's primary metric at any horizon. All per-task trade-offs are reported; there is no combined score.

### UM-GRAPH — multi-graph spatial learning
- H-GRAPH1: spatial propagation beats temporal-only.
- H-GRAPH2: geographic and OD graphs are complementary.
- H-GRAPH3: deseasonalised behavioural edges add information beyond geography.
- H-GRAPH4: reliability-aware aggregation improves robustness.
- C1 evidence: geo/OD Jaccard 0.155; the OD edge excess over matched controls is small (0.013); seasonality inflates raw correlations; geographic disruption neighbours are confounded with distance.
- Portfolio: G0 temporal-only (matched-capacity MLP control), G1 geographic, G2 directed fold-local OD, G3 fold-local deseasonalised behavioural, G4 geo + OD, G5 best validated combination + reliability weights.
- Controls: degree-preserving random graphs and distance-matched random graphs. Factors to investigate: sparsity (k), weighting, directionality, separate vs combined transforms, receptive field, and performance during disruption and corruption.
- Graph fitting: fold-local only. OD comes from `fold_od.npz`; behavioural graphs are fitted on fold training rows.
- Acceptance: the multi-graph configuration must beat both the strongest single-graph control and G0 under the C2-C rule, and the random-graph controls must not explain the gain.

### UM-REGIME — dynamic regime modelling (lowest priority: all C1 regime findings rejected)
- H-REG1: calendar conditioning explains most useful regime structure.
- H-REG2: causally observable state adds information beyond the calendar.
- H-REG3: explicit dynamic adaptation helps specific difficult conditions.
- Portfolio:
  - R0 static and R1 calendar-conditioned.
  - R2 causal dynamic-state features runs only with evidence of unexplained regime-related weakness in C4 residuals.
  - R3 learned gating runs only if R2 is positive.
- Regimes are inferred only from information at the origin and fitted inside fold training rows. Not used without evidence: HMM, HSMM, BOCPD, dynamic graphs, MoE.
- Acceptance: beat the parameter-matched R1 under the frozen rule, and survive confirmation; otherwise keep R1 and record the negative result.

### Sequential policy
1. Baselines (C3).
2. Single-graph controls.
3. Multi-resolution and seasonal representations.
4. Multi-task sharing.
5. Multi-graph combinations.
6. Regime mechanisms (only if justified).
7. Interactions of validated components.
8. Final assembly.
9. Ablations and robustness.
10. Freeze and confirm.

There is no Cartesian product of components.

## Budget
- C2 checks: at most 3 compute units (UM-C2-P profiling is synthetic-loss timing only). Record the actual balance before and after; the remaining balance is not assumed to be 100.
- Future program costs are estimated from `UM-C2-P/cost_model.csv`. They are reported in GPU-hours and converted to units with the owner-recorded L4 rate.

## C2 acceptance checklist (all must hold before C3)
- Explicit splits and boundaries.
- Leakage tests pass.
- Fold-local preprocessing verified.
- OD provenance handled.
- Validation/test isolation enforced.
- Metrics verified on hand examples.
- Coverage checks block inconsistent comparisons.
- Paired uncertainty implemented and tested.
- Selection and confirmation rules registered.
- Three programs registered.
- Limitations documented.

## Decisions requiring Amine's approval
1. Fold design F1-F4 and the confirmation cap (6 contenders).
2. Block length (from UM-C2-D).
3. Final-test training window: train only, or retrain on train + validation with a fixed epoch count.
4. Per-station flow-availability channel (contract extension).
5. Inner 14-day early-stopping hold-out.
6. Compute allocation for C3-C6 from the measured cost model.
