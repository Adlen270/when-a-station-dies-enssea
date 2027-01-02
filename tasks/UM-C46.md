# UM-C4.6 — Final Targeted Architecture Discovery

**Status:** implemented and tested locally (CPU, 16-station real-cache fixture). Awaiting Amine's L4 execution.
**Owner:** Amine. **Implementation:** Claude. **Independent review:** ChatGPT.
**Registered:** 2026-12-26, before any C4.6 result. C5 stays blocked until ChatGPT reviews the C4.6 results and Amine
approves the architecture.

## Starting evidence (must be respected)
- C4 horizon fusion: +2.52% vs B09.
- C45-A: not run (> 6 h estimate).
- C45-B: 0/60 global comparisons; best subgroup gain over the controls ~0.9%.
- Gating gain is negligible.
- Structured (Q, p) / (Q, N) flow targets: not accepted.
- Flow sharing improved the losses, but not MAE or macro-F1 consistently.
- D transition heads: not accepted.

Exploratory findings are not established generalization.

## Pre-registration
The executable form is `src/architecture_discovery/config.py::PREREG` (plus `SECONDARY_RULE`, `COMPONENTS` and
`DECISIONS`). Settings are in `experiments/UM-C46/run_config.md`.

### C46-A — Efficient conditional expert fusion (existing OOF only)
- **Constituents.** B05 + B09 for flows (primary pair; C4-A2/A3 complementarity). For status, B02 persistence is added,
  because C4-G4 found that B09 does not beat persistence beyond 15 min.
- **Methods:**
  - strongest earlier-fold constituent;
  - equal weights;
  - horizon-specific convex blend (exact simplex grid);
  - calendar-conditioned gate (time-of-day block, day type);
  - observable-state gate (time-of-day, day type, activity quintile, recent deviation, volatility, freshness / age,
    availability, B05–B09 disagreement tercile);
  - non-deployable oracle (descriptive only).
- **Gates.** Softmax over constituents, bias plus one embedding per condition level. The bias starts at the convex
  solution, so each gate nests the convex blend. Adam: ≤ 100 steps, lr 0.05, ridge 1e-3.
- **Efficiency.**
  - One deterministic stratified sample of 100,000 cells per fit, drawn from earlier folds only: equal share per fold,
    and per time-of-day block within a fold. The same cells are used for every fitted method.
  - Each fit is profiled together with full inference on the evaluated month before the investigation proceeds.
  - Sample, steps and model size are never increased automatically.
- **Schedule.** F1 → F2; F1–F2 → F3; F1–F3 → F4. Evaluation covers the entire eligible population of the evaluated
  outer month.
- **Acceptance.** The state gate must beat the strongest, equal and horizon-convex methods under the C2 rule:
  - flows: MAE and RMSE; status: macro-F1 plus no log-loss / Brier deterioration;
  - 3/3 evaluable folds;
  - Holm over the 3 references per task × horizon.

  A favourable result makes the gate a C5 candidate (`requires_C5_confirmation`), not a confirmed component.
- **Secondary findings:**
  - horizon-convex vs strongest (C46-A-hconvex);
  - state vs calendar (C46-A-calendar; this is the regime-information increment).

  `SECONDARY_RULE` applies: a pass in ≥ half of the comparisons and no registered loss.
- **Outputs:**
  - specialization heatmaps;
  - comparative tables;
  - weight distributions and weights by condition;
  - subgroup diagnostics;
  - inference cost;
  - gate decision.

### C46-B — Residual spatial learning (frozen B09)
- **Residual.** r1[b] = y(b) − B09(origin b, h = 1).
- **Maturity.** r1[b] is usable at origin t only if b ≤ t − 1 (target bin s + h − 1 ≤ t − 1), and only within the
  same outer month. Never contemporaneous, future, validation or test residuals.
- **Features.** Window means over 1 / 4 / 12 bins (an empty shorter window takes the longer window's mean, so only
  observed residuals are used) plus the available fraction. The neighbour block is the graph-weighted mean over
  neighbours with history, plus its coverage. Every corrector also gets log1p(B09).
- **Correctors (identical feature budget across graph variants):**
  - uncorrected;
  - own;
  - own + network mean;
  - own + degree-matched random graph;
  - own + distance-matched random graph;
  - own + geographic graph;
  - own + OD-out (fold-local);
  - own + OD-in (fold-local).
- **Fit.** Gaussian ridge regression on 200k sampled cells from earlier months, each with its own fold-local graphs.
  Evaluation covers the entire common population of F2–F4.
- **Exclusions.** Applied uniformly and counted in `population_funnel.csv`:
  - the first 12 origins of each month;
  - cells without matured own or neighbour residuals.
- **Acceptance.** A graph must beat all 5 controls under the C2 rule (MAE and RMSE, CI, Holm over the 5 controls per
  task × subgroup × horizon × graph, 3/3 folds).
- **Strata.** All, normal, unreliable, active high/low and disruption are assessed separately, as are the horizons.
- **Outputs:**
  - residual correlation maps and distance decay;
  - graph-advantage heatmaps;
  - horizon performance;
  - cost;
  - own-residual (error-feedback) finding;
  - decision on spatial residuals vs raw propagation (C45-B).

### C46-C — Multi-scale temporal complementarity
- **Already done in C4 (not repeated):**
  - C4-B2/B3/B4 measured each source standalone over identity + profile;
  - C4-B7 occlusion measured B09's reliance on the last hour.

  Missing, and measured here: the increments of daily (D) and weekly (W) lags and of the 4-week same-time mean (Wm)
  over recent multi-resolution history (R), their mutual redundancy, and their redundancy with the training profile
  (P).
- **Predictors** (all including the station level I):
  - single sources: I, R, D, W, Wm, P;
  - R+P, R+D, R+W, R+Wm;
  - R+D+W+Wm and R+P+D+W+Wm.

  Same Poisson GLM, rows and budget for every predictor; chronological fit on [E − 56 d, E).
- **Acceptance comparisons:**
  - R+D vs R; R+W vs R; R+Wm vs R; R+P vs R;
  - R+D+W+Wm vs each of R+D, R+W, R+Wm;
  - R+P+D+W+Wm vs R+P.

  C2 rule, Holm over the 8 comparisons per task × subgroup × horizon, ≥ 3/4 folds. A source is retained if it passes
  at ≥ 2 horizons with no registered loss.
- **Strata.** Activity (top / bottom 40%) and unusual demand (last-hour deviation above the fit-window 80th
  percentile).
- **Outputs:**
  - horizon × source utility matrix;
  - redundancy (increments given other sources);
  - cost;
  - recommended C5 temporal representation.

### Consolidated architecture-discovery report
`report/evidence_to_architecture_matrix.csv` covers C1, C3, C3B, C4, C4.5 and C4.6, with one row per component:
- temporal backbone / multi-scale;
- station embeddings;
- horizon-specific fusion;
- conditional gating;
- spatial residual propagation;
- multi-graph learning;
- own residual memory;
- dynamic regime modelling;
- selective task sharing;
- flow heads;
- status head.

Each row gives: motivation, supporting and contradictory evidence, effect size, replication / uncertainty, cost,
confounders, the required C5 control, the C4.6 findings (exact IDs), the prior decision, the decision and its
rationale.

The decision is updated deterministically (`report.update_decision`):
- a C4.6 pass promotes `defer` / `reject for now` to `optional challenger`;
- a registered loss demotes;
- an inconclusive result or an experiment that was not run keeps the prior decision.

## Constraints
- NVIDIA L4 only; all 1,200 stations.
- ≤ 3.0 CU including setup and report; ≥ 6 min reserved for the report.
- Priority A → B → C.
- No retraining, architecture training, hyperparameter search or C5.
- No official validation / test access.
- Metrics, masks, folds and leakage protections unchanged.
- Code hashes asserted unchanged: C3 28ed78a8cd35b7d2, C3B 61b29299a4ca0988, C4 36ce623c685b2b22,
  C4.5 9f88be5886900412.

## Implementation decisions taken before execution (code checks on the fixture, no result interpretation)
1. **Exact convex blend.** A 2-parameter blend fitted by Adam had not converged after 20 steps. The horizon-convex
   blend is therefore fitted exactly (simplex grid), and the gates start from it.
2. **Holm families.** The bootstrap p-value floor is 1/B = 0.001, so a family of 60 can never pass Holm at 0.05. The
   families were therefore set per task × horizon (A: 3; B: 5 per graph; C: 8), matching the intersection logic of
   each acceptance rule (C4.5 also used per-horizon families).
3. **Exact finding IDs in the matrix.** Matrix rows map to exact finding IDs, so that own-residual memory never counts
   as spatial evidence. A secondary-finding rule prevents a single pass among 12 from promoting a component.

## Deliverables
- `src/architecture_discovery/`;
- `tests/test_architecture_discovery.py`;
- `experiments/UM-C46/{build_package.py, run_config.md}`;
- `evidence/UM-C46.md`;
- `outputs/UM-C46_upload/{UM-C46_package.zip, UM-C46_Architecture_Discovery.ipynb, README.md, SHA256SUMS.txt}`.

Colab writes to `MyDrive/UM-C46/`: results, figures, config, logs, evidence register, `UM-C46_review.zip`.
