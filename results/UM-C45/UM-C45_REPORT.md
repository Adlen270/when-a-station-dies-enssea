# UM-C4.5 — Conditional predictive intelligence and architecture discovery

Generated 2026-12-26 03:10 UTC from saved results (no recomputation). Code version UM-C45-conditional-v2.

**All C4.5 findings are development evidence on F1-F4 (rows < 29,184) and require C5/C6 confirmation; none is confirmatory.** Evidence classes: `chronological_probe` (fitted strictly on each fold's training window, evaluated on its outer month, 4 folds), `chronological_stacking_limited` (weights from earlier-fold OOF, evaluated F2-F4; F1 missing; capped at requires_C5_confirmation), `neural_pilot_exploratory` (short F1 inner-window pilot), `single_fold_exploratory` (C3B), `descriptive`. Inference: C2 registered rule where stated (paired day-block bootstrap, L=7 flows / 3 status, B=1000, 1% minimum, MAE+RMSE agreement, Holm within declared families, >= 3/4 folds); no alternating-week fitting is used. Oracle selection is non-deployable. Closure results are associations, not displacement. No official validation or test outcome was loaded.


## Budget
C4.5 sessions wall-clock 0.44 h ~ 1.20 CU at 2.73 CU/h (hard cap 3.5 CU incl. setup and report). Owner-recorded balances: [{'utc': '2026-12-26T02:45:02Z', 'units_before': 61.1, 'units_after': None, 'units_per_hour': 2.73, 'note': 'session start, MODE=default', 'spent': None}]


## Experiment status

| experiment | title | status | seconds | findings | note |
|---|---|---|---|---|---|
| B | C45-B Conditional spatial dependence and reliability | done | 164.1 | 3 |  |
| C | C45-C Target representation engineering | done | 213.7 | 5 |  |
| A | C45-A Conditional model specialization | skipped_budget | nan | 0 | estimated 364.9 min (calibration x1.00) > 53.9 min available before the report reserve |
| D | C45-D Inventory dynamics and state transitions | done | 303.0 | 3 |  |
| E | C45-E Selective parameter sharing | done | 254.0 | 2 |  |


## Preflight (measured)
```
{
 "checks_ok": 52,
 "checks": 52,
 "coverage_verified": 92,
 "coverage_rows": 132,
 "prediction_load_seconds": 344.8,
 "unit_seconds": {
  "B_graphs": 0.59,
  "B_fitset": 2.48,
  "B_chunk": 0.44,
  "C_fit": 0.31,
  "D_fit": 0.83,
  "A_gate_500k": 29.31,
  "pilot_step_3enc": 0.123
 },
 "estimates_minutes": {
  "B": 4.4,
  "C": 6.1,
  "A": 291.9,
  "D": 5.9,
  "E": 6.7
 },
 "budget_minutes_left": 66.2
}
```


## Evidence-to-architecture decision matrix

| component | c4_evidence | c45_findings | c45_best_status | c45_evidence_classes | experiment_status | recommendation |
|---|---|---|---|---|---|---|
| Horizon-specific seasonal/recurrent fusion | C4-A2 +2.52% vs B09 (previous-fold weights, 3/3 folds); C4-A3 B05 >= B09 at 180 min |  | none |  | skipped_budget | not evaluated (experiment not run) |
| Conditional expert fusion (observable-state gate) | C4-F gating +2.0-2.2% but retrospective; increment over calendar ~0.14 pp |  | none |  | skipped_budget | not evaluated (experiment not run) |
| Spatial propagation (graph information vs own-only and every matched control) | C4-C graph-specific +0.10-0.23% vs random (retrospective) | C45-B1, C45-B2 | inconclusive | chronological_probe | done | optional C5 control only |
| Reliability gate on the spatial branch (gated vs same graph ungated; exploratory) | C4-H3 missing-input degradation | C45-B3 | inconclusive | chronological_probe_exploratory | done | optional C5 control only |
| Structured flow targets (Q, p) / (Q, N) | C4-D1 residual correlation 0.21 after common factors | C45-C-q_p, C45-C-q_p_unweighted, C45-C-q_n, C45-C-pilot | inconclusive | chronological_probe, neural_pilot_exploratory | done | optional C5 control only |
| Persistence-anchored / reliability-aware status head | C4-E1 transition recall 0.267; C4-G4 B09 not better than persistence (Brier) | C45-D-direct, C45-D-transition, C45-D-reliability_transition | inconclusive | chronological_probe | done | optional C5 control only |
| Task grouping (flow-shared encoder, separate status) | C4-D3 full sharing worse (+3.1/+3.0/+5.6% loss, 150 steps) | C45-E1, C45-E2 | requires_C5_confirmation | descriptive, neural_pilot_exploratory | done | include as a C5 candidate with its simpler control |


## Finding register (ranked)

| rank | finding_id | experiment | mechanism | effect_size | replication | evidence_class | candidate_module | status |
|---|---|---|---|---|---|---|---|---|
| 1 | C45-E1 | E | Task transfer under matched parameter budgets (holdout loss vs independent encoders) | configs improving every task in every seed: ['flow_shared'] | 2 seeds x 300 steps | neural_pilot_exploratory | task grouping | requires_C5_confirmation |
| 2 | C45-B1 | B | Spatial information conditional on observation reliability (real graph vs own-only AND eve... | max min-gain vs controls +0.009 | chronological, 4 folds | chronological_probe | spatial propagation (gating judged separately in C45-B3) | inconclusive |
| 3 | C45-B2 | B | Global graph-specific gain under the C2 rule (all cells, clean inputs) | accepted 0/60 (all required comparisons pass) | chronological, 4 folds | chronological_probe | graph propagation (global) | inconclusive |
| 4 | C45-B3 | B | Reliability gating: gated graph vs the SAME graph ungated (+9 features) | median gain +0.0001 | chronological, 4 folds; comparison not part of the pre-registered B acceptance rule (explo... | chronological_probe_exploratory | reliability gate on the spatial branch | inconclusive |
| 5 | C45-C-q_p | C | Flow targets represented as q_p (reconstructed D and A) vs independent predictors | mean -0.0018 | min folds positive 0/4 | chronological_probe | structured multi-task flow head | inconclusive |
| 6 | C45-C-q_p_unweighted | C | Flow targets represented as q_p_unweighted (reconstructed D and A) vs independent predicto... | mean -0.0052 | min folds positive 0/4 | chronological_probe | none (parameterisation check) | inconclusive |
| 7 | C45-C-q_n | C | Flow targets represented as q_n (reconstructed D and A) vs independent predictors | mean +0.0045 | min folds positive 1/4 | chronological_probe | structured multi-task flow head | inconclusive |
| 8 | C45-C-pilot | C | Matched neural pilot: (Q,p) / (Q,N) heads on a shared flow encoder vs independent encoders... | configs improving both tasks in all seeds: [] | 2 seeds, 300 steps | neural_pilot_exploratory | structured flow head | inconclusive |
| 9 | C45-D-direct | D | Status predictor 'direct' vs persistence (B02) and GRU (B09) | horizons meeting all criteria: 0/4 | min folds positive vs B09 0/4 | chronological_probe | inventory/flow-informed status head | inconclusive |
| 10 | C45-D-transition | D | Status predictor 'transition' vs persistence (B02) and GRU (B09) | horizons meeting all criteria: 0/4 | min folds positive vs B09 0/4 | chronological_probe | persistence-anchored transition head | inconclusive |
| 11 | C45-D-reliability_transition | D | Status predictor 'reliability_transition' vs persistence (B02) and GRU (B09) | horizons meeting all criteria: 0/4 | min folds positive vs B09 0/4 | chronological_probe | reliability-aware inventory/flow transition head | inconclusive |
| 12 | C45-C-check | C | Reconstruction checks (allocation bias, clipping, zero totals) | descriptive | 4 folds | descriptive | parameterisation | descriptive |
| 13 | C45-E2 | E | Gradient compatibility over training (cosine, conflict, norm imbalance, affinity) | max conflict frequency 0.58 | 2 seeds | descriptive | gradient surgery (only if conflict AND negative transfer) | descriptive |


## Paper-to-experiment mapping

| key | insight | experiments | limitation |
|---|---|---|---|
| MonteroManso2020_FFORMA | A meta-model maps series features to combination weights over base forecasters. | A: softmax conditional weighting of C3 constituents from origin-observable conditions | FFORMA learns across many series with XGBoost; we use a small regularised linear softmax o... |
| GiacominiWhite2006 | Whether one forecast beats another can depend on observable conditions; test E[loss differ... | A: GW-type Wald test of the B09-B05 loss differential on origin-level instruments (Newey-W... | Network-averaged origin-level differentials; HAC lag fixed in advance; exploratory, not th... |
| Fifty2021_TAG | Lookahead inter-task affinity measured during joint training predicts good task groupings. | E: affinity over training, gradient cosine/norm statistics, matched grouping configuration... | Short pilot on a B09-sized GRU; 3 tasks; affinity is not transfer. |
| LiuPelechrinis2021_excess | Recorded trips are censored by empty/full stations; availability data carry information on... | D: inventory boundary distances and transitions; C: interpretation of flows as observed (c... | We never estimate latent uncensored demand; unsuccessful attempts are not identifiable in ... |
| Marisca2024 | Missing data need explicit masks; neighbours and multi-scale summaries can substitute unre... | B: reliability-gated neighbour features under natural unreliability and identical corrupti... | Linear probes with feature-level corruption, not a trained spatio-temporal imputation mode... |
| Cini2023_local | Station-specific (local) components explain much of what global graph models appear to lea... | B: own-only control with station level and seasonal profile in every predictor | Local effects enter as identity/profile features, not embeddings. |
| Standley2020 | Measure transfer directly by training groupings; similarity does not predict cooperation. | E: independent vs full vs flow-shared vs structured groupings, matched parameters | Two seeds, short training. |


## Figures
- `investigations/B/figures/B_graph_utility_arrivals.png`
- `investigations/B/figures/B_graph_utility_departures.png`
- `investigations/B/figures/B_reliability_horizon_gain.png`
- `investigations/C/figures/C_allocation_bias.png`
- `investigations/C/figures/C_representation_comparison.png`
- `investigations/D/figures/D_calibration.png`
- `investigations/D/figures/D_persistence_failure_map.png`
- `investigations/D/figures/D_status_predictors.png`
- `investigations/D/figures/D_transition_matrices.png`
- `investigations/E/figures/E_gradient_compatibility.png`
- `investigations/E/figures/E_learning_curves.png`
- `investigations/E/figures/E_transfer_matrix.png`
