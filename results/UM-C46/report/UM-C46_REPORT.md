# UM-C4.6 — Final targeted architecture discovery

Generated 2026-12-26 04:12 UTC from saved results (no recomputation). Code version UM-C46-discovery-v1.

**All findings are development evidence on F1-F4 (rows < 29,184), exploratory and non-confirmatory; a favourable result is a C5 candidate, not established generalization.** A: weights/gates fitted on earlier folds' OOF only, evaluated on the entire eligible F2-F4 outer months (F1 has no earlier fold). B: frozen B09, matured residuals only (bins <= t-1 of the same month), fit on earlier months, evaluated F2-F4 on a common population. C: chronological probes, 4 folds. Inference: C2 registered rule (paired day-block bootstrap, L=7 flows / 3 status, B=1000, >= 1% gain, MAE AND RMSE for flows, macro-F1 + no log-loss/Brier deterioration for status, Holm within declared families, fold consistency, >= 5 informative blocks). The oracle is non-deployable. No official validation or test outcome was loaded.


## Budget
C4.6 sessions wall-clock 0.24 h ~ 0.66 CU at 2.73 CU/h (hard cap 3.0 CU incl. setup and report). Owner-recorded balances: [{'utc': '2026-12-26T03:58:00Z', 'units_before': 59.92, 'units_after': None, 'units_per_hour': 2.73, 'note': 'session start, MODE=default', 'spent': None}]


## Experiment status

| experiment | title | status | seconds | findings | profile | note |
|---|---|---|---|---|---|---|
| A | C46-A Efficient conditional expert fusion | done | 408.1 | 5 | {"unit_seconds": 13.98, "units_left": 47, "projected_minutes": 13.7, "available_minutes": ... |  |
| B | C46-B Residual spatial learning | done | 50.3 | 3 | {"unit_seconds": 3.76, "units_left": 6, "projected_minutes": 0.5, "available_minutes": 46.... |  |
| C | C46-C Multi-scale temporal complementarity | done | 33.9 | 2 | {"unit_seconds": 2.65, "units_left": 7, "projected_minutes": 0.4, "available_minutes": 45.... |  |


## Measured cost (seconds)

| experiment | rows | fit_seconds | eval_seconds | unit_seconds | seconds |
|---|---|---|---|---|---|
| A | 36 | 100.0 | 66.5 | 389.6 | nan |
| B | 32 | 2.3 | 21.5 | nan | 36.6 |
| C | 384 | 10.6 | nan | nan | nan |


## Preflight (measured)
```
{
 "checks_ok": 52,
 "checks": 52,
 "coverage_verified": 36,
 "coverage_rows": 36,
 "missing": [],
 "prediction_load_seconds": 153.7,
 "budget_minutes_left": 59.5
}
```


## Consolidated evidence-to-architecture matrix (C1, C3, C3B, C4, C4.5, C4.6)

| component | supporting_evidence | contradictory_evidence | effect_size | c46_findings | c46_status | prior_decision | decision | rationale |
|---|---|---|---|---|---|---|---|---|
| Temporal backbone and multi-scale representation | C1 D-F1/D-A3 multires proxy skill ratio 1.16-1.19; prior-day lags +0.013-0.032 R2; C4-B3 m... | C4-B2 seasonal anchors over identity+profile +0.8% (inconclusive) | +2-3.5% MAE (linear probes) | C46-C-departures, C46-C-arrivals | supported_candidate | prioritise | prioritise | C4.6 registered pass: prior decision kept (still requires C5/C6 confirmation) |
| Station embeddings | Identity/profile features carry most probe skill in C4/C4.5; own-only control rivals graph... | no direct embedding ablation yet | not isolated |  | none | prioritise | prioritise | C4.6 not targeted: prior decision kept |
| Horizon-specific fusion (seasonal + recurrent) | C4-A2 horizon blend +2.52% MAE vs B09 (previous-fold weights, 3/3 folds); C4-A3 B05 >= B09... | C4.5-A not run (budget) | +2.52% MAE | C46-A-hconvex | inconclusive | prioritise | prioritise | C4.6 inconclusive (no registered pass): prior decision kept |
| Conditional expert gating (observable state) | C4-F gating +2.0-2.2% (retrospective) | C4-F increment over calendar only ~0.14 pp; C1 regime findings rejected | unknown chronologically | C46-A-departures, C46-A-arrivals, C46-A-status | inconclusive | defer | defer | C4.6 inconclusive (no registered pass): prior decision kept |
| Spatial residual propagation | C1 D-E1 closure-associated neighbour effects (+0.28, not causal); C4-B6 lagged residual in... | C45-B 0/60 global comparisons; best subgroup gain over controls 0.9% | unknown | C46-B-departures, C46-B-arrivals | inconclusive | defer | defer | C4.6 inconclusive (no registered pass): prior decision kept |
| Multi-graph learning | C3B STGCN departures +1.9% vs B09NR (single fold, 37x parameters, epoch mismatch) | C45-B: no graph beat matched controls; C1 D-B1 OD edge confirmation weak (0.013); C3B AGCR... | <1% over matched controls | C46-B-departures, C46-B-arrivals | inconclusive | defer | defer | C4.6 inconclusive (no registered pass): prior decision kept |
| Own residual memory (error feedback) | C4-B6 lagged-residual information (retrospective) | C4-B6 inconclusive | unknown chronologically | C46-B-own | inconclusive | defer | defer | C4.6 inconclusive (no registered pass): prior decision kept |
| Dynamic regime modelling | C4-F retrospective gating gains | C1: all four regime findings rejected; C4-F increment over calendar ~0.14 pp | ~0.1 pp | C46-A-calendar | inconclusive | reject for now | reject for now | C4.6 inconclusive (no registered pass): prior decision kept |
| Selective task sharing | C45-E flow_shared improved NLL for every task in both seeds (D 1.1/1.7%, A 1.5/6.0%, statu... | C45-E arrival MAE worse in seed 0; status macro-F1 lower in both seeds; C4-D3 full sharing... | loss gains; registered metrics mixed |  | none | optional challenger | optional challenger | C4.6 not targeted: prior decision kept |
| Flow prediction heads | C4-G2 NB/mixture head supported candidate; C1 dispersion index ~1.25 | C45-C (Q,p)/(Q,N) no accepted gain | probabilistic calibration |  | none | prioritise | prioritise | C4.6 not targeted: prior decision kept |
| Status prediction head | C1 persistence 0.963 at 15 min; C4-G4 B09 does not beat persistence beyond 15 min (Brier) | C45-D transition / reliability-aware heads 0/4 horizons meeting all criteria | persistence-level |  | none | prioritise | prioritise | C4.6 not targeted: prior decision kept |


Full columns (motivation, replication, cost, confounders, required C5 control): `report/evidence_to_architecture_matrix.csv`.


## Finding register (ranked)

| rank | finding_id | experiment | mechanism | effect_size | replication | evidence_class | status |
|---|---|---|---|---|---|---|---|
| 1 | C46-C-departures | C | Increment of daily / weekly / seasonal sources over recent multi-resolution history (depar... | retained (>= 2 horizons, no loss): ['D / R', 'D+Wm / R+W', 'P / R', 'W / R', 'Wm / R'] | 4 chronological folds; Holm over the 8 comparisons per task x subgroup x horizon | chronological_probe | supported_candidate |
| 2 | C46-C-arrivals | C | Increment of daily / weekly / seasonal sources over recent multi-resolution history (arriv... | retained (>= 2 horizons, no loss): ['D / R', 'W+Wm / R+D', 'D+Wm / R+W', 'P / R', 'W / R',... | 4 chronological folds; Holm over the 8 comparisons per task x subgroup x horizon | chronological_probe | supported_candidate |
| 3 | C46-A-departures | A | Observable-state gate (departures) vs strongest earlier-fold constituent, equal weights an... | horizons passing all three: [] | 3 chronological folds (limited replication); Holm over the 3 references per task x horizon | chronological_stacking_limited | inconclusive |
| 4 | C46-A-arrivals | A | Observable-state gate (arrivals) vs strongest earlier-fold constituent, equal weights and ... | horizons passing all three: [] | 3 chronological folds (limited replication); Holm over the 3 references per task x horizon | chronological_stacking_limited | inconclusive |
| 5 | C46-A-hconvex | A | Horizon-specific convex blend vs strongest earlier-fold constituent | passes 2/12 | 3 chronological folds | chronological_stacking_limited | inconclusive |
| 6 | C46-A-calendar | A | Increment of observable-state conditions over a calendar-only gate (regime information) | passes 0/12 | 3 chronological folds; exploratory family | chronological_stacking_limited | inconclusive |
| 7 | C46-B-departures | B | Graph-propagated matured B09 residuals (departures) beyond own-residual memory, network me... | accepted: none | 3 chronological folds; Holm over the 5 controls per task x subgroup x horizon x graph | chronological_stacking_limited | inconclusive |
| 8 | C46-B-arrivals | B | Graph-propagated matured B09 residuals (arrivals) beyond own-residual memory, network mean... | accepted: none | 3 chronological folds; Holm over the 5 controls per task x subgroup x horizon x graph | chronological_stacking_limited | inconclusive |
| 9 | C46-B-own | B | Own matured residual memory (error feedback) vs uncorrected B09 | passes 0/8 | 3 chronological folds | chronological_stacking_limited | inconclusive |
| 10 | C46-A-status | A | Observable-state gate (status) vs strongest earlier-fold constituent, equal weights and ho... | horizons passing all three: [] | 3 chronological folds (limited replication); Holm over the 3 references per task x horizon | chronological_stacking_limited | rejected |


## Figures
- `investigations/A/figures/A_conditional_weights.png`
- `investigations/A/figures/A_gate_vs_controls.png`
- `investigations/A/figures/A_specialization_arrivals.png`
- `investigations/A/figures/A_specialization_departures.png`
- `investigations/A/figures/A_specialization_status.png`
- `investigations/B/figures/B_graph_advantage_arrivals.png`
- `investigations/B/figures/B_graph_advantage_departures.png`
- `investigations/B/figures/B_horizon_performance.png`
- `investigations/B/figures/B_residual_correlation_map_arrivals.png`
- `investigations/B/figures/B_residual_correlation_map_departures.png`
- `investigations/C/figures/C_strata.png`
- `investigations/C/figures/C_utility_matrix.png`
