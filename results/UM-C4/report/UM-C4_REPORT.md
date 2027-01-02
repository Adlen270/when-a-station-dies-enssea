# UM-C4 — Residual Intelligence and Evidence-Based Architecture Discovery

Generated 2026-12-26 01:29 UTC from saved results (report mode, no recomputation). Code version UM-C4-diagnostics-v2.

**All C4 evidence is exploratory; no finding is confirmatory or selects an architecture.** Status vocabulary: supported_candidate / rejected / inconclusive / requires_C5_confirmation (1% threshold, >= 3 of 4 folds); `descriptive` marks non-inferential summaries. Uncertainty: paired day-block bootstrap per fold/horizon only (no Holm, no C2 station-community/event sensitivity) -> exploratory, not the registered C2 protocol. Evidence classes: `retrospective_exploratory` = alternating-week cross-fitted corrections and regime gating inside the outer month (later weeks correct earlier ones; NOT chronological forecasting gains; status capped at requires_C5_confirmation); `chronological_exploratory` = fitted strictly before the evaluated period (training window or previous fold); `frozen_intervention_exploratory` = out-of-distribution interventions on frozen checkpoints. Any deployable gain must be shown with strictly chronological training and evaluation in C5. C3B results are single-fold. Oracle selection is non-deployable. No test outcomes or official validation rows were used.


## Budget
C4 sessions wall-clock 1.48 h ≈ 4.03 CU at 2.73 CU/h (cap 7.0 CU). Actual Colab balances must be recorded from `colab usage` before/after (record_units).


## Investigation status

| investigation | title | status | seconds | n_findings | error |
|---|---|---|---|---|---|
| A | Residual intelligence and error decomposition | done | 481.4 | 5 |  |
| G | Probabilistic distribution | done | 271.2 | 4 |  |
| E | Inventory and state transitions | done | 68.6 | 5 |  |
| H_obs | Disruption-associated errors | done | 63.6 | 2 |  |
| B | Temporal representation probes | done | 179.6 | 6 |  |
| C | Spatial and graph intelligence | done | 281.2 | 8 |  |
| F | Dynamic regimes | done | 85.2 | 3 |  |
| D | Multi-task affinity and gradients | done | 39.6 | 3 |  |
| B_occlusion | Recent-history occlusion on frozen checkpoints | done | 1499.9 | 1 |  |
| C_replacement | Graph replacement on frozen C3B checkpoints | done | 518.5 | 1 |  |
| H_corruption | Robustness to input corruption | done | 1224.9 | 1 |  |


## Preflight

```
{
 "inputs_identical": true,
 "b09_infer_origins_per_s": 433.5602294949182,
 "probe_seconds": {
  "direct_probe": 6.48,
  "correction_probe": 0.13
 },
 "estimates_minutes": {
  "A": 8.0,
  "G": 6.0,
  "E": 1.2,
  "H_obs": 4.0,
  "B": 24.5,
  "C": 4.6,
  "F": 4.1,
  "D": 6.0,
  "B_occlusion": 23.5,
  "C_replacement": 5.5,
  "H_corruption": 18.3
 },
 "budget_minutes_left": 143.8
}
```


## Architecture Discovery Register (ranked)

| rank | finding_id | investigation | mechanism | effect_size | replication | evidence_class | candidate_module | status |
|---|---|---|---|---|---|---|---|---|
| 1 | C4-B3 | B | multires adds forecast information over identity+profile (matched direct probe) | mean 0.0350 | 4/4 folds positive | chronological_exploratory | multi-resolution history encoder | supported_candidate |
| 2 | C4-A2 | A | Complementary errors across naive/tabular/recurrent models are exploitable by a fixed conv... | mean 0.0252 | 3/3 folds positive | chronological_exploratory | horizon-conditioned fusion of seasonal (B05-like) and recurrent branches | supported_candidate |
| 3 | C4-B4 | B | deviation adds forecast information over identity+profile (matched direct probe) | mean 0.0205 | 4/4 folds positive | chronological_exploratory | deviation-from-profile representation | supported_candidate |
| 4 | C4-G2 | G | Negative-binomial dispersion improves the log score of the B09 mean (cross-fold probe) | mean 0.0160 | 3/3 folds | chronological_exploratory | NB (or mixture) likelihood head; keep MAE reporting | supported_candidate |
| 5 | C4-A3 | A | Recurrent model loses its advantage over the seasonal profile at 180 min | mean -0.0149 | 4/4 folds below +1% | descriptive_exploratory | explicit seasonal-anchor channels / horizon-conditioned fusion | supported_candidate |
| 6 | C4-H1 | H_obs | Errors around origin-visible closures (descriptive) | +0.181 | 4 folds | descriptive_exploratory | closure-aware masking / neighbour reweighting module | requires_C5_confirmation |
| 7 | C4-H3 | H_corruption | Robustness to missing inputs and spill-over to uncorrupted stations | descriptive | single fold | frozen_intervention_exploratory | mask-aware encoder + missingness augmentation (Marisca et al. 2024) | requires_C5_confirmation |
| 8 | C4-C-replace | C_replacement | Dependence of trained STGNNs on their fixed graph | descriptive | single fold | frozen_intervention_exploratory | graph module necessity | requires_C5_confirmation |
| 9 | C4-A4 | A | C3B spatio-temporal architectures vs the matched no-refit GRU control (B09NR) | best 0.0190 | single fold, seed 0, 3-epoch cap (exploratory) | descriptive_exploratory | graph propagation module (only if C4-C graph-specific information is supported) | requires_C5_confirmation |
| 10 | C4-D2 | D | Gradient compatibility of the three tasks on a shared encoder (pilot) | min mean cosine 0.009 | single fold, seed 0 (exploratory) | descriptive_exploratory | shared encoder (+ gradient surgery only if conflict is frequent) | requires_C5_confirmation |
| 11 | C4-C-learned | C | C3B learned adjacency structure | descriptive | single fold (exploratory) | descriptive_exploratory | sparse learned graph (top-k) or none | requires_C5_confirmation |
| 12 | C4-D3 | D | Negative transfer check: shared vs single-task encoders (short pilot) | descriptive | single fold | descriptive_exploratory | task grouping decision | requires_C5_confirmation |
| 13 | C4-F-gate-calendarxdemand_anom | F | Regime gating among B05/B06/B09 (calendar x demand_anom) | mean 0.0216 | 4/4 folds positive | retrospective_exploratory | regime-aware expert gating | requires_C5_confirmation |
| 14 | C4-F-gate-calendar | F | Regime gating among B05/B06/B09 (calendar) | mean 0.0203 | 4/4 folds positive | retrospective_exploratory | regime-aware expert gating | requires_C5_confirmation |
| 15 | C4-B2 | B | anchors adds forecast information over identity+profile (matched direct probe) | mean 0.0082 | 4/4 folds positive | chronological_exploratory | daily/weekly seasonal anchor channels | inconclusive |
| 16 | C4-B5 | B | B09 misses anchors information (cross-fitted correction) | mean 0.0155 | 3/4 folds positive | retrospective_exploratory | weekly anchors in the input | inconclusive |
| 17 | C4-E4 | E | inventory -> arrivals: information not used by B09 (cross-fitted correction) | mean 0.0111 | 3/4 folds positive | retrospective_exploratory | inventory censoring input for flows | inconclusive |
| 18 | C4-B6 | B | B09 misses lagged residual information (cross-fitted correction) | mean 0.0092 | 3/4 folds positive | retrospective_exploratory | error-feedback / residual memory channel | inconclusive |
| 19 | C4-E3 | E | inventory -> departures: information not used by B09 (cross-fitted correction) | mean 0.0075 | 3/4 folds positive | retrospective_exploratory | inventory censoring input for flows | inconclusive |
| 20 | C4-F1 | F | Data-driven regimes add information beyond the calendar (cross-fitted) | mean 0.0025 | 3/4 folds positive | retrospective_exploratory | regime-conditioned gating / FiLM on network state | inconclusive |
| 21 | C4-C-resid | C | Graph-specific information of neighbour recent deviations (resid graph) | mean 0.0023 | 4/4 folds positive | retrospective_exploratory | resid message passing | inconclusive |
| 22 | C4-C-func | C | Graph-specific information of neighbour recent deviations (func graph) | mean 0.0022 | 4/4 folds positive | retrospective_exploratory | func message passing | inconclusive |
| 23 | C4-E2 | E | flow/inventory -> status: information not used by B09 (cross-fitted correction) | mean 0.0019 | 4/4 folds positive | retrospective_exploratory | inventory/flow-informed status head | inconclusive |
| 24 | C4-C-od_in | C | Graph-specific information of neighbour recent deviations (od_in graph) | mean 0.0011 | 4/4 folds positive | retrospective_exploratory | od_in message passing | inconclusive |
| 25 | C4-C-geo | C | Graph-specific information of neighbour recent deviations (geo graph) | mean 0.0010 | 4/4 folds positive | retrospective_exploratory | geo message passing | inconclusive |
| 26 | C4-C-od_out | C | Graph-specific information of neighbour recent deviations (od_out graph) | mean 0.0010 | 4/4 folds positive | retrospective_exploratory | od_out message passing | inconclusive |
| 27 | C4-B7 | B_occlusion | Reliance of B09 on the most recent hour of history | 0.442 | 2 folds | frozen_intervention_exploratory | short-term (nowcast) branch + seasonal fallback | descriptive |
| 28 | C4-A5 | A | Residuals of the graph models and their GRU control are highly correlated (shared failures... | 0.941 | single fold | descriptive_exploratory | diversity via different information (seasonal anchors, inventory) rather than more propaga... | descriptive |
| 29 | C4-G1 | G | Overdispersion and zero mismatch around the B09 mean under a Poisson reading | dispersion 1.31 | 4 folds | descriptive_exploratory | count likelihood (NB) head | descriptive |
| 30 | C4-E1 | E | State transitions (persistence failures) are where status models fail | h1 recall 0.267 | 4 folds | descriptive_exploratory | transition-aware status head (hazard of leaving state, inventory dynamics) | descriptive |
| 31 | C4-D1 | D | Departure and arrival errors share variation beyond common demand factors | 0.212 | 4 folds | descriptive_exploratory | shared encoder with task-specific heads | descriptive |
| 32 | C4-A1 | A | Error concentrated in high-activity / peak subgroups (largest error excess with >=2% suppo... | excess 0.202 | all available folds | descriptive_exploratory | station-identity / local scale components | descriptive |
| 33 | C4-B1 | B | Residual temporal dependence left by B09 (retrospective) | ACF1 0.001 | 4 folds | descriptive_exploratory | seasonal-anchor / residual memory channels | descriptive |
| 34 | C4-E5 | E | Inventory-balance discrepancies (not all rebalancing) and status difficulty | descriptive | 4 folds | descriptive_exploratory | unobserved-intervention (rebalancing) state / station reliability embedding | descriptive |
| 35 | C4-G3 | G | Status calibration of B09 by class and horizon | descriptive | 4 folds | descriptive_exploratory | post-hoc temperature / class calibration | descriptive |
| 36 | C4-H2 | H_obs | Reliability conditions at the origin (reopening, stale status, flow gaps) | descriptive | 4 folds | descriptive_exploratory | explicit reliability/age embedding | descriptive |
| 37 | C4-C-rand_dist | C | Control: neighbour aggregation over a rand_dist graph | mean 0.0030 | 4 folds | retrospective_exploratory | none (control) | descriptive |
| 38 | C4-C-rand_deg | C | Control: neighbour aggregation over a rand_deg graph | mean 0.0028 | 4 folds | retrospective_exploratory | none (control) | descriptive |
| 39 | C4-G4 | G | The GRU does not beat status persistence beyond 15 min (Brier) | h>15 mean 0.4040 | 0/4 folds below +1% | descriptive_exploratory | persistence-anchored status head (predict departures from the current state) | rejected |


## Component prioritisation for C5 (pending Amine / ChatGPT review)

| module | best_status | findings | evidence_classes | priority |
|---|---|---|---|---|
| multi-resolution history encoder | supported_candidate | C4-B3 | chronological_exploratory | 4.335 |
| horizon-conditioned fusion of seasonal (B05-like) and recurrent branches | supported_candidate | C4-A2 | chronological_exploratory | 4.3252 |
| deviation-from-profile representation | supported_candidate | C4-B4 | chronological_exploratory | 4.3205 |
| NB (or mixture) likelihood head; keep MAE reporting | supported_candidate | C4-G2 | chronological_exploratory | 4.316 |
| explicit seasonal-anchor channels / horizon-conditioned fusion | supported_candidate | C4-A3 | descriptive_exploratory | 3.9851 |
| closure-aware masking / neighbour reweighting module | requires_C5_confirmation | C4-H1 | descriptive_exploratory | 3.181 |
| mask-aware encoder + missingness augmentation (Marisca et al. 2024) | requires_C5_confirmation | C4-H3 | frozen_intervention_exploratory | 3.1 |
| graph module necessity | requires_C5_confirmation | C4-C-replace | frozen_intervention_exploratory | 3.1 |
| graph propagation module (only if C4-C graph-specific information is supported) | requires_C5_confirmation | C4-A4 | descriptive_exploratory | 3.019 |
| shared encoder (+ gradient surgery only if conflict is frequent) | requires_C5_confirmation | C4-D2 | descriptive_exploratory | 3.009 |
| sparse learned graph (top-k) or none | requires_C5_confirmation | C4-C-learned | descriptive_exploratory | 3.0 |
| task grouping decision | requires_C5_confirmation | C4-D3 | descriptive_exploratory | 3.0 |
| regime-aware expert gating | requires_C5_confirmation | C4-F-gate-calendarxdemand_anom, C4-F-gate-calendar | retrospective_exploratory | 2.7216 |
| daily/weekly seasonal anchor channels | inconclusive | C4-B2 | chronological_exploratory | 2.3082 |
| weekly anchors in the input | inconclusive | C4-B5 | retrospective_exploratory | 1.7154999999999998 |
| inventory censoring input for flows | inconclusive | C4-E4, C4-E3 | retrospective_exploratory | 1.7110999999999998 |
| error-feedback / residual memory channel | inconclusive | C4-B6 | retrospective_exploratory | 1.7091999999999998 |
| regime-conditioned gating / FiLM on network state | inconclusive | C4-F1 | retrospective_exploratory | 1.7025 |
| resid message passing | inconclusive | C4-C-resid | retrospective_exploratory | 1.7023 |
| func message passing | inconclusive | C4-C-func | retrospective_exploratory | 1.7022000000000002 |
| inventory/flow-informed status head | inconclusive | C4-E2 | retrospective_exploratory | 1.7019 |
| od_in message passing | inconclusive | C4-C-od_in | retrospective_exploratory | 1.7011 |
| geo message passing | inconclusive | C4-C-geo | retrospective_exploratory | 1.7009999999999998 |
| od_out message passing | inconclusive | C4-C-od_out | retrospective_exploratory | 1.7009999999999998 |
| persistence-anchored status head (predict departures from the current state) | rejected | C4-G4 | nan | 0.0 |


## Paper-to-experiment mapping

| key | insight | experiments | limitation |
|---|---|---|---|
| Shao2022_STID | Simple MLPs with spatial (node) and temporal (time-of-day, day-of-week) identity embeddings rival STGNNs: much of STGNN ... | B (calendar/profile anchors), C (station fixed-effect probe vs graph probes; identity control) | Traffic speed sensors with smooth signals; our 15-min station counts are sparse and noise-dominated (C1 D-G1). |
| Shao2022_D2STGNN | Separate diffusion (spatially propagated) and inherent (local) signal components; dynamic graphs. | C (neighbour information after local temporal history and seasonality), A/D (common-factor removal) | Decomposition is learned end-to-end there; our probes test only linear neighbour aggregates. |
| Cini2023_local | Global models need node-specific (local) components; learnable node embeddings capture local effects cheaply. | C (station fixed-effect probes), A (station heterogeneity, micro vs macro), C3B B15 interpretation | Transfer to unseen stations is not our task; embeddings are evaluated only on the same 1,200 stations. |
| Cini2022_SGP | Precomputed multi-scale spatiotemporal encodings (reservoir + graph powers) scale to large graphs. | C (precomputed neighbour aggregates as probe features), B (multi-resolution aggregations) | Untrained encoder representations; we test precomputed neighbour features only linearly. |
| Cini2023_sparse | Learn sparse graph distributions; dense learned adjacencies may be unnecessary or unstable. | C (learned-graph concentration, effective neighbours, stability; top-k sparse probes) | We analyse C3B learned graphs post hoc (one seed, short training); no sparse graph learning is trained. |
| Lin2018_bike | Data-driven graphs (demand correlation, OD) for bike-share GCNs outperform pure distance graphs. | C (geographic vs OD vs residual-dependence vs functional-similarity graphs) | Hourly demand; we use 15-min bins with fold-local training-only graph construction. |
| Standley2020 | Task cooperation is not predicted by task similarity; measure transfer directly. | D (shared vs single-task short pilot losses; negative-transfer indicator) | Exhaustive grouping search is unaffordable; three tasks only, short training. |
| Fifty2021_TAG | Inter-task affinity = relative loss change of task j after a lookahead step on task i's gradient. | D (lookahead affinity matrix on separate inner-training batches) | Affinity measured in a short pilot on shared GRU encoder, not on the final architecture. |
| Yu2020_PCGrad | Conflicting gradients (negative cosine) with large magnitude differences harm optimisation. | D (pairwise and layer-wise gradient cosine, conflict frequency, norm ratios) | Conflict is optimisation interference, not proof of negative transfer. |
| Marisca2024 | Missing data should be handled with explicit masks and multi-scale (downsampled) representations. | H (station, contiguous and spatially clustered input corruption; degradation curves), B (multi-resolution) | Corruptions are simulated on frozen models trained without missingness augmentation (out of distribution). |
| Czado2009 | Non-randomised PIT histograms, marginal calibration and proper scores (log score) for count forecasts. | G (Poisson PIT, interval coverage, dispersion, zero frequencies, NB/zero-inflation cross-fold probe) | Assessment assumes a Poisson predictive distribution around each model mean; models were trained as means. |


## Figures

| investigation | figure | png | pdf |
|---|---|---|---|
| A | A/figures/A_superiority_map_departures | investigations/A/figures/A_superiority_map_departures.png | investigations/A/figures/A_superiority_map_departures.pdf |
| A | A/figures/A_superiority_map_arrivals | investigations/A/figures/A_superiority_map_arrivals.png | investigations/A/figures/A_superiority_map_arrivals.pdf |
| A | A/figures/A_pareto | investigations/A/figures/A_pareto.png | investigations/A/figures/A_pareto.pdf |
| A | A/figures/A_bias_heatmap_departures | investigations/A/figures/A_bias_heatmap_departures.png | investigations/A/figures/A_bias_heatmap_departures.pdf |
| A | A/figures/A_residual_correlation | investigations/A/figures/A_residual_correlation.png | investigations/A/figures/A_residual_correlation.pdf |
| A | A/figures/A_bias_by_horizon | investigations/A/figures/A_bias_by_horizon.png | investigations/A/figures/A_bias_by_horizon.pdf |
| G | G/figures/G_pit_histograms | investigations/G/figures/G_pit_histograms.png | investigations/G/figures/G_pit_histograms.pdf |
| G | G/figures/G_status_reliability | investigations/G/figures/G_status_reliability.png | investigations/G/figures/G_status_reliability.pdf |
| E | E/figures/E_transition_diagram | investigations/E/figures/E_transition_diagram.png | investigations/E/figures/E_transition_diagram.pdf |
| E | E/figures/E_boundary_calibration | investigations/E/figures/E_boundary_calibration.png | investigations/E/figures/E_boundary_calibration.pdf |
| H_obs | H_obs/figures/H_closure_distance | investigations/H_obs/figures/H_closure_distance.png | investigations/H_obs/figures/H_closure_distance.pdf |
| B | B/figures/B_residual_acf_spectrum | investigations/B/figures/B_residual_acf_spectrum.png | investigations/B/figures/B_residual_acf_spectrum.pdf |
| B | B/figures/B_representation_probes | investigations/B/figures/B_representation_probes.png | investigations/B/figures/B_representation_probes.pdf |
| B | B/figures/B_residual_correction | investigations/B/figures/B_residual_correction.png | investigations/B/figures/B_residual_correction.pdf |
| C | C/figures/C_graph_information | investigations/C/figures/C_graph_information.png | investigations/C/figures/C_graph_information.pdf |
| C | C/figures/C_residual_corr_distance | investigations/C/figures/C_residual_corr_distance.png | investigations/C/figures/C_residual_corr_distance.pdf |
| C | C/figures/C_learned_topology_overlap | investigations/C/figures/C_learned_topology_overlap.png | investigations/C/figures/C_learned_topology_overlap.pdf |
| F | F/figures/F_regime_profiles | investigations/F/figures/F_regime_profiles.png | investigations/F/figures/F_regime_profiles.pdf |
| D | D/figures/D_task_affinity | investigations/D/figures/D_task_affinity.png | investigations/D/figures/D_task_affinity.pdf |
| B_occlusion | B_occlusion/figures/B_occlusion_curves | investigations/B_occlusion/figures/B_occlusion_curves.png | investigations/B_occlusion/figures/B_occlusion_curves.pdf |
| C_replacement | C_replacement/figures/C_graph_replacement | investigations/C_replacement/figures/C_graph_replacement.png | investigations/C_replacement/figures/C_graph_replacement.pdf |
| H_corruption | H_corruption/figures/H_corruption_curves | investigations/H_corruption/figures/H_corruption_curves.png | investigations/H_corruption/figures/H_corruption_curves.pdf |


## Limitations
- Linear (GLM) probes give lower bounds on available information; nonlinear interactions are not tested.
- Frozen-checkpoint interventions (occlusion, corruption, graph replacement) are out of distribution.
- C3B models: F1 only, seed 0, 3-epoch cap, no refit: architecture rankings are exploratory.
- Disruption analyses are associations; no causal displacement claims.
- Gradient pilot: short training on F1 inner window; describes early-training compatibility only.
