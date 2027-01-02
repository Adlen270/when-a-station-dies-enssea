# Research hypotheses

*Note of 28 December 2026. This page was written before and during the experiments and is kept unchanged below. "Pending" and
"untested" describe the situation on the day of writing. What the evidence says today about H1 to H7:
[index of results, section 10](results/README.md#10-the-seven-starting-hypotheses).*

| ID | Falsifiable hypothesis | Evidence to collect |
|---|---|---|
| H1 | Informative spatial graphs contribute complementary forecasting signal. | Matched temporal-only, single-graph and multi-graph comparisons. |
| H2 | Outage-aware graph adaptation improves forecasts during disruptions. | Event-level paired comparison, including nearby unaffected periods/stations. |
| H3 | Forecast horizons benefit from different temporal representations. | Matched lookback and temporal-scale ablations; per-horizon metrics. |
| H4 | Selective task sharing reduces negative transfer. | Single-task vs fully and selectively shared models; per-task error and gradient diagnostics. |
| H5 | Observation-age-aware learning improves robustness. | Train/validation freshness sensitivity and controlled missingness tests. |
| H6 | Historical outages contribute transferable predictive information. | Held-out outage event evaluation, no retrospective event labels as inputs. |
| H7 | Diagnostic-driven architecture changes improve fair comparisons. | Matched splits, budgets and paired errors with ablations. |

All hypotheses are pending. Acceptance thresholds and compute budgets will be recorded before each modeling experiment.

## Research questions from the supplied project brief

| Family | Questions |
|---|---|
| Spatial and graph learning | RQ1: spatial benefit vs temporal-only; RQ2: physical, OD, correlation and learned graphs; RQ3: graph complementarity; RQ4: directed flows; RQ5: receptive field by horizon; RQ6: dynamic graph adaptation to outages. |
| Temporal learning | RQ7: historical lookback; RQ8: multi-scale representation; RQ9: horizon-specific representations; RQ10: seasonal and operational shift generalization. |
| Multi-task learning | RQ11: joint vs independent learning; RQ12: task cooperation and negative transfer; RQ13: layer-specific gradient conflicts; RQ14: selective parameter sharing. |
| Reliability | RQ15: observation age; RQ16: missing/outdated observations; RQ17: message passing under unreliable inputs; RQ18: transfer to unseen outages. |
| Architecture discovery | RQ19: unexplained residual structure; RQ20: complementary architecture strengths; RQ21: information captured/lost in representations; RQ22: fair diagnostic-driven architecture comparisons. |
| Rare-event classification | RQ23: empty/full prediction failure mechanisms; RQ24: rare status transitions; RQ25: probability reliability by horizon and operating condition. |

The central outage/generalization question and mandatory course requirements take priority within the deadline. The full research agenda is retained; the actual tested subset will be explicitly reported.

## C1 model-independent hypotheses (pre-registered 2026-12-24, `tasks/UM-C1.md`; status: pending L4 execution)

| ID | Hypothesis | Decision rule | Links |
|---|---|---|---|
| H-A1 | relevant memory (lookback knee) differs across horizons | median OOS lookback knee differs by >= 2x between h=1 and h=12 | H3 |
| H-A2 | stations have heterogeneous temporal dependence (stable groups) | silhouette >= 0.25 and discovery->confirmation cluster consistency >= 0.70 | H3 |
| H-A3 | short-term and periodic (same-slot previous days) information are complementary | median OOS R2 gain of seasonal lags over raw16 >= 0.005 with station-bootstrap CI > 0 and positive in discovery | H3 |
| H-A4 | part of raw dependence disappears after removing training-only seasonal reference | median seasonal-null share of raw lag-1 ACF >= 0.5 | H3 |
| H-B1 | geographic and OD graphs are complementary (low overlap, OD edges carry out-of-block association beyond distance) | Jaccard(geo, OD) < 0.5 and OD-edge confirmation factor-adjusted correlation exceeds distance-matched control by >= 0.02 (CI > 0) | H1 |
| H-B2 | some distant stations are more strongly associated than near ones | >= 10% of residual-graph edges beyond 2 km and their confirmation correlation exceeds distance-matched controls by >= 0.02 (CI > 0) | H1 |
| H-B3 | raw correlations are inflated by common seasonality | median raw minus residual correlation >= 0.05 at <= 1 km | H1 |
| H-B4 | spatial relationships differ across mobility regimes beyond sampling noise | mean between-regime Jaccard < mean within-regime split-half Jaccard by >= 0.05 | H1 |
| H-E1 | during a reported closure, nearby stations' flows rise relative to matched normal periods | relative neighbour effect >= 2% with cluster-bootstrap CI excluding 0, pre-trend CI including 0, same sign in discovery and confirmation, placebo-time CI including 0 | H2/H6 |
| H-E2 | OD-coupled neighbours respond differently from geographic neighbours | OD minus geo relative effect CI excludes 0 (joint bootstrap) | H2/H6 |
| H-E3 | responses depend on duration, distance, activity and time of day (decay with distance) | effect at <= 0.5 km minus effect at 1-2 km CI excludes 0 | H2/H6 |
| H-E4 | stale observations, feed problems and reported closures are different mechanisms (own-trip O/E differs) | own-station trip O/E during reported closure and during stale-only periods differ with non-overlapping CIs | H2/H6 |
| H-C1 | arrivals and departures share deseasonalised variation | median hourly residual corr(dep, arr) after network-factor removal >= 0.10, CI > 0, positive in confirmation | H4 |
| H-C2 | inventory/status carries information about future flows not in flow history (demand censoring at empty/full) | daytime departures at empty minus mid-fill <= -10% of expected departures (CI excludes 0) and arrivals at full likewise | H4 |
| H-C3 | cross-task information depends on horizon | information gain of fill bin over class differs between h=1 and h=12 (non-overlapping CIs) | H4 |
| H-C4 | empty/full transitions behave differently from normal conditions | recent net-flow residual adds >= 0.005 bits beyond class and fill (CI > 0) | H4 |
| H-D1 | short-term residual dependence differs across time-of-day/day-type regimes | AM-peak minus night median lag-1 residual ACF |diff| >= 0.05 with CI excluding 0, same sign in confirmation | H3/RQ10 |
| H-D2 | high- and low-activity periods have different temporal signatures | high minus low network-anomaly hours |diff| >= 0.05, CI excluding 0, same sign in confirmation | H3/RQ10 |
| H-D3 | some stations show structural changes not explained by calendar seasonality or reported closures | >= 5% of stations with an FDR-significant, abrupt (step SSE <= 0.8 x linear-trend SSE) level shift >= 0.25 log-share not coincident with a closure-fraction change | H3/RQ10 |
| H-F1 | a compact multi-resolution representation retains most linear information of a 7-day raw window | multires_42 skill >= 95% of raw_672 at every horizon | RQ21/H5 |
| H-F2 | low-order Fourier truncation loses short-horizon information | fourier96_8 skill < 80% of raw_96 at h=1 | RQ21/H5 |
| H-F3 | event-based status features (time in state, time since closure, staleness) add information beyond class and fill | >= 0.005 bits gain with CI > 0 | RQ21/H5 |
| H-F4 | a missing last hour removes a large share of short-horizon information | >= 30% relative skill loss at h=1 | RQ21/H5 |
| H-F5 | station behavioural profiles are stable enough to serve as station embeddings | re-identification >= 0.8 | RQ21/H5 |
| H-G1 | 15-min station flows are dominated by Poisson-like sampling noise around the calendar reference | median Poisson share >= 0.7 | RQ23-25 |
| H-G2 | counts are overdispersed relative to Poisson within calendar cells | median dispersion >= 1.2 | RQ23-25 |
| H-G3 | status persistence is high at short horizons and decays with horizon | P(same class) h=1 >= 0.9 and decreasing | RQ23-25 |
| H-G4 | stale/unreliable origins carry less status information | stale-origin CE minus fresh-origin CE >= 0.05 bits with CI > 0 | RQ23-25 |
| H-G5 | stations form stable difficulty groups | D-centroid consistency on confirmation >= 0.7 | RQ23-25 |

C1 outcomes are descriptive candidate signals; acceptance of H1-H7 requires matched model comparisons (C5) and confirmation (C6).

## C5 architecture programs registered in UM-C2 (2026-12-24; designs only, `tasks/UM-C2.md`)

| ID | Hypothesis | Acceptance |
|---|---|---|
| H-MTL1 | Arrivals and departures benefit from a shared temporal representation | M1/M2 beat M0 on dep/arr under the C2-C rule |
| H-MTL2 | Status needs task-specific processing of inventory information | M1 status not worse than M2 status; task-specific status path wins |
| H-MTL3 | Complete sharing may produce negative transfer | M2 significantly worse than M0 on >= 1 task |
| H-MTL4 | Selective sharing beats complete sharing and independent models | M3/M4 beat both M0 and M2 (run only if justified) |
| H-GRAPH1 | Spatial propagation improves over temporal-only | G1 or G2 beats G0 and random-graph controls |
| H-GRAPH2 | Geographic and OD graphs are complementary | G4 beats the best of G1/G2 |
| H-GRAPH3 | Deseasonalised behavioural edges add information beyond geography | G3 (or G1+G3) beats G1 |
| H-GRAPH4 | Reliability-aware aggregation improves robustness | G5 beats its unweighted counterpart in disruption/corruption strata without full-population loss |
| H-REG1 | Calendar conditioning explains most useful regime structure | R1 beats R0; R2/R3 do not beat R1 |
| H-REG2 | Causally observable state adds information beyond calendar | R2 beats parameter-matched R1 |
| H-REG3 | Dynamic regime adaptation improves specific difficult conditions | R3 beats R2 in pre-declared strata and survives confirmation |

## UM-C3 baseline portfolio (registered 2026-12-24, before any C3 result; decision rule = UM-C2 paired rule)

| ID | Falsifiable hypothesis | Comparison |
|---|---|---|
| H-BL1 | Calendar climatology beats recent-signal persistence at long horizons but not at 15 min | B05 vs B02 per horizon |
| H-BL2 | Feature-based learners add information beyond the best naive references | B06/B07 vs B05 and B02 |
| H-BL3 | Recurrent/convolutional/multi-resolution temporal encoders add information beyond a non-recurrent MLP and the tabular references | B09 vs B08, B10/B11 vs B09, B09 vs B07 |
| H-BL4 | A single static geographic graph adds information beyond the matched temporal-only model and its parameter-matched non-spatial control | B12 vs B09 and B12 vs B12N |

## UM-C3B diagnostic spatio-temporal benchmark (registered 2026-12-25, before any C3B result; screening only, see tasks/UM-C3B.md)

| ID | Hypothesis (not confirmable by architecture-level comparison; requires later controlled mechanism ablations) | Screening comparison |
|---|---|---|
| H-C3B-01 | Fixed spatial propagation: STGCN exploits useful spatial dependence not captured by the node-independent GRU | B13 vs B09NR (B09 inner checkpoint, no refit), F1 and F3 |
| H-C3B-02 | Adaptive graph learning: Graph WaveNet captures predictive relations beyond the predefined geographic graph | B14 vs B09NR; learned vs geographic adjacency diagnostics |
| H-C3B-03 | Node-specific parameterisation: AGCRN improves heterogeneous stations through node embeddings, an adaptive graph and generated node-specific weights | B15 vs B09NR overall and in station-difficulty and activity strata |

## UM-C4 residual intelligence (registered 2026-12-26, before any C4 result; see tasks/UM-C4.md)

| ID | Hypothesis (prior observations treated as hypotheses) | Test |
|---|---|---|
| H-C4-01 | B05 matches or beats B09 at 180 min | C4-A3, per fold |
| H-C4-02 | B09 does not beat status persistence beyond 15 min | C4-G4 (Brier vs B02) |
| H-C4-03 | STGCN gains over B09NR are modest; GWN mixed; AGCRN worse (single fold, exploratory) | C4-A4 |
| H-C4-04 | Residuals of graph models and their control are highly correlated | C4-A5 |
| H-C4-05 | Anchors / multi-resolution / deviation representations add usable information | C4-B2..B6 |
| H-C4-06 | Neighbour information is graph-specific beyond matched random graphs | C4-C-* |
| H-C4-07 | Inventory and net flow carry status information under-used by B09; inventory censors flows | C4-E2..E4 |
| H-C4-08 | Data-driven regimes add information beyond the calendar; simple gating helps | C4-F* |
| H-C4-09 | Count misspecification remains after the mean error | C4-G1, G2 |
| H-C4-10 | Tasks are gradient-compatible on a shared encoder without negative transfer | C4-D2, D3 |
| H-C4-11 | Errors rise near origin-visible closures; missing inputs degrade models, with spill-over in graph models | C4-H1..H3 |


## 2026-12-26 independent checkpoint

C3B results are hypothesis-generating: fixed graph may help departure forecasts; adaptive graph may help some longer horizons. Neither effect is established; capacity and epoch-selection controls are required. See results/UM-C3B/README.md.

## 2026-12-26 C4 evidence update

See results/UM-C4/report/architecture_discovery_register.csv and independent review. Seasonal-recurrent fusion, multiresolution and deviations supported candidates; NB log-score improvement likelihood-specific. Graph and regime effects small or retrospective. Full MTL short pilot underperformed. Retain negative findings; C5 confirmation required.

## UM-C4.5 mapping (2026-12-26; no results yet)
| C4.5 | hypotheses tested (development evidence only) |
|---|---|
| B conditional spatial/reliability | H1, H2, H5 (graph signal conditional on unreliable own observations; spill-over; matched random/network controls) |
| C target representation | H4 (shared flow structure via (Q, p) / (Q, N)) |
| A conditional specialization | H3, H7 (state-dependent model accuracy; deployable conditional fusion) |
| D inventory transitions | H5, H6 (reliability-aware status transitions; inventory balance with unexplained U) |
| E selective sharing | H4 (transfer, gradient conflict, lookahead affinity) |



| C4.6 | hypotheses tested (development evidence only) |
|---|---|
| A efficient conditional fusion | H3, H7 (state-dependent constituent accuracy; deployable conditional fusion beyond horizon-specific blending) |
| B residual spatial learning | H1, H2 (spatially propagated matured forecast errors beyond own error memory and matched random graphs) |
| C temporal complementarity | multi-scale temporal hypothesis (daily / weekly information beyond recent multi-resolution history) |


| C4.7 | hypothesis tested (retrospective, development folds) |
|---|---|
| Screening reliability | An effect seen on F1 (or F1–F2) predicts a registered-favourable effect on the later folds, accurately enough to justify one- or two-fold screening of C5 variants |

| C5 | hypothesis (prepared; untested) |
|---|---|
| A3 RASP-Net | A reliability-attenuated residual over a causal seasonal profile improves on B09 / the blend on all four folds |
| A1 / A2 | Recurrent or multi-scale mixing of the multi-resolution history improves on B09 / the blend on all four folds |

## UM-FINAL (pre-registered 2026-12-27; untested)
| stage | hypothesis | decision rule |
|---|---|---|
| C5G | A spatial route (geo, fold-local OD, functional, adaptive) adds information beyond own history on the frozen RASP-Net core | beneficial only if it beats own-history AND both random graph controls (G5, Bonferroni) |
| C5R | An alternative representation of own history (folding, GAF, RP, MTF, CWT, SAX, Chronos-style or WaveToken-style tokens) beats raw history at matched lookback | ≤ 3 promoted from F4-inner screening; supported if beneficial on ≥ 1 flow task, harmful on none |
| C6-B | A persistence-aware transition anchor improves status where persistence beats A3 | trained only if B02 > A3 on all and unchanged cells at ≥ 2 horizons |
| C6-C | Selective departure/arrival sharing improves flows | ≥ 4/8 task-horizon comparisons beneficial vs A3, none harmful |
| C6-D | Reliability-aware models degrade less under simulated outages/staleness | descriptive with G5 classes (simulated) |
