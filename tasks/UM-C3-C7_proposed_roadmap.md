# Proposed C3–C7 scientific roadmap — 2026-12-24

**Status:** proposal for Amine's approval; no training, final-model choice, test evaluation or compute authorization. Supersedes no frozen contract. C1/C2 evidence: `evidence/UM-C1-review.md`, `evidence/UM-C2-review.md`, `evidence/UM-C2-P-review.md`.

## Research question
Can a station-specific temporal reference be improved by selectively routing complementary spatial and cross-task information when it is observable and reliable, particularly during disruptions? Predict recorded trips, not latent demand. Model gains do not establish causal redistribution. A dynamic mixture is optional, not a presumed contribution.

## Shared experimental contract
Use all 1,200 stations and the four registered horizons. F1–F4 expanding development folds; station selection and C1 exploratory exposure limit their independence. Fit every learned transform, graph, weights, thresholds and calibration only within the appropriate training period; use the purged 14-day inner stop window and refit outer training for the selected epoch count. Preserve matched keyed predictions across the full validation population. Official September–October confirmation: <=6 registered challengers plus necessary references; final November–December test once, frozen. Flow MAE/RMSE co-primary, status macro-F1 primary; no aggregate score. Report AP/recall empty/full, transitions, calibration, WAPE, macro nMAE and subgroup metrics. Registered paired minimum 1% gain plus CI excluding zero, agreement MAE/RMSE, >=3/4 same-sign folds, Holm within planned families, 7-day flow/3-day status blocks, event and community sensitivity. No material primary-task deterioration for general-purpose multi-task promotion; any targeted disruption-specific claim is declared separately. One seed screen, three seeds for promotion subject to budget; don't report screening as confirmation. Test untouched for decisions. Verify all real pipeline leakage, cache, target, mask, OD and coverage tests before training.

## C3 — baseline portfolio
| ID | Model/control | Purpose |
|---|---|---|
| C3-B01 | zero flow / majority status | floor |
| C3-B02 | last-bin flow / state persistence | short-term reference |
| C3-B03/B04 | daily/weekly seasonal naive | periodicity |
| C3-B05 | training-only station/day-type/slot profile | seasonal climatology |
| C3-B06 | lag/calendar linear count and multinomial logistic | interpretable nonlinear-free control |
| C3-B07 | GPU XGBoost global tabular | strong feature-based control; first profile real memory |
| C3-B08/B09/B10 | global node-independent MLP / GRU / TCN | non-spatial neural controls |
| C3-B11 | compact multiresolution patch GRU | representation reference, not PatchTST replication |
| C3-B12 | matched single-graph temporal model | spatial reference; retain strongest node-only control |

Masked softplus mean Poisson NLL for counts (constant terms optional); matched MSE challenger only when diagnostics justify; unweighted masked cross-entropy for status initially. Per-task/horizon reduction over valid targets. Compare same available inputs, origins, updates, and record parameter counts, training and inference time. No class weighting, negative-binomial loss or custom optimizer by default. Save complete OOF, metrics, predictions, learning curves, configs, seeds, checkpoint and actual usage. Start with real 1-epoch GPU pilot, including validation and checkpoint I/O; obtain measured units/hour and remaining balance.

## C4 — model-dependent failure forensics
| ID | Question | Diagnostic/control | Decision |
|---|---|---|---|
| C4-R1 | What temporal structure remains? | OOF residual ACF, lag/calendar conditional residuals, horizon and peak error; compare seasonal reference | seasonal anchors or multiresolution if residual predictive information |
| C4-R2 | Is error spatially structured beyond local signal? | residual edge association under distance/degree-matched nulls, directed lag, network factor removal, full coverage | targeted graph experiment only if incremental evidence |
| C4-R3 | Which tasks cooperate? | paired dep/arr residuals and status errors by fill; task-gradient cosines and magnitudes measured during separate diagnostic shared fit | grouped sharing or separate heads; test against independent models |
| C4-R4 | When does reliability matter? | stale/closed vs open; onset/ongoing, horizon, neighbor distance, train-only strata; event blocks; no causal interpretation | distinguish measurement masks from actual closure signals |
| C4-R5 | Why do rare states fail? | confusion, transition onset/recovery, PR, reliability diagrams, calibration, durations | rare weighting/threshold/calibration experiment only if needed |
| C4-R6 | Do unexplained regimes remain? | residual state dependence beyond calendar and observable fill/reliability; train-only causal state estimator, stable fold replication | no latent model if evidence absent (all four C1 regime hypotheses rejected) |

## C5 — controlled discovery programs
* T: same history and approximately same capacity, raw vs explicit lag anchors vs multiresolution representation; node embedding vs no embedding if station heterogeneity remains. C1 diagnostic proxy improvements are not neural accuracy results.
* MTL: compare independent D/A/S, shared D+A with S separate, D+S, A+S, all three (progressive pair screen, not full grid). Equal inputs, loss scaling fitted on train, target masks and budgets; parameter-matched control as well as practical runtime. Gradient conflicts are diagnostic, not proof of negative transfer; PCGrad only after interference evidence. Promote sharing only under task-wise rules.
* GRAPH: node-only, self-node capacity control, geographic, fold-local directed OD, both, matched randomized graph; if residual supports it, train-only deseasonalized behavioral graph. Separate fixed mixing from learned mixing. Keep direction and edge counts controlled; graph ablation and influence plots are not causal proof.
* REL: no reliability input vs reliability features (age, mask, fill, reported closure) vs reliability-conditioned messages; simple fixed gate control versus learned gate; preserve self path and explicit closure signal. Corrupt only input data, never targets; realistic station/network missingness, events, matched open-control strata. Retrospective outage records are evaluation-only. Avoid claiming prediction of unseen station IDs.
* REG: calendar-only vs causal observable state-conditioned model vs parameter-matched static model; latent HMM/MoE only if C4 detects stable extra information, otherwise reject. Any state representation assigned with only past data.
* INT: evaluate at most the most promising components in small factorial interaction (base, A, B, A+B), then one leave-one-component-out comparison for each retained module; no automatic stacking of improvements. Inventory consistency auxiliary only if measured status and cumulative flow support it; do not enforce hard conservation given unobserved rebalancing.

For all: scientific question, hypothesis, fixed control, registered endpoint/acceptance/rejection and compute cap per run in `EXPERIMENTS.csv`; save negative results. Screening on equal deterministic time blocks only if approved, full stations and full OOF evaluation, full-origin retraining for promotions. No test-based iteration.

## C6 — confirmation
Freeze <=6 contenders with exact architecture, hyperparameters, training schedule, seeds, calibration and primary hypotheses. Chronological official validation once, select registered winner(s), refit train+validation only if approved beforehand and fit all transforms anew, use locked Nov–Dec final test once. Report primary comparisons, horizon/rare/closure/operational strata, block/event/community uncertainty, sensitivity to feed gaps, station identity and freshness, clean-vs-corrupted input performance. Report all negative/inconclusive outcomes. Consider chronological split conformal for counts only with separately designated calibration period: report empirical coverage, width and interval score, no blanket guarantee under temporal dependence or regime drift. Test comparisons and ablations predeclared. If neither graph nor MTL helps, keep strong baseline and report the scientifically informative negative result.

## C7 — deployment and report
Station/horizon interactive map with arrivals, departures, status probabilities, prediction timestamp and observable reliability; fallback/uncertainty disclosures. New-input inference smoke test and screenshots. Teacher's README <=3 commands, pinned environment, download script/small samples, weights or reproduction script, DATASHEET, MODEL_CARD, reports and AI/contribution statement. Store each run's code/config/metrics/logs/figures in repository; Drive for full prediction/checkpoint archives, with hash and manifest. GitHub notebooks may show saved outputs but do not auto-run Colab.

## Budget and stopping
C2 stand-ins: ~46.28 h typical 8 full epochs scenario, ~86.61 h 15 epochs, not guaranteed; real pilot required. Proposed share of remaining units: C3 20%, C4 8%, C5 37%, C6 25%, reserve 10%. Only L4 for model/analysis runs, CPU housekeeping within notebook. Restrict architecture multiplicity before evaluation coverage. Cap screening and promote only justified models; do not use the 1/8-origin scenario as comparable full training.

## Literature anchors
1. Cini et al. (2023), Taming Local Effects in Graph-based Spatiotemporal Forecasting, NeurIPS: https://proceedings.neurips.cc/paper_files/paper/2023/hash/ad58c61c71efd5436134a3ecc87da6ea-Abstract-Conference.html — global/local control.
2. Nie et al. (2023), A Time Series is Worth 64 Words: https://arxiv.org/abs/2211.14730 — patch representation control.
3. Li et al. (2018), DCRNN: https://arxiv.org/abs/1707.01926 — directed spatial diffusion reference.
4. Geng et al. (2019), Spatiotemporal Multi-Graph Convolution Network for Ride-Hailing Demand Forecasting: https://aaai.org/papers/03656-spatiotemporal-multi-graph-convolution-network-for-ride-hailing-demand-forecasting/ — multiple relation types; not novelty by itself.
5. TAGCN (2021), Station-level demand prediction for bike-sharing system via a temporal attention graph convolution network: https://doi.org/10.1016/j.ins.2021.01.065 — hour/day/week periodicity and bike check-in/out control.
6. Standley et al. (2020), Which Tasks Should Be Learned Together?: https://proceedings.mlr.press/v119/standley20a.html — task grouping.
7. Yu et al. (2020), Gradient Surgery for Multi-Task Learning: https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html — gradient interference intervention.
8. Zhao et al. (2025), Robust spatio-temporal demand prediction for bike-sharing systems with dynamic hierarchical structure: https://link.springer.com/article/10.1007/s42486-024-00167-8 — spatial/temporal heterogeneity and targeted residual analysis; do not claim our combination is novel without systematic prior-art review.
