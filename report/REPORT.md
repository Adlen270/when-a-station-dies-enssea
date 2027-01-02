# When a Station Dies: Evidence-Driven Multi-Horizon Bike-Sharing Forecasting

**This is an earlier draft, kept for its links to the evidence. The submitted report is [Final_Report.pdf](Final_Report.pdf).**

ENSSEA — Introduction to Deep Learning, final project report (draft for Amine's review, 27 December 2026; application section and links
updated on 28 December 2026).
Every number below is taken from the archived evidence named in brackets; nothing is estimated for this report.

## 1. Abstract

We forecast 15-minute departures and arrivals and the operational status (empty / normal / full) of 1,200 New York Citi Bike
stations at 15, 30, 60 and 180 minutes. Instead of assuming that graph neural networks or task sharing help, we ran a staged,
budgeted research protocol (C0–C7): a data contract and leakage audit, model-independent investigations, a chronological
four-fold validation design, a baseline portfolio, residual and model-dependent investigations, three original architectures,
a matched graph-necessity study, confirmation, and a single sealed official test. The selected model, **RASP-Net** (A3), forecasts
each station from its own recent anomalies around a causal seasonal profile and has no graph. On the final test it beats
persistence, the seasonal profile and a blend baseline on flows at every horizon (MAE reductions 17.17–29.14%, 17.29–22.69% and
7.95–10.80%), but its 0.37–1.84% flow gain over a GRU is statistically inconclusive, and **persistence beats it on status
macro-F1 at all four horizons**. Matched graph branches added nothing measurable in our design. We report these negative and
inconclusive results as findings and ship a historical-replay application that runs the frozen checkpoints on CPU.

## 2. Introduction

Bike-sharing operators rebalance bikes using short-horizon expectations of where trips will start and end and which docks will
become empty or full. Station-level series are sparse, noisy, seasonal and affected by data-feed gaps and closures ("a station
dies"). The original project title asked whether *reliability-aware multi-graph spatio-temporal learning* improves such
forecasts. Our contribution is the evidence-driven answer to that question under a fixed compute budget:

1. A verified forecasting contract (C0): independently reconstructed flows (0 differing cells), explicit task/horizon masks,
   training-only statistics, and a four-fold expanding chronological validation with purging; 31/31 adversarial leakage checks (C2).
2. A diagnostic programme (C1, C4–C4.7) that turned 33 model-independent and 39 residual findings into architecture hypotheses,
   and an audit showing that single-fold screening preserved only 71.25% of non-baseline gains (C4.7) — hence all principal
   comparisons used four folds.
3. Three original architectures (A1 SeasonGRU, A2 MS-ID Mixer, A3 RASP-Net) at matched ~34–36k parameters, a matched graph study
   (C5G) and a sealed selection and test (C7), with every negative result preserved.
4. A historical-replay application with CPU inference validated against the saved development predictions.

The report follows the outline: related work (3), data (4), methods (5), protocol (6), results (7), application (8), discussion (9).

## 3. Related work

Spatio-temporal graph networks model road or station networks with fixed or learned graphs: STGCN combines graph and temporal
convolutions [1], Graph WaveNet adds an adaptive adjacency and dilated convolutions [2], and AGCRN learns node-specific
parameters and the graph inside a recurrent cell [3]. STID showed that simple spatial and temporal identity embeddings rival such
models on traffic benchmarks [4], suggesting much of the gain comes from distinguishing nodes and time slots rather than message
passing — a hypothesis our C4/C5G investigations tested directly on station flows. For periodic series, CycleNet models learnable
recurrent cycles and forecasts the residual [5], and TimeMixer mixes decomposed multi-scale components [6]; RASP-Net similarly
forecasts residuals around a seasonal anchor, but the anchor is a causal, training-only station × day-type × slot profile rather
than a learned cycle, and A2 adapts multi-scale mixing. Missing observations are handled in GRU-D by masks and decay [7] and, for
graphs, by spatio-temporal downsampling [8]; our availability masks and the gate q are a much simpler, network-level mechanism.
Global probabilistic recurrent models such as DeepAR [9] motivate our shared-weight station models with Poisson outputs, and
Chronos [10] motivated the symbolic-token representation screened in C5R. Course links: recurrent networks (GRU), MLP-Mixer
style token/feature mixing, residual connections and LayerNorm, embeddings, softmax cross-entropy and Poisson likelihoods,
Adam, early stopping and mixed precision.

## 4. Data

- **Sources:** Citi Bike trip histories (15 monthly archives, 56,942,461 rows), CityBikes station-status change logs (~3-minute
  scraper cadence), retrospective hourly weather (excluded from the final model) and a deterministic calendar [DATASHEET.md,
  evidence/UM-C0-002.md]. Licence terms are listed in DATASHEET.md for confirmation.
- **Grid:** 1,200 stations × 40,896 15-minute rows (1 Nov 2024 – 31 Dec 2025 UTC). Station selection (reconstructed exactly):
  the 1,200 stations nearest a central Brooklyn point among 1,976 stations present in all 10 training months with ≥ 2,400
  training trips — a compact active core (survivorship bias).
- **Targets:** departures and arrivals per bin (Poisson-like counts, mean ≈ 1 trip per bin) and the status class at the target
  instant; masks exclude invalid flow timesteps (112 of 40,896) and unknown status.
- **Splits:** development [0, 29184) with four expanding folds (validation months May, June, July, August 2025), official
  validation [29184, 35040) (Sep–Oct 2025) and official test [35040, 40896) (Nov–Dec 2025). Test outcomes were never used before
  the frozen selection.
- **Known issues:** out-of-service periods produce zero flows, stale and change-only status, 4 network-wide feed gaps, declining
  status coverage in validation/test, outcome-conditioned outage evidence (51 / 28 / 9 confirmed intervals).
- Figures: [report/figures/c0](figures/c0/README.md) (coverage, missingness, temporal and spatial patterns).

## 5. Methods

**Shared inputs.** At origin t a model sees flow bins ≤ t−1 and status instants ≤ t: a 96-bin (24 h) window of 32 channels
(normalised flows, availability, status fractions/flags, reliability bits, status age, calendar), static and target-calendar
context, causal anchors (same slot 1 day, 1–4 weeks earlier), and a causal profile P (station × day-type × slot) computed from
prefix sums with a hierarchical fallback (station → network → prior) frozen at the fit end.

**Losses.** Counts: Poisson negative log-likelihood with mean μ = softplus(score) (+1e-6); status: softmax cross-entropy over
three classes; four direct horizons; masked averaging over valid cells.

**A1 SeasonGRU** (36k parameters): GRU over the window, fused with recent/profile summaries, a station embedding and context,
then a per-horizon residual MLP head. **A2 MS-ID Mixer** (36k): mask-aware 15-min / 1-h / 3-h token scales with two
token/feature mixing blocks each. **A3 RASP-Net** (33.7k flows, 34.0k status):

  flows:  score_h = softplus⁻¹(P_h) + Δseason_h + q · Δlocal_h,   status:  logits_h = log P_h + Δseason_h + Δlocal_h

where Δseason is an MLP on profile/recent summaries, embedding, context and horizon, Δlocal reads the last 16 bins of anomalies
log1p(y) − log1p(P) with availability, and q = share of available flow bins among the last 16 bins of the network-wide feed.
Correction layers start near zero, so the untrained model equals the profile forecast. An optional late sparse spatial route
(graph ∈ {self, network, geographic, random controls}) was used only in C5G; the final model has graph = none.

![Diagram of RASP-Net: seasonal profile, seasonal correction and local correction, for trips and for the status](figures/c5/architectures/A3_RASP_Net.png)

*RASP-Net. Top: forecast of departures or arrivals, with two separate models. Bottom: forecast of the status.*

**Training.** Adam (lr 1e-3), effective batch 16, gradient clipping 1.0, fp16 autocast on an NVIDIA L4, ≤ 4 epochs with
inner-holdout early stopping (patience 2) and refit to the fold end, seed 0, reduced capacity (budget decision after L4 profiling).

## 6. Experimental protocol

- **Baselines (C3):** B01 zero/majority, B02 persistence, B03/B04 daily/weekly seasonal naive, B05 historical profile, B06 GLM,
  B09 GRU (84 completed jobs: 7 models × 4 folds × 3 tasks). B07 XGBoost and B08 MLP were interrupted — **no verified completed
  XGBoost evaluation** exists; B10–B12 were deferred. C3B ran STGCN, Graph WaveNet and AGCRN on F1 only (diagnostic).
- **Metrics:** MAE and RMSE (primary, flows), WAPE, Poisson deviance, station-macro NMAE; status macro-F1 (primary), log loss,
  Brier, per-class precision/recall, AP for empty/full; disruption sub-populations.
- **Inference (C2 rule):** paired day-block bootstrap (B = 1000), 1% minimum effect, MAE and RMSE agreement, fold-direction
  consistency, Holm/Bonferroni across horizons. A comparison is *beneficial*, *harmful*, *equivalent* or *inconclusive*.
- **Selection (C7, pre-registered):** flows min mean-horizon (MAE/MAE_B05 + RMSE/RMSE_B05)/2, status max mean macro-F1; relative
  tie < 0.25% → lower training time; research arm (custom contenders) and operational arm (+ B02, B05, B09, blend); frozen
  manifest and seal before the test gate; one test evaluation.
- **Compute:** owner budget 100 Colab compute units on an NVIDIA L4 only. C5 used 8.419 GPU-hours; the integrated campaign
  C5G–C7 had a 28-CU cap with a 7.39-CU protected reserve (19.7 CU reported remaining after C7); the C5R follow-up used an
  estimated 3.719 CU. Final balances after the last session were not independently verified.

## 7. Results

### 7.1 Development (C5, four folds)

All 36 principal jobs completed. Against the GRU (B09), A3's MAE gains were 2.09–2.72% (departures) and 2.90–4.07% (arrivals),
accepted at all eight flow cells; A1 passed 8/8 and A2 7/8 [results/UM-C5/final/report/comparisons.csv]. The three architectures
are closely comparable (A3 vs A1/A2 status differences inconclusive at all horizons); we hypothesise that they share the same
dominant seasonal/profile information, which C4.6 probes support (training-only profiles added 3.78–16.33% MAE gains to recent
inputs) but which is not an isolated causal demonstration. On status, A3 was worse than the GRU at 15 minutes and did not beat
persistence. A3 was the fastest (7,072 s summed observed training time vs 11,104 s A1 and 10,828 s A2).

### 7.2 Graph necessity (C5G) and confirmation (C6)

C5G attached graph branches (geographic, functional, adaptive) to a frozen A3 core for two epochs and compared them with
identical self, network-pooling and matched random graphs. All tested task-level graph branches were practically equivalent to
these controls; no global graph was accepted (120 units completed). A geographic status benefit appeared only in a high-activity
subgroup. This is a **restricted negative finding** about these graph variants, this core and this training budget — not proof
that spatial relationships do not exist. C3B's STGCN beat A3 on F1 (e.g. departures MAE 0.6346 vs 0.6778 at 15 min), but with
1,247,940 vs 33,746 parameters (≈ 37×), on one fold, without refit and with a different epoch protocol: a lead, not a matched result.
C6 found zero accepted gains for the shared-trunk variant A3S (8 comparisons, runtime ratio 0.71) and the transition-anchor
variant A3T (4 comparisons); simulated long gaps and stale observations produced materially harmful A3 comparisons.

![Gain in MAE of each graph branch over the branch without neighbours, departures and arrivals](../results/UM-FINAL/report/figures/c5g_graph_vs_self.png)

*C5G, development folds F1 to F4. Each point is the reduction of MAE compared with the same branch without neighbours, with its corrected
interval; a point on the right is better. `random_deg` and `random_dist` are random graphs, `network` is the network average and
`core` is RASP-Net without any added branch. The dotted lines mark ±1%, the minimum effect fixed in advance.*

### 7.3 Final test (C7)

| Horizon | Dep. MAE A3 / B09 | Arr. MAE A3 / B09 | Status macro-F1 A3 / B09 / B02 |
|---|---|---|---|
| 15 min | .4849 / .4867 | .4809 / .4892 | .8457 / .8578 / .8492 |
| 30 min | .4935 / .4975 | .4876 / .4967 | .7845 / .7883 / .7894 |
| 60 min | .5006 / .5065 | .4944 / .5001 | .7160 / .7112 / .7210 |
| 180 min | .5183 / .5245 | .5090 / .5143 | .5847 / .5531 / .5871 |

[evidence/UM-FINAL-result-review.md] 44 registered comparisons: 28 beneficial, 13 inconclusive, 2 equivalent, 1 harmful
(dependent, not independent trials). Flows: A3 beats B02, B05 and the blend at every horizon and task; vs B09 all eight joint
verdicts are inconclusive (0.37–1.84%). The gain over B05 is larger on the test than in development; seasonal drift between the
training months and November–December is a possible explanation, not a demonstrated one. Status: persistence beats A3 on
macro-F1 at all four horizons; vs B09, A3 is meaningfully harmful at 15 minutes, equivalent at 30, inconclusive at 60 and 180
(A3 +3.16 macro-F1 points at 180 minutes but worse log loss, .1923 vs .1845). A3 beats B05 on status at all horizons.

![MAE on departures and arrivals and macro-F1 on status, by horizon, official test](../results/UM-FINAL/report/figures/c7_test_horizons.png)

*Official test, November and December 2025. The dark grey line without a legend entry in the first two panels is the blend.*

Complete scores, intervals and descriptive results: [OFFICIAL_TEST.md](../results/OFFICIAL_TEST.md).

### 7.4 Negative and inconclusive results kept on record

C1: 12 of 33 findings rejected; C4: 39 exploratory findings, residual graph corrections not accepted (C4.6); C4.5: 0/60
conditional comparisons passed; C4.7: 28.75% of single-fold promotions not preserved; C5G: no graph accepted; C6: A3S/A3T not
accepted; C5R: no representation accepted (Appendix A); B07–B12 incomplete or deferred.

Figures: [comparison of the three architectures](../results/UM-C5/final/report/figures/), [error analysis](../results/UM-C4/README.md),
[single-fold decisions](../results/UM-C47/figures/), [architecture diagrams](figures/c5/architectures/). All results by question:
[index of results](../results/README.md).

### 7.5 Supplementary analysis (UM-POST; after the test was opened)

All five mandatory experiments completed on the L4 (8.41 estimated compute units). These use development folds only; they do not reopen selection or establish a new test-set gain. The frozen A3 selection remains unchanged.

| Question | Evidence | Interpretation |
|---|---|---|
| Does reliability gating help? | Removing q increased departures MAE by 1.08% relative to normal q during simulated 6-hour gaps | Harmful under the registered joint rule; clean and 1-hour conditions practically equivalent; arrivals also practically equivalent |
| Does the explicit seasonal anchor help? | Removing it increased departures MAE by 0.97%; A3-direct still beat GRU by 1.33% MAE | Anchor advantage inconclusive under the joint MAE/RMSE rule; other architectural features also matter |
| Does the departure result persist at another seed? | A3 seed 1 vs GRU seed 0: MAE -3.31%, RMSE -2.27% on F1-F4 | Both accepted; A3 seed 1 vs seed 0 overall inconclusive, so not a general variance estimate |
| Is GRU seed sensitivity decisive? | A3 seed 0 vs GRU seed 1: MAE -2.32% on F1/F4 | Descriptive only; two folds, joint verdict inconclusive |
| Is geographic propagation necessary in this STGCN? | Geographic vs diagonal self-only: MAE advantage 0.25%, RMSE 0.34%, 1,247,940 parameters each | Practically equivalent on F1; no four-fold or universal graph claim |

Source: [registered supplementary comparisons](../results/UM-POST/report/comparisons.csv), [run report](../results/UM-POST/report/POST_REPORT.md), [independent review](../evidence/UM-POST-completed-review.md). POST-06 was omitted before execution for the budget; POST-07/08 remain unexecuted. All new GPU experiments were restricted to development data.

## 8. Application

`app/` is a local historical-replay explorer. It sets the frozen A3 RASP-Net forecasts beside what was recorded at the 1,200 stations
for one week of the F4 development month: 31 July 2025, 20:00 to 7 August, 22:45, New York time. Real-time trip observations are not
available, so the application is explicitly a replay. The official test results are shown on a separate page.

**Architecture.** `app/prepare.py` runs the frozen pipeline on CPU, checks the checkpoint hashes against the C7 freeze manifest and
validates the outputs against the saved development predictions (counts |Δ| ≤ 0.02 + 0.02|ref|, probabilities ≤ 0.02 on ≥ 99.9% of
cells). `app/explorer.py` verifies the SHA-256 of the installed replay, places every forecast on the 15-minute bin that ends one lead
after its issue time, and refuses to start without validated forecasts. `app/app.py` is a standard-library server bound to
`127.0.0.1`. The page is plain HTML, CSS and JavaScript with bundled geography and a bundled copy of Leaflet, so the interaction runs
in the browser and the map works without internet.

**User guide.** One drawing is used at every scale: the ring is what the model expected, the disc is what was recorded, and colour is
the difference (orange: forecast above the record; blue: below). The wide map shows 67 neighbourhoods, which split into their stations
on zoom. A timeline of the week selects the time window for the map and the panel together. For a station, the panel gives the issue
time, the target bin, expected and recorded departures and arrivals, the signed error, the same hours on other days, the same window at
all four leads, and the status probabilities with the observed status. "Follow a station that went silent" replays a station whose
movements stopped and shows how long each lead kept expecting them. Full guide:
[app/README.md](../app/README.md).

**Derived signals.** A *clear miss* has a signed Poisson deviance residual of at least 3 in absolute value; in 2-hour windows, chance
alone would flag 0.2% of stations and the record flags 3.1%. It is a screening rule, not a confidence interval. A *silent station*
recorded no departure and no arrival for at least 2 hours while the 60-minute forecasts expected at least 20 movements; 20 stations
qualify in this week.

**Limits.** The replay covers one development week and is not evidence of test performance. It cannot say why a station went silent.
RASP-Net's reliability gate is network-wide and stayed at 100% all week, so it did not react to any single station. On the official
test persistence scored higher than RASP-Net on status macro-F1 at all four horizons, so the status probabilities are descriptive and
the map is never coloured by them.

![Network view: the two hours with the largest network-wide miss, Saturday 2 August 2025, 12:00 to 14:00](figures/app/explorer_city.png)

*Network view: the two hours with the largest network-wide miss, Saturday 2 August 2025, 12:00 to 14:00.*

![Station view: E 40 St & Park Ave in the same window, 192 movements expected one hour ahead and 571 recorded](figures/app/explorer_station.png)

*Station view: E 40 St & Park Ave in the same window, 192 movements expected one hour ahead and 571 recorded.*

![A silent station: 6 Ave & W 33 St recorded nothing for 18.3 hours while one-hour-ahead forecasts expected 143 movements](figures/app/explorer_silent_station.png)

*A silent station: 6 Ave & W 33 St recorded nothing for 18.3 hours while one-hour-ahead forecasts expected 143 movements.*

## 9. Discussion

**What worked.** The contract and validation design prevented the usual leakage paths and made negative results trustworthy; a
small seasonal-residual model reached the GRU's accuracy class at a lower cost and is easy to explain (an untrained RASP-Net *is*
the profile forecast).
**What did not.** Spatial graphs, task sharing and alternative temporal representations gave no measurable, confirmed benefit
in our matched designs; status forecasting did not beat persistence, which is very strong when labels are change-only and stale.
**Why (hypotheses).** Fifteen-minute station counts are noise-dominated; most predictable structure is seasonal and local; the
availability gate is network-wide, so it cannot express station-specific outages; budgets (single seed, four epochs, reduced
capacity) limit the power to detect small effects.
**Ethics and responsible use.** Forecasts of a selected active core may under-serve peripheral neighbourhoods if used for
rebalancing; the model is not a guarantee of availability nor a causal outage model; no personal data are used.
**Limitations.** One seed in the sealed campaign (a limited two-seed departures analysis was conducted afterwards); reduced capacity; four epochs; selected stations; observational disruption labels; weather
excluded; no secondary refit; incomplete XGBoost/MLP baselines; station-specific outage forecasting unresolved.
**Future work.** Station-level reliability gates; multi-seed confirmation; matched-protocol graph models at equal budgets;
calibrated status probabilities; real-time feeds for an operational service.

## 10. Conclusion

An honest answer to "when a station dies, do graphs and reliability-aware learning help?" is: in this network and protocol, a
compact seasonal-residual model without a graph forecasts flows as well as a GRU and much better than naive baselines, while
status remains dominated by persistence. The evidence, code and replay application are provided in the project repository for verification.

## References

1. B. Yu, H. Yin, Z. Zhu. Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting. IJCAI 2018, 3634–3640. https://doi.org/10.24963/ijcai.2018/505
2. Z. Wu, S. Pan, G. Long, J. Jiang, C. Zhang. Graph WaveNet for Deep Spatial-Temporal Graph Modeling. IJCAI 2019, 1907–1913. https://doi.org/10.24963/ijcai.2019/264
3. L. Bai, L. Yao, C. Li, X. Wang, C. Wang. Adaptive Graph Convolutional Recurrent Network for Traffic Forecasting. NeurIPS 2020. https://arxiv.org/abs/2007.02842
4. Z. Shao et al. Spatial-Temporal Identity: A Simple yet Effective Baseline for Multivariate Time Series Forecasting. 2022. https://arxiv.org/abs/2208.05233
5. S. Lin et al. CycleNet: Enhancing Time Series Forecasting through Modeling Periodic Patterns. NeurIPS 2024. https://papers.nips.cc/paper_files/paper/2024/hash/bfe7998398779dde03cad7a73b1f81b6-Abstract-Conference.html
6. S. Wang et al. TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting. ICLR 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/a7ac8a21e5a27e7ab31a5f42a0117bdb-Abstract-Conference.html
7. Z. Che, S. Purushotham, K. Cho, D. Sontag, Y. Liu. Recurrent Neural Networks for Multivariate Time Series with Missing Values. Scientific Reports 8, 2018. https://doi.org/10.1038/s41598-018-24271-9
8. I. Marisca, C. Alippi, F. M. Bianchi. Graph-based Forecasting with Missing Data through Spatiotemporal Downsampling. ICML 2024. https://proceedings.mlr.press/v235/marisca24a.html
9. D. Salinas, V. Flunkert, J. Gasthaus, T. Januschowski. DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks. International Journal of Forecasting 36(3), 2020. https://doi.org/10.1016/j.ijforecast.2019.07.001
10. A. F. Ansari et al. Chronos: Learning the Language of Time Series. 2024. https://arxiv.org/abs/2403.07815

(Seven of the ten are from 2020 or later. URLs 1–4 and 10 were opened and checked on 27 Dec 2026; 5–9 were recorded with URLs in
`tasks/UM-C5-architecture-proposal.md` during C5 design; Amine should confirm author lists against the PDFs before submission.)

## AI and external-resources declaration

This project used AI assistants under Amine's supervision. **ChatGPT** (OpenAI) acted as independent scientific reviewer of
designs, packages and results (reviews in `evidence/*review*.md`). **Claude** (Anthropic, via Claude Code) implemented code,
tests, Colab packages, analyses, documentation, this report draft and the application. All experiments ran on Google Colab
(NVIDIA L4); data from Citi Bike, CityBikes and a weather service (DATASHEET.md); open-source libraries in requirements.txt.
Decisions (scope, budgets, approvals, final-test opening) were taken by Amine. Members must review and edit this draft and state
their own contributions below.

## Member contributions

See the contribution table on page 34 of the [final report](Final_Report.pdf).

## Appendix A — C5R alternative temporal representations (exploratory)

C5R screened representation families (seasonal folding, recurrence plots, symbolic tokens, hybrids) on the F1 inner holdout
(selection-conditioned) and promoted R1 seasonal folding (L = 672) vs raw 672, R3 recurrence plot (L = 96) vs raw 96 and R7
Chronos-style symbolic tokens. The supplemental four-fold follow-up [evidence/UM-FINAL-C5R-followup-result-review.md] completed R1
and R3 (16 new jobs); R7's outer jobs were skipped for budget. Pooled over folds and horizons (positive = lower error):

| Representation / scenario | Departures MAE / RMSE gain (%) | Arrivals MAE / RMSE gain (%) | Verdict D / A |
|---|---|---|---|
| R1 seasonal folding, clean | −1.21 / −1.65 | −0.64 / −1.58 | harmful / harmful |
| R3 recurrence plot, clean | +1.13 / −0.25 | +0.63 / −0.80 | inconclusive / inconclusive |
| R1, 20% station history loss 3 h | −0.66 / −0.47 | −0.19 / −0.49 | inconclusive / inconclusive |
| R3, 20% station history loss 3 h | −1.21 / −1.76 | −1.65 / −2.31 | harmful / harmful |
| R1, simulated 1-h network gap | +1.43 / +1.37 | +1.95 / +1.47 | beneficial / beneficial |
| R3, simulated 1-h network gap | +1.61 / +2.04 | +1.22 / +1.35 | beneficial / inconclusive |

No representation was accepted for normal operation; conditional benefits under simulated network-wide gaps and transition
subgroups are descriptive. R7 has no outer-fold evidence; the incremental branch was not tested. These results do not change
the frozen C7 selection or test claim and do not show that all imaging/tokenisation families are harmful.

## Appendix B — submission checklist (status 28 Dec 2026)

Report draft: complete except the member table and Amine's edits. Application: implemented and tested; the replay file must be obtained from
the project team. Reproducibility: three-command path documented; clean-checkout tests in
[UM-CLOSEOUT-01](../evidence/UM-CLOSEOUT-01.md). Licence: MIT proposed for original code only. Details:
[submission checklist](submission_checklist.md).
