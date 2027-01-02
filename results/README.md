# Index of results

Each line gives a question, what was compared, what the data show, and the file that proves it. Start with the
[official test scores](OFFICIAL_TEST.md). Model names, stage codes and verdicts are explained in the
[project guide](../docs/PROJECT_GUIDE.md#what-the-codes-mean).

[Official test](#1-official-test) · [Baselines](#2-baselines) · [Model selection](#3-model-selection) · [Ablations](#4-ablations) ·
[Error analysis](#5-error-analysis) · [Robustness](#6-robustness-to-missing-data) ·
[Negative and incomplete results](#7-negative-inconclusive-and-incomplete-results) · [Reproducibility](#8-reproducibility) ·
[Folders](#9-folder-by-folder) · [The seven starting hypotheses](#10-the-seven-starting-hypotheses)

Two kinds of numbers appear here and must not be mixed:

- **Official test**: November and December 2025, opened once after the model was chosen (section 1).
- **Development**: May to August 2025, the four folds F1 to F4 used to build and compare models (all other sections). Only the final
  choice of the model, in section 3, uses September and October 2025.

A gain is always a reduction of the error (MAE or RMSE) or an increase of macro-F1, in percent of the reference. On the official test,
differences of macro-F1 are given in points (hundredths).

## 1. Official test

| Question | Compared | What the data show | Evidence |
|---|---|---|---|
| Does RASP-Net forecast trips better than simple references? | RASP-Net against persistence, seasonal profile and blend | Yes at all four horizons: MAE lower by 17.17 to 29.14%, 17.29 to 22.69% and 7.95 to 10.80% | [Scores](OFFICIAL_TEST.md#departures), [44 comparisons](UM-FINAL/c7/test/comparisons.csv) |
| Does it forecast trips better than a GRU? | RASP-Net against the GRU, same training data | Not established: MAE lower by 0.37 to 1.84%, all eight verdicts inconclusive | [Intervals](OFFICIAL_TEST.md#rasp-net-against-the-gru-with-intervals) |
| Does it forecast the station status better than "nothing changes"? | RASP-Net against persistence | No: persistence has the higher macro-F1 at all four horizons, by 0.24 to 0.50 points (equivalent at 15 minutes, inconclusive after) | [Scores](OFFICIAL_TEST.md#station-status) |
| And better than a GRU? | RASP-Net against the GRU | No: worse at 15 minutes, equivalent at 30, inconclusive at 60 and 180 | [Verdicts](OFFICIAL_TEST.md#verdicts-of-the-44-registered-comparisons) |
| Was RASP-Net the best of our three architectures on the test? | RASP-Net, SeasonGRU and MS-ID Mixer, for description only | Not on every score: the other two have a lower MAE on departures and arrivals | [Descriptive scores](OFFICIAL_TEST.md#the-two-architectures-that-were-not-selected) |

Independent review of this stage: [UM-FINAL-result-review](../evidence/UM-FINAL-result-review.md).

## 2. Baselines

| Question | Compared | What the data show | Evidence |
|---|---|---|---|
| Which simple model is hard to beat? | Seven completed baselines, four folds, three tasks (84 runs) | The GRU has the lowest MAE at 15, 30 and 60 minutes. At 180 minutes the seasonal profile is lower: 0.760 against 0.767 for departures, 0.752 against 0.767 for arrivals. On the status the GRU leads at 15 minutes only; persistence is as good or better after | [Means over folds](UM-C3/tables/headline_full_mean_over_folds.csv), [figure](UM-C3/figures/c3_01_baselines_by_task_horizon.png), [scope](UM-C3/README.md) |
| Do published graph networks beat a GRU here? | STGCN, Graph WaveNet and AGCRN against a GRU, fold F1 only, three epochs at most | Mixed: STGCN has a 1.9% lower MAE on departures and 0.9% on arrivals with about 37 times more parameters; Graph WaveNet gives no clear gain; AGCRN is 4.4 to 4.9% worse. One fold is a lead, not a proof | [Headline table](UM-C3B/tables/headline_full.csv), [training summary](UM-C3B/tables/training_summary.csv), [scope](UM-C3B/README.md) |

Not completed: XGBoost (B07) and MLP (B08) were interrupted, B10 to B12 were postponed. No result is claimed for them.

## 3. Model selection

| Question | Compared | What the data show | Evidence |
|---|---|---|---|
| Do our three architectures improve on the GRU? | SeasonGRU (A1), MS-ID Mixer (A2) and RASP-Net (A3), four folds, three tasks (36 runs) | On trips, yes in development: RASP-Net has a 2.09 to 4.07% lower MAE, accepted for all eight comparisons (A1 eight, A2 seven). None beats the blend under the joint rule, and none beats persistence on the status | [Comparisons](UM-C5/final/report/comparisons.csv), [heatmap](UM-C5/final/report/figures/gain_heatmap_departures.png), [review](../evidence/UM-C5-completed-run-review.md) |
| Is one of the three clearly better? | A1, A2 and A3 against each other | No: all 24 comparisons of RASP-Net with A1 and A2 are inconclusive. RASP-Net was the fastest to train (7,072 s in total, against 11,104 s and 10,828 s) | [Comparisons](UM-C5/final/report/comparisons.csv), [run times](UM-C5/final/report/job_status.csv) |
| How was the final model chosen? | Frozen models on September and October 2025, with a rule written in advance | RASP-Net had the best selection score for each task. Its lead over A2 on trips was within the tie margin, where the faster model is preferred. The choice was sealed before the test | [Selection report](UM-FINAL/c7/SELECTION_REPORT.md), [manifest](UM-FINAL/c7/selection_manifest.json) |
| Can a single fold be trusted to choose? | Decisions made on F1 against their outcome on F2 to F4 | Not alone: 114 of 160 promotions outside the baselines were confirmed (71.25%). This is why the main comparisons use four folds | [Screening table](UM-C47/tables/screening_strategy_comparison.csv), [review](../evidence/UM-C47-independent-review.md) |

## 4. Ablations

| Question | Compared | What the data show | Evidence |
|---|---|---|---|
| Does a graph between stations help? | Geographic, origin-destination, functional and learned graphs added to RASP-Net, against no neighbours, network average and two random graphs | No graph accepted: 89 of 92 comparisons equivalent, 2 inconclusive, 1 favourable (geographic, status, 180 minutes, against "no neighbours" only). At stations reported closed when the forecast is issued, the geographic branch is worse on trips (MAE +3.1% and +3.7%) | [Comparisons](UM-FINAL/report/c5g_comparisons.csv), [groups of stations](UM-FINAL/report/c5g_subgroups.csv), [decision](UM-FINAL/decisions/c5g_decision.json), [figure](UM-FINAL/report/figures/c5g_graph_vs_self.png) |
| Is the graph what makes STGCN work? | STGCN with the geographic graph against the same network without neighbours, fold F1 | Equivalent: 0.25% on MAE, 0.34% on RMSE | [POST-05](UM-POST/report/comparisons.csv) |
| Does the availability gate `q` help? | RASP-Net with the gate against the gate forced open | Only in one case: during simulated six-hour network gaps, removing it raises the MAE of departures by 1.1%. Equivalent in all other conditions | [POST-01](UM-POST/report/post01_metrics.csv), [figure](UM-POST/report/figures/post01_q_ablation.png) |
| Does the explicit seasonal anchor help? | RASP-Net against a version without it, departures | Inconclusive: MAE +1.0% without the anchor. The version without anchor still beats the GRU by 1.3% | [POST-02](UM-POST/report/comparisons.csv) |
| Does sharing one network between departures and arrivals help? | Shared version (A3S) against separate networks | No gain in accuracy: 0 of 8 comparisons accepted. Training takes 29% less time | [Acceptance](UM-FINAL/report/c6_acceptance.csv), [decision](UM-FINAL/decisions/c6_decision.json) |
| Does modelling status changes explicitly help? | Version with a transition term (A3T) against RASP-Net | No: 0 of 4 comparisons accepted | [Acceptance](UM-FINAL/report/c6_acceptance.csv) |
| Do other representations of time help? | Seasonal folding, recurrence plots and symbolic tokens against the raw series | None accepted. Folding is worse on clean data, recurrence plots are inconclusive, tokens were not evaluated on the four folds. Some gains appear only under simulated one-hour network gaps | [Comparisons](UM-C5R-FOLLOWUP/final/report/c5r_comparisons.csv), [review](../evidence/UM-FINAL-C5R-followup-result-review.md) |
| Does the result depend on the random seed? | Departures, one extra seed for RASP-Net (four folds) and for the GRU (two folds) | RASP-Net with seed 1 still beats the GRU with seed 0 (MAE −3.3%, RMSE −2.3%). Two seeds are too few to measure the variation | [POST-03 and POST-04](UM-POST/report/comparisons.csv), [review](../evidence/UM-POST-completed-review.md) |

The five POST experiments were run after the test, on development data only. They did not change the model or the official scores.

## 5. Error analysis

This analysis was done on the baselines, mainly the GRU, before our architectures were designed. It is exploratory.

| Question | What the data show | Evidence |
|---|---|---|
| Where are the largest errors? | In the peaks. The threshold is the 95th percentile of the station over its training months. In the evaluated months 15% of the observations reach it, and they carry 35% of the absolute error on departures | [Ranking of weak points](UM-C4/investigations/A/top_weaknesses_B09.csv), [errors by group](UM-C4/investigations/A/figures/A_bias_heatmap_departures.png), [errors by station](UM-C3/figures/c3_04_station_error_distribution.png) |
| When does the recurrent model stop helping? | At 180 minutes it loses its advantage over the seasonal profile in all four folds | [Finding C4-A3](UM-C4/report/architecture_discovery_register.csv), [figure](UM-C4/investigations/A/figures/A_bias_by_horizon.png) |
| Why is the status hard to forecast? | Because changes are missed: the GRU finds 27% of the changes at 15 minutes and 46% at 180 minutes. Persistence finds none, yet scores as well because most stations do not change | [Finding C4-E1](UM-C4/report/architecture_discovery_register.csv), [transitions](UM-C3/figures/c3_09_status_transitions.png), [confusion matrices](UM-C3/figures/c3_05_status_confusion_60min.png) |
| What happens around a closed station? | At its neighbours the error is 18% higher than at the same stations at other times; at the closed station itself it is 20% lower. This is an association, not proof that riders move to other stations | [Finding C4-H1](UM-C4/report/architecture_discovery_register.csv), [figure](UM-C4/investigations/H_obs/figures/H_closure_distance.png) |
| What does the seasonal profile bring? | Added to recent history in a Poisson regression, it lowers MAE by 3.8 to 15.5% (departures) and 4.3 to 16.3% (arrivals), more at long horizons | [C4.6 review](../evidence/UM-C46-independent-review.md), [investigation](UM-C46/investigations/C/) |

Complete account: [C4 report](UM-C4/report/UM-C4_REPORT.md) and its [independent review](UM-C4/INDEPENDENT_REVIEW.md).

## 6. Robustness to missing data

RASP-Net was tested with simulated faults on the development folds. The table gives the change against clean data.

| Simulated fault | Departures (MAE / RMSE) | Arrivals (MAE / RMSE) | Status (macro-F1) |
|---|---:|---:|---:|
| No trip data for the whole network in the last hour | +0.8% / +8.4% | +1.3% / +9.1% | −0.5% |
| No trip data for the whole network in the last 6 hours | +5.6% / +14.4% | +4.7% / +14.3% | −4.4% |
| No trip data for 20% of the stations in the last 3 hours | +0.7% / +2.9% | +0.8% / +3.2% | −0.6% |
| Status two hours out of date | +0.7% / +1.2% | +0.2% / +0.7% | −19.3% |

RASP-Net does not resist these faults better than A1 and A2, and is worse than A1 on trips in the six-hour case. The words
"reliability-aware" in its name describe its inputs, not a demonstrated robustness. Evidence:
[c6_robustness.csv](UM-FINAL/report/c6_robustness.csv), [figure](UM-FINAL/report/figures/c6_robustness.png).

## 7. Negative, inconclusive and incomplete results

| Result | Evidence |
|---|---|
| The gain over the GRU on trips is inconclusive on the test, although it was accepted in development | [Official test](OFFICIAL_TEST.md#rasp-net-against-the-gru-with-intervals) |
| The status forecast does not beat persistence, in development or on the test | [Official test](OFFICIAL_TEST.md#station-status), [development](UM-C5/final/report/comparisons.csv) |
| No graph, shared network, transition term or time representation was accepted | [Section 4](#4-ablations) |
| 12 of 33 findings rejected and 4 inconclusive in the first exploration of the data (C1) | [Register](UM-C1/archive/results/discovery_register.csv) |
| Graph features in a linear model (C4.5): 0 of 60 comparisons accepted over all stations. Where a station's own data were unreliable, the best gain was 0.9%, below the 5% required. The study of specialised models was skipped for lack of budget | [Report](UM-C45/UM-C45_REPORT.md), [review](../evidence/UM-C45-independent-review.md) |
| 7 of 10 findings inconclusive and 1 rejected on corrections by neighbours and by regime (C4.6) | [Register](UM-C46/report/finding_register.csv) |
| Symbolic tokens not evaluated on the four folds, stopped by the budget | [Coverage](UM-C5R-FOLLOWUP/final/report/followup_coverage.csv) |
| Five planned baselines without a result (B07, B08, B10, B11, B12) | [Scope of C3](UM-C3/README.md) |
| POST-06 omitted before execution, POST-07 and POST-08 not run | [Status](UM-POST/status.json) |
| Forecasting the outage of one particular station remains unresolved | [Report, section 9](../report/REPORT.md#9-discussion) |
| Rounding the forecasts to whole trips: exploratory check made after the test, outside the official results, with no script or table archived here | [Official test, last section](OFFICIAL_TEST.md#what-is-not-on-this-page) |

## 8. Reproducibility

| What | Where |
|---|---|
| Check that the archived results are intact (Python only, no data) | `python scripts/audit_submission.py` from the repository root |
| Data contract and exact reconstruction of the trip counts | [C0 audit](../evidence/UM-C0-002.md), [contract](../evidence/UM-C0-003.md) |
| Folds, purging and 31 leakage checks, all passed | [Validation rules](../VALIDATION.md), [leakage checks](UM-C2/archive_corrected/results/UM-C2-B/leakage_checks.csv) |
| Configuration of each run, seed included | `config.json` in each run folder, for example [RASP-Net, departures, F4](UM-C5/final/jobs/A3/departures/F4_s0/config.json) |
| Logs | [C3](UM-C3/logs/run_log.txt), [C5](UM-C5/final/logs/run_log.txt), [final campaign](UM-FINAL/logs/run_log.txt) |
| Sealed selection and test | [Freeze manifest](UM-FINAL/c7/freeze_manifest.json), [selection manifest](UM-FINAL/c7/selection_manifest.json), [test record](UM-FINAL/c7/test/TEST_DONE.json) |
| Fingerprint of each archived file | [Final campaign](UM-FINAL/SHA256SUMS_repo_copy.txt), [POST](UM-POST/MANIFEST.csv) |
| Computing budget | [Final campaign](UM-FINAL/report/budget_summary.csv), [POST](UM-POST/post_ledger.json) |
| Tests in a clean environment | [Checks of this version](../evidence/UM-DEFENCE-REPO-01.md), after a first run on 27 December that left two files unverified ([closeout, section 6](../evidence/UM-CLOSEOUT-01.md#6-clean-environment-tests)) |

Raw data, full prediction arrays and the RASP-Net weights are not in the repository. See
[what is not here](../docs/PROJECT_GUIDE.md#what-is-not-in-the-repository).

## 9. Folder by folder

| Folder | Stage | Read first |
|---|---|---|
| [UM-C1](UM-C1/) | Exploration of the data, before any model | [Dashboard](UM-C1/archive/results/dashboard.md) |
| [UM-C2](UM-C2/) | Validation design. `archive_corrected` replaces `archive`, whose cost profile failed for lack of memory | [Dashboard](UM-C2/archive_corrected/results/dashboard.md) |
| [UM-C3](UM-C3/) | Baselines | [README](UM-C3/README.md) |
| [UM-C3B](UM-C3B/) | Published graph networks, one fold | [README](UM-C3B/README.md) |
| [UM-C4](UM-C4/) | Error analysis | [README](UM-C4/README.md) |
| [UM-C45](UM-C45/), [UM-C46](UM-C46/) | Targeted probes that prepared the architectures | [C4.5 report](UM-C45/UM-C45_REPORT.md), [C4.6 report](UM-C46/report/UM-C46_REPORT.md) |
| [UM-C47](UM-C47/) | Audit of single-fold decisions | [Report](UM-C47/report/UM-C47_REPORT.md) |
| [UM-C5](UM-C5/) | The three architectures. `final` holds the results, the other folders the preparation | [Report](UM-C5/final/report/UM-C5_REPORT.md) |
| [UM-FINAL](UM-FINAL/) | Graphs (C5G), representations (C5R), confirmation (C6), selection and test (C7) | [README](UM-FINAL/README.md), [synthesis](UM-FINAL/report/UM-FINAL_SYNTHESIS.md) |
| [UM-C5R-FOLLOWUP](UM-C5R-FOLLOWUP/) | Four-fold follow-up of the representations | [Review](../evidence/UM-FINAL-C5R-followup-result-review.md) |
| [UM-POST](UM-POST/) | Five complementary experiments after the test, on development data | [README](UM-POST/README.md) |

The configurations and code that produced these folders are in [`experiments/`](../experiments/README.md) and [`src/`](../src/README.md).

## 10. The seven starting hypotheses

They were written before the experiments, in [HYPOTHESES.md](../HYPOTHESES.md).

| Hypothesis | What the evidence allows us to say | Where |
|---|---|---|
| H1. A graph between stations adds useful information | Not supported by our tests. This concerns our graphs, our model and our budget, not all graph networks | [Section 4](#4-ablations) |
| H2. A graph that adapts to closures helps during disruptions | Not tested in this form. In a related probe, neighbours were used where a station's own data were unreliable: the best gain was 0.9%, below the 5% required | [C4.5 review](../evidence/UM-C45-independent-review.md) |
| H3. Each horizon benefits from a different representation of time | Partly. The seasonal profile helps more at long horizons in simple models, but no alternative representation was accepted | [C4.6 review](../evidence/UM-C46-independent-review.md), [section 4](#4-ablations) |
| H4. Sharing part of the network between tasks avoids harm between them | Not supported. The shared version was equivalent in 7 of 8 comparisons and inconclusive in 1; it only trains faster | [Acceptance](UM-FINAL/report/c6_acceptance.csv) |
| H5. Taking the reliability of observations into account makes the model more robust | Not shown in general. The availability gate helps in one simulated case, and RASP-Net does not resist faults better than A1 and A2 | [Sections 4](#4-ablations) and [6](#6-robustness-to-missing-data) |
| H6. Past outages help to predict new ones | Not established | [Report, section 9](../report/REPORT.md#9-discussion) |
| H7. Studying the errors first leads to better models | Yes against the GRU on trips in development; inconclusive on the official test | [Sections 1](#1-official-test) and [3](#3-model-selection) |

The previous version of this page is in the [archive](../docs/archive/README.md).
