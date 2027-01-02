# Official test: complete scores

November and December 2025, 1,200 stations. The test was opened once, on 27 December 2026, after the model had been chosen and the
choice sealed ([selection report](UM-FINAL/c7/SELECTION_REPORT.md), [record of the opening](UM-FINAL/c7/test/TEST_DONE.json)).

This page only makes the archived files easier to read. The values come from the files linked under each table and are only rounded.
No experiment was rerun.

## How to read the tables

- **Horizon.** A 60-minute horizon means that the forecast is issued 60 minutes before the end of its target. For departures and
  arrivals the target is one 15-minute bin, never the total of the hour. For the status it is the state of the station at that moment.
- **MAE and RMSE** are in trips per station and 15-minute bin. Lower is better.
- **Macro-F1** is the average F1 score of the classes empty, normal and full. Higher is better. **Log loss** scores the predicted
  probabilities. Lower is better. Persistence gives no probability, only the current class, which explains its high log loss.
- **Same training data.** Every trained model used 1 November 2024 to 31 July 2025 and was frozen before the test.
- **Blend** is the fixed average of the seasonal profile and the GRU. It is defined for departures and arrivals only.

## Departures

| Model | MAE 15 min | 30 min | 60 min | 180 min | RMSE 15 min | 30 min | 60 min | 180 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RASP-Net (A3)** | 0.4849 | 0.4935 | 0.5006 | 0.5183 | 0.8698 | 0.8849 | 0.8987 | 0.9262 |
| GRU (B09) | 0.4867 | 0.4975 | 0.5065 | 0.5245 | 0.8743 | 0.8903 | 0.9062 | 0.9428 |
| Blend | 0.5422 | 0.5484 | 0.5536 | 0.5631 | 0.9279 | 0.9380 | 0.9481 | 0.9684 |
| Seasonal profile (B05) | 0.6270 | 0.6270 | 0.6269 | 0.6266 | 1.0905 | 1.0904 | 1.0902 | 1.0898 |
| Persistence (B02) | 0.5875 | 0.6004 | 0.6224 | 0.7199 | 1.2031 | 1.2372 | 1.2937 | 1.4996 |

Files: [RASP-Net](UM-FINAL/c7/test/primary/A3/departures/metrics.csv), [GRU](UM-FINAL/c7/test/primary/B09/departures/metrics.csv), [Blend](UM-FINAL/c7/test/primary/BLEND/departures/metrics.csv), [Seasonal profile](UM-FINAL/c7/test/primary/B05/departures/metrics.csv), [Persistence](UM-FINAL/c7/test/primary/B02/departures/metrics.csv).

## Arrivals

| Model | MAE 15 min | 30 min | 60 min | 180 min | RMSE 15 min | 30 min | 60 min | 180 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RASP-Net (A3)** | 0.4809 | 0.4876 | 0.4944 | 0.5090 | 0.8711 | 0.8849 | 0.8992 | 0.9281 |
| GRU (B09) | 0.4892 | 0.4967 | 0.5001 | 0.5143 | 0.8845 | 0.9014 | 0.9180 | 0.9471 |
| Blend | 0.5391 | 0.5437 | 0.5456 | 0.5534 | 0.9292 | 0.9403 | 0.9495 | 0.9671 |
| Seasonal profile (B05) | 0.6221 | 0.6220 | 0.6219 | 0.6216 | 1.0959 | 1.0957 | 1.0956 | 1.0952 |
| Persistence (B02) | 0.5806 | 0.5957 | 0.6196 | 0.7183 | 1.1998 | 1.2450 | 1.3127 | 1.5274 |

Files: [RASP-Net](UM-FINAL/c7/test/primary/A3/arrivals/metrics.csv), [GRU](UM-FINAL/c7/test/primary/B09/arrivals/metrics.csv), [Blend](UM-FINAL/c7/test/primary/BLEND/arrivals/metrics.csv), [Seasonal profile](UM-FINAL/c7/test/primary/B05/arrivals/metrics.csv), [Persistence](UM-FINAL/c7/test/primary/B02/arrivals/metrics.csv).

## Station status

| Model | Macro-F1 15 min | 30 min | 60 min | 180 min | Log loss 15 min | 30 min | 60 min | 180 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RASP-Net (A3)** | 0.8457 | 0.7845 | 0.7160 | 0.5847 | 0.0934 | 0.1198 | 0.1473 | 0.1923 |
| GRU (B09) | 0.8578 | 0.7883 | 0.7112 | 0.5531 | 0.0834 | 0.1101 | 0.1381 | 0.1845 |
| Seasonal profile (B05) | 0.3486 | 0.3486 | 0.3486 | 0.3486 | 0.2992 | 0.2992 | 0.2992 | 0.2992 |
| Persistence (B02) | 0.8492 | 0.7894 | 0.7210 | 0.5871 | 0.5830 | 0.8130 | 1.0757 | 1.5890 |

Files: [RASP-Net](UM-FINAL/c7/test/primary/A3/status/metrics.csv), [GRU](UM-FINAL/c7/test/primary/B09/status/metrics.csv), [Seasonal profile](UM-FINAL/c7/test/primary/B05/status/metrics.csv), [Persistence](UM-FINAL/c7/test/primary/B02/status/metrics.csv).

![MAE and macro-F1 by horizon on the official test](UM-FINAL/report/figures/c7_test_horizons.png)

*Original figure of the campaign. A3 is RASP-Net, B09 the GRU, B05 the seasonal profile and B02 persistence. The dark grey line without
a legend entry in the first two panels is the blend.*

## Verdicts of the 44 registered comparisons

RASP-Net is compared with every baseline by a rule fixed before the test. For departures and arrivals, each cell gives the reduction of
MAE, then of RMSE. For the status it gives the difference in macro-F1, in points (hundredths).

| Task | Baseline | 15 min | 30 min | 60 min | 180 min |
|---|---|---|---|---|---|
| Departures | GRU (B09) | 0.37% / 0.52%, inconclusive | 0.80% / 0.61%, inconclusive | 1.17% / 0.83%, inconclusive | 1.20% / 1.76%, inconclusive |
| Departures | Blend | 10.58% / 6.26%, beneficial | 10.01% / 5.66%, beneficial | 9.58% / 5.21%, beneficial | 7.95% / 4.35%, beneficial |
| Departures | Seasonal profile (B05) | 22.67% / 20.24%, beneficial | 21.29% / 18.85%, beneficial | 20.15% / 17.57%, beneficial | 17.29% / 15.01%, beneficial |
| Departures | Persistence (B02) | 17.47% / 27.71%, beneficial | 17.81% / 28.48%, beneficial | 19.57% / 30.53%, beneficial | 28.01% / 38.23%, beneficial |
| Arrivals | GRU (B09) | 1.69% / 1.51%, inconclusive | 1.84% / 1.82%, inconclusive | 1.15% / 2.05%, inconclusive | 1.02% / 2.00%, inconclusive |
| Arrivals | Blend | 10.80% / 6.25%, beneficial | 10.33% / 5.88%, beneficial | 9.39% / 5.29%, beneficial | 8.02% / 4.03%, beneficial |
| Arrivals | Seasonal profile (B05) | 22.69% / 20.51%, beneficial | 21.61% / 19.24%, beneficial | 20.50% / 17.92%, beneficial | 18.12% / 15.25%, beneficial |
| Arrivals | Persistence (B02) | 17.17% / 27.39%, beneficial | 18.16% / 28.92%, beneficial | 20.20% / 31.50%, beneficial | 29.14% / 39.23%, beneficial |
| Status | GRU (B09) | −1.21 points, harmful | −0.38 points, equivalent | +0.48 points, inconclusive | +3.16 points, inconclusive |
| Status | Seasonal profile (B05) | +49.71 points, beneficial | +43.58 points, beneficial | +36.74 points, beneficial | +23.61 points, beneficial |
| Status | Persistence (B02) | −0.35 points, equivalent | −0.49 points, inconclusive | −0.50 points, inconclusive | −0.24 points, inconclusive |

| Verdict | Meaning |
|---|---|
| beneficial | RASP-Net is better by at least 1%, and the corrected bootstrap interval excludes zero |
| harmful | RASP-Net is worse by at least 1%, and the corrected bootstrap interval excludes zero |
| equivalent | the corrected interval lies entirely between −1% and +1% |
| inconclusive | none of the above: the data do not settle the question |

Departures and arrivals need MAE and RMSE to agree. The status uses macro-F1, and a gain is refused if the probabilities get clearly
worse. The 28 beneficial, 13 inconclusive, 2 equivalent and 1 harmful verdicts share the same test days, so they are not 44 independent
experiments. Rule: [`src/campaign/stats.py`](../src/campaign/stats.py). Values: [comparisons.csv](UM-FINAL/c7/test/comparisons.csv).

### RASP-Net against the GRU, with intervals

| Task | Horizon | MAE reduction [95% interval] | RMSE reduction [95% interval] | Verdict |
|---|---:|---|---|---|
| Departures | 15 min | 0.37% [−0.75, 1.23] | 0.52% [−0.32, 1.14] | inconclusive |
| Departures | 30 min | 0.80% [−0.49, 1.80] | 0.61% [−0.32, 1.35] | inconclusive |
| Departures | 60 min | 1.17% [−0.12, 2.15] | 0.83% [−0.17, 1.65] | inconclusive |
| Departures | 180 min | 1.20% [−0.59, 2.57] | 1.76% [0.37, 2.82] | inconclusive |
| Arrivals | 15 min | 1.69% [−0.02, 3.01] | 1.51% [0.58, 2.20] | inconclusive |
| Arrivals | 30 min | 1.84% [−0.07, 3.33] | 1.82% [0.75, 2.62] | inconclusive |
| Arrivals | 60 min | 1.15% [−1.15, 2.90] | 2.05% [0.72, 3.04] | inconclusive |
| Arrivals | 180 min | 1.02% [−2.08, 3.33] | 2.00% [−0.09, 3.44] | inconclusive |

These are ordinary 95% bootstrap intervals. The registered decision uses wider ones, corrected for the number of comparisons, and needs
MAE and RMSE to agree. A verdict can therefore stay inconclusive even where one 95% interval excludes zero.

## The two architectures that were not selected

SeasonGRU (A1) and MS-ID Mixer (A2) were also scored on the test. The [test plan](UM-FINAL/c7/c7_plan.json) declared this evaluation in
advance as descriptive. It has no registered comparison and could not change the selection.

**Departures**

| Model | MAE 15 min | 30 min | 60 min | 180 min | RMSE 15 min | 30 min | 60 min | 180 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RASP-Net (A3)** | 0.4849 | 0.4935 | 0.5006 | 0.5183 | 0.8698 | 0.8849 | 0.8987 | 0.9262 |
| SeasonGRU (A1) | 0.4748 | 0.4829 | 0.4895 | 0.5019 | 0.8727 | 0.8884 | 0.9025 | 0.9265 |
| MS-ID Mixer (A2) | 0.4710 | 0.4794 | 0.4860 | 0.5018 | 0.8726 | 0.8850 | 0.8966 | 0.9199 |

**Arrivals**

| Model | MAE 15 min | 30 min | 60 min | 180 min | RMSE 15 min | 30 min | 60 min | 180 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RASP-Net (A3)** | 0.4809 | 0.4876 | 0.4944 | 0.5090 | 0.8711 | 0.8849 | 0.8992 | 0.9281 |
| SeasonGRU (A1) | 0.4773 | 0.4830 | 0.4883 | 0.4992 | 0.8738 | 0.8873 | 0.9011 | 0.9262 |
| MS-ID Mixer (A2) | 0.4755 | 0.4816 | 0.4871 | 0.5009 | 0.8744 | 0.8869 | 0.9004 | 0.9281 |

**Station status**

| Model | Macro-F1 15 min | 30 min | 60 min | 180 min | Log loss 15 min | 30 min | 60 min | 180 min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RASP-Net (A3)** | 0.8457 | 0.7845 | 0.7160 | 0.5847 | 0.0934 | 0.1198 | 0.1473 | 0.1923 |
| SeasonGRU (A1) | 0.8497 | 0.7812 | 0.7026 | 0.5563 | 0.0851 | 0.1117 | 0.1394 | 0.1848 |
| MS-ID Mixer (A2) | 0.8501 | 0.7828 | 0.7038 | 0.5519 | 0.0854 | 0.1117 | 0.1394 | 0.1863 |

**What this shows.** Both had a lower MAE than RASP-Net on departures and arrivals at every horizon. For A2 the difference is
2.9 to 3.2% on departures and 1.1 to 1.6% on arrivals. RMSE differs by less than 1% in either
direction. On the status, RASP-Net has the higher macro-F1 from 30 minutes on and the worse log loss at every horizon.

The choice had been made earlier, on September and October 2025. RASP-Net had the best selection score for all three tasks there, but its
lead over A2 was tiny on departures (0.8749 against 0.8750) and arrivals (0.8724 against 0.8732). RASP-Net is the model that the
protocol selected. It is not the best of the three on every test score.

Files: A1 [departures](UM-FINAL/c7/test/descriptive/A1/departures/metrics.csv), [arrivals](UM-FINAL/c7/test/descriptive/A1/arrivals/metrics.csv), [status](UM-FINAL/c7/test/descriptive/A1/status/metrics.csv);
A2 [departures](UM-FINAL/c7/test/descriptive/A2/departures/metrics.csv), [arrivals](UM-FINAL/c7/test/descriptive/A2/arrivals/metrics.csv), [status](UM-FINAL/c7/test/descriptive/A2/status/metrics.csv).

## What is not on this page

- **Rounded forecasts.** Rounding the forecasts to whole trips was examined after the test, as an exploration. The official scores are
  the unrounded ones above. No script or table of that exploration is archived in this repository, so no value is given here.
- **The application.** It replays a week of August 2025 from the development period. None of the scores above describe that week.
- **Other populations.** Each `metrics.csv` also holds scores by station activity, time of day, reported closure and other groups.

Back to the [index of results](README.md).
