# Project guide

[Reading paths](#three-ways-to-read-the-project) · [What the codes mean](#what-the-codes-mean) · [Stage by stage](#stage-by-stage) ·
[Course requirements](#where-each-course-requirement-is-met) · [What is not here](#what-is-not-in-the-repository) ·
[What remains](#what-remains-to-be-completed)

## Three ways to read the project

**In 30 seconds.** The [README](../README.md): the question, the answer in one sentence, the table of main results.

**In 10 minutes.**

1. [Official test scores](../results/OFFICIAL_TEST.md): what the model is worth, against which baselines.
2. [Index of results](../results/README.md), sections 3 and 4: how the model was chosen, what each ingredient brings.
3. [Section 7 of the index](../results/README.md#7-negative-inconclusive-and-incomplete-results): what did not work.
4. [Application](../app/README.md): screenshots and user guide.

**In full.** The [final report (PDF)](../report/Final_Report.pdf), then the [data sheet](../DATASHEET.md), the [model card](../MODEL_CARD.md) and the
[validation rules](../VALIDATION.md). The table [stage by stage](#stage-by-stage) leads to the raw evidence.

## What the codes mean

### Models

| Name | Code | Description |
|---|---|---|
| **RASP-Net** | A3 | Selected model. Starts from the seasonal profile of the station and adds learned corrections from its recent history. No graph ([diagram](../report/figures/c5/architectures/A3_RASP_Net.png)) |
| SeasonGRU | A1 | GRU over the recent history, combined with the seasonal profile. Not selected ([diagram](../report/figures/c5/architectures/A1_SeasonGRU.png)) |
| MS-ID Mixer | A2 | Mixes the recent history at three time scales (15 minutes, 1 hour, 3 hours). Not selected ([diagram](../report/figures/c5/architectures/A2_MS_ID_Mixer.png)) |
| GRU | B09 | Recurrent baseline, the strongest of the completed baselines at short horizons |
| Persistence | B02 | Repeats the last observed value |
| Seasonal profile | B05 | Average of the station for the same type of day and the same 15-minute slot |
| Blend | BLEND | Fixed average of the seasonal profile and the GRU, for departures and arrivals |
| Other baselines | B01, B03, B04, B06 | Zero trips or most frequent status; value of the same slot one day before; one week before; regression (GLM) |
| Graph networks | B13, B14, B15 | STGCN, Graph WaveNet, AGCRN, tested on one fold |

A3S and A3T are variants of RASP-Net tested in C6: training shared by departures and arrivals, and an explicit term for status changes.

### Periods

| Period | Dates (UTC) | Use |
|---|---|---|
| Development | 1 November 2024 to 31 August 2025 | Training and comparison of models |
| Folds F1, F2, F3, F4 | May, June, July, August 2025 | Each fold trains on everything before its month and is evaluated on that month |
| Official validation | September and October 2025 | Choice of the model, once |
| Official test | November and December 2025 | Final scores, once |

The application replays a week taken from fold F4. The official test appears there only as a page of archived scores.

### Horizons, metrics and verdicts

- A **horizon** of 15, 30, 60 or 180 minutes is the time between the moment the forecast is issued and the end of its target. For
  departures and arrivals the target is always one 15-minute bin.
- **MAE** and **RMSE** measure the error in trips per station and 15-minute bin. **Macro-F1** measures the status forecast.
- **Beneficial, harmful, equivalent, inconclusive** are the four possible verdicts of a comparison. The definition is with the
  [official scores](../results/OFFICIAL_TEST.md#verdicts-of-the-44-registered-comparisons). Inconclusive does not mean equivalent.

## Stage by stage

| Stage | Question | Answer in brief | Results | Notes and reviews |
|---|---|---|---|---|
| C0 | Are the data sound, and what is known when a forecast is issued? | Trip counts rebuilt from the raw files without any difference; status feed incomplete and sometimes late | [Figures](../report/figures/c0/README.md) | [Audit](../evidence/UM-C0-002.md), [contract](../evidence/UM-C0-003.md) |
| C1 | Which signals exist before any model? | 33 findings: 17 candidates, 12 rejected, 4 inconclusive | [UM-C1](../results/UM-C1/) | [Review](../evidence/UM-C1-review.md) |
| C2 | How to compare models without leakage? | Four chronological folds, 31 leakage checks passed | [UM-C2](../results/UM-C2/) | [Review](../evidence/UM-C2-review.md) |
| C3 | How good are simple models and a GRU? | On trips, the GRU up to 60 minutes and the seasonal profile at 180 | [UM-C3](../results/UM-C3/README.md) | [Implementation](../evidence/UM-C3.md) |
| C3B | Do published graph networks do better? | A lead for STGCN on one fold, with 37 times more parameters | [UM-C3B](../results/UM-C3B/README.md) | [Implementation](../evidence/UM-C3B.md) |
| C4 | Where do the baselines fail? | Peaks, status changes, neighbours of closed stations | [UM-C4](../results/UM-C4/README.md) | [Review](../results/UM-C4/INDEPENDENT_REVIEW.md) |
| C4.5, C4.6 | Which ideas deserve an architecture? | The seasonal profile; neither neighbours nor regimes | [C4.5](../results/UM-C45/UM-C45_REPORT.md), [C4.6](../results/UM-C46/report/UM-C46_REPORT.md) | [C4.5](../evidence/UM-C45-independent-review.md), [C4.6](../evidence/UM-C46-independent-review.md) |
| C4.7 | Can one fold decide? | No, 71.25% of such decisions are confirmed | [UM-C47](../results/UM-C47/report/UM-C47_REPORT.md) | [Review](../evidence/UM-C47-independent-review.md) |
| C5 | Do our three architectures improve on the GRU? | Yes on trips in development, no clear winner among them | [UM-C5](../results/UM-C5/final/report/UM-C5_REPORT.md) | [Review](../evidence/UM-C5-completed-run-review.md) |
| C5G, C5R, C6 | Do graphs, other representations or variants help? | None accepted | [Synthesis](../results/UM-FINAL/report/UM-FINAL_SYNTHESIS.md), [C5R follow-up](../results/UM-C5R-FOLLOWUP/) | [Review](../evidence/UM-FINAL-result-review.md), [C5R review](../evidence/UM-FINAL-C5R-followup-result-review.md) |
| C7 | Which model, and what is it worth? | RASP-Net, chosen then tested once | [Scores](../results/OFFICIAL_TEST.md), [selection](../results/UM-FINAL/c7/SELECTION_REPORT.md) | [Review](../evidence/UM-FINAL-result-review.md) |
| UM-POST | Which parts of RASP-Net matter? | The availability gate during long network gaps; otherwise equivalent or inconclusive | [UM-POST](../results/UM-POST/README.md) | [Review](../evidence/UM-POST-completed-review.md) |

The chronological record is in [EXPERIMENTS.csv](../EXPERIMENTS.csv), [DECISIONS.md](../DECISIONS.md) and [STATE.md](../STATE.md). The older
notes describe the situation on the day they were written. Words such as "pending", "locked" or "not executed" in them are therefore often
out of date. The table above and the [index of results](../results/README.md) give the final state. Do not rerun the old instructions.

## Where each course requirement is met

The requirements are recorded in [AGENTS.md](../AGENTS.md), sections 5.2 to 5.4.

### Report (5.2)

The ten sections are present, in order, in the [final report (PDF)](../report/Final_Report.pdf), with the statement on AI and the contribution
table on page 34. The earlier Markdown draft has the same outline, with links to the evidence: [abstract](../report/REPORT.md#1-abstract),
[introduction](../report/REPORT.md#2-introduction), [related work](../report/REPORT.md#3-related-work), [data](../report/REPORT.md#4-data),
[methods](../report/REPORT.md#5-methods), [protocol](../report/REPORT.md#6-experimental-protocol), [results](../report/REPORT.md#7-results),
[application](../report/REPORT.md#8-application), [discussion](../report/REPORT.md#9-discussion),
[conclusion](../report/REPORT.md#10-conclusion).

### Repository (5.3)

| Requirement | Where | Situation |
|---|---|---|
| `README.md`: problem, results, run in three commands at most | [README](../README.md) | Present. The replay file must be obtained separately |
| `requirements.txt` | [requirements.txt](../requirements.txt) | Present, with exact versions |
| `data/`: small samples or download script | [data/README.md](../data/README.md) | **Gap.** Instructions only: no sample and no download script |
| `src/`: reusable code | [src/README.md](../src/README.md) | Present |
| `notebooks/`: exploration and figures | [notebooks/README.md](../notebooks/README.md) | Present. The notebooks mostly launch the code of `src/` |
| `experiments/`: configurations, logs, result tables | [experiments/README.md](../experiments/README.md) | Present, but split: the result tables and most logs are in [`results/`](../results/README.md) |
| `app/`: working application | [app/README.md](../app/README.md) | Present. Runs on the user's computer |
| `report/`: sources of the report | [report/README.md](../report/README.md) | Present: [final PDF](../report/Final_Report.pdf) and the earlier Markdown draft. The LaTeX files are not in the repository |
| `DATASHEET.md`, `MODEL_CARD.md` | [Data sheet](../DATASHEET.md), [model card](../MODEL_CARD.md) | Present. The exact licence terms of the data are still to be quoted |
| Trained weights or a script that reproduces them | [C5 notebook](../notebooks/UM-C5_Architectures.ipynb), [architectures](../src/architectures/) | Script present. The RASP-Net weights are not published |
| Runs from a clean machine | [Clean-environment tests](../evidence/UM-CLOSEOUT-01.md#6-clean-environment-tests), [checks of this version](../evidence/UM-DEFENCE-REPO-01.md) | Checked on one Windows PC, in a new environment; tests that need private data are skipped |

### Application (5.4)

| Requirement | Situation |
|---|---|
| Station and horizon selection, arrivals, departures and status | Present: map, search, four horizons, panel for each station |
| Demonstration on new input | **Partly.** The user chooses station, moment and horizon in a recorded week. Values cannot be typed in, because live trip data are not available |
| Measured uncertainty, stated limits | Status probabilities and a rule for unusual errors are shown. No calibrated prediction interval |
| Architecture, user guide, screenshots and limits in the report | [Final report](../report/Final_Report.pdf), Section 8 |

## What is not in the repository

| Missing | Why | How to obtain it |
|---|---|---|
| Replay file of the application, `app_bundle.zip` | Redistribution rights not confirmed | From the project team. Fingerprint in the [application guide](../app/README.md#install-it-once) |
| Raw trips and processed dataset | Size and licence | Sources in the [data sheet](../DATASHEET.md), steps in [data/README.md](../data/README.md) |
| Forecast arrays, among them those of the official test | Size (5.48 GB for the final campaign) | [List with fingerprints](../results/UM-FINAL/export_records/UM-FINAL_not_in_compact.csv) |
| Weights of all models | Not approved for publication | Can be trained again with the notebooks, the processed dataset and a Colab L4 (RASP-Net: about 36 minutes) |
| Intermediate arrays and archives (`.npz`, `.npy`, `.gz`, `.zip`) | Left out of this public copy; the tables and figures made from them are here | From the project team. `scripts/audit_submission.py` counts the ones it cannot check |

This repository is a public copy of the project's private repository. Older notes may mention files, branches, commits or Google Drive archives
that exist only there. For the public copy, links to private files became plain text and personal folder names were replaced by `USER`,
except in the sealed files of `results/UM-FINAL/`. The results, tables and research code are unchanged. The content needed to check the results is in [`results/`](../results/README.md).

## What remains to be completed

- the confirmation of the [licence](../LICENSE) and of the right to share the replay file;
- a small data sample or a download script, if the course requires one.

No further training is needed for the results stated here. The previous version of this guide is in the [archive](archive/README.md).
