# When a Station Dies: Evidence-Driven Multi-Horizon Bike-Sharing Forecasting

ENSSEA, Introduction to Deep Learning, final project.

**[Final report (PDF)](report/Final_Report.pdf)** · **[Dashboard V1: screenshot and launch](#dashboard-v1)** · [Official results](results/OFFICIAL_TEST.md)

For 1,200 Citi Bike stations in New York, we forecast the number of departures, the number of arrivals and the station status (empty,
normal or full) 15, 30, 60 and 180 minutes ahead. Bike-sharing operators use such forecasts to decide where to move bikes. We ask which
modelling ingredients really improve them: a seasonal profile, a graph between stations, shared training, information on missing data.

**Answer in one sentence:** the selected model, RASP-Net, clearly beats simple references on departures and arrivals, has no conclusive
advantage over a GRU, and does not beat "the status stays as it is".

| To see | Open |
|---|---|
| The report | [Final report (PDF)](report/Final_Report.pdf) |
| The official results and their proof | [Official test scores](results/OFFICIAL_TEST.md), copied from the [sealed files](results/UM-FINAL/c7/test/) |
| All other results: baselines, ablations, errors, negative results | [Index of results](results/README.md) |
| Dashboard V1, the application shown at the defence | [Screenshot and launch](#dashboard-v1), [user guide](app/README.md), [code](app/) |
| How to reproduce the work | [Reproduce](#reproduce) |
| Where each course requirement is met | [Project guide](docs/PROJECT_GUIDE.md) |
| The data and the model in short | [Data sheet](DATASHEET.md), [model card](MODEL_CARD.md) |

## Main results

Official test: all 1,200 stations, November and December 2025. The test was opened once, after the model had been chosen.

| Task and metric | Model | 15&nbsp;min | 30&nbsp;min | 60&nbsp;min | 180&nbsp;min | RASP-Net against this baseline |
|---|---|---:|---:|---:|---:|---|
| **Departures**<br>MAE | RASP-Net | 0.4849 | 0.4935 | 0.5006 | 0.5183 |  |
|  | GRU | 0.4867 | 0.4975 | 0.5065 | 0.5245 | inconclusive at all four horizons |
|  | Persistence | 0.5875 | 0.6004 | 0.6224 | 0.7199 | RASP-Net better at all four |
| **Arrivals**<br>MAE | RASP-Net | 0.4809 | 0.4876 | 0.4944 | 0.5090 |  |
|  | GRU | 0.4892 | 0.4967 | 0.5001 | 0.5143 | inconclusive at all four horizons |
|  | Persistence | 0.5806 | 0.5957 | 0.6196 | 0.7183 | RASP-Net better at all four |
| **Status**<br>macro&#8209;F1 | RASP-Net | 0.8457 | 0.7845 | 0.7160 | 0.5847 |  |
|  | GRU | 0.8578 | 0.7883 | 0.7112 | 0.5531 | GRU better at 15 min, equivalent at 30, then inconclusive |
|  | Persistence | 0.8492 | 0.7894 | 0.7210 | 0.5871 | persistence higher at all four; equivalent at 15 min, then inconclusive |

MAE is the average error in trips per station and 15-minute bin: lower is better. Macro-F1 averages the three status classes: higher is
better. Persistence repeats the last observed value. The last column follows a rule fixed before the test.

**How to read a horizon.** A 60-minute forecast is issued 60 minutes before the end of its target. The number of trips always refers to
one 15-minute bin, never to a total over 60 minutes.

What the data show:

- **Departures and arrivals.** RASP-Net lowers the MAE of persistence by 17.17 to 29.14% and that of the seasonal profile by 17.29 to
  22.69%. Against the GRU the reduction is 0.37 to 1.84%, too small to conclude.
- **Status.** Repeating the current status is hard to beat, because [few stations change](results/UM-C4/investigations/E/transition_performance.csv)
  within the horizon.
- **Graph between stations.** We tested geographic, trip-based, functional and learned graphs against matched controls. None met the
  acceptance rule, so RASP-Net has no graph.
- **Our other two architectures.** SeasonGRU and MS-ID Mixer were scored on the test for description only. Their MAE on departures and
  arrivals is lower than RASP-Net's. The choice had been sealed before the test and was not changed.

Proof: [complete scores, intervals and the 44 comparisons](results/OFFICIAL_TEST.md). Ablations, error analysis and results that did not
work: [index of results](results/README.md).

## Dashboard V1

Dashboard V1 is the application presented at the defence (Section 8 of the [final report](report/Final_Report.pdf)). It compares what RASP-Net expected with what was recorded, station by station, for one week of the development period:
31 July to 7 August 2025 (fold F4). It is a replay of the past. It is not live, and it is not the official test.

![Map of New York with one circle per neighbourhood, a timeline of the week and a panel for the whole network](report/figures/app/explorer_city.png)

*Saturday 2 August 2025, 12:00 to 14:00, the two hours with the largest network-wide miss of the week. The ring is the number of movements
expected one hour ahead, the disc is what was recorded. Blue means more movements than expected; an orange ring marks a station that went
silent. Screenshot of 28 December 2026. The line of credits at the bottom of the map now also names Citi Bike and CityBikes.*

You can follow a station that suddenly recorded nothing, compare the four horizons for the same moment, and open the official scores on a
separate page. [User guide](app/README.md) · screenshots of [a station in detail](report/figures/app/explorer_station.png) and [a station that went silent](report/figures/app/explorer_silent_station.png).

**What opens where.** The report, results, figures, notebooks and code open directly on GitHub. The application does not: it runs on your
own computer and there is no online demo.

### Launch it on Windows

You need Windows, [Python 3.12](https://www.python.org/downloads/), Git, and about 2 GB of free disk space.

**1. Get the demo replay.** The application shows one recorded week, stored in a file named `app_bundle.zip` (28.6 MB). This file is **not in
the repository**: Citi Bike does not allow its data to be offered as a stand-alone dataset, and the right to redistribute the derived file has
not been confirmed. **Ask the two authors named on the cover of the report.** They send it to you directly, for the evaluation of this
project. Save it in a folder of your choice, for example `C:\replay`, and do not unzip it.

**2. Install, once.** In a terminal (Command Prompt or PowerShell), clone the repository, then run three commands:

```bat
git clone https://github.com/Adlen270/when-a-station-dies-enssea.git
cd when-a-station-dies-enssea
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m app.prepare --source "C:\replay"
```

The last command takes the **folder** that contains `app_bundle.zip`. It checks the fingerprint of the file and installs the replay in
`app\assets`, which Git ignores.

**3. Open it.** Double-click `Open dashboard.cmd` in the project folder. The page opens in Edge; keep the black window open while you use it.
From a terminal, `.venv\Scripts\python app\app.py` does the same.

Without the replay the program stops and says what is missing. It never shows substitute forecasts. More detail and the SHA-256 of the file:
[application guide](app/README.md#install-it-once).

**Other versions.** The report also shows a version 2, an alternative layout of the same data, which is not in this repository. Two earlier
applications made with Streamlit are kept in [app/previous_versions](app/previous_versions/README.md).

**Data credits.** Trips: [Citi Bike](https://citibikenyc.com/system-data). Station status: collected by [CityBikes](https://citybik.es).
Boundaries: NYC Department of City Planning and US Census Bureau. Streets: OpenStreetMap contributors. The application shows these credits on
its map and in "How to read this".

## Reproduce

| Level | Command or file | Needs |
|---|---|---|
| Check that the archived results are intact | `python scripts/audit_submission.py` | Python only |
| Run the tests | `python -m pytest tests -q` | `requirements.txt`; tests that need private data are skipped. The full suite is slow on a small PC |
| Rebuild the data contract and train again | [data/README.md](data/README.md), then the [notebooks](notebooks/README.md) | The processed dataset and a Colab L4 GPU |

Every main run uses seed 0 and saves its configuration. The three RASP-Net models of the official test took about 36 minutes to train on an
L4, in total ([run times](results/UM-C5/final/report/job_status.csv)). No trained weights are published; the
[C5 notebook](notebooks/UM-C5_Architectures.ipynb) trains the models again. What was left out of this public copy is listed in the
[project guide](docs/PROJECT_GUIDE.md#what-is-not-in-the-repository).

## Repository map

| Path | Content |
|---|---|
| [`src/`](src/README.md) | Reusable code: data contract, validation, baselines, architectures, final campaign |
| [`notebooks/`](notebooks/README.md) | Short Colab notebooks that call `src/`, one per stage |
| [`experiments/`](experiments/README.md) | Configurations, logs and packaging scripts of each stage |
| [`results/`](results/README.md) | Archived tables, figures and logs, with an index by question |
| [`evidence/`](evidence/README.md) | Verification notes and independent reviews, stage by stage |
| [`report/`](report/README.md) | Report, figures and submission checklist |
| [`app/`](app/README.md) | The explorer, its data preparation and the previous versions |
| [`data/`](data/README.md) | How to obtain the data. No raw data in Git |
| [`tests/`](tests/) | CPU tests |
| [DATASHEET.md](DATASHEET.md), [MODEL_CARD.md](MODEL_CARD.md) | Data sheet and model card |
| [requirements.txt](requirements.txt) | Dependencies with exact versions |
| [VALIDATION.md](VALIDATION.md), [HYPOTHESES.md](HYPOTHESES.md), [DECISIONS.md](DECISIONS.md), [STATE.md](STATE.md), [EXPERIMENTS.csv](EXPERIMENTS.csv) | Research log, kept as written at the time |

The [project guide](docs/PROJECT_GUIDE.md) explains the model names and stage codes, and compares the repository with the course
requirements.

## Limits

- One random seed for the main campaign. A second seed was tried later, for departures only.
- Small models and at most four training epochs, imposed by the computing budget.
- The 1,200 stations are an active and compact core of the network, so the results do not describe quiet outlying stations.
- The status feed records changes only and is sometimes out of date. Station closures are observed, not explained.
- Forecasting the outage of one particular station remains unresolved.

## Team, use of AI and licence

Rehamnia Adlen (Group 03) and Ahmed El Amine Benazza (Group 01).

Generative AI tools assisted with implementing and debugging the code, understanding research papers, and drafting the report. We used explanations of the literature to better understand the forecasting problem, refine our hypotheses, and design experiments.

External resources, credits and the contribution table are on page 34 of the [final report](report/Final_Report.pdf).

The MIT licence is proposed for the original code only and awaits confirmation ([LICENSE](LICENSE)). Data, model weights and predictions are
not covered and remain subject to their providers' terms ([data sheet](DATASHEET.md)).

The previous version of this page, with more detail on each finding, is in the [archive](docs/archive/README.md).
