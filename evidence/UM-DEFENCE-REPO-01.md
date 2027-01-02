# UM-DEFENCE-REPO-01: repository prepared for the defence (28 December 2026)

Presentation, documentation and navigation only. No training, no new evaluation, no change to research code, weights, manifests or results.
Branch `docs/soutenance-enssea`, created from commit `559dc98` of `main` (27 December 2026).

**This note describes the project's private repository.** Its branches and commits are not in this public copy.

## Situation before the change

- GitHub had one branch, `main`, with 2,767 files. It contained the first Streamlit application only.
- The current application and the animated-map version existed only in the working folder on the author's computer.
- 11 files differed between GitHub and that folder: the application and its guide, `requirements.txt`, five project notes and two agent
  instruction files. No published file was missing locally.

## What changed

| Files | Role |
|---|---|
| [README.md](../README.md) | New home page: question, answer, main results, application, map of the repository |
| [results/OFFICIAL_TEST.md](../results/OFFICIAL_TEST.md) (new) | Official scores, intervals and verdicts, taken by script from the sealed files |
| [results/README.md](../results/README.md) | Index of results by question, with the proof of each answer |
| [docs/PROJECT_GUIDE.md](../docs/PROJECT_GUIDE.md) | Reading paths, meaning of the codes, course requirements and gaps |
| `README.md` of `app`, `artifacts`, `data`, `evidence`, `experiments`, `notebooks`; new in `report` and `src` | Guides of each folder |
| `app/`, `tests/test_app_explorer.py`, `scripts/build_app_geography.py`, `Open dashboard.cmd` | Current application, identical to the verified local version except for its guide |
| [app/previous_versions](../app/previous_versions/README.md) (new) | The two earlier applications, exact copies |
| [report/REPORT.md](../report/REPORT.md) | Section 8 describes the current application; three existing figures are displayed; folder names became links |
| [report/section_8_application.md](../report/section_8_application.md) (new) | The former section 8, unchanged |
| `DATASHEET.md`, `HYPOTHESES.md`, `MODEL_CARD.md`, `STATE.md`, `NEXT.md`, `DECISIONS.md`, `report/JURY_QA.md`, `report/submission_checklist.md` | Dated notes and links; outdated statements completed |
| [First index of results](UM-results-index-20261226.md) | Its ten broken links repaired |
| [docs/archive](../docs/archive/README.md) (new) | Exact copies of 17 pages as they were in `559dc98` |
| `requirements.txt`, `.gitattributes` | Streamlit packages removed (kept with the former application); line endings of the copies protected |

## Conservation

The list of files of `559dc98` was compared with this branch, file by file, by Git object identifier.

| Check | Result |
|---|---|
| Published files missing from the branch | 0 of 2,767 |
| Published files modified | 24 |
| `src/`, `results/UM-*`, `experiments/UM-*`, `tasks/`, `outputs/`, seals, inventories and `EXPERIMENTS.csv` | 2,568 files, none modified |
| Archived pages against the originals | 17 of 17 identical |
| Former application against the original | 3 of 3 files identical |
| Modified files without an archived copy | `DECISIONS.md` and `.gitattributes`: text added at the end only. Two agent instruction files: one damaged character repaired in each |
| Raw data, forecast arrays, weights, replay file, credentials added | none |

## Content

| Check | Result |
|---|---|
| Official scores displayed in the README, the page of official scores, the report and the model card, read again from the sealed files | 284 values, 0 difference |
| Figures of the index of results, recomputed from the archived tables | all match. One description was wrong and has been corrected: the 0 of 60 comparisons of C4.5 concern all stations with clean inputs, not missing data |
| Links between files, 171 Markdown pages | every link written for this version works; the exact copies of old pages keep their old relative links, as explained in the [archive](../docs/archive/README.md) |
| `python scripts/audit_submission.py` | pass |

## Path of a reader who launches the application

Tested on 28 December 2026 in a folder extracted from Git as GitHub would deliver it, with a new Python environment (Windows 11, Python
3.12.6) and the authorised replay file.

| Step | Result |
|---|---|
| `python -m pip install -r requirements.txt` | installed; `pip check` finds no conflict |
| `python app/app.py` before the replay file is installed | stops with a message that points to the guide |
| `python -m app.prepare --source <folder>` | replay file checked, then installed |
| `python app/app.py`, then a visit in Edge with real mouse and keyboard events: neighbourhood, station, playback, time window, other day, silent station, search, back | 33 checks of 33, no console error |
| Numbers on the page against the replay arrays, 60 random views | 667 comparisons, 0 difference |
| Home screen against the screenshot of the README | identical, pixel for pixel |
| `Open dashboard.cmd` | the page answers after 2.5 seconds |
| The two former applications, with [their instructions](../app/previous_versions/README.md) | both start and run without exception; tested with the existing project environment, not with a new one |
| Fingerprints of the seven frozen code packages | identical to the recorded values |

The documented test command was also run in that folder, one file at a time and without the private data, as for an outside reader:
282 tests passed and 20 were skipped, in 16 files. Three files (`test_stgnn.py`, `test_campaign_corrections.py`, `test_campaign.py`) first
failed because Windows refused memory; they passed completely when run again on 29 December with more memory free.

## Limits of these checks

- The pages were checked with a local Markdown renderer that imitates GitHub. They were not checked on GitHub: the repository is private and
  this branch had not been published.
- Nothing was tested on Linux, on macOS or on a second computer.
- The notebooks, the GPU training and the reconstruction from raw data were not run.
- A few wording points found in the report were passed on to its authors and are not corrected here.
- What remains to be completed by the team is in the [project guide](../docs/PROJECT_GUIDE.md#what-remains-to-be-completed).

## Update of 29 December 2026: credit, replay instructions and launch from GitHub

The application now credits Citi Bike and CityBikes on its map and in "How to read this", with a link to citybik.es. The README gives the
Windows steps and says how to obtain the replay file. The screenshots of 28 December do not show the new credit.

The README steps were then followed in a new clone of the published branch (commit `ee0f64e`), with a new Python 3.12.6 environment, on the
same Windows 11 computer.

| Step | Result |
|---|---|
| Clone from GitHub, `pip install -r requirements.txt` | 2,835 files, none modified by the checkout; `pip check` finds no conflict |
| Start without the replay | stops and says which file is missing |
| `python -m app.prepare --source <folder>` | replay checked and installed in 7 seconds |
| `Open dashboard.cmd` | the page answers after 1.8 seconds and opens in Edge |
| Real mouse and keyboard events in Edge | 33 checks of 33, no console error |
| Credit visible and linked at three window sizes and in the notes | 5 checks of 5 |
| The forecast traced in Section 8.5 of the report | all displayed values identical |
| Numbers on the page against the replay arrays, 40 random views | 457 comparisons, 0 difference |
| `tests/test_app_explorer.py`, `tests/test_app_replay.py` | 36 passed |
| `python scripts/audit_submission.py` | pass |

This closes one limit listed above: the branch is now published. A second computer has still not been tried.
