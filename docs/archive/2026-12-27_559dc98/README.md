# When a Station Dies: Evidence-Driven Multi-Horizon Bike-Sharing Forecasting

ENSSEA Introduction to Deep Learning final project. We forecast recorded **departures and arrivals** (per 15-minute bin) and
**station status** (empty / normal / full) at 15, 30, 60 and 180 minutes for 1,200 New York Citi Bike stations, and test which
modelling ingredients actually help: spatial graphs, temporal representations, task sharing and observation reliability.
The selected model is **A3 RASP-Net** (reliability-aware seasonal-profile residual network). The research protocol C0–C7 is closed;
the official test was opened once, after a frozen selection.

## Start here

- [Project guide and experiment roadmap](docs/PROJECT_GUIDE.md)
- [Academic report](report/REPORT.md) · [Model card](MODEL_CARD.md) · [Data sheet](DATASHEET.md)
- [Official selection and final test](../../../results/UM-FINAL/c7/SELECTION_REPORT.md) · [Final campaign synthesis](../../../results/UM-FINAL/report/UM-FINAL_SYNTHESIS.md)
- [Supplementary evidence](../../../results/UM-POST/README.md) · [Application guide](../../../app/README.md)

**Research completed.** C0-C7 and five supplementary GPU experiments are recorded. The professor-facing app requires the authorised replay bundle, and the report is a draft pending team contributions and final screenshots. We do not claim state-of-the-art performance or live deployment.

## Quick start (three commands after cloning)

```sh
python -m pip install -r requirements.txt                      # 1. install (Python 3.12; CPU is enough)
python -m app.prepare --source /path/to/authorised/artifacts   # 2. data, frozen checkpoints and replay assets
streamlit run app/app.py                                       # 3. historical-replay application
```

Step 2 needs an authorised local copy of the project artifacts, which are not in Git (data licence, size). `--source` may hold
either `app_bundle.zip` (produced and validated in Colab by `notebooks/UM-CLOSEOUT_drive_export_cell.py`), or the processed
dataset (`urban_mobility_1200.zip` or a built `cache/`) plus the frozen checkpoints `checkpoints/A3/<task>/F4_s0/` and the saved
development predictions `reference/predictions/A3/`. See [app/README.md](../../../app/README.md) and [data/README.md](data/README.md).
Without checkpoints the app runs with observations only and says so; it never shows substitute predictions.

## Main findings (verified evidence; see `evidence/` and `results/`)

| Final test (official, opened once) | 15 min | 30 min | 60 min | 180 min |
|---|---:|---:|---:|---:|
| Departures MAE — A3 / GRU (B09) | .4849 / .4867 | .4935 / .4975 | .5006 / .5065 | .5183 / .5245 |
| Arrivals MAE — A3 / GRU (B09) | .4809 / .4892 | .4876 / .4967 | .4944 / .5001 | .5090 / .5143 |
| Status macro-F1 — A3 / GRU (B09) / persistence (B02) | .8457 / .8578 / .8492 | .7845 / .7883 / .7894 | .7160 / .7112 / .7210 | .5847 / .5531 / .5871 |

- **Flows:** A3 beats persistence (B02), the seasonal profile (B05) and the C3 blend under the registered criteria at every
  horizon (MAE reductions 17.17–29.14%, 17.29–22.69% and 7.95–10.80%). Against the GRU baseline the development gains were
  about **2.09–4.07%**, but final-test gains are **0.37–1.84% and statistically inconclusive** (all eight joint verdicts).
  Seasonal drift is a *possible* explanation for the larger final-test gain over B05; it is not demonstrated.
- **Status:** **persistence beats RASP-Net on final-test macro-F1 at all four horizons**, and RASP-Net is **meaningfully harmful
  versus the GRU at 15 minutes** under the registered comparison (equivalent at 30, inconclusive at 60 and 180 minutes).
- **Selection:** A3 had the best official-validation selection score and also satisfied the efficiency-based tie rule
  (relative score difference < 0.25% → cheaper model); both the research and the operational selection arms chose A3
  (selection seal `c535dad3…8f43`; source: the C7 selection record reviewed in `evidence/UM-FINAL-result-review.md` — the
  [manifest](../../../results/UM-FINAL/c7/selection_manifest.json) is preserved byte-for-byte; the closeout export checks it against Drive). The three C5 architectures had closely comparable development performance; that they are
  dominated by the same seasonal/profile features is a hypothesis, not a demonstrated mechanism.
- **Graphs:** the final RASP-Net has **no graph**. C5G supports a *restricted negative* finding (tested graph branches on a frozen
  core were practically equivalent to self, network and matched random controls), not a universal rejection of spatial models.
  STGCN outperformed A3 on fold F1, but with about **37×** A3's parameters (1,247,940 vs 33,746) and an unmatched training protocol.
- **Reliability gate:** RASP-Net's availability gate `q` is **network-wide** (share of available flow bins in the last 4 hours of
  the whole feed), not station-specific, and POST-01 finds a conditional effect for simulated 6-hour network gaps in departures; no meaningful clean/1-hour gain or station-outage proof.
- **Not established:** XGBoost (B07) has no verified completed full evaluation; station-specific outage forecasting remains
  unresolved; C5R representations (seasonal folding, recurrence plots, symbolic tokens) were not accepted (appendix only).

Material limitations: one seed in the original C0-C7 campaign (limited two-seed departures analysis added afterwards), reduced capacity and a four-epoch budget, 1,200 selected active core stations, observational
(not causal) disruption evidence, real-time trip availability assumed by the inputs but not available to the application.

### Supplementary analysis (UM-POST; after the test was opened)

All five mandatory experiments completed on the L4 (8.41 estimated compute units). These use development folds only; they do not reopen selection or establish a new test-set gain. The frozen A3 selection remains unchanged.

| Question | Evidence | Interpretation |
|---|---|---|
| Does reliability gating help? | Removing q increased departures MAE by 1.08% relative to normal q during simulated 6-hour gaps | Harmful under the registered joint rule; clean and 1-hour conditions practically equivalent; arrivals also practically equivalent |
| Does the explicit seasonal anchor help? | Removing it increased departures MAE by 0.97%; A3-direct still beat GRU by 1.33% MAE | Anchor advantage inconclusive under the joint MAE/RMSE rule; other architectural features also matter |
| Does the departure result persist at another seed? | A3 seed 1 vs GRU seed 0: MAE -3.31%, RMSE -2.27% on F1-F4 | Both accepted; A3 seed 1 vs seed 0 overall inconclusive, so not a general variance estimate |
| Is GRU seed sensitivity decisive? | A3 seed 0 vs GRU seed 1: MAE -2.32% on F1/F4 | Descriptive only; two folds, joint verdict inconclusive |
| Is geographic propagation necessary in this STGCN? | Geographic vs diagonal self-only: MAE advantage 0.25%, RMSE 0.34%, 1,247,940 parameters each | Practically equivalent on F1; no four-fold or universal graph claim |

Source: [registered supplementary comparisons](../../../results/UM-POST/report/comparisons.csv), [run report](../../../results/UM-POST/report/POST_REPORT.md), [independent review](../../../evidence/UM-POST-completed-review.md). POST-06 was omitted before execution for the budget; POST-07/08 remain unexecuted. All new GPU experiments were restricted to development data.

## Repository map

| Path | Content |
|---|---|
| `src/` | contract, validation, baselines (C3), graph models (C3B), investigations (C1–C4.7), `architectures/` (C5), `campaign/` (C5G–C7) |
| `app/` | historical-replay application: `prepare.py`, `replay.py` (frozen CPU inference), `app.py` (Streamlit) |
| `notebooks/` | Colab entry points (thin; code lives in `src/`) incl. the UM-FINAL master notebook and the closeout export cell |
| `experiments/`, `results/`, `evidence/` | run configurations, archived outputs/figures, independent reviews |
| `report/` | final report draft, jury questions, figures |
| `tests/` | CPU tests (synthetic + 16-station real-data subset when available) |
| `STATE.md`, `NEXT.md`, `DECISIONS.md`, `EXPERIMENTS.csv`, `VALIDATION.md`, `HYPOTHESES.md` | research record |
| `MODEL_CARD.md`, `DATASHEET.md` | model card and data sheet |

## Reproducing the research runs

All training ran on Google Colab with an NVIDIA L4 from the stage notebooks (`notebooks/`, `results/*/`), each package
recording code hashes, data/split fingerprints, budgets and logs. Re-running them requires the processed dataset and GPU budget
and is not part of the three-command path above. Tests: `python -m pytest tests -q` (some tests need the real-data subset and
are skipped without it; see `evidence/UM-CLOSEOUT-01.md` for the last clean-checkout result).

## Licence

Proposed: MIT for the original code only (see `LICENSE`), pending Amine's confirmation of ownership. Data, checkpoints and
predictions are not covered and remain subject to their providers' terms (`DATASHEET.md`).
