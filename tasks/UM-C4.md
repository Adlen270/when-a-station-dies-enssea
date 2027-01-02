# UM-C4 — Residual Intelligence and Evidence-Based Architecture Discovery

Owner: Claude (implementation). Independent review: ChatGPT (actual C4 results). Decisions: Amine.
Registered 2026-12-26, before any C4 result. Status: **implemented and tested locally; not executed on the L4.**

## Goal
Find where and why the existing C3/C3B models fail, and what usable information they leave unused. Each investigation ends
with an evidence-based decision for C5. Do not train more baselines. No C5 training, no full retraining and no
hyperparameter search.

## Budget and compute
- At most **7 CU** for C4. That is about 154 min at the observed L4 rate of 2.73 CU/h; the balance before C4 was 65.83 CU.
- The budget covers all C4 sessions, setup included.
- No investigation starts inside the 12 min reserve kept for the report and saving.
- L4 only; Amine launches the runtime (Claude does not).
- The preflight measures unit costs and writes per-investigation estimates before any diagnostic work.

## Inputs (verified at runtime, never trusted from STATE)
- **C3 (refit, all four folds, three tasks, seed 0).** The local snapshot (`results/UM-C3`) was audited read-only on
  2026-12-26:
  - 84 completed jobs: B01–B06 and B09, 12 each;
  - B08 departures F1 was started and never completed;
  - every C3 config has code hash 28ed78a8cd35b7d2;
  - the Drive inventory lists 84 OOF files, 12 target files and the B09 `inner_best` checkpoints.
- **C3B (no refit).** No artifact is available locally. Amine reports F1, both flow tasks, seed 0, a 3-epoch cap,
  6 graph jobs and 2 B09NR controls. The C4 preflight verifies this from `MyDrive/UM-C3B/`
  (`claim_6_graph_2_controls`, `epoch_caps`).
- **Keep the two protocols apart.** C3 models are refitted on [0, E). C3B models and B09NR are inner checkpoints with no
  refit. Comparisons never mix them: C3B models are compared only with B09NR.

## Hypotheses (prior observations treated as hypotheses)
| ID | Hypothesis | Test (finding) |
|---|---|---|
| H-C4-01 | B05 matches or beats the GRU at 180 min | 1 − MAE(B09)/MAE(B05) at h = 12, per fold (C4-A3) |
| H-C4-02 | The GRU does not beat status persistence beyond 15 min | Brier B09 vs B02 by horizon and fold (C4-G4) |
| H-C4-03 | STGCN gains over the matched control are modest; GWN is mixed; AGCRN underperforms | paired day-block CIs vs B09NR, F1 (C4-A4) |
| H-C4-04 | Residuals of the graph models are highly correlated (shared failures) | residual correlation and shared top-10% failures (C4-A5) |
| H-C4-05 | Seasonal anchors, multi-resolution and deviation representations add usable information (C1 D-A3, D-F1, D-A4) | matched direct probes and cross-fitted corrections (C4-B2…B6) |
| H-C4-06 | Neighbour information beyond a station's own history is graph-specific (not generic smoothing) | graph-lagged corrections vs degree- and distance-matched random graphs (C4-C-*) |
| H-C4-07 | Inventory and recent net flow carry status information that B09 under-uses; inventory censors flows (C1 D-C2, D-C3) | cross-fitted corrections (C4-E2…E4) |
| H-C4-08 | Data-driven regimes add information beyond the calendar; simple gating helps | calendar vs calendar + data-regime corrections; gating (C4-F*) |
| H-C4-09 | Count misspecification (overdispersion) remains after the mean error | Poisson PIT/dispersion; previous-fold NB probe (C4-G1, G2) |
| H-C4-10 | Tasks are gradient-compatible on a shared encoder without negative transfer | gradient cosine, Fifty lookahead affinity, shared vs single-task (C4-D2, D3) |
| H-C4-11 | Errors increase near origin-visible closures; models degrade under missing inputs, with spill-over in graph models | placebo-controlled populations; C2-E corruptions on frozen checkpoints (C4-H1…H3) |

## Paper-to-experiment mapping (insight → experiment; transfer limits in `src/diagnostics/config.py::PAPERS`)
| Paper | Insight | C4 experiment |
|---|---|---|
| Shao et al. 2022 (STID, arXiv 2208.05233) | identity embeddings explain much of the STGNN gain | identity + profile probe base; station fixed effects (B, C) |
| Shao et al. 2022 (D2STGNN, arXiv 2206.09112) | decoupling diffusion and inherent signals | neighbour information after own history and seasonality (C); common-factor removal (D) |
| Cini et al. 2023 (local effects, arXiv 2302.04071) | global models need local components | station heterogeneity, micro vs macro (A); C3B B15 interpretation |
| Cini et al. (SGP, arXiv 2209.06520) | precomputed multi-scale spatio-temporal encodings | precomputed graph aggregates and multi-resolution features (B, C) |
| Cini et al. (sparse graph learning, arXiv 2205.13492) | sparse learned graphs | concentration, effective neighbours and stability of the C3B learned graphs (C) |
| Lin, He & Peeta 2018 (bike GCN, TR-C 97) | data-driven graphs beat distance graphs | geographic vs OD vs residual vs functional graphs (C) |
| Standley et al. 2020 | measure transfer directly | shared vs single-task short pilot (D) |
| Fifty et al. 2021 (TAG, arXiv 2109.04617) | lookahead inter-task affinity | affinity matrix on separate inner batches (D) |
| Yu et al. 2020 (PCGrad) | gradient conflict | cosine and conflict frequency, per layer (D) |
| Marisca et al. 2024 | masks and multi-scale processing for missing data | station, cluster, contiguous and network corruption (H) |
| Czado, Gneiting & Held 2009 | count PIT and proper scores | Poisson PIT, coverage, dispersion, NB probe (G) |

## Protocol
- **Frozen contracts.**
  - C0 populations and masks are unchanged; frozen UM-C2 folds F1–F4, with F1 as the discovery fold.
  - Only training rows [0, 29184) are read. The official validation and test sets stay locked, and no test outcomes are
    used.
- **Leakage-safe fitting.**
  - Profiles, thresholds and graphs (geographic, fold-local directed OD, training-only residual and functional graphs,
    random controls) are fitted on [0, E) only.
  - No graph is built from outer-month residuals.
- **Probes.**
  - Direct probes are Poisson GLMs fitted on the last 56 days of the fold's training window.
  - Residual corrections are cross-fitted by alternating weeks inside the outer month, so no observation is used to fit
    a correction that is then evaluated on it (`test_correction_probe_is_cross_fitted`).
- **Inference.**
  - Relative gains use paired day-block bootstrap CIs.
  - The registered C2 rule applies: 1% threshold; at least 3 of 4 folds for `supported_candidate`; fewer folds give
    `requires_C5_confirmation`.
  - C3B results are single-fold and exploratory.
  - Oracle selection is labelled non-deployable. The deployable blend uses weights from the previous fold.
- **Frozen-checkpoint interventions** are labelled out of distribution, and each checkpoint must first reproduce its
  stored OOF predictions:
  - occlusion: B09 on F1 and F3; C3B models and B09NR on F1;
  - graph replacement: B13 and B14 with geographic, OD, residual, random-degree and self-only supports;
  - C2-E corruptions, plus a per-station flow-history extension.
- **Stop rules.** Leakage, alignment or contract violations raise `Critical` and stop the run. Optional failures are
  recorded and the run continues. A budget stop is recorded and the report is still built.

## Deliverables
- **Code:** `src/diagnostics/` (C4 code hash at packaging, see `PACKAGE.json`); `tests/test_diagnostics.py`;
  `tests/c4_fixture.py`.
- **Experiment:** `experiments/UM-C4/` (`run_config.md`, `build_package.py`).
- **Upload:** `outputs/UM-C4_upload/` (`UM-C4_package.zip`, `UM-C4_Residual_Intelligence.ipynb`, `README.md`,
  `SHA256SUMS.txt`).
- **Drive:** `MyDrive/UM-C4/`, including `UM-C4_review.zip`. Its `report/` holds the Architecture Discovery Register
  (CSV/JSON/MD), component prioritisation, paper map, figure index and the evidence-to-architecture diagram.

## Decisions pending
- **Amine:** run the notebook (`MODE="default"`) on one L4 runtime; record the balance before and after.
- **ChatGPT:** review the actual C4 register and figures before any C5 design.
- **Optional extensions after review**, which need Amine's approval because they cost budget:
  - occlusion and corruption on F2/F4;
  - nonlinear probes;
  - more pilot seeds.
