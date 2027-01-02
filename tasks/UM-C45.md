# UM-C4.5 — Conditional Predictive Intelligence and Architecture Discovery

Owner: Claude (implementation). Independent review: ChatGPT. Decisions and execution: Amine.
Registered 2026-12-26, before any C4.5 result. Status: **package 2 (ChatGPT review corrections applied); implemented and tested
locally; not executed on the L4.**

## Review corrections (package 2, 2026-12-26)
1. **B acceptance.** A real graph is accepted only if **every** required comparison passes: own-only, and each of
   rand_deg, rand_dist and network of the same variant. Each comparison must have:
   - MAE **and** RMSE verdicts of "A better";
   - gains ≥ 5% with relative-gain CIs > 0;
   - Holm correction;
   - ≥ 3/4 folds favourable and ≥ 3 folds with support;
   - enough informative blocks.

   A missing comparison means the cell is not accepted (B1 and B2).
2. **Gating judged separately (C45-B3, exploratory).** Each gated graph is compared directly with the same graph
   ungated. The +9 feature difference is reported, the 1% registered rule applies, and the evidence class is
   `chronological_probe_exploratory` (capped). B1 now covers spatial information only.
3. **Calendar-preserving, fold-stratified bootstrap.**
   - Every calendar day of each outer month is kept, including zero-support days, so blocks span real time.
   - Blocks never cross a fold boundary; folds are resampled independently from one generator in fold order.
   - The number of informative blocks is reported.
   - Fewer than 5 informative blocks → "inconclusive (insufficient support)", with no p-value and no claim.
   - For one fold this is identical to the C2 `compare.paired` (tested). The previous version pooled folds and dropped
     empty days before blocking.
4. **NaN-safe sums.** Masked-out NaN or Inf values are zeroed with `where()` before any product (statistics, C
   diagnostics, D metrics, pilot holdout). Non-finite values inside the mask still stop the run.
5. **More frequent budget checks:** before every horizon (B, C, A, D) and every 25 pilot steps.
   - A stop keeps all completed probes and tables. The investigation is marked `partial_budget_stop` and its findings
     are noted PARTIAL; the decision matrix flags them.
   - Interrupted or not-started pilot runs are labelled and never evaluated or compared.

The 3.5 CU cap, the priorities, the hypotheses, losses, metrics, folds, 1,200 stations and protected boundaries are
unchanged.

## Goal
Find the smallest scientifically justified set of architectural components for C5. Five bounded investigations test where
C4 left conditional structure. Every result is development evidence; none is confirmatory.

## Hard limits
- **Data:** all 1,200 stations; C0 contracts; C2 folds F1–F4; rows [0, 29184) only. The official validation and test
  rows are never touched.
- **Training windows:**
  - every probe, graph, threshold, profile and transition rate is fitted strictly before the evaluated outer month
    (`cells.fit_origins`: flow targets `flows[o+h-1] < E`; status targets `cls[o+h] < E`);
  - stacking weights use only earlier folds' outer months;
  - there is no alternating-week fitting anywhere in C4.5.
- **Excluded work:** no C5 training, no new full baseline training, no C0–C4 rerun, no hyperparameter search, no PCGrad.
- **Frozen code:** C3, C3B and C4 code are unchanged and asserted by hash: `28ed78a8cd35b7d2`, `61b29299a4ca0988`,
  `36ce623c685b2b22`.
- **Compute:**
  - L4 only, one runtime, launched by Amine;
  - **hard cap 3.5 CU** (about 77 min at 2.73 CU/h), setup and report included;
  - target 45–75 min, with a 6 min report reserve;
  - every investigation is gated by its measured preflight estimate × the observed/estimated calibration × 1.25;
  - the run is resumable; an investigation that does not fit is recorded as `skipped_budget`;
  - priority order: **B, C, A, D, E**.
- **Missing inputs:** a missing or unverifiable artifact is excluded and recorded (`preflight/excluded_artifacts.csv`),
  never imputed. A target or alignment mismatch stops the run (Critical).

## Statistics (C2 registered rule)
- **Metrics:** flows use MAE and RMSE, which must agree; WAPE and Poisson deviance are also reported. Status uses
  macro-F1, with Brier and log loss reported.
- **Bootstrap:** paired, non-overlapping day blocks (L = 7 flows, 3 status), B = 1,000. It is computed by
  `stats.paired`, which is tested equal to `validation.compare.paired`.
- **A claim needs all of:**
  - a gain of at least 1%;
  - a CI that excludes 0;
  - Holm correction within each pre-declared family;
  - the minimum number of favourable folds.
- **Families are kept small** (bootstrap p floor = 1/B):
  - B: task × horizon × subgroup × reference;
  - C: representation;
  - A: task × method × reference;
  - D: predictor × reference.
- **Replication labels:**
  - F2–F4-only results (A) are *limited chronological replication*;
  - C3B results are *single-fold exploratory* (F1 only);
  - the neural pilots (C, E) are *exploratory pilots*, not converged models.

## Evidence classes and the status cap
| class | meaning | maximum status |
|---|---|---|
| chronological_probe | probes fitted on [E − 56 d, E), evaluated on each fold's outer month, F1–F4 | supported_candidate |
| chronological_stacking_limited | weights from earlier folds' OOF, evaluated F2–F4 (F1 missing) | requires_C5_confirmation |
| neural_pilot_exploratory | short F1 inner-window pilot | requires_C5_confirmation |
| single_fold_exploratory | C3B F1 only | requires_C5_confirmation |
| descriptive | non-inferential | descriptive |

## Investigations (pre-registered; `src/conditional/config.py::PREREG`)

### B — Conditional spatial dependence and reliability (`spatial.py`)
**Setup.** These are matched Poisson probes, one per fold × flow task × h ∈ {1, 4, 12}.
- **Shared OWN block:**
  - identity, profile at the target time, and own multi-resolution levels and deviations;
  - the origin-visible reliability flags: missing, stale, reported-closed, age, network flow gap, corruption flag.
- **Predictors differ only in the neighbour block.** That block is the availability-weighted mean of neighbour deviations
  plus the available fraction, built from:
  - the training-only graphs geo, od_out, od_in, resid and func;
  - capacity-matched controls: degree- and distance-matched random graphs and a network aggregate;
  - for each source, a plain and a reliability-gated variant (17 predictors in all).
- **Corruption:**
  - simulated by removing the last 12 flow bins of own history for 10% of (origin, station) cells;
  - one seeded draw is shared by every predictor;
  - a separate draw is used for training augmentation;
  - targets are never altered.

**Subgroups:**
- normal;
- reported-closed station and neighbour;
- stale;
- network flow gap;
- outage duration so far: < 1 h, 1–6 h, ≥ 6 h;
- corrupted cells, spill-over onto uncorrupted geo-neighbours, and the remaining clean cells.

**Acceptance (all required):**
- MAE and RMSE gains ≥ 5% against own-only **and** against the best capacity-matched control;
- CI excludes 0;
- ≥ 3/4 folds;
- ≥ 20 station-days and ≥ 7 days per fold;
- the normal-operation relative-gain CI lower bound ≥ −1%.

Global gains follow the C2 rule, against own-only and every control.

**Exploratory gating comparison (C45-B3):** each gated graph is compared with the same graph ungated (+9 features).

**Limits. These are retrained probes on frozen inputs, with no frozen-checkpoint intervention. Closure results are
associations, not customer displacement.

### C — Target representation (`targets.py`)
**Representations**, with Q = A + D, N = A − D and p = A/Q:
- independent D and A Poisson;
- (Q, p): Q Poisson, p binomial with Q trials, so zero-total cells carry no share information;
- (Q, p) unweighted share: a mean-of-shares control, which is biased by design;
- (Q, N): Gaussian N, clipped to |N| ≤ Q, with the clipped fraction reported.

**Evaluation:**
- every representation is evaluated on the original D and A targets, on the common population (both flow masks valid,
  identical origins asserted);
- metrics: MAE, RMSE, WAPE, station-macro WAPE, high-activity quintile, Q and N errors, allocation bias, parameters and
  fit seconds;
- the B09 cross-task residual correlation is reported descriptively.

**Neural pilot.** A parameter-matched shared encoder (±5%) with direct, (Q, p) and (Q, N) heads, compared with
independent encoders. `shared_direct` is the sharing-only control.

**Acceptance:** both tasks pass the C2 rule (≥ 3/4 folds, Holm) at ≥ 2 horizons, with no registered loss. Gains on an
auxiliary target alone are insufficient.

### A — Conditional model specialization (`specialization.py`)
**Constituents:**
- B01–B06 and B09 C3 OOF, all three tasks;
- a missing constituent is dropped and recorded.

**Origin-observable conditions:** horizon, activity quintile, capacity, zero share, time-of-day block, day type, recent
deviation, volatility, status age, availability, disruption and B05/B09 disagreement. All thresholds come from training
rows or earlier folds.

**Methods:**
- equal B05/B09;
- the strongest constituent, chosen on earlier folds;
- a horizon-specific convex blend;
- a regularised conditional softmax gate;
- the non-deployable oracle, reported only as a ceiling.

**Evaluation and tests:**
- weights are fitted on earlier folds only and evaluated on F2–F4; F1 is reported as a missing comparison;
- a Giacomini–White test (HAC Wald on instrument slopes, Newey–West with 96 lags, Bonferroni) checks the state
  dependence of B09 versus B05;
- C3B is compared with B09NR by condition on F1, descriptively.

**Acceptance:** conditional weighting beats **all of** the strongest constituent, the horizon-convex blend and the
equal-weight B05/B09 blend under the C2 rule. The maximum status is `requires_C5_confirmation`.

### D — Inventory dynamics (`transitions.py`)
**Assumptions:**
- B(t+1) = B(t) + A − D + U;
- U is never assumed zero and never labelled rebalancing;
- the discrepancy |ΔB − (A − D)| is measured only from past rows.

**Predictors:**
- B02 persistence and B09;
- a direct multinomial probe;
- a per-state transition probe with smoothed training transition-rate priors (back-off for unseen states);
- a reliability-aware transition probe adding inventory, expected cumulative net inflow over **every** intervening bin
  (from the training profile), age, staleness and recent and historical discrepancy.

**Metrics:**
- macro-F1, Brier and log loss;
- class precision and recall;
- transition recall and stable-state accuracy;
- calibration (ECE);
- reliability strata and transition matrices.

**Acceptance (per horizon, supported at ≥ 2 horizons):**
- the macro-F1 C2 rule against B02 **and** B09;
- transition recall ≥ B09 + 0.05;
- Brier no more than 1% worse than the better comparator;
- stable-state accuracy no more than 1 point below B09.

### E — Selective parameter sharing (`sharing.py`, `pilot.py`)
**Configurations:**
- independent ×3;
- full shared;
- flow-shared with separate status;
- structured flow (Q, p), only if C supports it.

**Controls:**
- the same batches, seeds (0 and 1), initialisation draws and probe batches;
- parameters matched within ±5%;
- each loss term scaled by the inverse of its initial loss;
- the same optimiser, learning rate, clipping and F1 inner window.

**Measured:**
- holdout loss per task, as a transfer matrix;
- per-task gradient norms and imbalance;
- pairwise cosine over training stages and the conflict share;
- lookahead affinity (Fifty et al. 2021).

No PCGrad. **Acceptance:** a grouping is a candidate only if it improves every task's holdout loss over independent
encoders in both seeds. Gradient conflict alone never establishes negative transfer.

## Deliverables
- **Code:** `src/conditional/`.
- **Tests:** `tests/test_conditional.py`.
- **Builder and configuration:** `experiments/UM-C45/build_package.py` and `run_config.md`.
- **Upload folder:** `outputs/UM-C45_upload/`.
- **Results (on Drive):**
  - per-investigation tables and figures;
  - `report/finding_register.csv`;
  - `report/evidence_to_architecture_matrix.csv`;
  - `report/paper_to_experiment_map.csv`;
  - `report/UM-C45_REPORT.md` and `UM-C45_review.zip`.
- **Evidence:** `evidence/UM-C45.md`.
