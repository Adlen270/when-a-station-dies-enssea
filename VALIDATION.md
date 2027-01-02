# Validation contract (initial)

- Forecast origin: grid boundary t. Flow history bins end at or before t. Status input must be information available at t.
- Flow targets: bin [t+h-15min, t+h); status target: t+h. Horizons are 1, 2, 4, 12 steps.
- Chronological index splits (end exclusive): train [0,29184), validation [29184,35040), test [35040,40896). Target labels must remain inside the assigned split. Validation and test may use preceding observed history.
- Fit normalizers, graph estimates, station sampling decisions, losses' class weights and other learned preprocessing on training data only. Use validation for choices and freeze the model before final test evaluation.
- Retrospectively validated outage records are evaluation-only. Predictive closure flags must be available at the forecast origin. Historical weather publication latency needs review.
- Compare the same origins, station and target masks and horizons across models. Report rare-class metrics, flow errors by horizon, and disruption-specific analysis. Exact primary metrics and acceptance thresholds will be fixed before fitting baselines.

## UM-C0-003 contract (2026-12-24; proposed, pending ChatGPT review and Amine's C0-exit approval)

Implementation: `src/contract/` (spec, build_cache, loader, populations, metrics, evaluate, uncertainty), tests `tests/test_contract.py`, evidence `evidence/UM-C0-003.md`.
- Inputs at origin t: flow bins r <= t-1; status, observation age, reliability bits and trips-since-change as-of instants <= t; calendar (also at the target time); static training-only station features; training OD and static distance graphs. Weather is off by default (D4).
- Targets: primary flow = bin t+h-1 ([t+h-15min, t+h)); secondary cumulative = bins t..t+h-1; status = class at t+h with `classification_valid_24h`. A target is in split s iff its origin and every target index are in s. Populations do not depend on the lookback.
- Fixed populations: full (primary); operational (minus P1 out-of-service station-days; retrospective); disruption reported-at-origin affected/neighbour (input-visible, primary disruption population); validated confirmed/any-tier affected/neighbour (outcome-conditioned sensitivity). Retrospective arrays are never model inputs.
- Metrics: flows MAE and RMSE co-primary on full (conditional-mean forecasts; both must agree); status macro-F1 on full over classes with true support. Paired day-block bootstrap (1,000 resamples) with >= 1% minimum difference. No combined multi-task score. Test is evaluated once at C3 for frozen candidates.

## C1 investigation rules (2026-12-24)

- Training rows `[0, 29184)` only; validation/test outcomes never loaded. Discovery D `[0, 19488)` fits every learned reference, bin, graph, cluster and table; confirmation C `[19488, 29184)` scores them out-of-block; blocks B1-B4 (76 days) for stability. D vs C confounds chronology with season (winter-spring vs summer); reported as a limitation.
- Seasonal reference: per-station day-type (workday / Saturday / Sunday-holiday) x local 15-min slot mean, fitted on D. The training-aggregate OD graph is used descriptively only (cannot be refit per block).
- Uncertainty: station-cluster bootstrap, block replication, permutation / seasonal-Poisson / placebo-time / distance-matched nulls, BH-FDR within screens. Reported closures are input-visible flags; validated tiers are outcome-conditioned sensitivity only.
- No C1 quantity selects a model or hyperparameter; C1 shortlists hypotheses for C2-C5.

## UM-C2 proposed validation strategy (2026-12-24; pending ChatGPT review and Amine's approval) — details in `tasks/UM-C2.md`

- Outer splits unchanged; official test locked; official validation partly characterised (documented).
- Development: expanding walk-forward folds F1-F4 (train from 2024-11-01 to May/Jun/Jul/Aug 1st UTC; validate the following month), manifest `UM-C2-splits-v1`. Targets purged by horizon (flow t+h-1, status t+h inside the period); earlier history allowed as input.
- Fold-local preprocessing (`src/validation/preprocess.FoldState`): normalisation, capacity reference, age scaling, static features, activity strata, seasonal reference, OD graph (rebuilt from raw trips per fold) fitted on [0, E). Cache statistics (Nov-Aug) only for the confirmation protocol. Geographic graph static.
- Confirmation: official validation for <= 6 pre-registered contenders + required comparators, once; final test once for frozen candidates.
- Decision rule: C0 rule (95% CI excludes 0 and >= 1% relative gain; MAE and RMSE agree for flows; macro-F1 for status) on pooled fold-validation days with the UM-C2-D block length, same sign in >= 3/4 folds, all horizons reported, Holm within planned families; inconclusive != equivalent.
- Leakage-critical failures (UM-C2-B) block training. Predictions stored keyed and coverage-checked (`src/validation/predstore.py`).

## UM-C3 baseline training contract (2026-12-24; implemented, awaiting L4 pilot and review)

- Device data limited to rows [0, 29184); base statistics are NaN, so only fold/inner-local views can be used. Inputs: flow bins <= t-1, status/age/reliability as-of <= t, calendar, fold-local static; flow-availability channel (= time validity on clean data).
- Inner early stopping on the purged last 14 days of each fold's training window with fold-inner preprocessing; refit on the full fold at the selected epoch/round count; outer month for scoring only. B01-B06 fit the full fold without early stopping.
- Masked Poisson NLL (softplus + 1e-6, float32) and unweighted masked cross-entropy; per-horizon normalisation by the effective-batch valid count; no weighting or sampling.
- Every job asserts its target mask equals the C0 'full' population; OOF predictions keyed by (origin, horizon, station) with SHA-256 manifest.
- 11 adversarial checks on the actual training path (future invariance incl. planted leak, target indexes, sanitisation, train-only fitting, inner-holdout gradient isolation, availability channel, loss hand checks, causal architectures) plus CPU/GPU parity on the L4; any failure blocks training.

## UM-C3B diagnostic protocol (2026-12-25; implemented, awaiting L4 profiling)

- Same data, inputs, targets, masks, fold-local preprocessing, losses and evaluation code as C3 (unchanged C3 code hash 28ed78a8cd35b7d2). Folds F1 and F3, arrivals and departures, seed 0.
- No refit: train on [0, E-1344) for at most 5 epochs, select the checkpoint on the purged 14-day inner holdout only, evaluate it on the full eligible outer-month population. The training-path mask must equal the C0 'full' population (coverage gate), and predictions must be finite and positive (fail closed).
- Matched comparator B09NR: the C3 B09 inner checkpoint, evaluated in the same way (inference only). If the B09 inner best epoch is above 5, the protocol difference is reported, not hidden.
- Screening flags (≥1% MAE gain on both folds, RMSE not worse by more than 1%) are provisional. Two folds give no significance claim; Amine decides promotion.

## UM-C4 protocol (2026-12-26; implemented, awaiting L4)

- Frozen C0 masks/populations and UM-C2 folds; rows [0, 29184) only; F1 discovery, F2-F4 replication; C3B single-fold exploratory.
- Profiles, thresholds and graphs fitted on [0, E); no graph from outer-month residuals. Direct probes fitted on the training window;
  residual corrections cross-fitted by alternating weeks inside the outer month (tested).
- Paired day-block bootstrap; registered rule (1%, >= 3/4 folds; fewer folds -> requires_C5_confirmation). Oracle labelled
  non-deployable; deployable blend uses previous-fold weights.
- Critical stop on target/cache misalignment, targets outside the outer month, C3/C3B target or mask mismatch, input-path difference.
  Excluded and recorded: SHA mismatch, invalid values, unreproduced metrics, checkpoints not reproducing stored OOF.
- Review corrections (2026-12-26):
  - evidence classes in the register, with retrospective results capped at `requires_C5_confirmation`;
  - `confirmatory = False` for all C4 findings;
  - C4 bootstrap intervals labelled exploratory;
  - deployable gains require strictly chronological C5 tests.


## 2026-12-26 independent checkpoint

C3B actual execution used F1 only, seed 0 and no refit with 3-epoch maximum. B09NR used epoch 5, so screening cannot isolate architectural effects; do not apply the four-fold or significance acceptance rules to these comparisons. C4 findings are exploratory; final test remains reserved. See results/UM-C3B/README.md.

## 2026-12-26 C4 execution update

72/72 checks, 92/132 prediction coverage, 11 investigations. C4 outer folds used for discovery; intervals exploratory and not equivalent to C2 corrected inference. Official validation and final test still reserved. Frozen interventions use their own clean comparison; retrospective corrections not deployable forecast estimates.

## UM-C4.5 protocol (2026-12-26; implemented, awaiting L4)
- **Data and training windows:**
  - F1–F4 outer months, rows [0, 29184);
  - every probe, graph, threshold, profile, transition rate and discrepancy history is fitted on [0, E) or
    [E − 56 d, E), with targets < E (`cells.fit_origins`);
  - stacking weights use earlier folds only (F2–F4 evaluated; F1 reported as missing);
  - no alternating-week fitting.
- **Inference:**
  - the C2 registered rule (paired day-block bootstrap L = 7 / 3, B = 1000, 1% minimum, MAE+RMSE agreement, Holm within
    small pre-declared families, ≥ 3/4 folds; 3/3 for F2–F4);
  - `stats.paired` is an exact fast equivalent of `compare.paired` (tested).
- **Status caps:**
  - limited-replication stacking, neural pilots and C3B F1 are capped at `requires_C5_confirmation`;
  - all findings have `confirmatory = False`.
- **Pre-defined subgroups and thresholds:** see `tasks/UM-C45.md`. Closure associations are not causal displacement;
  simulated corruption is labelled.

### UM-C4.5 package 2 bootstrap correction (2026-12-26)
- **Calendar-preserving resampling:**
  - each fold contributes every calendar day of its outer month, zero-support days included;
  - non-moving blocks of L days are resampled within each fold, never across a fold boundary, from one generator in fold
    order.
- **Equivalence with C2:** for a single fold this is exactly `validation.compare.paired` (tested). The package 1
  version pooled folds and removed empty days before blocking.
- **Support minimum:** fewer than 5 informative blocks → "inconclusive (insufficient support)", with no p-value and no
  claim.
- **B acceptance:** requires passing own-only and every capacity-matched control (MAE and RMSE). Gating is tested
  separately (gated vs ungated, exploratory).


## UM-C4.6 validation rules (registered 2026-12-26)
- **Chronology:**
  - A fits every weight, gate and threshold on earlier folds' OOF only (F1 → F2, F1–F2 → F3, F1–F3 → F4) and
    evaluates the entire eligible outer month;
  - B fits on earlier months and evaluates F2–F4;
  - C fits on [E − 56 d, E).
- **Residual maturity (B):** a residual from bin b is usable at origin t only if b ≤ t − 1, within the same month and
  model. Cells without matured history are excluded uniformly from every comparator and counted; nothing is imputed.
- **Acceptance:**
  - C2 rule: MAE AND RMSE for flows; macro-F1 with no log-loss / Brier deterioration for status;
  - ≥ 1% gain with the relative-gain CI above 0;
  - ≥ 3 favourable folds, ≥ 3 evaluated folds, ≥ 5 informative blocks;
  - Holm within per task × horizon families (A: 3 references; B: 5 controls per graph; C: 8 comparisons). All are
    passable at B = 1000 (tested).
- **Secondary findings** (horizon blend vs strongest, state vs calendar, own residual memory): a pass in ≥ half of the
  comparisons and no registered loss.


## UM-C4.7 screening-reliability audit
- **Folds:** development folds F1–F4 only. A row outside them raises a critical stop; C47-F asserts T = 29184.
- **Population and compatibility:** primary population only. Units are compatible only with identical day keys (C3) or
  coverage counts; incompatible units are excluded and listed.
- **Registered favourable outcome:** pooled gain ≥ 1% on every primary metric, a majority of evaluation folds positive,
  and a C2 registered pass where day statistics exist. Inconclusive outcomes are kept separate.
- **Uncertainty:**
  - Wilson intervals plus a cluster bootstrap over (family × task);
  - leave-one-family-out ranges;
  - no IID resampling of station-time cells;
  - < 10 clusters → labelled limited.
- **Reported quantities** are empirical screening proportions, not formal type-I/II error rates. The retrospective
  oracle is not a prospective rule. LOFO is descriptive only.

## UM-C5 (prepared, not run)
- C3 protocol and metrics unchanged.
- Registered paired day-block bootstrap (7-day flows / 3-day status, B = 1000), Holm across horizons within candidate × comparator × task, ≥ 3/4 folds, ≥ 1% on MAE and RMSE (flows) or on macro-F1 without log-loss/Brier deterioration (status).
- Models with fewer than four completed folds are never compared.
- Single seed: no seed-robustness claim.

## UM-FINAL (pre-registered; not run; package 2 corrections in `evidence/UM-FINAL-corrections.md`)
- Development folds F1–F4 only for C5G/C5R/C6; the runner asserts T ≤ 29184.
- G5 classes per metric: 1% threshold; Bonferroni superiority (1−α/m) and equivalence (1−2α/m) CIs from the paired day-block bootstrap (7/3 days, B=1000); ≥ 3/4 favourable folds; ≥ 5 informative blocks; flows need MAE and RMSE agreement; status macro-F1 with a log-loss/Brier veto. Community-cluster and reported-disruption CIs are sensitivity analyses. (C5 used Holm across horizons.)
- C7: freeze manifest → official validation evaluated once → pre-registered selection → selection manifest SHA-256 → final-test gate; test evaluated once; no tuning afterwards.
