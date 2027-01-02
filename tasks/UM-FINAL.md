# UM-FINAL — integrated final campaign (C5G, C5R, C6, C7): pre-registration

Status: **implemented, locally tested, not executed**. Awaiting ChatGPT's independent review and Amine's approval. No GPU job and no
official validation/test access has taken place. Registry: `src/campaign/config.py` (`UM-FINAL-campaign-v1`). Every rule below is
fixed before any new outcome is seen and is never tuned on outcomes.

## Fixed foundations (unchanged)
Development rows [0, 29184); folds F1–F4 (train ends 17376/20352/23232/26208, 4-week outer months); inner holdout = last 14 days;
horizons 1/2/4/12 steps; C0 populations; C3 targets/keys/OOF; C5 A1/A2/A3 reduced capacity, 4-epoch cap, patience 2, seed 0.
Frozen code: C3 `28ed78a8cd35b7d2`, C3B `61b29299a4ca0988`, C4 `36ce623c685b2b22`, C4.5 `9f88be5886900412`, C4.6 `ed4ca33f5b8cd7a5`,
C4.7 `fb0604a0d6c0ef84`, C5 `6316f82526e35134` (asserted by the package builder; new code lives only in `src/campaign/`).
C5G/C5R/C6 run in a runner whose data object asserts T ≤ 29184. Official rows are loaded only by `official.SealedRunner`
(validation: rows < 35040 after the freeze manifest exists; test: rows < 40896 only behind the final-test gate).

## Budget (owner brief 2026-12-27)
Balance 35.39 CU; L4 only; 2.73 CU/h. Stage caps: C5G 6, C5R 6, C6 10, C7 6 CU (incl. setup, profiling, training, evaluation,
figures, reporting); protected reserve 7.39 CU. Persistent ledger `budget_ledger.json`: all wall clock attributed to the active
stage (setup before the first stage of a session → that stage); no rollover between stages; no automatic increase.
A unit starts only if stage spent + 1.25 × profiled estimate + 0.08 h report reserve ≤ cap, and (if `UNITS_BEFORE` is given) the
projected balance stays above the reserve. Complete matched sets (all four folds of a model/representation) start only if the whole
set fits. Outcomes: done / failed / skipped_budget / partial_budget_stop / skipped_design / blocked. Profiling: short real-loss
CUDA bursts on F4 with all 1,200 stations (core cache rate, branch/probe steps, every representation, C5 jobs, shared model,
prediction, fast statistics), reused only for the same campaign code hash and device.

## Statistics (G5, all stages)
Units: calendar-day blocks (7-day block length for flows, 3 for status), B = 1000 paired moving-block bootstrap across folds.
Relative difference d (positive = A better): MAE, RMSE, WAPE, Poisson deviance (flows); macro-F1, log loss, Brier (status).
Bonferroni within each declared family of m comparisons: superiority CI level 1 − α/m, equivalence CI level 1 − 2α/m (α = 0.05).
Class per metric: **beneficial** if d ≥ 1 %, superiority CI > 0 and ≥ 3/4 folds favourable; **harmful** symmetric; **equivalent**
if the equivalence CI lies within (−1 %, +1 %); otherwise **inconclusive**; inconclusive also with < 5 informative blocks.
Flows: overall class requires MAE and RMSE to agree (a harmful + equivalent pair is harmful); status: macro-F1, demoted to
inconclusive if log loss or Brier is harmful. Sensitivity CIs (reported, not decisive): station-community cluster bootstrap and the
reported-disruption population. Per-fold and pooled point estimates are always reported. Single-period comparisons (C7) use 1/1.

## C5G — graph necessity
H-G: a spatial information route adds predictive value beyond own history at matched capacity.
Backbone: the frozen C5 A3 (RASP-Net) final checkpoint per fold/task; its core score, local representation `a` (48-d) and
attenuation `q` are cached for origins [0, outer end) after a reproduction check against the stored C5 OOF (p99 relative
difference ≤ 0.5 %, max ≤ 0.05; failure → the fold/task is blocked, not repaired).
- **G2** (retrained ablations, identical branch = the C5 spatial route; 2 epochs, Adam 1e-3, effective batch 16, clip 1, seed 0,
  on [0, E)): self (own-only), geo (C3 kNN), od (fold-local OD top-K of od+odᵀ, `experiments/UM-C2/fold_od.npz`), func (correlation
  of the core's h=1 Pearson residuals on training origins), random_deg, random_dist, network (global pooling), adaptive (low-rank
  rank-4 attention over the geo∪od∪func candidates; extra parameters flagged). Status: self, geo, od, random_dist, network.
- **G1** conditional dependence (flows): nonlinear probes on the frozen core with own residual/anomaly lags (4) and neighbour
  aggregates (own, geo, od, random_dist, network); inputs strictly before the origin; inference-only neighbour-lag removal.
- **G3** frozen-checkpoint interventions on trained geo/od branches: 50 % edge removal, degree-preserving rewiring, identity,
  global replacement — reported separately from retrained ablations.
- **G4** subgroups: operational, reported-disruption affected/neighbour, rush/off-peak, low/high activity, missing local history,
  origin empty/full, target transition, horizons; simulated `station_missing20_3h` corruption (flows).
- **Decision**: a graph is *beneficial* only if it beats self **and** both random controls (G5 classes, Bonferroni within family).
  Primary family: graph variants vs self per task. Otherwise equivalent / harmful / inconclusive; subgroup-only gains are reported
  as such and do not change the decision.

## C5R — temporal representations (flows)
H-R: an alternative representation of own history beats raw 1-D history at matched lookback and capacity.
Standalone matched backbone (profile anchor + encoder (d = 32) + embedding + context + horizon head), all 1,200 stations,
fold-local scaling and thresholds (training windows only), explicit availability masks (missing ≠ zero), magnitude channel tested
(R2 vs R2N), clean and corrupted inputs. Representations: R0 raw 96 (control), R0L raw 672 (lookback control), R1 TimesNet-style
period folding (672), R2 GASF/GADF (+ magnitude), R2N (no magnitude, diagnostic), R3 recurrence plot, R4 MTF, R5 Ricker CWT
scalogram, R6 SAX, R7 Chronos-style mean-scaled uniform tokens, R8 WaveToken-style Haar-coefficient tokens, R9 hybrid only if
justified. Images are built on GPU from 32-point masked PAA windows (no large images).
- Screening: all on the F4 inner holdout, both flow tasks, 2 epochs; NLL relative to the matched control (R1 → R0L, others → R0).
  Promote ≤ 3 with the lowest mean relative NLL, none worse than +2 %; R2N never promoted; R9 = control + best only if best ≤ 0.
- Principal: R0, R0L, promoted (+R9) on F1–F4 × 2 flow tasks, clean + `station_missing20_3h` + `network_gap_1h` (simulated).
  Lookback effect (R0L vs R0) is reported separately from representation effects (vs matched control).
- Incremental (C5R-INC): best promoted vs its control as branches on the frozen RASP-Net core (F1–F4).
- Decision: a representation is supported if beneficial for ≥ 1 flow task and harmful for none; incremental support requires a
  beneficial and no harmful incremental result.

References (verified 2026-12-27) — our encoders are **simplified adaptations**, not reimplementations:
Wang & Oates, *Imaging Time-Series to Improve Classification and Imputation*, IJCAI 2015 (GASF/GADF, MTF);
Wu et al., *TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis*, ICLR 2023 (period folding; we use the fixed
daily period, no FFT period selection, no inception block); Lin, Keogh, Lonardi & Chiu, *A Symbolic Representation of Time Series*,
DMKD workshop 2003 (SAX); Ansari et al., *Chronos: Learning the Language of Time Series*, TMLR 2024 (mean scaling + uniform
quantisation; no pretrained language model); Masserano et al., *Enhancing Foundation Models for Time Series Forecasting via
Wavelet-based Tokenization*, ICML 2025 (WaveToken; we use Haar coefficients with fold-local quantile bins, no pretraining);
Eckmann, Kamphorst & Ruelle, *Recurrence Plots of Dynamical Systems*, Europhys. Lett. 1987, and Torrence & Compo, *A Practical
Guide to Wavelet Analysis*, BAMS 1998 (standard references; not re-checked online in this session).

## C6 — confirmation and optimisation (portfolio fixed here)
- **C6-D** (first): robustness of the C5 A1/A2/A3 checkpoints under network_gap_1h, contiguous_gap_6h, station_missing20_3h,
  clustered_missing_3h (geo communities), stale_status_2h (+ clean), all folds/tasks; simulated scenarios labelled as such.
- **C6-B**: status diagnosis from stored OOF (transition/unchanged cells, per-class P/R, calibration, flow-information probe). Train
  A3T (persistence-aware transition anchor, causal daily-prefix counts) only if B02 > A3 on all **and** unchanged cells at ≥ 2
  horizons; else `skipped_design`.
- **C6-C**: A3S shared departures/arrivals model (fixed 0.5/0.5 loss weights), gradient cosine logged; 4 jobs.
- **C6-A**: A3+ joint retraining of RASP-Net with the C5G-beneficial graph or, failing that, the C5R-INC representation; else
  `skipped_design`.
- **C6-E**: A3 seed 1 (flows, 8 jobs) only if the complete set fits.
- Acceptance vs C5 RASP-Net (C3 protocol, F1–F4): flows ≥ 4 of 8 task-horizon comparisons beneficial and none harmful; status ≥ 2
  of 4; runtime ≤ 2× A3.

## C7 — official validation and final test
- Freeze (development runner): contenders A1, A2, A3 + accepted C6 candidates (cap 6), comparators B02, B05, B09, BLEND
  (0.5 B05 + 0.5 B09), F4-fold checkpoints (train [0, 26208)) with SHA-256 → `c7/freeze_manifest.json`.
- Validation (once): all frozen models on [29184, 35040). Selection per task — flows: min mean over horizons of
  (MAE/MAE_B05 + RMSE/RMSE_B05)/2; status: max mean macro-F1; ties < 0.25 % → lower C5 training time. Confirmation vs comparators
  with the C2 rule on validation days.
- **Refit strategy (deviation to decide):** primary test arm = the same frozen F4-fold checkpoints for every model (equal training
  window, no post-selection training). Secondary, budget-gated arm = selected principal architecture refit on [0, 35040) for the F4
  selected epoch count. The C2-registered recommendation was "final frozen retraining on train+validation"; making it secondary is a
  deviation that Amine/ChatGPT must accept or reverse before execution.
- Selection manifest + SHA-256 → STOP. Final test only with `APPROVED_FINAL_TEST = True` and `FROZEN_MANIFEST_SHA256` equal to that
  hash (checkpoint hashes re-verified). Metrics: MAE, RMSE, WAPE, station-macro NMAE, Poisson deviance, macro-F1, per-class P/R,
  balanced accuracy, log loss, Brier, calibration (ECE), AP empty/full, transition and reported-disruption subgroups. Evaluated once.

## Inventory and job counts (maxima)
| stage | units |
|---|---|
| C5G | 12 core caches; flows per fold-task 16 (core, 8 G2, G3, 5 G1, corruption) × 8 = 128; status 7 × 4 = 28 |
| C5R | 22 screening; principal 16–48 (R0, R0L, ≤ 3 promoted, R9); incremental ≤ 16 |
| C6 | 36 robustness; 1 diagnosis; A3S 4 (8 evaluations); A3T ≤ 4; A3+ ≤ 8; A3 seed 1 ≤ 8 |
| C7 | validation ≤ 6 contenders × tasks + 11 comparator evaluations; ≤ 3 refits; test = same + secondary + descriptive |

## Limitations (declared in advance)
Reduced capacity, short epoch caps and one seed; frozen-core branches test incremental spatial information, not jointly trained
graph models; status representations not studied; corruption scenarios simulated; official validation used once for selection.

## Review-mandated corrections (package 2, 2026-12-27; objectives unchanged)
Per `evidence/UM-FINAL-independent-review.md` (details and tests: `evidence/UM-FINAL-corrections.md`). These replace the
corresponding lines above; they are implementation/integrity corrections, not new objectives.
- C5G: status graphs = self, geo, od, **random_deg**, random_dist, network. A graph is beneficial only if it beats self, **both
  matched random controls and network pooling**; a missing control comparison → inconclusive; equivalence only by the equivalence
  criterion; no universal claim about spatial dependence. Mandatory group = the complete four-fold matched set; probes,
  interventions, adaptive and corruption are optional groups (declared only if they fit).
- C5R: screening on the **F1 inner holdout [16032, 17376)** (before every outer validation month), promotion frozen once
  written; F1–F4 comparisons of promoted representations are selection-conditioned / exploratory.
- C7: two frozen decisions per task — research arm (best custom) and operational arm (best of custom + B02/B05/B09/BLEND),
  both in the primary test on matched F4 checkpoints; baseline wins reported. The refit (accepted as secondary by the review) is
  a predeclared unequal-data deployment experiment, never chosen from test. A C7 plan reserving validation + primary test is
  hashed before any official access; every test arm is gated separately.
- Budget: declared schedule written once in preflight (complete groups only, priority order); measured-balance reconciliation
  (campaign total ≤ 28 CU); in-loop guards; 7.39 CU reserve never spent.
