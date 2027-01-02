# Decisions

## 2026-12-24

- User: use 1,200 stations and Colab Pro+, with no existing GitHub repository.
- Project scope follows the supplied When a Station Dies notes, with three tasks and four horizons. Prioritize the central reliability/outage question plus the mandatory professor deliverables.
- Initialize the project locally. Keep large data and checkpoints outside source control; package/version them separately. GitHub publication and final deployment remain pending.
- Verify the existing dataset independently before model fitting. No specific architecture is accepted yet.
- UM-D0-001 passed 31/31 internal package checks, with 41 payload hash/size matches. Advance to preprocessing provenance and forecast-loader review. The 112 invalid flow time bins must be honored. No raw replay or training-only OD provenance claim follows from this audit.
- Local `git init -b main` failed because creation of `.git` was denied in this workspace. Retain the portable local project until Git setup is available.
- Adopt the user-approved Research Lab V2.5.2 lightweight manual collaboration workflow. Claude owns the C0 provenance audit, ChatGPT independently reviews it and owns the evaluation contract. Use project-specific forecasting evaluation rather than applying unsupported generic engines. Preserve the professor's required deliverables as final acceptance criteria.
- Amine authorizes a maximum project GPU budget of 100 Colab compute units and L4 GPUs only. The starting balance is reported by Amine; obtain actual `colab usage` readings before and after each training batch. Do not buy additional units, switch accelerators, or assume a fixed hourly rate. Use local CPU for data checks, analysis and appropriate baselines. Preserve compute for final confirmation and ablations.
- Amine requests high-quality graphs for the teacher and concise Colab notebooks. Generate decision-relevant visualizations with real evidence, reusable plotting scripts, units and readable labels. Keep notebooks focused on execution and graphics; avoid verbose comments, unnecessary prints and progress chatter. Preserve required scientific methodology in the report and repository.

## 2026-12-24 — UM-C0-002 proposals (pending ChatGPT review and Amine approval; nothing applied)

- D1: add a retrospective station-day service mask (P1: zero trips and no operational fresh status that day) to flow targets in the UM-C0-003 contract; report masked and unmasked metrics.
- D2: optionally build a distinct derived status version joining on native `nuid` for the 4 re-identified stations (430, 438, 836, 1020); never overwrite package v1.0. Otherwise keep those cells masked.
- D3: document the station selection as the reverse-engineered rule (`src/audit/selection_check.py`) and state that it is not the original script.
- D4: exclude weather from the baseline contract; weather variants are reported as a retrospective-weather proxy sensitivity.
- D5: freeze the 24 h label freshness threshold (12 h as a train/validation sensitivity only); report status metrics with and without network feed gaps and the 2 status-decoupled stations (195, 1118). Closure flags, observation age and validated outage records stay separate; stale closure flags are not outage labels.

## 2026-12-24 — UM-C0-003 decisions requested (pending ChatGPT review and Amine approval)

- C1: adopt the UM-C0-003 contract as frozen: future-bin primary flow target; full population primary; MAE+RMSE co-primary (flows); macro-F1 (status); paired day-block bootstrap with >= 1% minimum difference.
- C2: the primary disruption population is input-visible (reported closed at origin and its neighbours); validated outage tiers are outcome-conditioned sensitivity only.
- C3: D2 nuid re-join remains deferred; run a sensitivity analysis on the 4 re-identified stations at C1.
- C4: approve C0 exit and one L4 profiling pilot (budget proposal below 2 compute units) before any GPU training.

## 2026-12-24 - ChatGPT independent C0-003 review

- Independently verified the review ZIP SHA-256 (matches handoff), all 15 post-review recorded hashes (0 mismatches), and reran `.venv/Scripts/python.exe -m pytest tests -q`: 17 passed. Reviewed the contract report, loader, cache construction, evaluator and uncertainty implementation. No raw-data replay or full GPU parity test was performed.
- Scientific C0 exit: approved conditionally by ChatGPT, subject to Amine's execution approval. Adopt the future-bin flow / future-instant status definitions, full-network primary flow population, input-visible reported-closure disruption populations (validated tiers exploratory), and provisional 24 h status freshness. Keep D2 deferred.
- Before C3 fitting: harden split isolation in the GPU loader (masked cross-boundary flow labels currently retain raw values; sanitize invalid targets and test invariance to validation/test perturbations); enforce complete, identical origin/target coverage and finite predictions; implement paired RMSE and macro-F1 comparisons (current paired function covers MAE only), transition stratum and event-level uncertainty. C2 must fit preprocessing/OD/feature statistics per training fold, and assess block-length and repeated-selection sensitivity. Test population counts have already been seen, but outcome scores must remain locked.
- Revised user-directed roadmap supersedes the older C1 baseline sequence: C1 = deep model-independent investigation (training data only), C2 = validation design and freeze, C3 = baseline portfolio, C4 = model-dependent diagnostics, C5 = architecture discovery, C6 = final confirmation, C7 = application/report. From C1 onward execute on Colab L4 (CPU-only operations within that runtime), 100 CU total. One setup/profiling pilot <=2 CU conditional on Amine approval; prioritize GPU cache/window parity, transfer and throughput, no scientific model fitting or selection before C2 is frozen. Defer real-data model training profile to C3; synthetic timing only is acceptable in C1. Record before/after CU, stop the runtime, and reserve remaining funds for C3-C6.

## 2026-12-24 — C0 exit and revised roadmap (Amine; ChatGPT review of UM-C0-003)

- ChatGPT verified 15 UM-C0-003 artifact hashes and reran the tests (17/17). C0 exit approved under the reviewed conditions above (contract frozen; input-visible disruption primary; D2 deferred to sensitivity; L4 pilot capped at 2 compute units).
- Roadmap replaced: C1 deep model-independent investigation; C2 advanced validation strategy; C3 baseline portfolio; C4 model-dependent investigation; C5 architecture discovery; C6 scientific confirmation; C7 application and report. Earlier C1–C3 labels in this file refer to the old roadmap.
- From C1 all experiments run on Colab with NVIDIA L4, including model-independent investigations. The test split stays excluded from exploratory analysis.

## 2026-12-24 — UM-C1 batch brief (Amine)

- Full C1 campaign (A temporal, B spatial, C multi-task, D regime, E disruption, F representation, G predictability, synthesis) authorised with <= 10 additional compute units / ~3.5 h L4, browser notebook only (no Colab CLI or MCP bridge), reuse of `MyDrive/UM-C1-001/` data, GPU gate on `torch.cuda.get_device_name(0)`.
- Implementation choices (Claude): discovery/confirmation split at step 19488; out-of-block knees; same-block reference for inventory analyses; factor-adjusted coupling; tightened H-B2/H-B5/H-D3 rules — all fixed before any full-data run and recorded in `tasks/UM-C1.md` / `evidence/UM-C1.md`.

## 2026-12-24 - UM-C1 execution and preliminary ChatGPT review

- Drive run log/dashboard confirm all seven investigations done on L4 in 4.4 min (excluding setup); 33 findings, 17 candidate / 4 inconclusive / 12 rejected. Actual CU consumption not recorded. Full archive retained in Drive; readable evidence saved in `results/UM-C1/drive_snapshot/` and code frozen in `outputs/UM-C1_code_ca2a2e50b8aa98b4.zip`. Detailed review: `evidence/UM-C1-review.md`.
- Provisionally accept C1 as an exploratory campaign. No architecture is selected. Prioritize seasonal/multi-resolution inputs, inventory-aware flows and status duration, geographic/OD comparisons and factorized reliability. Do not infer closure causality, irreducible noise or positive multi-task transfer. C2 validation design next; final archive inspection, actual CU reporting and fold-local graph provenance remain outstanding.

## 2026-12-24 — UM-C2 brief (Amine) and implementation choices (Claude, proposed)

- Brief: rigorous leakage-resistant, selection-bias-aware validation + registered MTL/GRAPH/REGIME programs; <= 3 units for C2; no training; stop after C2 for ChatGPT review and Amine's approval.
- OD provenance: option 1 (fold-local OD rebuilt from raw trips, both trip ends inside the fold training window); local CPU preprocessing from the read-only raw archives (raw trips are not in Drive), exact reproduction of the processed training OD.
- Proposed (pending approval): folds F1-F4; confirmation cap 6 contenders; inner 14-day early-stopping hold-out; promotion rule incl. >= 3/4 fold sign consistency and Holm within families; block length from the UM-C2-D rule; per-station flow-availability channel as a contract extension; final-test training window to be decided.

## 2026-12-24 - UM-C2 independent review (ChatGPT)

- Full Drive archive retrieved and ZIP CRC verified (48 entries, eleven figures in PNG/PDF); saved in `results/UM-C2/UM-C2_review.zip` and extracted under `results/UM-C2/archive/`. Execution package frozen in `outputs/UM-C2_code_4a3a27847ebfa22e.zip`. Details and hashes: `evidence/UM-C2-review.md`.
- Scientific A/B/D/E completed; leakage 31/31, no critical failures. P failed CUDA OOM; actual compute consumption unknown. No model training. Recommend conditional C2 acceptance: seven-day flow and three-day status uncertainty blocks, six-contender confirmation cap, 14-day inner early stop with inner-local preprocessing/OD, availability-channel extension with tests, final frozen retraining on train+validation. C1 exposure and station-selection limitations remain.
- Pending Amine approval: fix P with safe microbatch profiling, preserve full populations, report measured costs and remaining units. No repeat of completed checks; no full C3 before approved contract and profiling.

## 2026-12-24 - UM-C2-P corrected GPU run reviewed (ChatGPT)

- Retrieved corrected 57-entry ZIP, verified CRC and all 23 A/B/D/E entries unchanged, plus four status records. Saved as `results/UM-C2/UM-C2_review_corrected.zip`; prior failed archive retained. Detailed review in `evidence/UM-C2-P-review.md`.
- L4 1,200 stations, 36/36 successful profiling rows, zero OOM/errors, seven configs, 23.1 s. All five C2 checks now completed. Typical projected C3–C6 46.28 GPU-hours (8 epochs full origins); longer scenario 86.61 h, 1/8 origin screening scenario 5.96 h. No measured CU rate or remaining balance supplied.
- Accept profiling feasibility only, not model performance or cost guarantee. Do not automatically adopt subsampling; keep all stations and full evaluation populations. Matched comparison effective batch 16; mb32 exploratory patch rows have effective batch 32 and are not selected. Require actual real-loss one-epoch timing and contract gates before launching the full C3 portfolio.

## 2026-12-24 - UM-C3 implementation (Claude; proposals, not decisions)

- Brief (Amine): implement B01-B12 with the frozen losses/metrics and the C2 validation strategy, local tests first, real-loss L4 profiling before the portfolio, resumable saving to MyDrive/UM-C3, one notebook with pilot and full modes under an approved budget cap; stop after C3 for ChatGPT review. Follow-up instruction: do not launch full GPU training yet.
- Implemented and locally tested (no L4 run, no result): `src/baselines/`, `tests/test_baselines.py`, `outputs/UM-C3_upload/` (notebook + c3_package.zip + SHA256SUMS). Evidence `evidence/UM-C3.md`; config `experiments/UM-C3/run_config.md`.
- Proposed for approval: (1) flow-availability input channel as the C2 contract extension; (2) causal seasonal anchors instead of fitted profile features in B06/B07 (avoid in-sample target encoding); (3) B12N parameter-matched non-spatial control; (4) a-priori fixed hyperparameters (max 8 epochs, patience 2; XGBoost depth 8, lr 0.1, <= 1000 rounds; GLM ridge 1e-4 n); (5) float16 OOF storage; (6) budget gate on the pilot's upper-bound estimate. Pending Amine: run pilot, record CU balance/rate, approve BUDGET_GPU_HOURS and model order/subset.

## 2026-12-24 - UM-C3 independent review (ChatGPT): conditional approval; no full GPU training authorised

- Approved: B12N as the capacity-matched non-spatial control (report actual trainable parameters of B12 and B12N); causal seasonal features in B06/B07 subject to explicit timestamp / forecast-origin assertions; 8 epochs + patience 2 only as an initial screening budget (record best epoch, stop reason, curves and cap-while-improving; no automatic extension); flow-availability channel conditionally (verify strict causality and no exposure of future target availability).
- **B11 confound (recorded):** B11 is approved as a competitive baseline with its native seven-day window. Its comparison with B09/B10 confounds window length (7 days vs 24 h) with the patch/multi-resolution encoder, so a B11-vs-B09 difference cannot be attributed to patching. A controlled factorial (window length x patching) is reserved for C5.
- Float16 OOF storage not accepted pending an audit (MAE, RMSE, probabilities, log loss, residual correlations, paired comparisons, rankings, storage vs compressed float32). Implementation response: predictions stored in compressed float32; float16 audited in the pilot and in every report.
- Additional requirements implemented in `c3_package` UM-C3-package-2: float32 rate/loss under AMP (asserted); NaN/Inf/invalid-rate/probability guards (fail closed in the evaluation population, warnings otherwise); effective sample counts per model/task/horizon/fold; L4 micro-batch accumulation check; XGBoost CUDA verification and full-scale memory; bootstrap block counts and limitations; the synthetic i.i.d. rehearsal is not evidence of error-rate control. C2 contract, losses and metrics unchanged.
- Still not authorised: full C3 training, C4, C5. Next: Amine runs the updated pilot; ChatGPT reviews `pilot/PILOT_REPORT.md`.

## 2026-12-25 - UM-C3B implementation (Claude; implementation choices, not scientific decisions)

- Brief (Amine): implement B13 STGCN, B14 Graph WaveNet and B15 AGCRN for diagnostic screening. Batch cap 20 CU (balance 75.49), profiling ≤ 30 min / 1.5 CU, no diagnostic training before approval.
- **New module `src/stgnn/`**, not `src/baselines/`: the C3 code hash, and with it the keys of every completed C3 job, stays at 28ed78a8cd35b7d2. The package builder and a test assert this.
- **Reuse of C3 code without modification:** data views, targets, losses, accumulation, autotune, epoch-checkpointed training and resume, prediction, evaluation, OOF storage, boundary and contract checks.
- **Architecture deviations:** recorded per model in `src/stgnn/config.py` and `experiments/UM-C3B/architectures.json`. Main ones:
  - 96-step window and the C3 head for comparability with B09;
  - no dropout; LayerNorm instead of BatchNorm in Graph WaveNet (both preserve micro-batch equivalence);
  - one fixed transition support, because the C0 distance graph is symmetric;
  - Graph WaveNet's unused last-layer graph-convolution branch removed (identical outputs);
  - AGCRN with one layer and hidden size 32.
- **Optimisations:** all exact. Fixed supports are precomputed. Dense or exact-sparse propagation is chosen by profiling. The adaptive adjacency and AGCRN node weights are generated once per forward pass. AGCRN's S·x is computed for all steps in one product. Nothing trainable is cached across optimizer updates.
- **No top-k adaptive sparsification.** If it is needed, it becomes a separately registered variant.
- **Pending (Amine):** after the C3 session ends, run MODE="profile" once on the L4 and review `profile/PROFILING_REPORT.md`, then approve the schedule. Diagnostic training is not authorised yet.

## UM-C4 (2026-12-26, Claude implementation; pending Amine / ChatGPT)

- C4 implemented as `src/diagnostics/` without touching C3 (28ed78a8cd35b7d2) or C3B (61b29299a4ca0988) code; C3 refit models and C3B
  no-refit models are never compared directly (C3B only vs B09NR).
- Budget: <= 7 CU at 2.73 CU/h, cross-session ledger, 12 min reserve; existing-prediction analyses first, frozen-checkpoint
  interventions last (infer_stride 2, documented).
- AP in C4 uses the contract histogram AP (200 bins), as in the C3 evaluation accumulator (exact AP is quadratic).
- Graph findings are classified against degree/distance-matched random graphs, not only against own history.
- Pending (Amine): run `UM-C4_Residual_Intelligence.ipynb` MODE="default" on one L4 runtime; record balances. Pending (ChatGPT):
  review the actual register before any C5 design. C5 not started.
- 2026-12-26 (ChatGPT review, accepted with corrections):
  - **Retrospective evidence:** alternating-week corrections and regime gating are retrospective exploratory evidence, never
    confirmatory or architecture-selecting; their status is capped.
  - **Deployable gains** require strictly chronological training and evaluation in C5.
  - **Uncertainty** outside the registered C2 protocol is labelled exploratory.
  - **Budget gates** use the measured, calibrated preflight estimates.
  - Package e5620909…; C5 prohibited until the actual C4 results are reviewed.


## 2026-12-26 independent checkpoint

C3B completion confirmed from original archive; F1-only reduced design, max 3 epochs, seed 0, no refit; no promotion to confirmatory winner. C4 final review required before architecture selection. See results/UM-C3B/README.md.

## 2026-12-26 C4 completed

Execution accepted, findings exploratory. Recommended C5 sequence in results/UM-C4/INDEPENDENT_REVIEW.md, pending human approval. Graph-specific increment weak; full MTL negative in short pilot; prioritize chronological seasonal fusion and temporal features. No C5 or test launched.

## 2026-12-26 — UM-C4.5 implementation (Claude; pending ChatGPT review and Amine execution)
- **Scope:** UM-C4.5 implemented as `src/conditional/`, separate from C4. C3/C3B/C4 code untouched and asserted by hash.
- **Budget:** priority order B, C, A, D, E under a 3.5 CU hard gate with a 6 min reserve. Lower-priority
  investigations are skipped, never truncated, if estimates do not fit.
- **Stricter than the brief:**
  - A must beat the strongest constituent, the horizon-convex blend **and** the equal B05/B09 blend;
  - B must beat own-only **and** the best capacity-matched control (random graphs, network aggregate) and keep
    normal-operation non-inferiority.
- **Representation:** the (Q, p) share model is Q-weighted (binomial with Q trials); the unweighted share is kept only
  as a biased control.
- **Pilots:** E's structured configuration runs only if C supports (Q, p). The pilots are exploratory (2 seeds, 300
  steps), with no PCGrad.

## 2026-12-26 — UM-C4.5 package 2 (ChatGPT review corrections)
- **Review:** ChatGPT approved the C4.5 design subject to localized corrections; all are applied without redesign.
- **B decisions:**
  - all-controls acceptance;
  - gating evidence separated from spatial evidence;
  - every missing required comparison blocks acceptance.
- **Bootstrap:** calendar- and fold-preserving, with an informative-block minimum of 5.
- **Budget:** a stop inside an investigation keeps completed parts and labels the investigation `partial_budget_stop`.
  Completing it requires Amine's budget decision.
- **Unchanged:** budget cap 3.5 CU, priorities B, C, A, D, E, hypotheses, losses, metrics, folds and boundaries.


## 2026-12-26 — UM-C4.6 design decisions (Claude implementation; Amine owns approval)
- **A replaces the unaffordable C45-A:**
  - 100k-cell stratified earlier-fold samples, ≤ 100 Adam steps;
  - exact convex horizon blend; gates nested on it;
  - status adds B02 persistence (C4-G4);
  - no automatic scaling.
- **B tests matured residual propagation, not raw propagation** (C45-B already found no raw-propagation gain). It runs
  against own-residual memory, a network mean and degree- / distance-matched random graphs, with fold-local OD.
- **C measures only what C4 did not:** daily / weekly increments over recent history and their redundancy.
- **Consolidated matrix:**
  - deterministic decision update from prior (C1–C4.5) decisions;
  - exact finding-ID mapping;
  - inconclusive or not-run components keep their prior decision.
- **Unchanged:** budget cap 3.0 CU, priority A → B → C, metrics, masks, folds, boundaries; C3 / C3B / C4 / C4.5 code.


## UM-C4.7 — screening-reliability audit (2026-12-26, Claude implementation; owner and reviewer decisions pending)
- **Evidence and scope:** reuses existing per-fold evidence only. No training; no C0–C4.6 reruns; F1–F4 only. The
  conclusions are retrospective and not prospective guarantees.
- **Pre-registered criteria** (`src/screening_audit/config.py` `PREREG`):
  - preservation ≥ 0.80;
  - false promotion ≤ 0.20;
  - false rejection ≤ 0.25;
  - median / worst relative regret ≤ 1% / 3%;
  - ≥ 20 promoted, ≥ 5 clusters;
  - consistency across tasks, classes and leave-one-family-out;
  - S1 must not be worse than S2 by more than 0.05 on the common F3–F4 population.
- **Decision ladder:** S1 → S2 → full four-fold; sparse evidence → the conservative option.
- **Disclosed amendments** (after the first local run; all stricter):
  - baseline rankings are excluded from the decision population;
  - promoted-but-inconclusive counts as not preserved;
  - class consistency is added.
- **Proposed (pending review):** principal C5 comparisons and contribution ablations always use all four folds.
  Screening is adopted only if the L4 result and the ChatGPT review support it.

## 2026-12-26 — C5 proposal and factual correction (ChatGPT; pending Amine approval)
- C4-G4 text headline (and downstream C46 summary) contradicts its numeric Brier gains and C3 full metrics: B09 Brier improves versus B02 at every horizon. B09 macro-F1 beats B02 at 15 min but is lower at 30/60/180 min. Preserve original evidence and distinguish discrimination from calibration. See `tasks/UM-C5-architecture-proposal.md` section 1 for exact values and sources.
- Proposed three families: SeasonGRU, MS-ID Mixer and custom RASP-Net; graph extension and flow-sharing are controlled hypotheses, not mandatory architectural complexity. Direct count means/independent status primary; budget and exact width/config frozen after profile and before training outcomes. All main models and claimed ablations on F1–F4. No new scientific run or model selection has taken place.

- **Amine approval (2026-12-26):** all three architecture families, F1–F4, one seed (0) for the C5 principal comparison. This authorizes implementation and preparation of the L4 profiling notebook, not a confirmed full-training budget, optional graph/MTL runs, or protected validation/test access. Confirm exact resource envelope from L4 profile before full training.

- **UM-C5 implementation choices (2026-12-26, Claude; for review):**
  - Widths matched to about 60k parameters by count only, with a reduced setting of about 35k as the budget fallback (all folds and stations kept).
  - The causal profile uses hierarchical shrinkage (a_key 2, b_station 96) with a cutoff at min(origin, fit end).
  - OOF predictions are stored as float32.
  - Full training is blocked unless APPROVED_FULL=True and the profiled upper estimate × 1.25 fits the cap.
  - Comparisons require all four folds and identical evaluation cells.

## 2026-12-26 - C5 measured profile review (proposed, not approved)
- Both capacity profiles passed, but neither 8-epoch upper schedule fits 12 GPU-h. Recommend reduced 4-epoch cap (11.05 h + overhead, 36 jobs) pending user approval and actual balance. Preserve all folds, tasks, and stations. Document possible cap-limited convergence and do not extend based on outer fold performance.

- **UM-C5 full configuration (Amine, 2026-12-26, pending ChatGPT's final review):**
  - Reduced capacity, max 4 epochs, patience 2, all 36 jobs, 12 GPU-h total including setup and report.
  - The L4 profile is reused without reprofiling, because the cost-affecting code is unchanged (perf hash `84585afbeaf8bceb`).
  - Comparisons require verified C3 key identity and four folds.
  - The epoch cap is a disclosed limitation; there is no extension.

- **UM-FINAL package 2 (Claude, 2026-12-27; implements ChatGPT's blocking review):** objectives, four folds, 28 CU caps and 7.39 CU reserve unchanged. Refit accepted by the review as a secondary predeclared unequal-data deployment experiment; primary = matched F4 checkpoints. Selection now freezes a research arm (best custom) and an operational arm (custom + B02/B05/B09/BLEND). C5G graph-specific claim requires self + random_deg + random_dist + network; C5R screening on the F1 inner holdout. Details: `evidence/UM-FINAL-corrections.md`.
- **UM-FINAL design (Claude, 2026-12-27; package 1, reviewed: changes required):**
  - Single integrated campaign with stage caps C5G 6 / C5R 6 / C6 10 / C7 6 CU and a 7.39 CU protected reserve; no rollover, no automatic increase.
  - C5G: retrained matched branches on the frozen A3 core, with frozen-checkpoint interventions reported separately.
  - C5R: a standalone matched backbone for flows.
  - C6: portfolio fixed in advance, with triggered training only.
  - C7 primary test arm: frozen F4-fold checkpoints for every model. The C2 "retrain on train+validation" recommendation becomes a secondary budget-gated arm. **This is a deviation requiring Amine's decision.**

## 2026-12-27 - Supplementary development analysis closed

Retain the frozen A3 model; report the completed five POST experiments without reusing test outcomes for selection. Treat the q effect as conditional on simulated long network gaps; anchor and within-A3 seed joint comparisons inconclusive; graph equivalence only for the F1 matched STGCN design. No new GPU execution. Evidence and full local backups recorded in `results/UM-POST/README.md`.

## 2026-12-28 - Application rebuilt as a local explorer

Amine delegated the choice of design. The Streamlit app is replaced by a local page that compares expected and recorded movements at
every scale and starts from the stations that went silent. The replay, checkpoints and results are unchanged. Reasons, checks and limits:
`evidence/APP-REDESIGN-01.md`. The previous app is kept in `outputs/previous_streamlit_app_20261228.zip`.

In this repository the previous app is unpacked in `app/previous_versions/streamlit_map_2026-12-28/`, and the version published in commit
`559dc98` in `app/previous_versions/streamlit_2026-12-27/`.

## 2026-12-28 - Repository prepared for the defence

Amine asked for a repository that can be read directly on GitHub, without deleting or moving a file and without changing a scientific result.
New README, index of results, page of official scores and navigation guide; exact copies of the rewritten pages in `docs/archive/`. The current
application is included next to its two predecessors. Work stays on branch `docs/soutenance-enssea` until Amine reviews it. Checks:
`evidence/UM-DEFENCE-REPO-01.md`.
