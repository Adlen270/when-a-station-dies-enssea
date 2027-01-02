# UM-FINAL package 2: corrections of the independent review (2026-12-27)

Source: `evidence/UM-FINAL-independent-review.md` (ChatGPT, package 1: changes required). Scope: implementation and protocol-
integrity fixes only. The registered objectives (C5G graph necessity, C5R temporal representations, C6 confirmation and robustness,
C7 official validation then final test) and the four-fold protocol are unchanged, as are the 28 CU campaign budget (C5G 6, C5R 6,
C6 10, C7 6) and the 7.39 CU protected reserve. Frozen code C3/C3B/C4/C4.5/C4.6/C4.7/C5 was not modified (the builder asserts the
hashes). No GPU was used. No earlier result, checkpoint or dataset was touched. No real official-validation or test rows were read
locally.

## Corrections (review item → change)

1. **C7 candidate crash / bound state.** Development fit cutoffs are now immutable (`dev_folds`, `fold_end`). Graphs and
   representation thresholds are saved as `state/graphs_E<cutoff>_<task>.npz` and `state/thresholds_E<cutoff>.npz`, bound to the
   checkpoints trained with them, and listed with their SHA-256 in the freeze manifest (`entries[].state`, `fit_end`). The sealed
   runner only loads them: it never refits them and STOPs if they are missing. Tested: accepted A3G-geo and A3R-R0 candidates
   go through freeze, sealed validation and selection.
2. **Resume and integrity.**
   - Every stored official evaluation records an evaluation key (freeze/selection hash, model, task, period rows, refit flag,
     checkpoint and state hashes; BLEND also records its parts' keys) plus the hashes of `metrics.csv`, `eval_extras.npz` and
     `pred.npz`. On resume these are verified. A mismatch STOPs; nothing is silently recomputed or reused.
   - BLEND is restored on resume.
   - All checkpoint and bound-state hashes (entries, comparators and descriptive entries) are verified before validation and
     before the test.
   - An existing selection manifest is authoritative: no refit, no report rewrite, and its `.sha256` is checked.
   - Both test approval gates and all hash checks now run before any full-period data is constructed.
   - The validation phase STOPs if `c7/test` exists.
3. **Budget and storage.**
   - A declared schedule is written once (`preflight/declared_schedule.json` + `.sha256`). Each stage lists its registered
     groups in priority order. A group is included only if its complete pending cost fits the stage cap. Mandatory groups must
     fit, or the stage does not start. Excluded groups are recorded as `not_declared` and are never started later. The preflight
     report shows the reduced schedule.
   - C7 writes `c7/c7_plan.json` (hashed into the selection manifest) before any official-period access. It reserves validation
     plus the primary test and declares the optional arms (descriptive test, secondary refit) only if they fit.
   - Every test arm is gated separately.
   - The ledger reconciles the measured balance: campaign spend = 35.39 − `UNITS_BEFORE` + this session, capped at 28 CU.
   - An in-loop guard ticks the ledger every epoch in all training loops (C3-protocol jobs, branches, representations, shared
     model, refit) and stops at the stage cap, the reserve or the campaign total. Per-epoch checkpoints remain.
   - A per-unit Drive space gate (`skipped_storage`) and an estimated artifact size appear in the preflight. Nothing is ever
     deleted automatically.
   - The redundant C5G/C5R `predictions.npz` files are dropped; paired sufficient statistics, the checkpoint and the manifest
     suffice.
4. **Graph claim.** Status graphs now include `random_deg`. A graph-specific benefit requires beating self, `random_deg`,
   `random_dist` and network pooling. A missing control comparison gives inconclusive. Equivalence is only by the equivalence
   criterion. Decisions carry a scope note ("frozen RASP-Net core + residual branch, this network and period; not a universal
   claim"). The complete four-fold matched set is the mandatory C5G group; probes, interventions, adaptive graphs and corruption
   are optional groups.
5. **Representation promotion.** Screening uses the F1 inner holdout [16032, 17376), which ends before every outer validation
   month. The promotion decision is frozen once written. F1–F4 comparisons of promoted representations are labelled
   selection-conditioned / exploratory.
6. **Selection.** There are two frozen decisions per task.
   - **Research arm:** the best custom architecture.
   - **Operational arm:** the best of the custom contenders and the B02, B05, B09 and BLEND baselines (BLEND for flows only).
     Ties go to the simpler baseline.
   - Both arms are evaluated in the primary test with matched F4 checkpoints, at training window [0, 26208). A baseline win is
     reported explicitly (`baseline_wins`).
   - The refit is a predeclared, secondary, unequal-data deployment experiment. It is never the primary comparison and never
     chosen from test.
7. **Artifact discovery.** The verified `MyDrive/UM-C1-001/<dir>` is searched first. A C3 or C5 root is accepted only with a
   complete inventory: manifest, all targets and B09 checkpoints for C3; all A1/A2/A3 checkpoints for C5. All candidate roots
   are reported. Stored C5 job keys must equal the frozen configuration/data/split keys (`preflight/c5_key_identity.csv`) before
   any training.

## Tests (targeted, synthetic, CPU; Python 3.12.6, torch 2.16.0+cpu)

New tests in `tests/test_campaign_corrections.py`: **8/8 passed** (79 s).
- C7 with accepted A3G-geo and A3R-R0 candidates: bound state (`fit_end` 2016 in the synthetic folds), sealed evaluation, and
  the research and operational arms (BLEND included).
- The selection manifest is authoritative on resume: the report, manifest and refit checkpoints are byte-identical.
- Interrupted validation: the deleted BLEND is resumed, verified evaluations are not recomputed, and a tampered `pred.npz`
  STOPs.
- A tampered checkpoint or a tampered bound graph state STOPs before validation.
- Both test gates fire before any data is loaded (bogus cache path), and a tampered descriptive checkpoint STOPs before the test.
- Each test arm is gated: the descriptive arm is recorded as `skipped_budget` and the primary arm still runs.
- C5R screening trains on [0, F1 − 1344) with the holdout ending at F1's training end.
- Status graphs include `random_deg`. The graph rule: beating the randoms but not network gives no claim; beating all gives a
  claim; a missing `random_deg` fold gives no claim and lists it under `missing_controls`.

Existing `tests/test_campaign.py`: **11/11 passed** (in separate runs because of low local RAM).
- One run passed the first 7 tests. The end-to-end test then failed because a 1.3 MB CPU allocation failed: 2.0 GB of RAM
  was free, and the failure is environmental (recorded in `failed.json`).
- On rerun, the end-to-end and budget-skip tests passed (433 s), and the real-subset boundary and C6-A joint-job tests passed
  (28 s).
- Test-side changes: the expected tamper message is now "hash mismatch"; the ledger test also checks the measured-balance
  reconciliation; the synthetic settings set `require_balance=False`. In production, campaign and final-test modes STOP without
  `UNITS_BEFORE`.

No real official-validation or test rows were read.

## Residual limitations (not changed; stated honestly)
- One training seed (seed variability is not established); reduced capacity and 4-epoch caps.
- The cost estimates come from the L4 preflight profile. The declared schedule is only as good as that profile, which is why the
  in-loop guards exist.
- The C6 component choice (graph vs representation) is made after C5G/C5R. Its four-fold set is planned at the A3G-geo cost and
  gated again with the real component.

## Correction 1 after the L4 preflight (2026-12-27; per `evidence/UM-FINAL-preflight-review.md`)
One notebook cell, `notebooks/UM-FINAL_correction_1_cell.py` (SHA-256 `93ee7c894bc5c79132fd4c8ccfa0f6301c273355a2c2c05bfa8d4f55f6962bda`), run in the existing runtime with no package
re-upload.
- **Guards:** it refuses to run if any campaign unit, job or `c7/` exists. It copies `preflight/`, `profile/`, `config/` and
  the ledger to `corrections/<tag>/original/`. It saves its own source and SHA256SUMS.
- **Ledger:** it reconciles the ledger with the measured balance (`UNITS_NOW`, required). The unledgered preflight runtime is
  charged to C5G, as preflight setup already is.
- **Warm re-profile:** each matched graph kind is timed for flows and status (the status kinds include random_deg). One warm-up
  epoch is discarded, then 3 synchronised epochs of 24 steps run. It also re-times the geo probe and the core cache. It records
  peak memory, finite loss and GPU residency of the graph buffers. Rate = max over repeats and tasks. The old cold profile is
  kept as `profile/campaign_profile.v1_cold_preflight.json`.
- **Prospective allocation (28 CU, reserve 7.39 CU):**
  - Minimum CU per stage: C5G complete four-fold matched set; C5R screening + R0/R0L + one promoted alternative at
    worst-case cost; C6 robustness + diagnosis; C7 validation + primary test. Each stage's minimum includes its spent time, report
    reserve and setup allowance.
  - The reviewer's proposal (C5G 4 / C5R 9 / C6 9 / C7 6) is used if it covers these minimums. Otherwise the minimums are used,
    and optional groups are added in priority order.
  - If the minimums do not fit 28 CU, nothing is re-declared and the options are reported.
- **Re-declaration:** the old declared schedule is kept as `*.v1`. Outputs: `preflight/PREFLIGHT_CORRECTION_1.md` and
  `config/stage_cu_amendment.json`.
- **Local check:** a single CPU smoke run on synthetic data with CUDA calls stubbed passed. No real data was used locally.

**Independent review follow-up:** because the owner disconnected after the preflight, the original cell's restart path would reference `settings` before the notebook's third cell defines it. ChatGPT added construction of the restart settings from the notebook's first two cells, an elapsed-time guard, and an explicit stop for missing required profiling graphs. The amended `notebooks/UM-FINAL_correction_1_cell.py` SHA-256 is `b09b6496825b4831e18c00679d6f07b3d7301614277db8692156ab79965f07e6`; Python AST syntax verified. No new L4 execution or full local test was done. Use the amended local file, not the previously pasted version.
