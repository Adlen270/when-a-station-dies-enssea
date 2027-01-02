# UM-FINAL — implementation evidence (prepared 2026-12-27; NOT executed)

Experiment IDs: UM-C5G, UM-C5R, UM-C6, UM-C7 (one integrated campaign). Owner of the implementation: Claude. Independent review:
ChatGPT. Decisions: Amine. Pre-registration: `tasks/UM-FINAL.md`. Run configuration: `experiments/UM-FINAL/run_config.md`.

## Status
- Implemented in `src/campaign/` (13 modules: config, ledger, artifacts, inputs, core, stats, probes, reps, c6, analysis, runner,
  official, report, master). No earlier code or result was modified. The frozen hashes were asserted at build time:
  C3 `28ed78a8cd35b7d2`, C4 `36ce623c685b2b22`, C4.5 `9f88be5886900412`, C4.6 `ed4ca33f5b8cd7a5`, C4.7 `fb0604a0d6c0ef84`,
  C5 `6316f82526e35134`. C3B (`61b29299a4ca0988`) is registered but not re-asserted, because its code is not imported by the campaign.
- Campaign code hash `21d2e5a40d011766`. Package `outputs/UM-FINAL_upload/UM-FINAL_package.zip` (UM-FINAL-package-1, 140 files,
  6.05 MB), SHA-256 `cc9ed5bf704414e9cdd295e7555f184831d3562d68ee0734608c94b27e32bec8`. Notebook `UM-FINAL_Master_Research.ipynb`
  SHA-256 `af430339f43f180b277edabb8e00767d76115889936cae5e64b5532ef3a06447`.
- **No GPU job, no Colab runtime and no training on real data was launched.** Real-data computation was limited to inputs and
  features for development rows of the 16-station subset (F1 and F4 boundaries). **Official validation and test rows were never
  loaded or evaluated**: those code paths ran only on synthetic data.
- Environment: Windows 11, Python 3.12.6, torch 2.16.0+cpu, numpy 2.1.1, pandas 2.2.2; no Git repository (artifacts identified by
  hashes).

## Tests (`tests/test_campaign.py`, CPU)
11/11 passed in the working tree (544 s) and 11/11 from the clean extracted ZIP with the synthetic C3/C5 reference rebuilt from scratch (1,086 s).

| test | what it proves |
|---|---|
| station bank = C5 bank; corruption local | the station-level availability path equals the frozen C5 features for uniform masks; corrupted stations lose the last 12 local bins (q ≤ 4/16) and other stations are untouched |
| scenarios + stale view | every robustness scenario mask is exact; clustered missingness removes whole communities; the stale status view lags 8 steps and leaves flows untouched |
| core forward = model; reproduce stored OOF | the cached frozen RASP-Net core equals `model(b)` (≤ 1e-5) and reproduces the stored C5 OOF |
| transition anchor causal | changing rows ≥ 1100 leaves the A3T anchor at origin 1000 bit-identical; probabilities are normalised |
| branch/probe/rep shapes + non-finite guard | all 11 representations and all branches give finite outputs of the right shapes; NaN predictions fail closed |
| ledger | setup charged to the first stage; stage cap; protected reserve; cumulative across sessions; a done unit is never overwritten |
| compare classes | beneficial / harmful / equivalent / inconclusive behave as pre-registered |
| **end to end** (`master.execute`) | preflight → unapproved campaign refused → campaign (C5G 156, C5R 86, C6 53 + 1 skipped_design, C7 3 units; 0 failed) → freeze → validation once → selection manifest → STOP; resume adds no units; final test refused without approval, with a wrong hash, and with a tampered checkpoint; approved final test; report-only rebuild; 7 figures |
| C6-A joint jobs | A3G-od and A3R-R2 run through the C3 protocol (key identity, OOF store, resume) |
| budget skips | under tiny caps every unit is `skipped_budget`; official validation is never started; C7 status `partial_budget_stop`; the partial report builds |
| real subset (16 stations) | station-level features are finite and equal to C5 at the F1 and F4 boundaries (development rows only) |

Defects found by these tests and fixed before packaging:
1. `ResidualBank` status guard lacked a station axis.
2. C7 refit used the hard-coded 35040 boundary instead of the runner's periods.
3. Duplicate key in the validation record.
4. The official-validation budget refusal was raised instead of being recorded.
5. Wrong imports for `is_oom` / `BudgetStop`.

Found by review rather than by test:
- `Branch` graph indices were not buffers, so they would not move to the GPU.
- The refit and validation gates did not reserve the final-test cost.

Synthetic folds were widened to 96-step validation windows, because the frozen C3 contract checks need more than 50 steps.

## CUDA (honest limitations)
Local tests run on CPU only. CUDA-specific behaviour is covered only by design and by the mandatory preflight:
- C3 contract checks with CPU/GPU parity.
- C5 checks with CPU/GPU parity.
- Campaign checks: every representation encoder and the geo / random_dist / network / adaptive branches compared on CPU and GPU
  in fp32 with TF32 disabled (relative ≤ 1e-3); core identity; feature equality; end-of-period masking.
- Short real-loss CUDA profiling of each unit type on F4 with all 1,200 stations.
Any failure stops before campaign units. AMP (fp16) is used in representation training (with GradScaler) and in prediction;
branches and probes train in fp32 on cached fp16 representations.

## Cost estimates (planning only; replaced by the L4 preflight measurements)
Based on C5 L4 timings (A3 ≈ 83 s/epoch and ≈ 700 s/job at F4; A1/A2 ≈ 1,200 s/job). Planning ranges, before the margin: C5G
1.5–1.9 h (cap 2.20 h), C5R ≈ 1.3 h (cap 2.20 h), C6 3.0–3.5 h (cap 3.66 h; robustness inference + A3S/A3T are the largest
items, so conditional jobs are the most likely `skipped_budget`), C7 ≈ 0.3 h validation + ≈ 0.3 h test (cap 2.20 h). The
secondary refit (≈ 3 × 4 epochs over 35,040 origins) probably does **not** fit once the test is reserved, so it would be recorded
as skipped_budget. The preflight writes `schedule.csv` / `schedule_summary.csv` (×1.25) before any approval to run.

## Deviations / decisions requested
1. **C7 refit:** primary test arm = frozen F4-fold checkpoints for every model; the C2 "retrain on train+validation" becomes a
   secondary, budget-gated arm. Accept or reverse this.
2. **Multiplicity:** UM-FINAL uses Bonferroni within declared families (C5 used Holm across horizons). This is more conservative
   and fixed in advance.
3. C5R studies flow representations only; status uses the C6-B diagnosis instead.
4. C5G spatial branches are trained on the frozen C5 core, not jointly. Joint retraining (A3G) runs in C6-A only if C5G supports
   a graph.

## Next decision
ChatGPT's independent review of the package and pre-registration, then Amine's approval. The approved sequence would be: preflight on
the L4 (review the measured schedule) → campaign → review the selection → final test (separate approval).

## Superseded by package 2 (2026-12-27)
The independent review required corrections; see `evidence/UM-FINAL-corrections.md`. Package 2: ZIP `8518b604169a042bc8a25de5433f0771e87c59bd8b6f3b8899b6c49a59f9915d`, notebook `d7f73a27100f4f4b9e1d6af96b6fc709d8541d80d34c41e6bcc514c872631362`, campaign code `3e6ea48b5c472bea`.
