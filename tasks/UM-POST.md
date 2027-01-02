# UM-POST — final supplementary experiments (post-test supplementary analysis)

Owner brief: 2026-12-27 (Amine). Implementation: Claude. Review: ChatGPT. **No GPU launch before ChatGPT's review and Amine's
explicit approval.** The C0–C7 campaign is closed; A3 RASP-Net remains the selected architecture; every result produced here is
labelled *post-test supplementary analysis* and reopens no selection.

## Experiments (execution order)

| ID | Experiment | Protocol | Control(s) | Folds |
|---|---|---|---|---|
| POST-01 | Reliability ablation: normal q vs forced q = 1 | frozen C5 A3 flow checkpoints, inference only; clean, `network_gap_1h`, `contiguous_gap_6h` (existing C6 scenarios); identical corrupted inputs, clean targets | same checkpoint, normal q | F1–F4, departures + arrivals |
| POST-02 | A3-direct (explicit profile anchor → learned intercept; seasonal features and station embedding kept) | C5 reduced, 4-epoch cap, patience 2, refit, seed 0 | C5 A3 seed 0; B09 seed 0 | F1–F4, departures |
| POST-03 | A3 seed 1 | identical C5 protocol | C5 A3 seed 0; B09 seed 0 | F1–F4, departures |
| POST-04 | B09 GRU seed 1 | original C3 protocol (8-epoch cap, patience 2, refit) | B09 seed 0; A3 seed 0 | F1, F4 (descriptive) |
| POST-05 | STGCN with diagonal self-only Chebyshev support (L~ = −I, K = 3, 1,247,940 parameters, NodeLayerNorm kept) | C3B diagnostic: 3-epoch cap, no refit | B13 geographic (matched); B09NR (matched); A3 (unmatched) | F1 (descriptive) |
| POST-06 (optional) | Geographic STGCN on F4 | as the C3B B13 run | A3, B09 (unmatched: refit); B09NR F4 (matched, if readable) | F4 (descriptive) |

CPU scripts, prepared and **not executed**: POST-07 (`experiments/UM-POST/post07_thresholds.py`: empty/full thresholds tuned on
official validation probabilities, frozen, then applied once to saved test probabilities in a separate approved step) and POST-08
(`experiments/UM-POST/post08_seasonal_profile.py`: trailing four-week same-local-slot profile with daylight-saving handling and
explicit fallback).

## Scientific protocol
- All 1,200 stations; development folds only (rows < 29184; F4 trains on [0, 26208), validates on [26208, 29184)); masked Poisson
  training loss, horizons 15/30/60/180 min and C0 evaluation populations unchanged.
- Report MAE, RMSE, Poisson deviance (and WAPE) per horizon and pooled, per-fold effects, fold-stratified calendar day-block
  bootstrap intervals (L = 7, B = 1000) and the frozen campaign classes (±1% margin; Bonferroni m = 1 pooled, m = 4 per horizon;
  POST-01 m = 6 pooled, 24 per horizon). Fewer than four folds → *descriptive (k/4 folds; not four-fold confirmation)*.
- POST-01: both arms from one input batch; targets/cells verified against the C3 targets; equality where q = 1 on clean inputs;
  the normal arm must reproduce the recorded C6 robustness metrics (relative ≤ 1e-3), otherwise POST-01 comparisons are withheld.
- POST-05 measures the benefit of explicit graph propagation in this STGCN configuration, not proof that capacity alone explains
  the STGCN F1 result (the diagonal support keeps every parameter tensor, but the three Chebyshev blocks then act as one
  per-station channel mixing W0 − W1 + W2).
- Preserve negative, equivalent and inconclusive results; never overwrite earlier artifacts; frozen code untouched (wrappers in
  `src/post/`, new experiment IDs, new output root).

## Compute and storage
- Physical NVIDIA L4 only. Hard maximum 12 CU including setup, profiling, reporting; at least 3 CU protected
  (effective cap = min(12, balance − 3)). Wall-clock charging at the measured 2.73 CU/h (override with the actual rate).
- Upper estimates = worst-case epoch counts × 1.25 from measured runtimes; an experiment starts only if it fits; the first that
  does not fit stops the sequence (order preserved); POST-06 is dropped first at planning; the frozen per-epoch checks stop
  training at the cap.
- **Google Drive is read-only** (mounted `readonly=True`; guarded output paths; watched Drive folders fingerprinted before/after).
  The package is uploaded from the PC into Colab temporary storage; everything is written under `/content/UM-POST/`; archives are
  downloaded to the PC: results (small), checkpoints, predictions (separate, optional), resume snapshots.
- Recovery: a verified resume snapshot (checkpoints included, no prediction arrays) is downloaded after every job and at most
  every 15 minutes during training; in a new runtime set `RESUME = True` and upload the newest snapshot.
