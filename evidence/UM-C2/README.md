# UM-C2 evidence — validation strategy (status: prepared; L4 execution pending)

No forecasting model trained or selected. Compute units used by C2 so far: 0 (local CPU only). No Git repository; artifacts hashed (package `4a3a27847ebfa22e`).

## Verified locally (CPU)
- `tests/test_validation.py` 27/27 + `tests/test_research.py` 7/7 (one data-root test skipped without the env var); also pass inside the extracted package. Covered: fold boundaries and UTC month starts; invalid/overlapping/protected splits rejected; purged origin ranges equal the loader masks; no target crosses any boundary; batches invariant to future perturbation; negative controls (wrong boundary, future-valued feature `flows[t]` / `status[t+1]`, full-data normaliser and seasonal reference) are detected; legal past-only feature not flagged (null fixture); OD guard; forbidden input names; CPU/device equivalence on fold splits with fold-local statistics; hand-calculated MAE/RMSE/WAPE/deviance/macro-F1/log loss/Brier; paired rule (identical -> inconclusive, clear gain -> A better for 1/3/7-day blocks, coverage mismatch raises, zero reference -> not evaluable, macro-F1 direction); ESS; prediction-store duplicate/misordered/missing/non-finite detection and mask-fingerprint comparability; corruption leaves targets unchanged and is deterministic.
- Fold-local OD rebuild from raw trips: final matrix equals `OD_training_counts.npy` exactly (24,307,206 trips, 0 differing cells); fold sums 11.53M / 14.41M / 17.57M / 20.91M trips (`experiments/UM-C2/fold_od.json`).
- Runner on a 40-station subset (code test only, numbers not cited): leakage audit 31/31 checks passed; coverage, strata, uncertainty and figures produced. Observations to verify at full scale: (i) validated-tier ('confirmed'/'any') disruption populations are empty or tiny in F1-F3 and absent for status (status labels are invalid during closures) - outcome-conditioned sensitivity analysis is only possible in late folds / official validation; (ii) daily paired loss differences are positively autocorrelated for flows (lag-1 ACF ~0.3-0.4) - day-level resampling would understate uncertainty; (iii) station-community resampling widens flow CIs substantially - spatial dependence must be reported.
- Profiling (UM-C2-P) ran at L = 96 on CPU and stopped on local memory at L = 192; full profile runs on the L4.

## Pending (L4 run)
Full-network audit, coverage, shift, disruption coverage, strata, block-length rule, cost model, actual compute units. Results go to `MyDrive/UM-C2/UM-C2_review.zip`, then this file and the ChatGPT handoff.

## Deviation 2 (2026-12-24) — UM-C2-P failed on the L4 (CUDA OOM), corrected
- ChatGPT review: UM-C2-A, B, D, E passed on the L4; UM-C2-P failed with CUDA out-of-memory in the GRU forward. Cause: 16 origins x 1,200 stations = 19,200 GRU sequences per step, fp32, with no per-configuration isolation, so one OOM ended the experiment.
- Fix `src/validation/profile_c2.py` (sha256/16 `59bc19b205beb91d`). The old `c2.run_profile` is kept for provenance and marked superseded.
  - All 1,200 stations are kept. Micro-batches step through 1, 2, 4, 8, 16, 32 origins and stop once peak reserved memory exceeds 40% of VRAM, so the next doubling stays under 80%, or on OOM.
  - Effective batch of 16 origins via gradient accumulation; fp16 autocast with GradScaler.
  - Each configuration and micro-batch is wrapped in try/except: OOM or error is recorded, memory is released (del, gc, empty_cache), and the CSV is saved after every row.
  - Forward-only inference timing is included.
  - The cost model covers C3-C6 in three scenarios: upper bound (15 epochs, all origins), typical (8 epochs), and an alternative with 1/8 of origins sampled per epoch (a C3 design decision, not adopted). It falls back conservatively, and flags it, if a configuration cannot be profiled.
- Delivery: one Colab cell, `outputs/UM-C2P_fix_cell.py` (sha256/16 `0f38c281e99e8eef`).
  - It embeds the corrected module and writes it to `/content/proj` and `MyDrive/UM-C2/code/`.
  - It reuses the verified cache and does not touch A, B, D or E.
  - It backs up the failed P folder, `status.json` and the previous archive with timestamps, updates only the `UM-C2-P` status entry, and rebuilds the dashboard and `MyDrive/UM-C2/UM-C2_review.zip`.
- Local tests (CPU, 40 stations, simulated OOM): 10 ok / 5 OOM rows recorded and profiling continued. The 23 A/B/D/E files were byte-identical before and after; the other status entries were unchanged; the archive contains the code and figure. The runner adapter path also passes. `tests/test_validation.py` now has 28 tests, all passing. CPU timings are not results.
- Limitations:
  - Real OOM behaviour and timings can only be measured on the L4.
  - The profile uses representative small encoders (GRU hidden 64, patch-16 GRU, dense 1-2 graph layers) with a synthetic loss. C3-C5 models may differ, so the costs are planning estimates, not commitments.
  - The upper bound assumes every origin in every epoch, without early stopping.
  - Compute units need the L4 rate from the Colab Resources panel (`L4_UNITS_PER_HOUR`); otherwise only GPU-hours are reported.
