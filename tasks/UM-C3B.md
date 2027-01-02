# UM-C3B — Diagnostic spatio-temporal architecture benchmark (registered 2026-12-25, before any C3B result)

Owner brief: Amine, 2026-12-25. Implementation: Claude. Independent review: ChatGPT. Budget: at most 20 compute units for the batch, profiling included (balance reported by Amine: 75.49 CU). NVIDIA L4 only. **Profiling only after this delivery; diagnostic training only after Amine approves the profiling report.**

## Purpose
Extract information from three published spatio-temporal graph architectures to design the C5 reliability-aware multi-graph model. This is not a leaderboard. Architecture-level differences are not evidence for a mechanism: controlled ablations come later.

## Hypotheses (screening; none can be confirmed by this batch)
- **H-C3B-01, fixed spatial propagation:** STGCN (B13) exploits useful spatial dependence that the node-independent GRU (B09) does not capture.
- **H-C3B-02, adaptive graph learning:** Graph WaveNet (B14) captures predictive relations beyond the predefined geographic graph.
- **H-C3B-03, node-specific parameterisation:** AGCRN (B15) helps heterogeneous stations through node embeddings, adaptive graphs and generated node-specific weights.

## Protocol (frozen)
- 1,200 stations; arrivals and departures, as independent single-task models; horizons 15, 30, 60 and 180 min (direct outputs); folds F1 and F3; seed 0.
- Inputs, targets, masks, fold boundaries, purging, fold-local preprocessing, loss (masked Poisson NLL in float32), effective batch 16, Adam 1e-3, clip 1.0 and fp16 AMP are those of C3 (`src/baselines`, unchanged; C3 code hash 28ed78a8cd35b7d2).
- Training runs on the inner window [0, E−1344) for at most 5 epochs. Early stopping uses patience 2 on the purged 14-day inner holdout. There is **no refit**: the selected inner checkpoint is evaluated on the full eligible population of the outer month. The official validation and test rows are never loaded.
- **Matched comparator B09NR:** the C3 B09 GRU inner checkpoint (`ckpt/inner_best.pt`), evaluated without refit (inference only).
  - Its selection is identical when the C3 B09 best inner epoch is ≤ 5. Otherwise the difference is reported: the C3 run used cap 8, and the 5-epoch checkpoint is not stored.
  - B09 is not retrained without approval. The refit C3 B09 and B05 metrics are shown as secondary comparators under a different protocol.
- **Jobs:** 3 architectures × 2 tasks × 2 folds = 12, plus 4 control evaluations.

## Provisional screening criteria (Amine decides)
- **Promote for mechanism study** if one of the following holds:
  - a mean MAE gain of at least 1% over the horizons relative to B09NR on both F1 and F3, with RMSE no more than 1% worse (computed in `tables/screening_flags.csv`);
  - a reproducible gain in a scientifically important subgroup: reported disruptions, neighbours of disruptions, peak demand, difficult stations.
- **Retain for mechanism investigation** despite no aggregate gain if the residuals are complementary (`tables/residual_correlation.csv`).
- **Reject or defer** for any of: unacceptable cost, persistent numerical instability, invalid predictions, leakage or population mismatch, or no predictive or diagnostic benefit.
- No significance claim from two screening folds.

## Artifacts per job (prepared for C4; no interpretation here)
- **Predictions and targets:** float32 predictions keyed by origin × horizon × station, with shared target files carrying the C0 population masks. Residuals are reconstructed as prediction − truth.
- **Metrics and subgroups:** C3 metrics by population and stratum, and zero / positive / peak subgroups.
- **Training:** curves including gradient-norm summaries, the selected epoch, the selected and last checkpoints, and memory and timing.
- **Learned graph:** adaptive adjacency and embeddings at the selected and last epochs, with statistics and a distance profile.
- **Representations:** float16 representations at the forecast origin for a documented sample (8 days × grid slots 32 and 72 of the outer month, all stations), with oversmoothing indicators.

## Profiling mode (≤ 30 min, ≤ 1.5 CU)
- **Checks before profiling:**
  - read-only C3 ledger audit (B09 12/12, B01–B05 F4, B07 and B08 states);
  - B09 checkpoint compatibility;
  - reuse of the C3 contract checks when the hashes are identical, plus the boundary checks.
- **Measurements:**
  - real-loss forward, backward and optimizer timing on the F3 inner window;
  - fused throughput and inference throughput;
  - autotuned micro-batch and peak VRAM;
  - graph-propagation device-time share;
  - non-finite and skipped steps;
  - parameters and analytic complexity.
- **Outputs:**
  - conservative runtime, compute-unit and storage estimates, with reduced schedules if the 12 jobs do not fit;
  - `profiling_summary.csv`, `architecture_complexity.csv`, `gpu_memory.csv`, `throughput.csv`, `runtime_estimates.csv` and `PROFILING_REPORT.md`.
