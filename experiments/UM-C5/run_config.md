# UM-C5 run configuration — evidence-driven architectures

- **Specification:** `tasks/UM-C5-architecture-proposal.md` (ChatGPT) and the approved brief in `tasks/UM-C5.md`.
- **Code:** `src/architectures/` (`UM-C5-architectures-v1`). The C5 code hash includes the C3 code it executes; the C3
  infrastructure (`src/baselines`, hash 28ed78a8cd35b7d2) is reused unchanged.
- **Hardware:** Google Colab, NVIDIA L4 only, one runtime.

## Principal experiment (36 jobs)
- A1 SeasonGRU, A2 MS-ID Mixer, A3 RASP-Net (local core, no graph).
- 3 tasks: departures, arrivals, status.
- 4 folds: F1–F4. Seed 0. All 1,200 stations.
- Every job predicts all four horizons (15, 30, 60, 180 min).

## Protocol (frozen C3)
- Inner 14-day purged holdout for early stopping: ≤ 8 epochs, patience 2.
- Refit on the full fold for the selected epoch count; predict the outer month.
- Effective batch 16 origins (micro-batches autotuned on the L4; gradients accumulated).
- Adam lr 1e-3, gradient clipping 1.0, fp16 autocast with fp32 losses.
- Losses: masked Poisson NLL (flows) and unweighted cross-entropy (status).
- Evaluation, populations, coverage gates and OOF storage come from the C3 `run_job`. OOF predictions are stored in
  float32.

## Feature bank (causal)
- **C3 recent window** (96 × 32) and context (44), unchanged.
- **C3 seasonal anchors:** day, week and 4-week mean; status day and 4-week frequencies; status state; calendar;
  static features.
- **R:** masked means over 4/12/24/96 bins, coverage, matching profile means, log deviations.
- **Causal profile P:** station × day-type × local slot.
  - Read from prefix sums with cutoff min(origin, fit end): training rows use their own past only; holdout rows are
    frozen at the inner fit end; outer rows at the fold end.
  - Fallback: station → network → fixed prior.
- **RASP local window:** 16 bins, q_flow attenuation.
- **Station embedding:** d = 8.

## Capacity
Parameters at N = 1,200, departures:

| setting | A1 | A2 | A3 |
|---|---|---|---|
| standard | 62,657 | 62,029 | 60,082 |
| reduced | 36,241 | 35,921 | 33,746 |

All within ±10% of A1. Widths were set by parameter count only, before any metric.

## Budget
- C5 envelope 12 GPU-hours, including profiling. Profiling is capped at 30 min.
- Full training refuses to start without `APPROVED_FULL = True`. Each job is gated by the profiled upper estimate
  (8 + 8 epochs × 1.25 margin) against the cap.

## Prepared, NOT launched (each needs approval)
- RASP controls `A3-direct` and `A3-noatt`.
- Graph controls `A3-self`, `A3-geo`, `A3-rdeg`, `A3-rdist`, `A3-net`.
- Inference-only corruption (`robustness=True`).
- Negative Binomial calibration.
- Selective flow sharing.

## Modes
- `profile` (default): checks plus profiling.
- `full`: the 36 jobs, after approval.
- `report`: rebuild from saved jobs.
