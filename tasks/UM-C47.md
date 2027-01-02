# UM-C47 — Empirical validation of single-fold architecture screening

- **Owner:** Claude implements and tests; Amine runs on the L4; ChatGPT independently reviews the results before any C5
  screening policy is approved.
- **Question:** do improvements on one chronological development fold reliably predict improvements on the remaining folds?
- **Status:** implemented and tested; awaiting the L4 run. No C5 training; no official validation or test evaluation.

## Scope and constraints (from the owner's brief)
- Hardware and budget:
  - NVIDIA L4 only, one runtime;
  - ≤ 2 CU including setup, analysis and report.
- Coverage: all 1,200 stations; F1–F4 development folds only (rows [0, 29184)).
- Reuse only existing per-fold evidence:
  - C3 refit baselines (day-level C2 sufficient statistics);
  - C4 probe tables;
  - C4.6 population metrics;
  - C4.5-C per-fold probe metrics, if present on Drive.
- No neural training; no reruns of C0–C4.6.
- Excluded evidence goes to `missing_evidence.csv` rather than into multi-fold comparisons:
  - C1 descriptive work;
  - C3B graph models;
  - single-fold multi-task pilots;
  - C4.6-A/B, which cover F2–F4 only. They are used only in ranking analyses and in strategies whose discovery folds
    they cover.

## Design
- **Comparison units:**
  - unit = (family, candidate, control, task, horizon); primary population only;
  - classes: baseline ranking / proxy probe / architectural ablation / stacking;
  - compatibility is checked on day keys (C3) and on coverage counts; incompatible units are excluded and recorded.
- **C47-A:** per (family, task, horizon, metric) candidate set, compute for every fold pair:
  - Spearman and Kendall τ-b;
  - top-1 and top-3 agreement;
  - pairwise agreement (ties = ½) and reversals;
  - Kendall's W with tie correction across the four folds.
- **C47-B:** F1 discovery.
  - P(F2/F3/F4 improves | F1 improves);
  - P(all three), P(≥ 2), P(pooled F2–F4 positive), P(registered-favourable);
  - attenuation ratio, worst subsequent-fold effect, sign reversal, Spearman/Pearson.
  - Uncertainty: Wilson intervals plus a cluster bootstrap over (family × task).
- **C47-C:** rules > 0, ≥ 1%, ≥ 2%, ≥ 3% (descriptive), registered, and the decision rule (registered where available,
  otherwise ≥ 1%).
  - TP / FP / FN / TN, with inconclusive kept separate;
  - precision, recall, false-promotion and false-rejection proportions, sign agreement, coverage, raw denominators.
- **C47-D:** select the best candidate on the discovery folds and evaluate it on the evaluation folds. Compare with the
  retrospective oracle (not a prospective rule): regret, relative regret, optimism, selection accuracy.
- **C47-E:**
  - S1, S2, S3;
  - fair comparisons on common populations: S1@F3F4 vs S2; S1@F4, S2@F4 vs S3;
  - LOFO (descriptive, non-deployable);
  - cost from C3 B06+B09 measured per-fold seconds.
- **Family sensitivity:** per family, equal family weights, leave-one-family-out ranges.
- **C47-F:** per outer month:
  - demand, missingness, unknown status, empty/full shares;
  - for each fold pair: activity Wasserstein distance, daytype×slot profile correlation, status Jensen–Shannon
    distance, B09 station-MAE Wasserstein distance;
  - these are related descriptively to fold-pair sign agreement.
- **Registered criteria and decision ladder:** `C.PREREG` in `src/screening_audit/config.py`. The amendments in
  `C.AMENDMENTS` are disclosed (see the evidence file).

## Deliverables
- `src/screening_audit/`, `tests/test_screening_audit.py`, `experiments/UM-C47/{build_package.py, run_config.md}`, `evidence/UM-C47.md`.
- `outputs/UM-C47_upload/`: `UM-C47_package.zip`, `UM-C47_Screening_Reliability.ipynb`, `README.md`, `SHA256SUMS.txt`.
- Results in `MyDrive/UM-C47/`:
  - the 12 tables;
  - figures (PNG + PDF);
  - `report/UM-C47_REPORT.md` and `report/UM-C47_HANDOFF.md`;
  - `UM-C47_review.zip`.
