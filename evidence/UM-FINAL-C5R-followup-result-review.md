# C5R supplemental result independent review — 2026-12-27

## Provenance and completeness

- PC archive `results/UM-C5R-FOLLOWUP/UM-C5R_FOLLOWUP_FULL_20261227_102756.zip` (12,410,550 bytes; SHA-256 `8bde6a6d755067772eec7e15ef527849ba010c6d815c2ecbd233a1c897ee6bc2`); 326 ZIP entries, CRC passed. Reports/decisions/log extracted into `results/UM-C5R-FOLLOWUP/final/`. Source archive remains in Downloads; complete contents including unit checkpoints and sufficient statistics preserved in ZIP (no raw predictions).
- Embedded package hash matches `8518b604169a042bc8a25de5433f0771e87c59bd8b6f3b8899b6c49a59f9915d`; cache verification 22 outputs, zero mismatches. Follow-up config retains frozen selection `c535dad31ad54c24531c70d130af60b9ef75406fe03d528c158a6bcd08818f43`, development only. Original C7 unaffected; no new test-driven selection.
- 22 prior screens + 16 prior controls + 16 new jobs = 54 completed records in ZIP. R1 and R3 each complete 4 folds x 2 flow tasks. R7 all eight outer jobs skipped_budget, not failed; R7 inner screens exist. Incremental branch not declared; no hybrid promoted. Stage `partial_budget_stop`. 4903.85 s, 1.3622 h, 3.719 estimated CU; actual Colab ending balance not verified. R7 group excluded by conservative prospective planning (1410 s margin-adjusted group estimate did not fit the remaining planned group schedule).
- Independently recomputed all 18 available pooled MAE/RMSE rows from saved sufficient statistics over all four folds and horizons: 72 paired fold/scenario comparisons have identical daily cell counts and target sums, exact numeric agreement with the published point estimates (max absolute discrepancy 0). Bootstrap intervals and raw predictions not independently regenerated.

## Main comparisons (positive gain means lower error)

| Representation and scenario | Departures MAE / RMSE gain (%) | Arrivals MAE / RMSE gain (%) | Joint verdict D / A |
|---|---:|---:|---|
| R1 seasonal folding vs raw 672, clean | -1.21 / -1.65 | -0.64 / -1.58 | harmful / harmful |
| R3 recurrence plot vs raw 96, clean | +1.13 / -0.25 | +0.63 / -0.80 | inconclusive / inconclusive |
| R1, simulated 20% station history loss 3h | -0.66 / -0.47 | -0.19 / -0.49 | inconclusive / inconclusive |
| R3, simulated 20% station history loss 3h | -1.21 / -1.76 | -1.65 / -2.31 | harmful / harmful |
| R1, simulated 1h network gap | +1.43 / +1.37 | +1.95 / +1.47 | beneficial / beneficial |
| R3, simulated 1h network gap | +1.61 / +2.04 | +1.22 / +1.35 | beneficial / inconclusive |

All figures pool eligible cells over the four horizons and folds; they are not horizon-specific results. Clean raw 672 versus 96 practically equivalent for both tasks. Subgroup target_transition R1/R3 had beneficial joint verdicts for both flow tasks; MAE gains R1 +1.36% departures / +1.98% arrivals, R3 +2.74% / +2.03%. Target-conditioned subgroup analysis is descriptive, not an oracle-free deployment gate.

## Decision

No representation accepted for normal operation; do not claim all imaging/tokenization families proven harmful. Conditional benefits possible under simulated network-wide missing history and transition cases. R7 absent outer-fold evidence; incremental branch untested; all promoted representations selection-conditioned because screening used F1 inner holdout. Scope is matched standalone backbone, two-epoch/one-seed budget and this dataset, not all neural encoders. Preserve negative results, make no change to RASP-Net or the frozen C7 final-test claim. Close supplemental investigation under the course-project budget rather than re-open model selection. GitHub synchronization not performed in this review.
