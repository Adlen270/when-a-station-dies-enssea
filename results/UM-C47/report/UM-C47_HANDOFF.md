# UM-C4.7 handoff

Code UM-C47-screening-v1. Recommendation: **Full four-fold evaluation without preliminary promotion for principal candidates (screening not shown reliable or evidence insufficient); single- or two-fold runs only as non-decisive diagnostics**

Read `report/UM-C47_REPORT.md`, `tables/final_screening_decision.csv`, `tables/screening_strategy_comparison.csv`, `tables/gain_preservation.csv` and `tables/missing_evidence.csv`.


## Step status

| step | title | status | seconds | note |
|---|---|---|---|---|
| INV | C47 comparison inventory | done | 7.3 |  |
| A | C47-A Fold ranking stability | done | 9.6 |  |
| B | C47-B Cross-fold gain preservation | done | 8.6 |  |
| C | C47-C Screening false promotions / rejections | done | 33.8 |  |
| D | C47-D Selection optimism and regret | done | 1.7 |  |
| E | C47-E One- vs two- vs three-fold screening | done | 4.1 |  |
| F | C47-F Temporal heterogeneity diagnostics | done | 1.6 |  |


## For the independent reviewer (ChatGPT)

- Check that the pre-registered criteria in `src/screening_audit/config.py` were applied unchanged.

- Check dependence: proportions per unit vs equal family weights vs cluster bootstrap (`comparison_family_sensitivity.csv`).

- Check that C4.6-A/B (F2-F4 only) were never used for F1 screening and that LOFO rows are treated as descriptive.

- Retrospective reliability is not prospective validation; the C5 principal comparisons stay four-fold.


No C5 training, no official validation or test evaluation.
