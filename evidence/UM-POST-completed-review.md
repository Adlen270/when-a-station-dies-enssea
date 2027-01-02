# Independent review of completed UM-POST (27 December 2026)

**Evidence:** checks.json, status.json, ledger, comparisons.csv, per-job results, and full SHA-256 verified archives; linked in [results/UM-POST](../results/UM-POST/README.md). Results are from the NVIDIA L4, real 1,200-station development data, rows [0,29184). The preflight passed, eight A3 checkpoints validated, registered identity and boundary checks passed, all 38 reference files matched, and the 385 watched Drive files were unchanged. The five mandatory experiments completed; POST-06 was omitted and POST-07/08 were not executed. Estimated spending 8.41 CU (wall-clock ledger), not an observed billing total. No new final-test access or selection.

### Supplementary analysis (UM-POST; after the test was opened)

All five mandatory experiments completed on the L4 (8.41 estimated compute units). These use development folds only; they do not reopen selection or establish a new test-set gain. The frozen A3 selection remains unchanged.

| Question | Evidence | Interpretation |
|---|---|---|
| Does reliability gating help? | Removing q increased departures MAE by 1.08% relative to normal q during simulated 6-hour gaps | Harmful under the registered joint rule; clean and 1-hour conditions practically equivalent; arrivals also practically equivalent |
| Does the explicit seasonal anchor help? | Removing it increased departures MAE by 0.97%; A3-direct still beat GRU by 1.33% MAE | Anchor advantage inconclusive under the joint MAE/RMSE rule; other architectural features also matter |
| Does the departure result persist at another seed? | A3 seed 1 vs GRU seed 0: MAE -3.31%, RMSE -2.27% on F1-F4 | Both accepted; A3 seed 1 vs seed 0 overall inconclusive, so not a general variance estimate |
| Is GRU seed sensitivity decisive? | A3 seed 0 vs GRU seed 1: MAE -2.32% on F1/F4 | Descriptive only; two folds, joint verdict inconclusive |
| Is geographic propagation necessary in this STGCN? | Geographic vs diagonal self-only: MAE advantage 0.25%, RMSE 0.34%, 1,247,940 parameters each | Practically equivalent on F1; no four-fold or universal graph claim |

Source: [registered supplementary comparisons](../results/UM-POST/report/comparisons.csv), [run report](../results/UM-POST/report/POST_REPORT.md), [independent review](../evidence/UM-POST-completed-review.md). POST-06 was omitted before execution for the budget; POST-07/08 remain unexecuted. All new GPU experiments were restricted to development data.

### Reading the graph comparison correctly

STGCN geographic MAE: 0.6590186; diagonal: 0.6606895; no-refit GRU: 0.6717297. Diagonal STGCN is 1.64% lower MAE than the no-refit GRU on F1. The geographic branch itself gives only 0.25% improvement over diagonal; both MAE and RMSE are practically equivalent by the registered rule. This isolates the contribution of propagation in this matched STGCN setup, not the effect of every graph or of parameter count alone. The diagonal comparison with A3 uses unmatched training and is descriptive.

### Integrity and limitations

Run results 12.53 MiB and checkpoints 29.91 MiB match the original SHA-256 list. The 12 prediction chunks were reconstructed into the 1,763,089,389-byte archive (69 entries), SHA-256 `8ba7305c0e877b0156f0bc5a000bb8ae7e824c39acd69396b93205cfe2bcd35e`. Full local archives retained outside Git; only compact evidence tracked. The registered inference uses paired day blocks, a 1% effect margin, multiple-comparison correction and MAE/RMSE joint verdict; do not promote descriptive fold-limited results to confirmation. Simulated network gaps do not establish station-specific outage performance.
