# UM-POST: supplementary experiments (27 December 2026)

**Status:** completed, post-test supplementary analysis only. C0-C7 selection and final test are closed. POST-01-05 done; POST-06 omitted on conservative budget estimates; POST-07/08 not executed. No official validation/test data used by the GPU experiments. A3 remains frozen.

- [Independent interpretation](../../evidence/UM-POST-completed-review.md)
- [Generated run report](report/POST_REPORT.md) and [comparison table](report/comparisons.csv)
- [q ablation](report/post01_metrics.csv), [forest plot](report/figures/post_forest_mae.png)
- [Run status](status.json), [compute ledger](post_ledger.json), [checks](checks.json), [preflight](preflight/checks.json)
- [Source inventory](MANIFEST.csv) and [export archive hashes](EXPORT_SHA256SUMS.txt)

The compact Git record retains the report, configs, per-job metrics, daily sufficient-statistics NPZs, curves, logs and figures: 216 of 218 result-archive members with byte-exact SHA-256 entries. It excludes two representation/support tensors, raw predictions (69 files; 1.76 GB ZIP), weights and resume archives, all verified in the owner's local backup. No raw data or credentials are included. Access to the complete archives is controlled by the owner. The comparison statistics are saved, not reconstructed from the omitted predictions here.

This public copy also leaves out the sufficient-statistics NPZs; the verification script counts them. To verify the files that are present, run `python scripts/audit_submission.py` from the root. For methodology and code: [registered protocol](../../tasks/UM-POST.md), [implementation](../../src/post/), [historical references](../../experiments/UM-POST/reference/).
