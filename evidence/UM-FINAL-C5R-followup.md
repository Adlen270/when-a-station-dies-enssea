# UM-FINAL-C5R-FOLLOWUP — supplemental representation evaluation

Prepared 2026-12-27. User requests a separate Colab cell for missing C5R work rather than rerunning the campaign.

- Source package: UM-FINAL-package-2 (SHA-256 8518b604169a042bc8a25de5433f0771e87c59bd8b6f3b8899b6c49a59f9915d).
- Frozen screening promotion reviewed from campaign: R1 (seasonal fold, L=672) versus R0L; R3 (recurrence plot, L=96) versus R0; R7 (Chronos-style symbolic tokens, L=96) versus R0. No hybrid was promoted. Screening on F1 inner holdout is selection-conditioned evidence, not independent confirmation.
- Reuse 22 completed screening and 16 raw-control jobs, enforcing original unit keys and artifact presence. Evaluate only absent promoted-representation jobs: up to 3 x 2 flow tasks x 4 development folds = 24.
- Reuse the original representation runner, losses, evaluation populations, seed, two-epoch protocol, corruption scenarios and registered paired comparisons. No changes to src/ or the original package. Optional incremental branch not included: a separate hypothesis with additional cost, not a required missing standalone comparison.
- Budget: up to 6 CU, conservative profiled complete-group estimates; measured CU and 7.39-CU protected reserve govern resume. If a group does not fit, do not start it. A running group may remain incomplete if the actual runtime exceeds estimates.
- Require completed C7 final test with matching selection seal before execution. No official validation/test outcomes used and no update of the original selection. New outputs exclusively in MyDrive/UM-C5R-FOLLOWUP. A supplemental result cannot retroactively change the primary test.
- Cell: notebooks/UM-FINAL_C5R_followup_cell.py.
- Review: syntax validated; exact local package checksum verified; relevant source files match archived implementations. No L4 execution from this PC.
- On completion: report/followup_coverage.csv and original-style C5R comparison/subgroup tables, decision JSON, ledger, UM-C5R_followup_review.zip; only completed job statistics enter comparisons.
- Reused budget ledger and statistical comparison tests: 2 passed, 9 deselected (local CPU); the new cell itself has not been executed on L4.

PC-only output variant (19.7 CU reported after C7): notebooks/UM-FINAL_C5R_followup_PC_cell.py. It uses /content/UM-C5R-FOLLOWUP, restores/validates the cache read-only, does not invoke setup.prepare (which could write to Drive), copies the package to the local output, and exports a full CRC-checked SHA-256-identified timestamped ZIP via Colab browser download, including partial artifacts on ordinary exceptions. Colab local disk is ephemeral; the user must finish the download before disconnecting. Syntax and output-routing checks passed; a local ZIP/export smoke test with mocked browser passed. GPU execution and actual browser download are not yet verified.
