# Project guide for reviewers

## Read in this order

1. [README](../README.md): research question, scope, actual held-out performance, three-command usage.
2. [Academic report](../report/REPORT.md): methods, experiment protocol, results, discussion. Draft pending contribution table and final replay screenshots.
3. [Data sheet](../DATASHEET.md) and [model card](../MODEL_CARD.md): inputs, splits, intended use, limits.
4. [Frozen selection](../../../../results/UM-FINAL/c7/SELECTION_REPORT.md) and [campaign synthesis](../../../../results/UM-FINAL/report/UM-FINAL_SYNTHESIS.md): primary evaluation. The selection and freeze manifests are preserved byte-for-byte.
5. [UM-POST review](../../../../evidence/UM-POST-completed-review.md): additional development-only ablations after the test opened.
6. [App guide](../../../../app/README.md): historical replay, not live forecasting. Requires the authorised replay bundle (not redistributed in Git).

## Evidence map

| Stage | Research question | Material |
|---|---|---|
| C0-C2 | Data contract, independent signal diagnostics, time-aware validation | [Evidence](../evidence/), [C1 outputs](../../../../results/UM-C1/), [C2 outputs](../../../../results/UM-C2/), [validation protocol](../../../../VALIDATION.md) |
| C3 / C3B | Naive, statistical, recurrent and graph baselines | [C3](../../../../results/UM-C3/), [C3B](../../../../results/UM-C3B/) |
| C4-C4.7 | Residual, conditional, representation and screening investigations | [C4](../../../../results/UM-C4/), [C4.5](../../../../results/UM-C45/), [C4.6](../../../../results/UM-C46/), [C4.7](../../../../results/UM-C47/) |
| C5 | Three candidate architectures, 36 principal jobs | [C5](../../../../results/UM-C5/), [architecture source](../../../../src/architectures/) |
| C5G/C5R/C6 | Matched graph controls, representations, robustness, component confirmation | [Campaign synthesis](../../../../results/UM-FINAL/report/UM-FINAL_SYNTHESIS.md), [C5R follow-up](../../../../results/UM-C5R-FOLLOWUP/) |
| C7 | Pre-registered official validation and sealed final test | [Selection](../../../../results/UM-FINAL/c7/SELECTION_REPORT.md), [final evidence](../../../../results/UM-FINAL/) |
| UM-POST | Reliability, profile anchor, seeds, matched STGCN ablation | [Results](../../../../results/UM-POST/), [review](../../../../evidence/UM-POST-completed-review.md) |

The chronological run record lives in [EXPERIMENTS.csv](../../../../EXPERIMENTS.csv), [DECISIONS.md](../../../../DECISIONS.md), and [STATE.md](../STATE.md). Past implementation checkpoints may say pending because they reflect the status *at that time*; the completed result rows and current status supersede them. Do not rerun historical instructions.

## Reproduce without opening the test again

- Install the documented Python requirements and run the CPU tests. Data-dependent tests can skip when the approved local data are absent.
- Follow the app guide to use the verified replay bundle or the approved data and frozen checkpoints. In the absence of those files, no artificial forecasts are substituted.
- `python scripts/audit_submission.py` verifies the repository's compact frozen campaign and supplementary evidence without training or loading official test rows.
- Raw archives, full predictions and checkpoints are kept outside Git. The owner can supply authorised artifacts; redistribution and the final software licence require approval. The compact C7 records omit some large original arrays; this is disclosed in their inventory.

## Outstanding submission items

Final team contribution table, author review of references and final report, forecast screenshots, confirmation of redistribution/licence permissions, and a clean-dependency-install check on the instructor's target OS. No additional GPU training is necessary for the stated claims.
