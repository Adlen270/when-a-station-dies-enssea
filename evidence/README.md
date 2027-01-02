# Verification notes and reviews

Two kinds of documents are kept here. The **notes** were written by the agent that implemented a stage: what was built, tested and
decided. The **reviews** were written by the other agent, which checked the stage independently. For the results themselves, use the
[index of results](../results/README.md).

Each document describes the situation on the day it was written. "Pending", "not executed" or "awaiting approval" in an old note does not
describe the project today. The [project guide](../docs/PROJECT_GUIDE.md#stage-by-stage) gives the final state of every stage.

## Reviews of completed results

| Stage | Review | What was checked |
|---|---|---|
| C1 | [UM-C1-review](UM-C1-review.md) | Exploration of the data before any model |
| C2 | [UM-C2-review](UM-C2-review.md), [UM-C2-P-review](UM-C2-P-review.md) | Validation design and its cost profile |
| C4 | [INDEPENDENT_REVIEW](../results/UM-C4/INDEPENDENT_REVIEW.md) | Error analysis (kept with its results) |
| C4.5, C4.6, C4.7 | [C4.5](UM-C45-independent-review.md), [C4.6](UM-C46-independent-review.md), [C4.7](UM-C47-independent-review.md) | Targeted probes and the audit of single-fold decisions |
| C5 | [UM-C5-completed-run-review](UM-C5-completed-run-review.md) | The three architectures, 36 runs |
| C5G, C6, C7 | [UM-FINAL-result-review](UM-FINAL-result-review.md) | Graphs, confirmation, selection and official test |
| C5R | [UM-FINAL-C5R-followup-result-review](UM-FINAL-C5R-followup-result-review.md) | Other representations of time |
| UM-POST | [UM-POST-completed-review](UM-POST-completed-review.md) | Five complementary experiments |

## Data and protocol

| Document | Content |
|---|---|
| [UM-C0-002](UM-C0-002.md), [review](UM-C0-002-review.md), [files](UM-C0-002/) | Origin of the data, exact reconstruction of the trip counts, status audit |
| [UM-C0-003](UM-C0-003.md), [files](UM-C0-003/) | Forecasting contract: what is known when a forecast is issued |
| [UM-D0-001.json](UM-D0-001.json) | First integrity check of the processed dataset |

## Implementation notes

| Stage | Notes |
|---|---|
| C1 | [UM-C1](UM-C1.md), [pilot on the L4](UM-C1-001.md) |
| C2 | [Files](UM-C2/README.md) |
| C3 | [UM-C3](UM-C3.md), [first handoff](UM-C3-handoff-1-implementation.md), [second handoff](UM-C3-handoff.md) |
| C3B | [UM-C3B](UM-C3B.md), [handoff](UM-C3B-handoff.md) |
| C4 to C4.7 | [UM-C4](UM-C4.md), [UM-C45](UM-C45.md), [UM-C46](UM-C46.md), [UM-C47](UM-C47.md) |
| C5 | [UM-C5](UM-C5.md); reviews before training: [implementation](UM-C5-independent-implementation-review.md), [profile](UM-C5-independent-profile-review.md), [final package](UM-C5-final-training-review.md) |
| C5G to C7 | [UM-FINAL](UM-FINAL.md), [corrections](UM-FINAL-corrections.md); reviews before execution: [package 1](UM-FINAL-independent-review.md), [package 2](UM-FINAL-package2-independent-review.md), [preflight](UM-FINAL-preflight-review.md) |
| C5R follow-up | [UM-FINAL-C5R-followup](UM-FINAL-C5R-followup.md) |
| UM-POST | [Preparation](UM-POST-preparation.md) |

## Application and repository

| Document | Content |
|---|---|
| [APP-REDESIGN-01](APP-REDESIGN-01.md) | Checks of the current application |
| [UM-CLOSEOUT-01](UM-CLOSEOUT-01.md) | Clean-environment tests, corrections and first application |
| [UM-DEFENCE-REPO-01](UM-DEFENCE-REPO-01.md) | Reorganisation of this repository and conservation checks |
| [UM-SUBMISSION-audit](UM-SUBMISSION-audit.md), [audit of 26 December](UM-submission-audit-20261226.md) | Earlier audits of the submission |
| [Results index of 26 December](UM-results-index-20261226.md) | First index, with the origin of the C0 to C5 archives |
