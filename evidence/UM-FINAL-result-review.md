# UM-FINAL — independent result review (2026-12-27)

## Evidence and completion

- Reviewed synthesis (private file), C7 comparison table (private file), C5G comparisons (private file), C6 acceptance (private file), and the existing local C4–C5 independent reviews. The final review ZIP is on Drive, not independently backed up here by this review.
- C5: 36/36 primary jobs done. C5G: 120 done, 1 not declared. C5R: 38 done, 4 not declared, 1 budget-skipped group; original promoted representations R1/R3/R7 have 0/4 outer-fold results each per flow task. The PC-only follow-up archive is not yet verified; do not claim C5R completed or infer representation rejection from absent comparisons. C6: 45 done, 2 not declared, 1 design-skip. C7: final_test_complete, 14 primary evaluations, 0 secondary refits, 6 descriptive evaluations. No new GPU work requested by this review.
- Selection seal `c535dad31ad54c24531c70d130af60b9ef75406fe03d528c158a6bcd08818f43`. Both research and operational arms selected A3 during official validation. Frozen F4 fit end 26208; official validation [29184,35040), test [35040,40896). Equal training window; remaining descriptive comparisons cannot change the frozen test selection. Preserve earlier campaign results if supplemental work finishes.

## C7 primary test

| Horizon | A3 departures MAE | B09 departures MAE | A3 arrivals MAE | B09 arrivals MAE | A3 status macro-F1 | B09 status macro-F1 | B02 status macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 15 min | .4849 | .4867 | .4809 | .4892 | .8457 | .8578 | .8492 |
| 30 min | .4935 | .4975 | .4876 | .4967 | .7845 | .7883 | .7894 |
| 60 min | .5006 | .5065 | .4944 | .5001 | .7160 | .7112 | .7210 |
| 180 min | .5183 | .5245 | .5090 | .5143 | .5847 | .5531 | .5871 |

- 44 registered comparisons: 28 meaningfully beneficial, 13 inconclusive, 2 practically equivalent, 1 meaningfully harmful. These are dependent comparisons, not independent trials. Flows: A3 beats B02, B05 and BLEND under registered criteria at every horizon and both tasks. MAE reductions vs B02: 17.17–29.14%; B05: 17.29–22.69%; BLEND: 7.95–10.80%. Against B09, numerical MAE reductions 0.37–1.84%, all eight registered joint verdicts inconclusive. Do not claim proven GRU superiority.
- Status: B02 remains strong. Compared with B09, A3 is harmful at 15 min, equivalent at 30 min under the reported primary verdict, inconclusive at 60 and 180 min. At 180 min A3 gains 3.16 macro-F1 points but log loss is worse (.1923 vs .1845); the joint verdict remains inconclusive. A3 beats B05 at all four horizons. Do not equate probability accuracy with macro-F1 or claim universal superiority.

## Mechanistic conclusions

- C46 chronological GLM probes: training-only seasonal profile added to recent multi-resolution input yields MAE gains 3.78–15.48% departures and 4.32–16.33% arrivals as horizon increases, all eight pass the probe criterion. This is not an isolated neural-architecture contribution or a final-test effect. A3 retains seasonal/profile residual structure; A3's C5 summed observed durations are 7072 s versus 11104 s A1 and 10828 s A2 (different selected epoch counts).
- C5G: all tested task-level graph-specific branches practically equivalent to self and matched random/network controls; no global graph accepted. Frozen core + 2-epoch residual branches; subgroup-only geographic status benefit among high-activity stations; no universal assertion that spatial relationships do not exist.
- C6: A3S sharing (8 comparisons) and A3T transition anchor (4 comparisons) have zero accepted beneficial comparisons. A3S runtime ratio .7068, potentially useful efficiency tradeoff, not an accuracy gain. Simulated long gaps/stale observations can give materially harmful A3 comparisons; reliability mechanism not proof of universal robustness.
- C5R initial screens do not support superiority of imaging/tokenization; promoted candidates were selected from F1 inner holdout as exploratory, not confirmatory; absent four-fold follow-up prevents verdict.
- C47: retrospective strict preservation 71.25% for non-baseline F1 promotions, with 28.75% not preserved (including inconclusive results). This supports caution about single-fold screening. It does not make all F1 findings false. Main C5 architectures subsequently evaluated all four folds.

## Scientific close-out

The primary research protocol is finished. No selection change or tuning based on test scores. Remaining work: verify supplemental C5R archive/coverage, back up final artifacts locally and to GitHub (excluding large raw data/checkpoints), reconcile ledgers and final manifests, update README/DATASHEET/MODEL_CARD, report, application and defense. Preserve partial baseline coverage and missing optional tests explicitly. Single seed, reduced capacity and four-epoch budget, no secondary refit, limited graph intervention design and blocked optional experiments are material limitations. Actual GitHub synchronization and complete local final backup have not been verified here.
