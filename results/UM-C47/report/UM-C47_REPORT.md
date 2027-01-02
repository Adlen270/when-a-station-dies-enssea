# UM-C4.7 — Empirical validation of single-fold architecture screening

Code version UM-C47-screening-v1. Rebuilt from saved tables (no recomputation).

**Scope.** Retrospective screening reliability on the development folds F1-F4 of this project, measured on EXISTING comparisons (C3 refit baselines, C4 probes, C4.6 probes/stacking; C4.5 only if its per-fold tables were on Drive). It is not independent evidence of prospective screening performance for unseen architectures: the candidates were not chosen by screening, most families are linear probes or baselines rather than C5-style neural ablations, all results use one seed, and comparisons sharing models / tasks / horizons are dependent. No model was trained; no official validation or test outcome was loaded.


## Budget
C4.7 sessions wall-clock 0.03 h ~ 0.09 CU (cap 2.0 CU incl. setup and report). Owner-recorded balances: [{'utc': '2026-12-26T07:23:00Z', 'units_before': 58.88, 'units_after': None, 'units_per_hour': 2.73, 'note': 'session start, MODE=default', 'spent': None}]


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



## Pre-registered criteria (fixed before outcomes)

- preservation: 0.8
- false_promotion_max: 0.2
- false_rejection_max: 0.25
- median_rel_regret_max: 0.01
- worst_rel_regret_max: 0.03
- min_promoted: 20
- min_clusters: 5
- consistency: criteria met in every task with >= 5 promoted units and not overturned by leaving out any family
- common_fold_tolerance: 0.05


**Disclosed amendments (made after a first local mechanical run; both stricter):**
- 1. Decision population excludes baseline-ranking comparisons (C3 model-vs-model), reported separately as the brief requires; first-run outcome with baselines pooled: S1 acceptable (decisive-only precision 0.996).
- 2. Promoted units whose later outcome is inconclusive count as NOT preserved (they fail the registered favourable criterion); decisive-only precision is reported as a sensitivity.
- 3. Consistency also required across evidence classes with >= 5 promoted units.

- favourable: pooled rel. gain on the evaluation folds >= 1% on EVERY available primary metric (status: macro-F1 and no deterioration of log loss / Brier), positive in a majority of evaluation folds (2/3, 2/2, 1/1), and where day statistics exist: registered C2 pass (CI, Holm within family x task x horizon, >= 5 informative blocks)
- unfavourable: pooled gain <= 0 on any primary metric, or a registered C2 'B better' verdict
- inconclusive: neither (e.g. 0 < gain < 1%, CI includes 0, too few folds positive, < 5 informative blocks); kept separate


## Evidence inventory

| family | cls | units |
|---|---|---|
| C3_baselines | baseline_ranking | 252 |
| C45_representation | proxy_probe | 24 |
| C46_fusion | stacking | 72 |
| C46_residual | architectural_ablation | 136 |
| C46_temporal | proxy_probe | 104 |
| C4_ensembles | stacking | 16 |
| C4_graph | architectural_ablation | 56 |
| C4_regime_gating | stacking | 16 |
| C4_representation | proxy_probe | 48 |
| C4_residual_correction | proxy_probe | 40 |
| C4_status_usefulness | proxy_probe | 16 |


Classes: baseline_ranking (C3 model-vs-model), proxy_probe (linear probes), architectural_ablation (graph/residual branches), stacking (fusion of OOF forecasts). Only C3 has day-level statistics (registered C2 inference per fold); C4 probes give per-fold CIs on MAE only; C4.6-C gives MAE and RMSE without per-fold uncertainty; C4.6-A/B cover F2-F4 only.


## Missing evidence

| source | reason |
|---|---|
| C1 independent investigations | discovery/confirmation time split, not the F1-F4 folds; no per-fold scores |
| C3B graph models (B13-B15, B09NR) | F1 only, one seed, <= 3 inner epochs, no refit: no cross-fold stability |
| C3 B07, B08, B10-B12, B12N | not completed in the C3 run (B08 F1 interrupted); no OOF |
| C4-D multi-task pilots / C4.5-E sharing pilots | single F1 inner-window pilots |
| C4-H corruption, C4-C replacement | F1 frozen-checkpoint interventions only |
| C4.5-A | not run (skipped_budget) |
| C4.5-B / C4.5-D per-fold tables | pooled registered comparisons only; per-fold tables not ingested |
| seeds | every comparable result has one seed (0): seed variance cannot be separated from fold vari... |


## C47-A Fold ranking stability (mean over candidate sets and metrics)

| task | cls | sets | spearman | kendall_tau_b | top1_agree | pairwise_agreement | kendall_w |
|---|---|---|---|---|---|---|---|
| arrivals | architectural_ablation | 48 | 0.49 | 0.435 | 0.396 | 0.717 | 0.575 |
| arrivals | baseline_ranking | 96 | 0.98 | 0.951 | 0.938 | 0.976 | 0.985 |
| arrivals | proxy_probe | 144 | 0.749 | 0.699 | 0.771 | 0.85 | 0.812 |
| arrivals | stacking | 36 | 0.853 | 0.773 | 0.667 | 0.878 | 0.964 |
| departures | architectural_ablation | 48 | 0.51 | 0.443 | 0.417 | 0.722 | 0.602 |
| departures | baseline_ranking | 96 | 0.981 | 0.954 | 0.938 | 0.977 | 0.986 |
| departures | proxy_probe | 144 | 0.813 | 0.761 | 0.806 | 0.88 | 0.86 |
| departures | stacking | 36 | 0.809 | 0.732 | 0.667 | 0.86 | 0.961 |
| status | baseline_ranking | 72 | 0.996 | 0.988 | 0.958 | 0.994 | 0.997 |
| status | proxy_probe | 24 | 0.8 | 0.708 | 0.833 | 0.854 | 0.85 |
| status | stacking | 36 | 0.734 | 0.615 | 0.194 | 0.8 | 0.823 |


## C47-B Gain preservation (F1 discovery, all units)

| condition | measure | k | n | value | wilson_lo | wilson_hi | cluster_lo | cluster_hi | n_clusters | uncertainty |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 improves (all primary > 0) | P(F2 improves) | 422.0 | 466 | 0.9055793991416308 | 0.8756151430307118 | 0.9289113186533962 | 0.7628000907584894 | 0.9906200136767722 | 18.0 | cluster bootstrap |
| F1 improves (all primary > 0) | P(F3 improves) | 457.0 | 466 | 0.98068669527897 | 0.96370613405202 | 0.9898067094254414 | 0.9546823766364552 | 0.9939400036583136 | 18.0 | cluster bootstrap |
| F1 improves (all primary > 0) | P(F4 improves) | 454.0 | 466 | 0.9742489270386266 | 0.9555333488180304 | 0.9852092333628578 | 0.9483856260417688 | 0.9904766431287344 | 18.0 | cluster bootstrap |
| F1 improves (all primary > 0) | P(all three improve) | 411.0 | 466 | 0.8819742489270386 | 0.8495103427197024 | 0.9081918275436373 | 0.7331725909703504 | 0.9704442586297783 | 18.0 | cluster bootstrap |
| F1 improves (all primary > 0) | P(>= 2 of 3 improve) | 458.0 | 466 | 0.9828326180257512 | 0.9664935735891326 | 0.991276023653853 | 0.956647203032724 | 0.9962441705529648 | 18.0 | cluster bootstrap |
| F1 improves (all primary > 0) | P(pooled F2-F4 positive) | 458.0 | 466 | 0.9828326180257512 | 0.9664935735891326 | 0.991276023653853 | 0.9643488319420176 | 0.9938293516640372 | 18.0 | cluster bootstrap |
| F1 improves (all primary > 0) | P(pooled F2-F4 favourable, registered criterion) | 312.0 | 466 | 0.6695278969957081 | 0.6255855998609742 | 0.7106979476154519 | 0.4041606457720862 | 0.829715113020736 | 18.0 | cluster bootstrap |
| F1 improves (all primary > 0) | P(sign reversal: pooled F2-F4 <= 0) | 8.0 | 466 | 0.0171673819742489 | 0.0087239763461468 | 0.0335064264108674 | 0.0061706483359627 | 0.0356511680579822 | 18.0 | cluster bootstrap |
| F1 meaningful (registered or >= 1%) | P(F2 improves) | 273.0 | 313 | 0.8722044728434505 | 0.8306534185292659 | 0.9047298139755569 | 0.6622441520467836 | 0.9966814322628276 | 14.0 | cluster bootstrap |
| F1 meaningful (registered or >= 1%) | P(F3 improves) | 312.0 | 313 | 0.9968051118210862 | 0.982127211577234 | 0.9994358155000184 | 0.9889188981224992 | 1.0 | 14.0 | cluster bootstrap |
| F1 meaningful (registered or >= 1%) | P(F4 improves) | 313.0 | 313 | 1.0 | 0.9878753295021868 | 1.0 | 1.0 | 1.0 | 14.0 | cluster bootstrap |
| F1 meaningful (registered or >= 1%) | P(all three improve) | 273.0 | 313 | 0.8722044728434505 | 0.8306534185292659 | 0.9047298139755569 | 0.6622441520467836 | 0.9966814322628276 | 14.0 | cluster bootstrap |
| F1 meaningful (registered or >= 1%) | P(>= 2 of 3 improve) | 312.0 | 313 | 0.9968051118210862 | 0.982127211577234 | 0.9994358155000184 | 0.9889188981224992 | 1.0 | 14.0 | cluster bootstrap |
| F1 meaningful (registered or >= 1%) | P(pooled F2-F4 positive) | 312.0 | 313 | 0.9968051118210862 | 0.982127211577234 | 0.9994358155000184 | 0.9888475836431226 | 1.0 | 14.0 | cluster bootstrap |
| F1 meaningful (registered or >= 1%) | P(pooled F2-F4 favourable, registered criterion) | 266.0 | 313 | 0.8498402555910544 | 0.8060354060537009 | 0.8851617094765831 | 0.6529997723132969 | 0.9666721854304636 | 14.0 | cluster bootstrap |
| F1 meaningful (registered or >= 1%) | P(sign reversal: pooled F2-F4 <= 0) | 1.0 | 313 | 0.0031948881789137 | 0.0005641844999816 | 0.0178727884227659 | 0.0 | 0.0111524163568773 | 14.0 | cluster bootstrap |
| F1 improves | attenuation ratio pooled F2-F4 / F1 (median, primary metric) | nan | 466 | 0.9552746846490098 | 0.577123974723865 | 1.215085965388408 | nan | nan | nan | interquartile range |
| F1 improves | worst subsequent-fold effect (min over units and folds) | nan | 466 | -0.0161836451243436 | nan | nan | nan | nan | nan | nan |
| all units | Spearman(F1 gain, pooled F2-F4 gain) | nan | 564 | 0.9334308330878004 | nan | nan | nan | nan | nan | nan |
| all units | Pearson(F1 gain, pooled F2-F4 gain) | nan | 564 | 0.9933343034678412 | nan | nan | nan | nan | nan | nan |


## C47-C Screening decisions, S1 (descriptive thresholds; the decision rule is fixed)

| rule | units | promoted | true_promotion | false_promotion | false_rejection | true_rejection | inconclusive | rule_unavailable | precision | recall | false_promotion_prop | false_rejection_prop | sign_agreement |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 564 | 320 | 312 | 8 | 24 | 66 | 154 | 0 | 0.975 | 0.9285714285714286 | 0.025 | 0.0714285714285714 | 0.9769503546099292 |
| 0.01 | 564 | 301 | 298 | 3 | 38 | 71 | 154 | 0 | 0.9900332225913622 | 0.8869047619047619 | 0.0099667774086378 | 0.1130952380952381 | 0.9769503546099292 |
| 0.02 | 564 | 275 | 275 | 0 | 61 | 74 | 154 | 0 | 1.0 | 0.8184523809523809 | 0.0 | 0.181547619047619 | 0.9769503546099292 |
| 0.03 | 564 | 240 | 240 | 0 | 96 | 74 | 154 | 0 | 1.0 | 0.7142857142857143 | 0.0 | 0.2857142857142857 | 0.9769503546099292 |
| decision | 564 | 267 | 266 | 1 | 70 | 73 | 154 | 0 | 0.99625468164794 | 0.7916666666666666 | 0.0037453183520599 | 0.2083333333333333 | 0.9769503546099292 |
| registered | 564 | 216 | 215 | 1 | 42 | 51 | 127 | 128 | 0.9953703703703703 | 0.8365758754863813 | 0.0046296296296296 | 0.1634241245136186 | 0.9769503546099292 |


These are empirical screening-performance proportions relative to later development-fold criteria, not formal type-I/II error rates.


## C47-D Selection regret and optimism

| strategy | sets | mean_rel_regret | median_rel_regret | worst_rel_regret | selection_accuracy | mean_optimism |
|---|---|---|---|---|---|---|
| LOFO_F1 | 64 | 0.0008 | 0.0 | 0.0257 | 0.7812 | -0.0001 |
| LOFO_F2 | 64 | 0.0025 | 0.0 | 0.0283 | 0.7188 | -0.0021 |
| LOFO_F3 | 64 | 0.0 | 0.0 | 0.0004 | 0.8906 | 0.0003 |
| LOFO_F4 | 64 | 0.0001 | 0.0 | 0.0018 | 0.8281 | 0.0057 |
| S1 | 64 | 0.0008 | 0.0 | 0.0257 | 0.7812 | -0.0001 |
| S1@F3F4 | 64 | 0.0008 | 0.0 | 0.0204 | 0.7812 | -0.0021 |
| S1@F4 | 64 | 0.0009 | 0.0 | 0.0205 | 0.75 | -0.0039 |
| S2 | 64 | 0.0001 | 0.0 | 0.0039 | 0.8281 | -0.0043 |
| S2@F4 | 64 | 0.0002 | 0.0 | 0.0053 | 0.7969 | -0.0062 |
| S3 | 64 | 0.0001 | 0.0 | 0.0053 | 0.8281 | -0.0054 |


The retrospective oracle (best on the evaluation folds) is not an available prospective rule.


## C47-E Screening strategies

| strategy | kind | discovery | evaluation | units | promoted | precision | false_promotion_prop | false_rejection_prop | preservation_strict | nonbaseline_promoted | nonbaseline_preservation_strict | nonbaseline_false_promotion_strict | nonbaseline_false_rejection | median_rel_regret | worst_rel_regret | mean_ranking_spearman | screening_cost_share | expected_cost_share_per_candidate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | chronological | F1 | F2,F3,F4 | 564 | 267 | 0.99625468164794 | 0.0037453183520599 | 0.2083333333333333 | 0.8498402555910544 | 160 | 0.7125 | 0.2875 | 0.2244897959183673 | 0.0 | 0.0257217862580241 | 0.9141358641358642 | 0.1915118366125312 | 0.5742535735353222 |
| S2 | chronological | F1,F2 | F3,F4 | 564 | 288 | 0.9930555555555556 | 0.0069444444444444 | 0.1898016997167138 | 0.9727891156462584 | 112 | 0.9821428571428572 | 0.0178571428571428 | 0.3604651162790697 | 0.0 | 0.0039056649483784 | 0.9128306589244092 | 0.3896498114141766 | 0.7013179928197033 |
| S3 | chronological | F1,F2,F3 | F4 | 564 | 296 | 1.0 | 0.0 | 0.1518624641833811 | 0.9801324503311258 | 121 | 0.9834710743801652 | 0.0165289256198347 | 0.2958579881656805 | 0.0 | 0.0052539198449536 | 0.9225636342823844 | 0.6678136700011362 | 0.8421525949650789 |
| S1@F3F4 | chronological, common population with S2 | F1 | F3,F4 | 564 | 290 | 1.0 | 0.0 | 0.178470254957507 | 0.926517571884984 | 160 | 0.86875 | 0.13125 | 0.191860465116279 | 0.0 | 0.0203872563518145 | 0.9212927697302696 | 0.1915118366125312 | 0.6072238355174354 |
| S1@F4 | chronological, common population with S3 | F1 | F4 | 564 | 289 | 1.0 | 0.0 | 0.1719197707736389 | 0.9233226837060704 | 160 | 0.85 | 0.15 | 0.1952662721893491 | 0.0 | 0.020488709849396 | 0.9089878871128872 | 0.1915118366125312 | 0.6057903458660392 |
| S2@F4 | chronological, common population with S3 | F1,F2 | F4 | 564 | 287 | 0.9965156794425089 | 0.0034843205574912 | 0.1805157593123209 | 0.9727891156462584 | 112 | 0.9821428571428572 | 0.0178571428571428 | 0.3491124260355029 | 0.0 | 0.0052539198449536 | 0.906062166999667 | 0.3896498114141766 | 0.7002358116342675 |
| LOFO_F1 | descriptive, NOT a deployable chronological protocol | F1 | F2,F3,F4 | 564 | 267 | 0.99625468164794 | 0.0037453183520599 | 0.2083333333333333 | 0.8498402555910544 | 160 | 0.7125 | 0.2875 | 0.2244897959183673 | 0.0 | 0.0257217862580241 | 0.9141358641358642 | 0.1915118366125312 | 0.5742535735353222 |
| LOFO_F2 | descriptive, NOT a deployable chronological protocol | F2 | F1,F3,F4 | 564 | 300 | 0.9866666666666668 | 0.0133333333333333 | 0.1542857142857142 | 0.9426751592356688 | 132 | 0.9015151515151516 | 0.0984848484848484 | 0.2958579881656805 | 0.0 | 0.028348758398759 | 0.7892859744422245 | 0.1981379748016454 | 0.6246603286305574 |
| LOFO_F3 | descriptive, NOT a deployable chronological protocol | F3 | F1,F2,F4 | 564 | 318 | 0.9842767295597484 | 0.0157232704402515 | 0.0821114369501466 | 0.937125748502994 | 164 | 0.8719512195121951 | 0.1280487804878048 | 0.0774193548387096 | 0.0 | 0.0004411291589675 | 0.9046854187479187 | 0.2781638585869596 | 0.6851565766177163 |
| LOFO_F4 | descriptive, NOT a deployable chronological protocol | F4 | F1,F2,F3 | 564 | 323 | 1.0 | 0.0 | 0.035820895522388 | 0.9255014326647564 | 169 | 0.863905325443787 | 0.136094674556213 | 0.0519480519480519 | 0.0 | 0.0018066038472599 | 0.9225636342823844 | 0.3321863299988637 | 0.7146399034215003 |


`precision` counts only decisive outcomes; `preservation_strict` counts promoted-but-inconclusive units as not preserved (registered decision basis, non-baseline units).


LOFO rows select on one fold and evaluate on the others, including earlier folds: descriptive only, not deployable.


## Comparison-family sensitivity

| rule | view | units | promoted | precision | false_promotion_prop | false_rejection_prop | n_clusters |
|---|---|---|---|---|---|---|---|
| 0.01 | all units | 564.0 | 301.0 | 0.9900332225913622 | 0.009966777408637873 | 0.1130952380952381 | 18 |
| 0.01 | family=C3_baselines | 252.0 | 186.0 | 0.989247311827957 | 0.010752688172043012 | 0.026455026455026454 | 3 |
| 0.01 | family=C45_representation | 24.0 | 0.0 | nan | nan | nan | 2 |
| 0.01 | family=C46_temporal | 104.0 | 51.0 | 1.0 | 0.0 | 0.35443037974683544 | 2 |
| 0.01 | family=C4_ensembles | 8.0 | 7.0 | 1.0 | 0.0 | 0.0 | 2 |
| 0.01 | family=C4_graph | 56.0 | 0.0 | nan | nan | nan | 2 |
| 0.01 | family=C4_regime_gating | 16.0 | 16.0 | 1.0 | 0.0 | 0.0 | 2 |
| 0.01 | family=C4_representation | 48.0 | 35.0 | 1.0 | 0.0 | 0.125 | 2 |
| 0.01 | family=C4_residual_correction | 40.0 | 6.0 | 0.8333333333333334 | 0.16666666666666666 | 0.0 | 2 |
| 0.01 | family=C4_status_usefulness | 16.0 | 0.0 | nan | nan | nan | 1 |
| 0.01 | equal family weights | nan | nan | 0.9704301075268816 | 0.029569892473118278 | 0.08431423436697698 | 18 |
| 0.01 | leave-one-family-out range | nan | nan | 0.988-0.993 | 0.007-0.012 | 0.039-0.224 | 18 |
| decision | all units | 564.0 | 267.0 | 0.9962546816479401 | 0.003745318352059925 | 0.20833333333333334 | 18 |
| decision | family=C3_baselines | 252.0 | 152.0 | 1.0 | 0.0 | 0.19576719576719576 | 3 |
| decision | family=C45_representation | 24.0 | 0.0 | nan | nan | nan | 2 |
| decision | family=C46_temporal | 104.0 | 51.0 | 1.0 | 0.0 | 0.35443037974683544 | 2 |
| decision | family=C4_ensembles | 8.0 | 7.0 | 1.0 | 0.0 | 0.0 | 2 |
| decision | family=C4_graph | 56.0 | 0.0 | nan | nan | nan | 2 |
| decision | family=C4_regime_gating | 16.0 | 16.0 | 1.0 | 0.0 | 0.0 | 2 |
| decision | family=C4_representation | 48.0 | 35.0 | 1.0 | 0.0 | 0.125 | 2 |
| decision | family=C4_residual_correction | 40.0 | 6.0 | 0.8333333333333334 | 0.16666666666666666 | 0.0 | 2 |
| decision | family=C4_status_usefulness | 16.0 | 0.0 | nan | nan | nan | 1 |
| decision | equal family weights | nan | nan | 0.9722222222222223 | 0.027777777777777776 | 0.11253292925233853 | 18 |
| decision | leave-one-family-out range | nan | nan | 0.991-1.000 | 0.000-0.009 | 0.163-0.224 | 18 |
| registered | all units | 564.0 | 216.0 | 0.9953703703703703 | 0.004629629629629629 | 0.16342412451361868 | 18 |
| registered | family=C3_baselines | 252.0 | 152.0 | 1.0 | 0.0 | 0.19576719576719576 | 3 |
| registered | family=C45_representation | 24.0 | 0.0 | nan | nan | nan | 2 |
| registered | family=C46_temporal | 104.0 | 0.0 | nan | nan | nan | 2 |
| registered | family=C4_ensembles | 8.0 | 7.0 | 1.0 | 0.0 | 0.0 | 2 |
| registered | family=C4_graph | 56.0 | 0.0 | nan | nan | nan | 2 |
| registered | family=C4_regime_gating | 16.0 | 16.0 | 1.0 | 0.0 | 0.0 | 2 |
| registered | family=C4_representation | 48.0 | 35.0 | 1.0 | 0.0 | 0.125 | 2 |
| registered | family=C4_residual_correction | 40.0 | 6.0 | 0.8333333333333334 | 0.16666666666666666 | 0.0 | 2 |
| registered | family=C4_status_usefulness | 16.0 | 0.0 | nan | nan | nan | 1 |
| registered | equal family weights | nan | nan | 0.9666666666666668 | 0.03333333333333333 | 0.06415343915343916 | 18 |
| registered | leave-one-family-out range | nan | nan | 0.984-1.000 | 0.000-0.016 | 0.074-0.174 | 18 |


## C47-F Temporal heterogeneity (descriptive)

| fold | rows | demand_per_station_bin | departures | arrivals | flow_missing_share | status_unknown_share | reliability_flag_share | empty_share | full_share | fold_a | fold_b | activity_wasserstein | demand_ratio | profile_corr | status_js_distance | B09_station_mae_wasserstein | B09_station_mae_spearman | single_fold_sign_agreement | single_fold_gain_spearman | units | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | [17376,20352) | 0.9382511973381042 | 0.9393808841705322 | 0.9371214509010316 | 0.0 | 0.005902777891606 | 0.0130348345264792 | 0.0359770937320428 | 0.0584783049587056 | F1 | month | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| F2 | [20352,23232) | 1.064610242843628 | 1.066681981086731 | 1.062538504600525 | 0.0 | 0.0072337961755692 | 0.0405862256884574 | 0.0286193529583211 | 0.0696957155348294 | F2 | month | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| F3 | [23232,26208) | 1.0867154598236084 | 1.0884333848953247 | 1.084997534751892 | 0.0 | 0.0048795924521982 | 0.0096586588770151 | 0.0315225447650863 | 0.0561073945613874 | F3 | month | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| F4 | [26208,29184) | 1.1073204278945925 | 1.1086394786834717 | 1.106001377105713 | 0.0 | 0.0049224351532757 | 0.0153841851279139 | 0.0348120972945623 | 0.0570907814873899 | F4 | month | nan | nan | nan | nan | nan | nan | nan | nan | nan | nan |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | F1 | F2 | 0.2527182447987919 | 1.134675145149231 | 0.9152061594852202 | 0.0256988719042674 | 0.035345730482535 | 0.9857583512210772 | 0.9078014184397164 | 0.8897319247260872 | 564.0 | nan |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | F1 | F3 | 0.2970404974316868 | 1.1582350730895996 | 0.9720187746402764 | 0.0115344152747635 | 0.0611413851879724 | 0.9814041190306382 | 0.973404255319149 | 0.935373515138158 | 564.0 | nan |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | F1 | F4 | 0.3381933238644464 | 1.1801960468292236 | 0.9899623405878274 | 0.0037708815629757 | 0.0483133472197799 | 0.9662705043545168 | 0.973404255319149 | 0.943101702856734 | 564.0 | nan |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | F2 | F3 | 0.0488058176163274 | 1.0207635164260864 | 0.9693228360676256 | 0.0245695849647526 | 0.0263757155146115 | 0.9826190157076498 | 0.9202127659574468 | 0.9495693277767616 | 564.0 | nan |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | F2 | F4 | 0.0864546220120974 | 1.0401179790496826 | 0.9351357578916982 | 0.0260640192396369 | 0.0148696651860377 | 0.9646902324237724 | 0.9166666666666666 | 0.9532129602657844 | 564.0 | nan |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | F3 | F4 | 0.0497796194038043 | 1.0189608335494995 | 0.9829577971180774 | 0.0080968727294698 | 0.0142231829499151 | 0.9674075606996948 | 0.9858156028368794 | 0.9781620170342528 | 564.0 | nan |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | association | activity_wasserstein | nan | nan | nan | nan | nan | nan | 0.0579771035652448 | nan | nan | descriptive Spearman over the 6 fold pairs (dependent; not inferential) |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | association | profile_corr | nan | nan | nan | nan | nan | nan | 0.8986451052612952 | nan | nan | descriptive Spearman over the 6 fold pairs (dependent; not inferential) |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | association | status_js_distance | nan | nan | nan | nan | nan | nan | -0.8406680016960503 | nan | nan | descriptive Spearman over the 6 fold pairs (dependent; not inferential) |
| nan | nan | nan | nan | nan | nan | nan | nan | nan | nan | association | B09_station_mae_wasserstein | nan | nan | nan | nan | nan | nan | -0.0579771035652448 | nan | nan | descriptive Spearman over the 6 fold pairs (dependent; not inferential) |


## Decision

| strategy | criterion | value | threshold_met |
|---|---|---|---|
| S1 | promoted non-baseline units with an evaluable outcome | 160 | True |
| S1 | independent clusters (family x task) | 15 | True |
| S1 | preservation P(favourable / promoted), inconclusive = not preserved | 0.7125 | False |
| S1 | false-promotion proportion (fails the registered criterion) | 0.2875 | False |
| S1 | false-rejection proportion | 0.22448979591836735 | True |
| S1 | median relative selection regret (non-baseline sets) | 0.0 | True |
| S1 | worst relative selection regret (non-baseline sets) | 0.0124661247319731 | True |
| S1 | consistency across tasks (>= 5 promoted) | arrivals: 0.73/0.27; departures: 0.69/0.31 | False |
| S1 | consistency across evidence classes (>= 5 promoted) | architectural_ablation: 0.00/1.00 (n=2); proxy_probe: 0.68/0.32 (n=134); stacking: 0.96/0.... | False |
| S1 | robust to leaving out any family | 1/8 | False |
| S1 | baseline-ranking comparisons (reported separately, not decisive) | preservation 0.993, false rejection 0.196, promoted 153 | nan |
| S2 | promoted non-baseline units with an evaluable outcome | 112 | True |
| S2 | independent clusters (family x task) | 15 | True |
| S2 | preservation P(favourable / promoted), inconclusive = not preserved | 0.9821428571428571 | True |
| S2 | false-promotion proportion (fails the registered criterion) | 0.017857142857142856 | True |
| S2 | false-rejection proportion | 0.36046511627906974 | False |
| S2 | median relative selection regret (non-baseline sets) | 0.0 | True |
| S2 | worst relative selection regret (non-baseline sets) | 0.0039056649483784 | True |
| S2 | consistency across tasks (>= 5 promoted) | arrivals: 0.98/0.02; departures: 0.98/0.02 | True |
| S2 | consistency across evidence classes (>= 5 promoted) | architectural_ablation: nan/nan (n=0); proxy_probe: 0.98/0.02 (n=99); stacking: 1.00/0.00 ... | True |
| S2 | robust to leaving out any family | 8/8 | True |
| S2 | baseline-ranking comparisons (reported separately, not decisive) | preservation 0.967, false rejection 0.028, promoted 182 | nan |
| S3 | promoted non-baseline units with an evaluable outcome | 121 | True |
| S3 | independent clusters (family x task) | 15 | True |
| S3 | preservation P(favourable / promoted), inconclusive = not preserved | 0.9834710743801653 | True |
| S3 | false-promotion proportion (fails the registered criterion) | 0.01652892561983471 | True |
| S3 | false-rejection proportion | 0.2958579881656805 | False |
| S3 | median relative selection regret (non-baseline sets) | 0.0 | True |
| S3 | worst relative selection regret (non-baseline sets) | 0.0006465943579463 | True |
| S3 | consistency across tasks (>= 5 promoted) | arrivals: 0.98/0.02; departures: 0.98/0.02 | True |
| S3 | consistency across evidence classes (>= 5 promoted) | architectural_ablation: nan/nan (n=0); proxy_probe: 0.98/0.02 (n=108); stacking: 1.00/0.00... | True |
| S3 | robust to leaving out any family | 8/8 | True |
| S3 | baseline-ranking comparisons (reported separately, not decisive) | preservation 0.978, false rejection 0.017, promoted 181 | nan |
| S1 vs S2 (F3-F4) | S1 not materially worse than S2 on identical non-baseline units and folds | preservation S1 0.869 vs S2 0.982; false promotion S1 0.131 vs S2 0.018; units 312 | False |
| RECOMMENDATION | decision ladder (registered) | Full four-fold evaluation without preliminary promotion for principal candidates (screenin... | nan |


**Recommendation:** Full four-fold evaluation without preliminary promotion for principal candidates (screening not shown reliable or evidence insufficient); single- or two-fold runs only as non-decisive diagnostics

S1 not acceptable; S2 not acceptable; S3 not acceptable. architectural-branch ablations (graph / residual propagation): 2 promoted of 56 on F1 -> no evidence that screening is reliable for this class. retrospective development-fold screening reliability; not a prospective guarantee for unseen architectures


## Explanation for the professor

We asked whether an improvement seen on one chronological development fold predicts improvements on the later folds. Using every existing multi-fold comparison, we simulated a fixed screening rule (registered C2 criterion where day-level statistics exist, otherwise >= 1% on every primary metric), and checked each promotion or rejection against the registered outcome on the remaining folds. The criteria for acceptable screening were fixed before the outcomes were computed, and the decision follows a pre-registered ladder that defaults to the more conservative strategy when evidence is sparse or inconclusive. Whatever the outcome, the principal C5 architecture comparisons and contribution ablations are evaluated on all four folds; screening only decides which minor variants reach that stage. The estimates describe this project's past comparisons; they do not guarantee how screening will behave for new neural architectures.
