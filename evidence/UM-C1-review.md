# UM-C1 independent preliminary review — 2026-12-24

## Evidence and preservation

- Drive review archive (49,452,987 bytes): private Drive file
- Drive results folder: private Drive file
- Local readable snapshots: `results/UM-C1/drive_snapshot/dashboard.md`, `discovery_register.csv`, `run_log.txt` (text retrieval, not exact raw-byte copies).
- Frozen local code package: `outputs/UM-C1_code_ca2a2e50b8aa98b4.zip`, SHA-256 `ca2a2e50b8aa98b4a26aec6ba503f122274c310ab94e922efe9e28b9136cc0d9`. Source remains in `src/research/` and the master notebook in `notebooks/Urban_Mobility_Research.ipynb`.
- The full archive and figures remain saved in Drive; the archive has not been materialized locally or independently unpacked. No GitHub push is claimed. No GPU rerun performed for this review.

## Observed execution

Dashboard and log agree: all seven investigations completed on NVIDIA L4; 1,200 stations x 29,184 training timesteps; total investigation runtime 4.4 minutes (excluding setup/transfer), maximum reported peak allocated GPU memory 8.16 GB, 49 figure entries. The register contains 33 findings: 17 candidate, 4 inconclusive, 12 rejected. Before/after CU fields are null; obtain the real balance before attributing cost. Local code inspection confirms C1Data loads training rows only, but OD is aggregated across the entire original training period.

## Prioritized scientific interpretation

1. D-F1/D-A3: 42-element multi-resolution proxy vs 672 raw bins yields skill ratios 1.163–1.191; adding same-slot prior-day lags to raw16 gives median OOS R2 gains +0.0129, +0.0151, +0.0195, +0.0317 for 15/30/60/180 min. Prioritize explicit seasonal lags and compact multi-resolution encoder candidates. These are diagnostic linear-reference outcomes, not neural scores or MAE gains; compare at matched history, parameter capacity and seeds later.
2. D-C1/D-C2/D-F3: residual dep/arr correlation after network factor removal ~0.247 discovery/~0.265 confirmation; daytime empty vs mid-fill departure relative residual difference -0.609, full vs mid-fill arrival difference -0.436 at 15 min. Fill over class improves status conditional information by 0.055–0.075 bits; time-in-state adds ~0.009–0.011 bits, while incremental time-since-closure/stale terms are slightly negative in the pooled tables. Prioritize inventory-aware flow inputs and status fill/duration ablation; shared flow model is a hypothesis, not established positive transfer. Observed flow is constrained by availability and does not measure unmet demand.
3. D-E1/D-E2/D-E3/D-E4: geographic-neighbor closure-associated relative DiD ~+0.283 (95% interval 0.238–0.332), but pre-period imbalance ~+0.099 and discovery/confirmation heterogeneity make causal redistribution inconclusive. OD neighbor statistic +0.088 vs geographic +0.283; OD neighbors are farther, so do not promote OD weighting solely from this. Ring effects decline 0.382, 0.202, 0.125, 0.089 over distances 0–0.25, 0.25–0.5, 0.5–1, 1–2 km. Separate closure and staleness channels; evaluate geographic/OD/matched distance alternatives and onset vs ongoing with event clustering and placebo checks.
4. D-B1/D-B3: geographic/OD overlap Jaccard 0.155; OD edge confirmation correlation 0.040 vs matched 0.027 (effect 0.013), not sufficient to adopt two graphs. Entire-original-training OD construction means internal confirmation is not independent for graph provenance. Calendar removal reduces raw local-edge correlation median by 0.184. Require fold-local graphs and a temporal-only control before spatial model claims.
5. D-G1/D-G2/D-G3: estimated Poisson share of residual variance 0.783–0.810 is a proxy (not a fundamental noise floor); dispersion index ~1.23–1.28. Status persistence 0.963 at 15 min and 0.902 at 180 min, likely influenced by the majority class. Compare macro-F1, rare-class recall, transitions and calibration against persistence. Count losses may be tested but NB not justified by modest overdispersion alone.
6. Negative evidence: do not prioritize a learned regime module, nonlinear graph discovery, long-distance edge expansion or horizon-specific lookback solely from C1. All four regime findings rejected under registered criteria. D-G4 stale origins have lower conditional entropy, not evidence of superior reliability; population selection remains plausible. D-C3 fill gain is not monotonically decreasing across all four horizons; it peaks at 60 min then drops at 180 min.

## Decision

Execution complete; scientific evidence provisionally accepted as exploratory, not causal or model-based confirmation. Move to C2 validation design without repeating all C1. Before C3, implement hard coverage checks, paired RMSE/macro-F1, event-aware and temporal block uncertainty; use fold-local preprocessing, graph construction or honestly restrict the OD graph to periods after its fit; account for spatial dependence in station bootstrap and multiplicity; verify full review archive and record actual compute usage. Preserve the official test outcomes as locked. No model architecture selected yet.
