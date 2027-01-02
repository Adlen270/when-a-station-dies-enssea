# ChatGPT independent review: C4 results (26 December 2026)

## Acceptance and limits

Accept execution completion: all 11 investigations done; ZIP integrity passed; 72/72 contract checks; 92 completed prediction artifacts; 39 findings = 5 supported candidates, 9 requires C5 confirmation, 12 inconclusive, 12 descriptive, 1 rejected. No confirmatory finding. No final test or official validation outcomes used in C4 under the reported contract. Actual ending CU balance absent. Prior failed-session cost not fully captured by duration ledger.

## High-priority candidates

1. C4-A2: previous-fold-fit convex recurrent/seasonal blend improves B09 mean MAE by 2.518% averaged over 24 fold/task/horizon comparisons (F2-F4), all positive; 3/3 folds. Fixed equal B05/B09 weights improve 2.789% on average over all four folds, but one comparison slightly worse. Evaluate against B05 as well as B09. Oracle 48.6% is nondeployable. Horizon head / seasonal fallback is defensible.
2. C4-B3: multires +3.499% mean MAE vs identity+profile linear Poisson probe; all 4 folds favorable. C4-B4 deviation +2.053%; deseason +3.580%; all features +5.061%. Probes remain worse than B09 on average (multires -9.373%, all -7.587% relative gain vs B09), so add representations to identically trained temporal model, not replace GRU.
3. C4-G2: previous-fold dispersion calibration yields ~1.6% relative log-score gain for B09 mean over Poisson; not MAE improvement or proof end-to-end NB superior. Add post-hoc NB calibration first, then matched count likelihood if time. Check coverage, interval width and proper scores.
4. C4-E1/G4: rare state transitions are difficult (15-minute transition recall 0.267 in report), B09 does not beat persistence on Brier beyond 15 minutes. Test persistence-anchored transition probabilities with task-specific status loss/calibration; register rejection refers to GRU superiority, not evidence against an untested persistence-anchored head.
5. C4-H1/H3: origin-visible closure associated error +18.1% in report. Frozen corruption B09 flow MAE ~15.26% worse on 3-hour network gap, averaged across arrivals/departures. Random missing 20% ~2.0% worse. Masking latest hour both inputs increases status Brier ~114-135% in F1/F3, whereas flow MAE ~3.99% on average. Test mask-aware reliability inputs and train-time augmentation against same encoder/seed and corruption draws, plus natural outages. Association is not causal redistribution.

## Negative or weak evidence

- True graph increment compared with random controls only 0.10% geo, 0.10-0.11% OD, 0.22% functional, 0.23% residual on MAE; alternating-week corrections retrospective. None meets 1% threshold. Own-only gains 0.41-0.55%, including random gains ~0.28-0.30%. Frozen STGCN self-only slightly improves MAE (~0.45%); Graph WaveNet self-only degrades ~5.54%. OOD changes cannot establish retrained graph necessity. If testing graph, use cheap sparse train-fold graph branch vs self-only, shuffled, parameter-matched controls. No dense learned multigraph by default.
- Multi-task: 150 steps, F1 inner holdout, 48 origins, single seed. Shared vs single loss changes: departures +3.09%, arrivals +2.98%, status +5.58% (worse); residual dependence 0.212 after common factors not transfer benefit. Four gradient snapshots show flow tasks often aligned, status mixed. Compare two-flow sharing with separate status vs full separation if justified. Loss scaling, clipping and head initialization are possible confounds. D warning from np.nanmean on all-masked origin/station slices: 32 reported finite dependence rows, valid pair mask excludes nonfinite source cells, so warning alone not invalidation. Verify before relying on precise correlations; scalar conversion for logging only.
- Regime gate calendar +2.026%, calendar x demand anomaly +2.164% vs B09 (retrospective). Increment over calendar only ~0.138 percentage points; previous-fold convex blend stronger chronological evidence. No dynamic experts without incremental chronological gain.
- C3B single-fold comparisons not definitive. Frozen reproduction tolerance allows ~1.6% maximum relative error on some graph runs: use original clean inference reference in interventions. Artifact coverage incomplete, not failed contract.

## Proposed C5 order (not launched)

A. Cheap confirmation: fixed/previous-fold-fit seasonal + GRU blend against both constituents on same populations, per task/horizon, no later observations in earlier weights.
B. Matched GRU temporal variants, one change at a time: multi-resolution, deviation-from-profile; combine only if individual gains replicate. Match epochs, seeds, parameter budget, masks and loss.
C. Reliability masks + missing-input augmentation and fallback on best temporal contender; clean noninferiority and predeclared corruption/disruption subgroup gain.
D. Separate status transition head vs persistence and GRU on macro-F1, Brier/log loss, transition recall. NB calibration on flows; separately assess uncertainty.
E. Optional lightweight train-fold graph residual branch, matched no-graph and randomized topology controls; never train on evaluated residuals. Optional two-flow MTL under matched budget. No mandatory adaptive multigraph or dynamic regimes absent incremental results.

Apply registered C2 population, paired comparisons, temporal/spatial sensitivity and multiplicity rules; C4 intervals exploratory. F1-F4 used for discovery; official validation still reserved for capped confirmation, test for frozen final architecture only. Strong reliable temporal forecasts are first priority, graph only if it earns its place; graph comparison already satisfies course requirement. Report negative findings and retain project title as a research question, not a graph-win claim.
