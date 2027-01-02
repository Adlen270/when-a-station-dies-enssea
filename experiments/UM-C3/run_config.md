# UM-C3 run configuration (frozen before any C3 result)

Registry: `src/baselines/config.py` (`UM-C3-baselines-v1`). Every job records its exact config, code hash, data hash
(cache manifest), split manifest hash, seed and key in `MyDrive/UM-C3/jobs/<model>/<task>/<fold>_s<seed>/config.json`.

| Setting | Value |
|---|---|
| Stations / horizons / tasks | 1,200 / h ∈ {1,2,4,12} (15, 30, 60, 180 min), direct outputs / departures, arrivals, status (independent models) |
| Folds | UM-C2 F1–F4: train [0, E), outer month = scoring only. Rows ≥ 29,184 (official validation/test) never loaded |
| Inner early stopping | last 14 days (1,344 steps) of fold training; fold-inner preprocessing fitted on [0, E−1344); refit on [0, E) with fresh fold preprocessing at the selected epoch / round count |
| Count loss | masked Poisson NLL, μ = softplus + 1e-6, NLL = μ − y log μ (log y! omitted), float32 |
| Status loss | unweighted masked cross-entropy, softmax over (empty, normal, full) |
| Reduction | per horizon: sum over valid cells / valid cells in the effective batch; mean over horizons with ≥ 1 valid cell |
| Neural training | Adam lr 1e-3, no weight decay, grad-clip 1.0, effective batch 16 origins × 1,200 stations, fp16 autocast + GradScaler, micro-batch autotuned (1–16, ≤ 80% VRAM), max 8 epochs, patience 2 |
| Neural inputs (B08–B10, B12) | 24 h history × 32 channels: flow z (2), flow availability (1), status fractions/flags (5), status observed (1), log-age z (1), reliability bits (8), log trips since change (1), class one-hot incl. unknown (4), calendar (9); context: fold-local static (8) + target-time calendar (4 × 9) |
| B11 | same channels, one-week window: patch-16 GRU (42 tokens) + most recent patch + seasonal anchors (target slot −1 day / −1 week per horizon) |
| B12 / B12N | B09 encoder + one residual message layer on the static kNN distance graph / identical layer with self-only aggregation (parameter-matched non-spatial control) |
| B06 | Poisson / reference-class multinomial GLM, Newton–IRLS on GPU over streamed chunks, ridge 1e-4·n (intercept unpenalised), ≤ 25 passes, tol 1e-7, full fold train |
| B07 | XGBoost hist on CUDA, depth 8, lr 0.1, subsample/colsample 0.8, λ 1, 256 bins, ≤ 1,000 rounds, early stop 25 on the inner holdout; QuantileDMatrix from a device DataIter |
| B06/B07 features (64) | lags/sums of both flows (log1p), flow validity, causal seasonal anchors (target slot −1 day, −1 week, mean of −1..−4 weeks), status at t (as neural), class at t+h−96 and 4-week class frequency, target-time calendar, fold-local static |
| Naive | B01 zero / fold-train majority; B02 latest valid bin / current valid class; B03/B04 same target slot −96 / −672 steps; B05 station × day-type × local slot mean / Dirichlet(α = 1) smoothed probabilities; fallbacks → B05 (train-only) |
| Deterministic probabilities | one-hot clipped to [1e-7, 1], renormalised |
| Uncertainty / decisions | paired block bootstrap over pooled outer-month days, 7-day flow / 3-day status blocks, 1,000 draws, seed 0; ≥ 1% gain, CI excludes 0, MAE and RMSE agree, ≥ 3/4 folds, Holm over 4 horizons within comparison × task × metric |
| Seeds | 0 (screening). Three seeds only for configurations promoted after review |
| OOF storage | **compressed float32** values + int16 labels + packed C0 population masks; SHA-256 manifest. Float16 only audited (pilot and every report) until review accepts it |
| Numerics | Poisson rate (softplus + 1e-6) and loss reductions in float32 under fp16 autocast (asserted); NaN/Inf/non-positive rates/invalid probabilities fail the job inside the evaluation population, counted as warnings outside; AMP-skipped steps, non-finite and clipped gradient norms recorded per epoch |
| Convergence records | per job: best epoch / rounds / Newton iterations, stop reason, cap reached while still improving, curves (tables/convergence.csv, figure c3_10). No automatic extension |
| Effective samples | valid target cells per model × task × fold × horizon for inner / holdout / refit / evaluation windows; tabular row counts reconciled with target cells (tables/effective_samples.csv) |
| Pilot verification | micro-batch accumulation gradient equivalence (float32 ≤ 1e-4 relative, fail closed; fp16 difference reported), XGBoost booster device = CUDA (fail closed) and device-wide peak memory, host RSS peak, float16 audit, measured storage, cost of all 156 jobs and of 3-seed confirmation (`pilot/PILOT_REPORT.md`) |

Colab: `outputs/UM-C3_upload/UM-C3_Baselines.ipynb` + `c3_package.zip` (`experiments/UM-C3/build_package.py`).
