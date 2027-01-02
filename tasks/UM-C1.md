# UM-C1 — Deep model-independent scientific investigation (task file)

Owner: Claude (implementation and execution on Colab L4 by Amine's browser session). Reviewer: ChatGPT (independent review of the C1 handoff). Decision: Amine.

## Scope and frozen rules

- Training rows only, `[0, 29184)` (2024-11-01 to 2025-08-31 UTC). Validation and test outcomes are never loaded (`C1Data` slices the cache at `TRAIN_END`; tested in `tests/test_research.py`).
- Chronological discovery D = `[0, 19488)` (203 days) and confirmation C = `[19488, 29184)` (101 days); stability blocks B1-B4 = 4 x 76 days. Learned references, graphs, bins, clusters and tables are fitted on D and scored on C unless explicitly a per-block stability refit.
- UM-C0-003 contract unchanged: primary flow target = bin ending at t+h; status = class at t+h with `classification_valid_24h`; reliability bits as-of origin; weather excluded.
- No forecasting-model training, gradient-conflict analysis, HOA or hyperparameter optimisation. Closed-form linear information and plug-in entropy tables are diagnostic references only.
- Statistics: station-cluster bootstrap (1,000) for ratios and paired contrasts, block (B1-B4) replication, permutation / seasonal-Poisson / placebo-time / distance-matched nulls, BH-FDR 5% within each screen. Every finding is a candidate hypothesis, not a confirmed mechanism; no causal redistribution claim.
- Budget: <= 10 compute units and ~3.5 h L4 wall-clock, whichever first; runner ceiling 150 min per session (checkpoint and resume, never silent scope reduction). Priority A, B, E, then C, D, then F, G.
- Pilot: `UM-C1-001_results.zip` was not available locally. If it exists in `MyDrive/UM-C1-001/` the notebook inspects it; otherwise the limitation is recorded and a light GPU-vs-CPU loader equivalence check (7 train origins x 3 window specs) runs before any analysis.

## Execution

Upload `outputs/UM-C1_upload/c1_package.zip` to `MyDrive/UM-C1-001/`, open `Urban_Mobility_Research.ipynb` on the existing L4 runtime, Run all. Outputs: `MyDrive/UM-C1/results/<experiment>/{prereg.json,result.json,*.npz}`, `figures/*.png|pdf`, `status.json`, `run_log.txt`, `discovery_register.csv`, `dashboard.md`; archive `MyDrive/UM-C1/UM-C1_review.zip`.

## Pre-registration (written to `prereg.json` before each run)

### UM-C1-A Temporal intelligence

- Question: Which historical time scales and temporal dependencies carry potentially useful information per task and horizon?
- H-A1: relevant memory (lookback knee) differs across horizons — minimum effect / decision rule: median OOS lookback knee differs by >= 2x between h=1 and h=12
- H-A2: stations have heterogeneous temporal dependence (stable groups) — minimum effect / decision rule: silhouette >= 0.25 and discovery->confirmation cluster consistency >= 0.70
- H-A3: short-term and periodic (same-slot previous days) information are complementary — minimum effect / decision rule: median OOS R2 gain of seasonal lags over raw16 >= 0.005 with station-bootstrap CI > 0 and positive in discovery
- H-A4: part of raw dependence disappears after removing training-only seasonal reference — minimum effect / decision rule: median seasonal-null share of raw lag-1 ACF >= 0.5
- Variables: departures/arrivals per 15-min bin, flow_time_valid; status reliability for sensitivity
- Population: all 1,200 stations, training rows only; discovery [0,19488) fit, confirmation [19488,29184) out-of-block; linear-information on an activity-stratified 240-station sample (seed 0)
- Measurements: masked ACF/PACF-free YW linear information; periodogram; Morlet CWT (3 documented stations); conditional MI
- Controls: Poisson draws from the discovery seasonal reference (seasonality-preserving null); CMI at a 28-day same-slot shift; identical masks across representations
- Uncertainty: station bootstrap (1,000) for medians; 4 chronological blocks for stability; BH-FDR 5% for per-station tests
- Acceptance: candidate only if magnitude criterion met, control does not explain it, and same direction in discovery and confirmation
- Budget: < 6 min L4
- Limitations: OD counts are a training-period aggregate (start and end in training) and cannot be refit per block from the package

### UM-C1-B Spatial intelligence

- Question: Which spatial relationships describe mobility dependence beyond proximity and shared seasonality?
- H-B1: geographic and OD graphs are complementary (low overlap, OD edges carry out-of-block association beyond distance) — minimum effect / decision rule: Jaccard(geo, OD) < 0.5 and OD-edge confirmation factor-adjusted correlation exceeds distance-matched control by >= 0.02 (CI > 0)
- H-B2: some distant stations are more strongly associated than near ones — minimum effect / decision rule: >= 10% of residual-graph edges beyond 2 km and their confirmation correlation exceeds distance-matched controls by >= 0.02 (CI > 0)
- H-B3: raw correlations are inflated by common seasonality — minimum effect / decision rule: median raw minus residual correlation >= 0.05 at <= 1 km
- H-B4: spatial relationships differ across mobility regimes beyond sampling noise — minimum effect / decision rule: mean between-regime Jaccard < mean within-regime split-half Jaccard by >= 0.05
- Variables: hourly residual flows (discovery daytype x slot reference), 15-min departure/arrival residuals, training OD counts, distances
- Population: all station pairs (exhaustive linear screening, 1,438,800 ordered pairs); nonlinear MI only on screened edges + matched controls
- Measurements: top-10 graphs; Jaccard overlap; reciprocity; components; Louvain communities; Moran's I; distance-dependence curves
- Controls: distance-matched non-neighbour pairs; out-degree-preserving random graphs; permutation null for Moran's I; split-half (odd/even day) within-regime graphs vs between-regime graphs; selection on discovery, strength on confirmation
- Uncertainty: cluster bootstrap over source stations (1,000); permutation null (199) for Moran's I
- Acceptance: candidate only if criterion met on confirmation (out-of-block) data and control does not explain it
- Budget: < 6 min L4

### UM-C1-E Disruption intelligence

- Question: What changes around reported station closures, unreliable observations and reopenings?
- H-E1: during a reported closure, nearby stations' flows rise relative to matched normal periods — minimum effect / decision rule: relative neighbour effect >= 2% with cluster-bootstrap CI excluding 0, pre-trend CI including 0, same sign in discovery and confirmation, placebo-time CI including 0
- H-E2: OD-coupled neighbours respond differently from geographic neighbours — minimum effect / decision rule: OD minus geo relative effect CI excludes 0 (joint bootstrap)
- H-E3: responses depend on duration, distance, activity and time of day (decay with distance) — minimum effect / decision rule: effect at <= 0.5 km minus effect at 1-2 km CI excludes 0
- H-E4: stale observations, feed problems and reported closures are different mechanisms (own-trip O/E differs) — minimum effect / decision rule: own-station trip O/E during reported closure and during stale-only periods differ with non-overlapping CIs
- Variables: reliability bits at instant t (input-visible), 15-min flows, discovery seasonal reference, distances, training OD
- Population: reported-closure episodes >= 2 h fully inside training with a clean 24 h pre-period and operational 2 h pre-period; neighbours: geo = 5 nearest within 1 km (pre-registered), OD = top-5 by symmetric training OD, rings to 2 km
- Measurements: difference-in-differences: neighbour residual flow minus the mean of up to 8 same-slot placebo windows (+-1..4 weeks) with no closure at the closed station; relative effect = sum DiD / sum expected flow during the closure (<= 24 h)
- Controls: matched placebo periods; placebo event times (+3 days, no closure); far (3-8 km) activity-decile-matched stations at the same event times; pre-event trend; overlapping-closure exclusion
- Uncertainty: cluster bootstrap over closed stations (1,000 resamples)
- Acceptance: candidate only when all listed criteria hold; otherwise inconclusive or rejected; confirmed tiers never decide status
- Budget: < 8 min L4

### UM-C1-C Multi-task intelligence

- Question: Which tasks share information and which contain distinct mechanisms?
- H-C1: arrivals and departures share deseasonalised variation — minimum effect / decision rule: median hourly residual corr(dep, arr) after network-factor removal >= 0.10, CI > 0, positive in confirmation
- H-C2: inventory/status carries information about future flows not in flow history (demand censoring at empty/full) — minimum effect / decision rule: daytime departures at empty minus mid-fill <= -10% of expected departures (CI excludes 0) and arrivals at full likewise
- H-C3: cross-task information depends on horizon — minimum effect / decision rule: information gain of fill bin over class differs between h=1 and h=12 (non-overlapping CIs)
- H-C4: empty/full transitions behave differently from normal conditions — minimum effect / decision rule: recent net-flow residual adds >= 0.005 bits beyond class and fill (CI > 0)
- Variables: departure/arrival residuals, bikes and docks at status instants, status class with cls_valid, age, reliability
- Population: training; operational origins for status-conditioned analyses; jointly valid task cells
- Measurements: residual correlations and lead-lag CCF; conditional mean residual by fill bin; plug-in conditional cross-entropy (fit discovery, score confirmation); transition matrices; inventory balance residual between consecutive fresh observations
- Controls: calendar-conditioned residuals (discovery reference; same-block reference for the fill-conditioned contrast); mid-fill (0.3-0.7] reference bin; daytime-only strata; station-activity stratification via per-station clusters
- Uncertainty: cluster bootstrap over stations (1,000)
- Acceptance: candidate only if the criterion holds on confirmation (out-of-block) data
- Budget: < 5 min L4

### UM-C1-D Regime intelligence

- Question: Are temporal/spatial mechanisms stable or do they change across identifiable conditions?
- H-D1: short-term residual dependence differs across time-of-day/day-type regimes — minimum effect / decision rule: AM-peak minus night median lag-1 residual ACF |diff| >= 0.05 with CI excluding 0, same sign in confirmation
- H-D2: high- and low-activity periods have different temporal signatures — minimum effect / decision rule: high minus low network-anomaly hours |diff| >= 0.05, CI excluding 0, same sign in confirmation
- H-D3: some stations show structural changes not explained by calendar seasonality or reported closures — minimum effect / decision rule: >= 5% of stations with an FDR-significant, abrupt (step SSE <= 0.8 x linear-trend SSE) level shift >= 0.25 log-share not coincident with a closure-fraction change
- Variables: flows, discovery residuals, local calendar, reported-closure bit
- Population: training; complete local days (DST-change and partial days excluded) for day regimes and change points
- Measurements: pooled lag-1 residual autocorrelation by regime; k-means day-profile regimes (fit discovery, assign confirmation) vs calendar labels (ARI); CUSUM single-change statistic on deseasonalised log activity share with week-block permutation p-values, BH-FDR
- Controls: calendar-defined regimes; week-block permutation null; closure-fraction change at the detected date
- Uncertainty: station bootstrap for medians; permutation for change points
- Acceptance: candidate only if criteria hold; empirical regimes count as distinct only if ARI with calendar < 0.8 and assignment is stable
- Budget: < 4 min L4

### UM-C1-F Representation intelligence

- Question: Which representations preserve potentially relevant temporal and spatial information efficiently?
- H-F1: a compact multi-resolution representation retains most linear information of a 7-day raw window — minimum effect / decision rule: multires_42 skill >= 95% of raw_672 at every horizon
- H-F2: low-order Fourier truncation loses short-horizon information — minimum effect / decision rule: fourier96_8 skill < 80% of raw_96 at h=1
- H-F3: event-based status features (time in state, time since closure, staleness) add information beyond class and fill — minimum effect / decision rule: >= 0.005 bits gain with CI > 0
- H-F4: a missing last hour removes a large share of short-horizon information — minimum effect / decision rule: >= 30% relative skill loss at h=1
- H-F5: station behavioural profiles are stable enough to serve as station embeddings — minimum effect / decision rule: re-identification >= 0.8
- Variables: discovery-referenced residual flows; status class, fill, reliability bits; seasonal profiles; static/graph descriptors
- Population: linear information: 240 activity-stratified stations x 2 channels; status: all station-origins (fit discovery, score confirmation)
- Measurements: out-of-block skill vs seasonal reference; dimension and memory cost; plug-in conditional cross-entropy; PCA re-identification
- Controls: identical sample, masks and target for every representation; raw-window family as reference
- Uncertainty: station bootstrap; joint station-cluster bootstrap for cross-entropy gains
- Acceptance: representations are shortlisted, not selected; any choice requires C5 model-based confirmation
- Budget: < 4 min L4

### UM-C1-G Predictability intelligence

- Question: Which targets, stations, conditions and horizons appear easier or harder to predict?
- H-G1: 15-min station flows are dominated by Poisson-like sampling noise around the calendar reference — minimum effect / decision rule: median Poisson share >= 0.7
- H-G2: counts are overdispersed relative to Poisson within calendar cells — minimum effect / decision rule: median dispersion >= 1.2
- H-G3: status persistence is high at short horizons and decays with horizon — minimum effect / decision rule: P(same class) h=1 >= 0.9 and decreasing
- H-G4: stale/unreliable origins carry less status information — minimum effect / decision rule: stale-origin CE minus fresh-origin CE >= 0.05 bits with CI > 0
- H-G5: stations form stable difficulty groups — minimum effect / decision rule: D-centroid consistency on confirmation >= 0.7
- Variables: flows, discovery reference, status class with cls_valid, reliability bits
- Population: all stations; training; discovery fit, confirmation scoring where a fit is involved
- Measurements: zero fraction vs Poisson-expected; dispersion index; Poisson share of residual variance (difficulty proxy); persistence curves; plug-in conditional cross-entropy; onset rates; k-means difficulty groups
- Controls: Poisson expectation from the same reference; fresh-origin comparison for stale origins; identical label masks
- Uncertainty: station bootstrap
- Acceptance: difficulty proxies are descriptive; no claim of intrinsic unpredictability
- Budget: < 3 min L4
