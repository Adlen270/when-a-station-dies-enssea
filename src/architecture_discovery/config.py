"""UM-C4.6 final targeted architecture discovery: registry, settings and pre-registration (registered 2026-12-26, before
any C4.6 result). Reuses verified C3 OOF predictions, C4 loaders/features/graphs and C4.5 statistics; changes none of them."""

import hashlib
from pathlib import Path

VERSION = "UM-C46-discovery-v1"
H = (1, 2, 4, 12)
FLOW = ("departures", "arrivals")
FOLDS = ("F1", "F2", "F3", "F4")
ORDER = ("A", "B", "C")                         # owner priority
TITLES = {"A": "C46-A Efficient conditional expert fusion", "B": "C46-B Residual spatial learning",
          "C": "C46-C Multi-scale temporal complementarity"}
FROZEN = {"C3": "28ed78a8cd35b7d2", "C3B": "61b29299a4ca0988", "C4": "36ce623c685b2b22", "C45": "9f88be5886900412"}

SETTINGS = dict(
    units_budget=3.0, units_per_hour=2.73, reserve_minutes=6.0, estimate_margin=1.25,
    folds=FOLDS, run=ORDER, resume=True, c3_dir=None, c3b_dir=None, verify_hashes=True, stations=None, seed=0,
    local_cache=None,                           # None -> /content/c46_local on Colab (verified decompressed mirror)
    load_models=("B02", "B05", "B09"),          # only these C3 OOF arrays are verified and loaded (no C3B needed)
    min_start_minutes=3.0,                      # an investigation needs at least this much budget beyond the reserve to start
    boot=1000, ridge=1e-3, newton_iters=12,
    # A
    gate_fit_cells=100_000, gate_steps=100, gate_lr=0.05, gate_ridge=1e-3,
    # B
    resid_fit_cells=200_000, resid_windows=(1, 4, 12), graph_k=10,
    # C (and C4.5 probe defaults, kept identical)
    fit_days=56, fit_stride=3,
)

BLOCK_LEN = {"departures": 7, "arrivals": 7, "status": 3}
MIN_REL, ALPHA, MIN_FOLDS_A, MIN_FOLDS_B, MIN_FOLDS_C = 0.01, 0.05, 3, 3, 3

PREREG = {
    "A": dict(
        constituents={"departures": ("B05", "B09"), "arrivals": ("B05", "B09"), "status": ("B02", "B05", "B09")},
        constituent_rationale="B05 (seasonal) and B09 (GRU) are the primary pair (C4-A2/A3: complementary by horizon); B02 "
                              "persistence is added for status only because C4-G4 found B09 does not beat persistence beyond 15 min.",
        methods=("strongest", "equal", "horizon_convex", "calendar", "state", "oracle_nondeployable"),
        calendar_vars=("tod_block", "daytype"),
        state_vars=("tod_block", "daytype", "activity_q", "recent_dev", "volatility_t", "age_bin", "avail", "disagreement_t"),
        sample="deterministic stratified sample of gate_fit_cells cells per fit: equal share per earlier fold, equal share per "
               "time-of-day block within a fold, among eligible cells (seed fixed by task, evaluated fold and horizon); identical "
               "cells for horizon_convex, calendar and state",
        schedule="fit F1 -> evaluate F2; fit F1-F2 -> F3; fit F1-F3 -> F4 (one fit per task x evaluated fold x horizon)",
        estimators="strongest: best constituent on the full earlier-fold population (MAE / macro-F1); equal: 1/K; horizon_convex: "
                   "exact grid search over the weight simplex (step 0.01 for 2 models, 0.05 for 3) minimising MAE (flows) or "
                   "mixture log loss (status) on the sample; calendar / state: softmax gate (bias + one embedding per condition "
                   "level), Adam lr 0.05, gate_steps <= 100, ridge 1e-3, bias initialised at the horizon_convex solution (nested); "
                   "disagreement terciles from earlier folds; condition codes from each cell's own fold features (origin-observable)",
        acceptance="state gate beats ALL of: strongest earlier-fold constituent, equal weights, horizon-specific convex blend under "
                   "the C2 rule (flows: MAE and RMSE; status: macro-F1), favourable in 3/3 evaluable folds, Holm over the 3 "
                   "references per task x horizon (intersection: all three must pass). Favourable -> C5 candidate "
                   "(requires_C5_confirmation), never confirmatory.",
        profile_rule="the first fit + full evaluation is timed; if the projected total exceeds the remaining budget (minus reserve, "
                     "x1.25) A stops and records the projection; sample size, steps and model size are never increased."),
    "B": dict(
        base="frozen B09 OOF flow predictions (C3 refit models; F_k predictions from the model trained on [0, E_k))",
        residual="r1[b] = y[b] - B09 prediction for bin b made at origin b (h=1); matured (observed) at every origin t >= b + 1",
        features="own: availability-weighted mean of matured r1 over the last 1, 4, 12 bins + fraction available (4 dims); "
                 "neighbour block: graph-weighted mean of the neighbours' own means (only neighbours with history) + coverage "
                 "(4 dims); every model also gets log1p(B09 prediction). Corrected = max(B09 + gaussian GLM correction, 0)",
        models=("uncorrected", "own", "own+network", "own+rand_deg", "own+rand_dist", "own+geo", "own+od_out", "own+od_in"),
        graphs=("geo", "od_out", "od_in"), controls=("uncorrected", "own", "own+network", "own+rand_deg", "own+rand_dist"),
        exclusion="origins with fewer than 12 bins of in-month residual history (first 3 h of each outer month) are excluded "
                  "uniformly from every comparator and counted; no residual is ever imputed",
        subgroups=("all", "normal", "unreliable", "active_high", "active_low", "disruption"),
        acceptance="a graph correction is a candidate only if it beats EVERY control (uncorrected B09, own-history correction, "
                   "network mean, degree- and distance-matched random graphs) under the C2 rule with MAE AND RMSE, CI, Holm "
                   "over the 5 controls per task x subgroup x horizon x graph (intersection: all five must pass), favourable in "
                   "3/3 evaluable folds (F2-F4)."),
    "C": dict(
        sources={"R": "recent multi-resolution history (means over the last 1 h, 3 h, 6 h, 24 h; 8 dims)",
                 "D": "same time previous day (flows at target bin - 1 day; 2 dims)",
                 "W": "same time previous week (target bin - 7 days; 2 dims)",
                 "Wm": "4-week same-time mean (weekly seasonal level; 2 dims)",
                 "P": "training seasonal profile at the target time (2 dims)"},
        base="I = station level (training mean, 2 dims), included in every predictor",
        predictors=("I", "R", "D", "W", "Wm", "P", "R+P", "R+D", "R+W", "R+Wm", "R+D+W+Wm", "R+P+D+W+Wm"),
        comparisons=(("R+D", "R"), ("R+W", "R"), ("R+Wm", "R"), ("R+P", "R"), ("R+D+W+Wm", "R+D"), ("R+D+W+Wm", "R+W"),
                     ("R+D+W+Wm", "R+Wm"), ("R+P+D+W+Wm", "R+P")),
        prior="C4-B2/B3/B4 measured each source over identity+profile only (standalone); C4-B7 occlusion measured B09's "
              "reliance on the last hour. Not repeated: C46-C measures increments over recent history.",
        subgroups=("all", "active_high", "active_low", "unusual", "usual"),
        acceptance="an added source is retained for a horizon if it beats its simpler matched predictor under the C2 rule (MAE "
                   "AND RMSE, CI, Holm over the 8 comparisons per task x subgroup x horizon, >= 3/4 folds); recommended as a C5 component if retained "
                   "at >= 2 horizons with no registered loss at any horizon."),
}

# Prior evidence (C1-C4.5) for the consolidated evidence-to-architecture matrix; C4.6 findings are added at report time.
COMPONENTS = [
    dict(component="Temporal backbone and multi-scale representation", c46=("C46-C-departures", "C46-C-arrivals"),
         motivation="Demand is dominated by recent level and daily/weekly cycles; a compact multi-resolution history is cheaper than raw long lookbacks.",
         supporting="C1 D-F1/D-A3 multires proxy skill ratio 1.16-1.19; prior-day lags +0.013-0.032 R2; C4-B3 multires +3.5% MAE (4/4 folds); C4-B4 deviation-from-profile +2.05% (4/4)",
         contradictory="C4-B2 seasonal anchors over identity+profile +0.8% (inconclusive)",
         effect="+2-3.5% MAE (linear probes)", replication="4 chronological folds (C4, exploratory bootstrap)", cost="negligible (pooled windows)",
         confounders="linear probes, not neural; overlap with profile", control="GRU on raw recent bins vs multires + deviation channels (matched parameters)",
         prior_decision="prioritise"),
    dict(component="Station embeddings", c46=(),
         motivation="Station-specific levels explain much of what graph models appear to learn (Cini et al. 2023).",
         supporting="Identity/profile features carry most probe skill in C4/C4.5; own-only control rivals graph probes (C45-B)",
         contradictory="no direct embedding ablation yet", effect="not isolated", replication="indirect", cost="N x d parameters",
         confounders="station profile already encodes level", control="model with vs without station embedding (same backbone)",
         prior_decision="prioritise"),
    dict(component="Horizon-specific fusion (seasonal + recurrent)", c46=("C46-A-hconvex",),
         motivation="The seasonal model catches up with / beats the recurrent model at long horizons.",
         supporting="C4-A2 horizon blend +2.52% MAE vs B09 (previous-fold weights, 3/3 folds); C4-A3 B05 >= B09 at 180 min (4/4)",
         contradictory="C4.5-A not run (budget)", effect="+2.52% MAE", replication="3 chronological folds", cost="negligible",
         confounders="weights from one previous fold", control="single recurrent model; equal-weight blend", prior_decision="prioritise"),
    dict(component="Conditional expert gating (observable state)", c46=("C46-A-departures", "C46-A-arrivals", "C46-A-status"),
         motivation="Which forecaster is best may depend on activity, deviations and reliability (Giacomini-White).",
         supporting="C4-F gating +2.0-2.2% (retrospective)", contradictory="C4-F increment over calendar only ~0.14 pp; C1 regime findings rejected",
         effect="unknown chronologically", replication="none chronological before C4.6", cost="small gate",
         confounders="retrospective fitting in C4", control="horizon-specific blend and calendar-conditioned blend", prior_decision="defer"),
    dict(component="Spatial residual propagation", c46=("C46-B-departures", "C46-B-arrivals"),
         motivation="Neighbours may predict unexpected deviations even if raw-count propagation adds little.",
         supporting="C1 D-E1 closure-associated neighbour effects (+0.28, not causal); C4-B6 lagged residual information (retrospective, inconclusive)",
         contradictory="C45-B 0/60 global comparisons; best subgroup gain over controls 0.9%", effect="unknown", replication="none before C4.6",
         cost="sparse aggregation", confounders="shared failures across models (C4-A5 residual corr 0.94)", control="own-residual memory; network-mean and random-graph residual controls",
         prior_decision="defer"),
    dict(component="Multi-graph learning", c46=("C46-B-departures", "C46-B-arrivals"),
         motivation="Geographic and OD relations differ (Jaccard 0.155).",
         supporting="C3B STGCN departures +1.9% vs B09NR (single fold, 37x parameters, epoch mismatch)",
         contradictory="C45-B: no graph beat matched controls; C1 D-B1 OD edge confirmation weak (0.013); C3B AGCRN -4.4/-4.9%",
         effect="<1% over matched controls", replication="single fold / linear probes", cost="high (multiple propagations)",
         confounders="capacity, epochs", control="temporal-only model; matched random graph", prior_decision="defer"),
    dict(component="Own residual memory (error feedback)", c46=("C46-B-own",),
         motivation="Recent forecast errors of the same station may carry information the frozen forecaster does not use.",
         supporting="C4-B6 lagged-residual information (retrospective)", contradictory="C4-B6 inconclusive",
         effect="unknown chronologically", replication="none chronological before C4.6", cost="negligible (running means)",
         confounders="error feedback needs matured targets; frozen B09", control="same backbone without the residual-memory input",
         prior_decision="defer"),
    dict(component="Dynamic regime modelling", c46=("C46-A-calendar",),
         motivation="Regime shifts (events, weather, disruptions) might change dynamics.",
         supporting="C4-F retrospective gating gains", contradictory="C1: all four regime findings rejected; C4-F increment over calendar ~0.14 pp",
         effect="~0.1 pp", replication="retrospective only", cost="moderate", confounders="calendar effects",
         control="calendar-conditioned model", prior_decision="reject for now"),
    dict(component="Selective task sharing", c46=(),
         motivation="Departures and arrivals share demand drivers; status differs.",
         supporting="C45-E flow_shared improved NLL for every task in both seeds (D 1.1/1.7%, A 1.5/6.0%, status CE 3.3/3.8%), matched parameters",
         contradictory="C45-E arrival MAE worse in seed 0; status macro-F1 lower in both seeds; C4-D3 full sharing worse (+3-5.6% loss)",
         effect="loss gains; registered metrics mixed", replication="2 seeds, 300 steps, F1 inner holdout", cost="none (fewer encoders)",
         confounders="short training; loss scaling", control="independent encoders and fully shared encoder (matched parameters)",
         prior_decision="optional challenger"),
    dict(component="Flow prediction heads", c46=(),
         motivation="Counts are sparse and overdispersed; reconstructing structure (Q,p) did not help.",
         supporting="C4-G2 NB/mixture head supported candidate; C1 dispersion index ~1.25", contradictory="C45-C (Q,p)/(Q,N) no accepted gain",
         effect="probabilistic calibration", replication="4 folds (C4)", cost="negligible",
         confounders="MAE favours medians", control="independent non-negative Poisson heads (D, A)", prior_decision="prioritise"),
    dict(component="Status prediction head", c46=(),
         motivation="Status is persistent; transitions are rare.",
         supporting="C1 persistence 0.963 at 15 min; C4-G4 B09 does not beat persistence beyond 15 min (Brier)",
         contradictory="C45-D transition / reliability-aware heads 0/4 horizons meeting all criteria", effect="persistence-level",
         replication="4 folds", cost="negligible", confounders="majority-class dominance",
         control="persistence (B02) and B09 status; separate status head", prior_decision="prioritise"),
]

DECISIONS = ("prioritise", "optional challenger", "defer", "reject for now")
SECONDARY_RULE = ("secondary findings (C46-A-hconvex, C46-A-calendar, C46-B-own): requires_C5_confirmation only if the registered "
                  "pass holds in at least half of their comparisons (tasks x horizons) and none is a registered loss; rejected if "
                  "there is a registered loss and no pass; otherwise inconclusive")


def code_hash(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for p in sorted((root / "src/architecture_discovery").glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]
