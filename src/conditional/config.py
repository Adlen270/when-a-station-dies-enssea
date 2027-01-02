"""UM-C4.5 pre-registered configuration: settings, investigation order, subgroups, effect thresholds, evidence classes, papers.

Everything in PREREG is fixed BEFORE execution (tasks/UM-C45.md mirrors it); the report embeds this file's hash.
"""

import hashlib
from pathlib import Path

VERSION = "UM-C45-conditional-v2"
H = (1, 2, 4, 12)
FLOW = ("departures", "arrivals")
FOLDS = ("F1", "F2", "F3", "F4")

# Priority order of the brief (B, C, A, D, E): executed in this order so that the budget gate drops the lowest priority first.
ORDER = ("B", "C", "A", "D", "E")
TITLES = {"A": "C45-A Conditional model specialization", "B": "C45-B Conditional spatial dependence and reliability",
          "C": "C45-C Target representation engineering", "D": "C45-D Inventory dynamics and state transitions",
          "E": "C45-E Selective parameter sharing"}

SETTINGS = dict(
    units_budget=3.5, units_per_hour=2.73, reserve_minutes=6.0, estimate_margin=1.25,     # hard 3.5 CU incl. setup and report
    folds=FOLDS, run=ORDER, resume=True, c3_dir=None, c3b_dir=None, verify_hashes=True, stations=None, seed=0,
    fit_days=56, fit_stride=3, newton_iters=12, ridge=1e-3,                               # chronological probes (training window only)
    boot=1000, infer_stride=2,                                                            # C2: 1000 resamples; infer_stride unused (no inference)
    spatial_h=(1, 4, 12), corrupt_frac=0.10, corrupt_bins=12, graph_k=10,               # B
    gate_fit_cells=4_000_000, gate_steps=300, gate_lr=0.05, gate_ridge=1e-3,             # A
    pilot_steps=300, pilot_seeds=(0, 1), pilot_batch=8, pilot_probe_every=10, pilot_affinity_every=50, pilot_holdout=96,
    pilot_eval_every=100, param_tol=0.05,                                                 # C (neural) and E
)

# C2 registered comparison rule (src/validation/compare.py): 1% minimum, 95% CI excludes 0, MAE and RMSE agree for flows,
# macro-F1 for status; paired block bootstrap with the UM-C2-D block length; >= 3/4 folds same sign; Holm within families.
BLOCK_LEN = {"departures": 7, "arrivals": 7, "status": 3}
MIN_REL, ALPHA = 0.01, 0.05
MIN_INFORMATIVE_BLOCKS = 5           # per comparison (all folds pooled): fewer -> "inconclusive (insufficient support)"

PREREG = dict(
    A=dict(constituents_flow=("B01", "B02", "B03", "B04", "B05", "B06", "B09"),
           constituents_status=("B01", "B02", "B03", "B04", "B05", "B06", "B09"),
           equal_pair=("B05", "B09"),
           conditions=("horizon", "activity_q", "capacity_t", "zero_t", "tod_block", "daytype", "recent_dev", "volatility_t",
                       "age_bin", "avail", "disruption", "disagreement_t"),
           acceptance="conditional weighting beats ALL of: the strongest predetermined constituent (chosen on earlier folds) AND the "
                      "horizon-specific convex combination AND the equal-weight B05/B09 combination under the C2 rule on F2-F4 (3/3 folds); F1 has no earlier OOF and is "
                      "reported as missing. Limited chronological replication -> at most requires_C5_confirmation."),
    B=dict(predictors=("own", "geo", "od_out", "od_in", "resid", "func", "rand_deg", "rand_dist", "network"),
           real_graphs=("geo", "od_out", "od_in", "resid", "func"), controls=("rand_deg", "rand_dist", "network"),
           subgroups=("normal", "closed_station", "closed_neighbor", "stale", "flow_gap", "outage_lt1h", "outage_1to6h",
                      "outage_ge6h", "corrupted", "spillover_neighbor", "corruption_clean"),
           min_gain=0.05, min_station_days=20, min_days=7, min_folds=3, clean_noninferiority=-0.01,
           acceptance="subgroup MAE and RMSE gain >= 5% vs own-only AND vs the best capacity-matched control (random graphs, "
                      "network aggregate), CI excludes 0, >= 3/4 folds, >= 20 station-days and >= 7 days per fold, and normal-"
                      "operation gain CI lower bound >= -1%. Global gains: C2 rule."),
    C=dict(representations=("independent", "q_p", "q_p_unweighted", "q_n"),
           acceptance="reconstructed arrivals AND departures improve on independent predictors under the C2 rule (MAE and RMSE), "
                      ">= 3/4 folds, Holm over task x horizon; auxiliary-target gains alone are insufficient."),
    D=dict(predictors=("B02", "B09", "direct", "transition", "reliability_transition"),
           min_transition_gain=0.05, max_brier_loss=0.01, max_stable_drop=0.01,
           acceptance="macro-F1 C2 rule vs B02 AND vs B09 (>= 1%, CI, >= 3/4 folds, Holm over horizons) AND transition recall >= "
                      "B09 + 0.05 absolute AND Brier not worse than the better comparator by > 1% AND stable-state accuracy not "
                      "more than 1 point below B09."),
    E=dict(configs=("independent", "full_shared", "flow_shared", "structured_flow"),
           acceptance="descriptive pilot (2 seeds, short): a grouping is a C5 candidate only if it improves every task's holdout "
                      "loss vs independent in both seeds; gradient conflict alone never establishes negative transfer."),
)

# Evidence classes (C4 review corrections carried forward): NO alternating-week fitting anywhere in C4.5.
EVIDENCE = {"chronological_probe": "fitted strictly on [E - fit_days, E) of each fold, evaluated on its outer month",
            "chronological_probe_exploratory": "chronological probes; comparison outside the pre-registered acceptance rule",
            "chronological_stacking_limited": "weights fitted on earlier-fold OOF only, evaluated F2-F4 (F1 missing)",
            "neural_pilot_exploratory": "short F1 inner-window pilot; not a converged model",
            "single_fold_exploratory": "C3B F1 only, descriptive",
            "descriptive": "non-inferential summary"}
STATUSES = ("supported_candidate", "rejected", "inconclusive", "requires_C5_confirmation", "descriptive")

PAPERS = [
    dict(key="MonteroManso2020_FFORMA", ref="Montero-Manso P., Athanasopoulos G., Hyndman R.J., Talagala T.S. (2020). FFORMA: Feature-based "
         "forecast model averaging. International Journal of Forecasting 36(1):86-92. doi:10.1016/j.ijforecast.2019.02.011",
         insight="A meta-model maps series features to combination weights over base forecasters.",
         experiments="A: softmax conditional weighting of C3 constituents from origin-observable conditions",
         limitation="FFORMA learns across many series with XGBoost; we use a small regularised linear softmax on binned conditions."),
    dict(key="GiacominiWhite2006", ref="Giacomini R., White H. (2006). Tests of Conditional Predictive Ability. Econometrica 74(6):1545-1578. "
         "doi:10.1111/j.1468-0262.2006.00718.x",
         insight="Whether one forecast beats another can depend on observable conditions; test E[loss differential | instruments] = 0.",
         experiments="A: GW-type Wald test of the B09-B05 loss differential on origin-level instruments (Newey-West)",
         limitation="Network-averaged origin-level differentials; HAC lag fixed in advance; exploratory, not the C2 rule."),
    dict(key="Fifty2021_TAG", ref="Fifty C., Amid E., Zhao Z., Yu T., Anil R., Finn C. (2021). Efficiently Identifying Task Groupings for "
         "Multi-Task Learning. NeurIPS 2021 (arXiv:2109.04617)",
         insight="Lookahead inter-task affinity measured during joint training predicts good task groupings.",
         experiments="E: affinity over training, gradient cosine/norm statistics, matched grouping configurations",
         limitation="Short pilot on a B09-sized GRU; 3 tasks; affinity is not transfer."),
    dict(key="LiuPelechrinis2021_excess", ref="Liu X., Pelechrinis K. (2021). Excess demand prediction for bike sharing systems. PLOS ONE "
         "16(6):e0252894. doi:10.1371/journal.pone.0252894",
         insight="Recorded trips are censored by empty/full stations; availability data carry information on unmet demand.",
         experiments="D: inventory boundary distances and transitions; C: interpretation of flows as observed (censored) trips",
         limitation="We never estimate latent uncensored demand; unsuccessful attempts are not identifiable in our data."),
    dict(key="Marisca2024", ref="Marisca et al. (2024) Graph-based Forecasting with Missing Data through Spatiotemporal Downsampling, ICML "
         "(C4 reference)",
         insight="Missing data need explicit masks; neighbours and multi-scale summaries can substitute unreliable local history.",
         experiments="B: reliability-gated neighbour features under natural unreliability and identical corruption draws",
         limitation="Linear probes with feature-level corruption, not a trained spatio-temporal imputation model."),
    dict(key="Cini2023_local", ref="Cini et al. (2023) Taming Local Effects in Graph-based Spatiotemporal Forecasting, arXiv:2302.04071 "
         "(C4 reference)",
         insight="Station-specific (local) components explain much of what global graph models appear to learn.",
         experiments="B: own-only control with station level and seasonal profile in every predictor",
         limitation="Local effects enter as identity/profile features, not embeddings."),
    dict(key="Standley2020", ref="Standley et al. (2020) Which Tasks Should Be Learned Together?, ICML (C4 reference)",
         insight="Measure transfer directly by training groupings; similarity does not predict cooperation.",
         experiments="E: independent vs full vs flow-shared vs structured groupings, matched parameters",
         limitation="Two seeds, short training."),
]


def code_hash(root=None):
    base = Path(root) if root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for p in sorted((base / "src" / "conditional").glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]
