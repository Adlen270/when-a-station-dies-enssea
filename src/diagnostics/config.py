"""UM-C4 registry: investigations, settings, artifact locations, paper-to-experiment mapping, decision rules."""

import hashlib
from pathlib import Path

from ..baselines import config as BC

VERSION = "UM-C4-diagnostics-v2"
C3_CODE_HASH = "28ed78a8cd35b7d2"
H = BC.H
FLOW = ("departures", "arrivals")
FOLDS = ("F1", "F2", "F3", "F4")
C3_MODELS = ("B01", "B02", "B03", "B04", "B05", "B06", "B09")       # refitted C3 screening models (all folds, 3 tasks)
C3B_MODELS = ("B13", "B14", "B15", "B09NR")                         # no-refit diagnostic models (C3B: F1, flow tasks)
LEARNED = ("B06", "B09")
C3_CANDIDATES = ("/content/drive/MyDrive/UM-C1-001/UM-C3", "/content/drive/MyDrive/UM-C3")
C3B_CANDIDATES = ("/content/drive/MyDrive/UM-C3B",)

# Investigation order = execution priority (existing-prediction analyses first, frozen-checkpoint inference last).
INVESTIGATIONS = ("A", "G", "E", "H_obs", "B", "C", "F", "D", "B_occlusion", "C_replacement", "H_corruption")
TITLES = dict(A="Residual intelligence and error decomposition", B="Temporal representation probes",
              B_occlusion="Recent-history occlusion on frozen checkpoints", C="Spatial and graph intelligence",
              C_replacement="Graph replacement on frozen C3B checkpoints", D="Multi-task affinity and gradients",
              E="Inventory and state transitions", F="Dynamic regimes", G="Probabilistic distribution",
              H_obs="Disruption-associated errors", H_corruption="Robustness to input corruption")

SETTINGS = dict(units_budget=7.0, units_per_hour=2.73, units_before=None, reserve_minutes=12.0, folds=FOLDS,
                discovery_fold="F1", run=INVESTIGATIONS, probe_stride=3, probe_iters=60, boot=500, seed=0,
                pilot_steps=150, pilot_probe_every=50, c3_dir=None, c3b_dir=None, verify_hashes=True, stations=None,
                graph_k=10, occlusion_folds=("F1", "F3"), corruption_folds=("F1",), fit_days=56, threshold=0.01,
                infer_stride=2, pilot_batch=8, resume=True, estimate_margin=1.25)

PAPERS = [
    dict(key="Shao2022_STID", ref="Shao et al. (2022) Spatial-Temporal Identity, arXiv:2208.05233",
         insight="Simple MLPs with spatial (node) and temporal (time-of-day, day-of-week) identity embeddings rival STGNNs: much "
                 "of STGNN gain is sample indistinguishability, not message passing.",
         experiments="B (calendar/profile anchors), C (station fixed-effect probe vs graph probes; identity control)",
         limitation="Traffic speed sensors with smooth signals; our 15-min station counts are sparse and noise-dominated (C1 D-G1)."),
    dict(key="Shao2022_D2STGNN", ref="Shao et al. (2022) Decoupled Dynamic STGNN, arXiv:2206.09112",
         insight="Separate diffusion (spatially propagated) and inherent (local) signal components; dynamic graphs.",
         experiments="C (neighbour information after local temporal history and seasonality), A/D (common-factor removal)",
         limitation="Decomposition is learned end-to-end there; our probes test only linear neighbour aggregates."),
    dict(key="Cini2023_local", ref="Cini et al. (2023) Taming Local Effects in Graph-based Spatiotemporal Forecasting, arXiv:2302.04071",
         insight="Global models need node-specific (local) components; learnable node embeddings capture local effects cheaply.",
         experiments="C (station fixed-effect probes), A (station heterogeneity, micro vs macro), C3B B15 interpretation",
         limitation="Transfer to unseen stations is not our task; embeddings are evaluated only on the same 1,200 stations."),
    dict(key="Cini2022_SGP", ref="Cini et al. Scalable Spatiotemporal GNNs, arXiv:2209.06520",
         insight="Precomputed multi-scale spatiotemporal encodings (reservoir + graph powers) scale to large graphs.",
         experiments="C (precomputed neighbour aggregates as probe features), B (multi-resolution aggregations)",
         limitation="Untrained encoder representations; we test precomputed neighbour features only linearly."),
    dict(key="Cini2023_sparse", ref="Cini et al. Sparse Graph Learning from Spatiotemporal Time Series, arXiv:2205.13492",
         insight="Learn sparse graph distributions; dense learned adjacencies may be unnecessary or unstable.",
         experiments="C (learned-graph concentration, effective neighbours, stability; top-k sparse probes)",
         limitation="We analyse C3B learned graphs post hoc (one seed, short training); no sparse graph learning is trained."),
    dict(key="Lin2018_bike", ref="Lin, He, Peeta (2018) Predicting station-level hourly demand in a large-scale bike-sharing network: "
                                 "a graph convolutional neural network approach, Transportation Research Part C 97",
         insight="Data-driven graphs (demand correlation, OD) for bike-share GCNs outperform pure distance graphs.",
         experiments="C (geographic vs OD vs residual-dependence vs functional-similarity graphs)",
         limitation="Hourly demand; we use 15-min bins with fold-local training-only graph construction."),
    dict(key="Standley2020", ref="Standley et al. (2020) Which Tasks Should Be Learned Together?, ICML",
         insight="Task cooperation is not predicted by task similarity; measure transfer directly.",
         experiments="D (shared vs single-task short pilot losses; negative-transfer indicator)",
         limitation="Exhaustive grouping search is unaffordable; three tasks only, short training."),
    dict(key="Fifty2021_TAG", ref="Fifty et al. (2021) Efficiently Identifying Task Groupings for Multi-Task Learning, arXiv:2109.04617",
         insight="Inter-task affinity = relative loss change of task j after a lookahead step on task i's gradient.",
         experiments="D (lookahead affinity matrix on separate inner-training batches)",
         limitation="Affinity measured in a short pilot on shared GRU encoder, not on the final architecture."),
    dict(key="Yu2020_PCGrad", ref="Yu et al. (2020) Gradient Surgery for Multi-Task Learning, NeurIPS",
         insight="Conflicting gradients (negative cosine) with large magnitude differences harm optimisation.",
         experiments="D (pairwise and layer-wise gradient cosine, conflict frequency, norm ratios)",
         limitation="Conflict is optimisation interference, not proof of negative transfer."),
    dict(key="Marisca2024", ref="Marisca et al. (2024) Graph-based Forecasting with Missing Data through Spatiotemporal Downsampling, ICML",
         insight="Missing data should be handled with explicit masks and multi-scale (downsampled) representations.",
         experiments="H (station, contiguous and spatially clustered input corruption; degradation curves), B (multi-resolution)",
         limitation="Corruptions are simulated on frozen models trained without missingness augmentation (out of distribution)."),
    dict(key="Czado2009", ref="Czado, Gneiting, Held (2009) Predictive Model Assessment for Count Data, Biometrics 65",
         insight="Non-randomised PIT histograms, marginal calibration and proper scores (log score) for count forecasts.",
         experiments="G (Poisson PIT, interval coverage, dispersion, zero frequencies, NB/zero-inflation cross-fold probe)",
         limitation="Assessment assumes a Poisson predictive distribution around each model mean; models were trained as means."),
]


def code_hash(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for pat in ("src/diagnostics/*.py",):
        for p in sorted(root.glob(pat)):
            h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def classify(rel_by_fold, ci_by_fold=None, threshold=0.01, min_folds=3):
    """Registered C2 practical rule, applied to relative improvements (positive = better).
    supported_candidate: mean >= threshold, CI (if any) excludes 0 on the discovery fold and same sign on >= min_folds folds
    (or on all available folds when fewer than min_folds exist -> 'requires_C5_confirmation');
    rejected: mean <= 0 with CI (if any) below 0 or excluding positive gains; otherwise inconclusive."""
    v = [x for x in rel_by_fold.values() if x == x]
    if not v:
        return "inconclusive"
    mean = sum(v) / len(v)
    pos = sum(x > 0 for x in v)
    ci_ok = True
    if ci_by_fold:
        ci_ok = all(lo > 0 for lo, hi in ci_by_fold.values() if lo == lo)
    if mean >= threshold and ci_ok:
        if len(v) >= min_folds and pos >= min_folds:
            return "supported_candidate"
        return "requires_C5_confirmation"
    if mean <= 0 and (not ci_by_fold or all(hi < threshold for lo, hi in ci_by_fold.values() if hi == hi)):
        return "rejected"
    return "inconclusive"


# ---- evidence classes (ChatGPT C4 review, 2026-12-26) -------------------------------------------------------------
# Alternating-week cross-fitting inside the outer month uses LATER weeks to correct EARLIER weeks: leakage-free with respect to
# the evaluated observations but NOT a chronological forecast. Such results are retrospective exploratory evidence and can never
# receive confirmatory / architecture-selection status. Only chronological designs (fit strictly before the evaluated period)
# may support a deployable-gain claim, and even those remain C5 candidates.
RETROSPECTIVE = ("C4-B5", "C4-B6", "C4-C-geo", "C4-C-od_out", "C4-C-od_in", "C4-C-resid", "C4-C-func", "C4-C-rand", "C4-E2", "C4-E3",
                 "C4-E4", "C4-F1", "C4-F-gate")
CHRONOLOGICAL = ("C4-A2", "C4-B2", "C4-B3", "C4-B4", "C4-G2")       # fitted on the fold training window / previous fold only
FROZEN = ("C4-B7", "C4-C-replace", "C4-H3")                          # frozen-checkpoint interventions (out of distribution)
UNCERTAINTY_EXPLORATORY = ("exploratory: paired day-block bootstrap per fold/horizon only; no Holm correction, no C2 station-community "
                           "or event sensitivity; not the registered C2 inference protocol")


def evidence_class(fid):
    if fid.startswith(RETROSPECTIVE):
        return "retrospective_exploratory"
    if fid.startswith(CHRONOLOGICAL):
        return "chronological_exploratory"
    if fid.startswith(FROZEN):
        return "frozen_intervention_exploratory"
    return "descriptive_exploratory"


def cap_status(fid, status):
    """Retrospective evidence is capped below candidate status; nothing in C4 is confirmatory."""
    if evidence_class(fid) == "retrospective_exploratory" and status == "supported_candidate":
        return "requires_C5_confirmation"
    return status
