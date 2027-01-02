"""UM-C4.7: empirical validation of single-fold architecture screening (registered 2026-12-26, before any C4.7 outcome).

Retrospective audit of EXISTING development-fold evidence (C3, C4, C4.5 if available on Drive, C4.6). No training, no C5, no
official validation/test rows. Every conclusion is retrospective screening reliability on F1-F4 of THIS project; it is not
independent evidence of prospective screening performance for unseen architectures."""

import hashlib
from pathlib import Path

VERSION = "UM-C47-screening-v1"
FOLDS = ("F1", "F2", "F3", "F4")
H = (1, 2, 4, 12)
TASKS = ("departures", "arrivals", "status")
PROTECTED_START = 29184                      # official validation / test rows start here; never read
ORDER = ("INV", "A", "B", "C", "D", "E", "F")
TITLES = {"INV": "C47 comparison inventory", "A": "C47-A Fold ranking stability", "B": "C47-B Cross-fold gain preservation",
          "C": "C47-C Screening false promotions / rejections", "D": "C47-D Selection optimism and regret",
          "E": "C47-E One- vs two- vs three-fold screening", "F": "C47-F Temporal heterogeneity diagnostics"}
FROZEN = {"C3": "28ed78a8cd35b7d2", "C3B": "61b29299a4ca0988", "C4": "36ce623c685b2b22", "C45": "9f88be5886900412",
          "C46": "ed4ca33f5b8cd7a5"}

SETTINGS = dict(units_budget=2.0, units_per_hour=2.73, reserve_minutes=6.0, estimate_margin=1.25, min_start_minutes=1.0,
                boot=1000, seed=0, cluster_boot=2000, thresholds=(0.0, 0.01, 0.02, 0.03), resume=True, run=ORDER,
                evidence_dir=None, c45_dir=None, need_data=True)
BLOCK_LEN = {"departures": 7, "arrivals": 7, "status": 3}
MIN_REL, ALPHA = 0.01, 0.05

# Registered BEFORE any outcome: what "favourable subsequent evidence" means and when screening is acceptable.
PREREG = dict(
    unit="comparison unit = (family, candidate, control, task, horizon, population); primary population only (C3 'full', "
         "probes 'all'); secondary populations stay in the inventory and are not counted as extra comparisons",
    primary_metrics={"flows": ("mae", "rmse"), "status": ("macro_f1",)},
    safeguards={"status": ("log_loss", "brier")},
    screening_rules=("any positive gain (> 0) on every available primary metric",
                     ">= 1%, >= 2%, >= 3% on every available primary metric (status: + no safeguard deterioration)",
                     "registered: C2 paired day-block bootstrap verdict 'A better' (MAE AND RMSE), >= 1%, Holm within family x "
                     "task x horizon (C3 day statistics only); per-fold CI above 0 and >= 1% (C4 probes, MAE only)"),
    favourable="pooled rel. gain on the evaluation folds >= 1% on EVERY available primary metric (status: macro-F1 and no "
               "deterioration of log loss / Brier), positive in a majority of evaluation folds (2/3, 2/2, 1/1), and where "
               "day statistics exist: registered C2 pass (CI, Holm within family x task x horizon, >= 5 informative blocks)",
    unfavourable="pooled gain <= 0 on any primary metric, or a registered C2 'B better' verdict",
    inconclusive="neither (e.g. 0 < gain < 1%, CI includes 0, too few folds positive, < 5 informative blocks); kept separate",
    acceptable_screening=dict(
        preservation=0.80,                   # P(favourable | promoted), registered or >= 1% rule
        false_promotion_max=0.20,            # FP / promoted
        false_rejection_max=0.25,            # FN / genuinely favourable
        median_rel_regret_max=0.01, worst_rel_regret_max=0.03,
        min_promoted=20, min_clusters=5,     # below -> 'insufficient evidence' -> conservative default
        consistency="criteria met in every task with >= 5 promoted units and not overturned by leaving out any family",
        common_fold_tolerance=0.05),         # S1 must not be worse than S2 on F3-F4 by more than this (preservation, FP)
    decision_ladder=("S1 one-fold screening if acceptable and not materially worse than S2 on the common F3-F4 population",
                     "else S2 two-fold screening if acceptable",
                     "else full four-fold evaluation without preliminary promotion",
                     "sparse / inconclusive evidence -> the more conservative option",
                     "in every case the principal C5 architecture comparisons and contribution ablations use all four folds"),
    dependence="cluster = (family, task); proportions reported per unit, per family (equal family weights) and with a cluster "
               "bootstrap over clusters (2000 draws); < 10 clusters -> uncertainty labelled limited; leave-one-family-out range",
    scope="retrospective development-fold screening reliability; not a prospective guarantee for unseen architectures",
)

# Disclosed amendments to the decision rule, made by Claude AFTER a first local mechanical run on the real evidence (CPU,
# identical tables) had produced outcomes. Both make the rule stricter and follow the C4.7 brief; they are frozen from here.
AMENDMENTS = (
    "1. Decision population excludes baseline-ranking comparisons (C3 model-vs-model), reported separately as the brief "
    "requires; first-run outcome with baselines pooled: S1 acceptable (decisive-only precision 0.996).",
    "2. Promoted units whose later outcome is inconclusive count as NOT preserved (they fail the registered favourable "
    "criterion); decisive-only precision is reported as a sensitivity.",
    "3. Consistency also required across evidence classes with >= 5 promoted units.",
)

# Families of comparable evidence. cls: baseline_ranking | architectural_ablation | proxy_probe | stacking
FAMILIES = {
    "C3_baselines": dict(cls="baseline_ranking", evidence="refit_baselines_day_statistics", control="B02",
                         note="7 refit baselines, seed 0, identical masks per fold; day-level C2 sufficient statistics"),
    "C4_representation": dict(cls="proxy_probe", evidence="chronological_probe_mae_only", control="base",
                              note="C4-B direct linear probes vs identity+profile; MAE (+ per-fold CI) only"),
    "C4_residual_correction": dict(cls="proxy_probe", evidence="retrospective_crossfit_mae_only", control="base",
                                   note="C4-B residual-correction probes, alternating-week cross-fit inside the month"),
    "C4_graph": dict(cls="architectural_ablation", evidence="retrospective_crossfit_mae_only", control="own",
                     note="C4-C incremental graph information vs own-only correction; own MAE derived from the reported gain"),
    "C4_ensembles": dict(cls="stacking", evidence="mixed_mae_only", control="B09",
                         note="C4-A fixed / previous-fold ensembles vs B09 (oracles excluded); B09 MAE derived"),
    "C4_regime_gating": dict(cls="stacking", evidence="retrospective_gain_only", control="B09",
                             note="C4-F regime gating relative gains vs B09 only (no absolute scores)"),
    "C4_status_usefulness": dict(cls="proxy_probe", evidence="chronological_probe_logloss_only", control="base",
                                 note="C4-E status usefulness probes; log loss only (macro-F1 unavailable)"),
    "C45_representation": dict(cls="proxy_probe", evidence="chronological_probe", control="independent",
                               note="C4.5-C structured targets vs independent heads (ingested only if present on Drive)"),
    "C46_temporal": dict(cls="proxy_probe", evidence="chronological_probe_no_fold_ci", control="I",
                         note="C4.6-C temporal sources, MAE and RMSE per fold, no per-fold uncertainty"),
    "C46_fusion": dict(cls="stacking", evidence="earlier_fold_stacking_F2_F4", control="strongest",
                       note="C4.6-A, F2-F4 only (F1 has no earlier fold): never usable for F1 screening"),
    "C46_residual": dict(cls="architectural_ablation", evidence="earlier_fold_stacking_F2_F4", control="uncorrected",
                         note="C4.6-B, F2-F4 only: never usable for F1 screening"),
}

MISSING = [
    dict(source="C1 independent investigations", reason="discovery/confirmation time split, not the F1-F4 folds; no per-fold scores"),
    dict(source="C3B graph models (B13-B15, B09NR)", reason="F1 only, one seed, <= 3 inner epochs, no refit: no cross-fold stability"),
    dict(source="C3 B07, B08, B10-B12, B12N", reason="not completed in the C3 run (B08 F1 interrupted); no OOF"),
    dict(source="C4-D multi-task pilots / C4.5-E sharing pilots", reason="single F1 inner-window pilots"),
    dict(source="C4-H corruption, C4-C replacement", reason="F1 frozen-checkpoint interventions only"),
    dict(source="C4.5-A", reason="not run (skipped_budget)"),
    dict(source="C4.5-B / C4.5-D per-fold tables", reason="pooled registered comparisons only; per-fold tables not ingested"),
    dict(source="seeds", reason="every comparable result has one seed (0): seed variance cannot be separated from fold variance"),
]


def code_hash(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for p in sorted((root / "src/screening_audit").glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]
