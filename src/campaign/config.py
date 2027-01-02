"""UM-FINAL integrated campaign registry (pre-registered in tasks/UM-FINAL.md before any new evaluation outcome).

Stages: C5G graph necessity, C5R temporal representations, C6 confirmation/optimisation, C7 official validation + final test.
Everything here (inventory, budgets, rules, thresholds) is fixed before execution and is never tuned on outcomes.
"""

import hashlib
import json
from pathlib import Path

from ..architectures import config as AC
from ..baselines import config as BC

VERSION = "UM-FINAL-campaign-v2"                       # v2: corrections of the independent review (2026-12-27)
TASKS, FLOW_TASKS, H, NH = BC.TASKS, BC.FLOW_TASKS, BC.H, BC.NH
FOLDS = ("F1", "F2", "F3", "F4")
DEV_END = BC.DEV_END                                   # 29184
OFFICIAL = dict(validation=(29184, 35040), test=(35040, 40896))

# ------------------------------------------------------------------ budget (owner brief 2026-12-27; balance 35.39 CU)
UNITS_PER_HOUR = 2.73
STAGE_CU = {"C5G": 6.0, "C5R": 6.0, "C6": 10.0, "C7": 6.0}     # caps include setup, profiling, training, evaluation, figures, report
PROTECTED_RESERVE_CU = 7.39                                     # never spent without explicit approval
BALANCE_AT_APPROVAL = 35.39
STAGES = ("C5G", "C5R", "C6", "C7")
MARGIN = 1.25                                                   # conservative multiplier on every profiled estimate

# ------------------------------------------------------------------ frozen upstream code (never modified)
FROZEN = dict(AC.FROZEN, C5="6316f82526e35134")
C5_CAPACITY = "reduced"                                         # the approved and executed C5 configuration
C5_EPOCHS, C5_PATIENCE = 4, 2

# ------------------------------------------------------------------ statistics (C2 protocol + G5 extension)
BLOCK_LEN = {"departures": 7, "arrivals": 7, "status": 3}       # calendar-day blocks (UM-C2-D)
N_BOOT, BOOT_SEED, ALPHA = 1000, 0, 0.05
MIN_REL = 0.01                                                  # registered 1% practical threshold
EQUIV_MARGIN = 0.01                                             # G5 equivalence bounds: relative difference in (-1%, +1%)
MIN_FOLDS_POS = 3                                               # >= 3/4 folds with the favourable sign
MIN_INFORMATIVE_BLOCKS = 5
CLASSES = ("meaningfully_beneficial", "practically_equivalent", "meaningfully_harmful", "inconclusive")

# ------------------------------------------------------------------ C5G graph necessity (frozen RASP-Net core + matched branch)
GRAPHS = ("self", "geo", "od", "func", "random_deg", "random_dist", "network", "adaptive")
GRAPHS_STATUS = ("self", "geo", "od", "random_deg", "random_dist", "network")   # both matched random controls + network (review 4)
GRAPH_SPECIFIC = ("geo", "od", "func", "adaptive")              # must beat self, BOTH random controls AND network pooling
GRAPH_CONTROLS = ("self", "random_deg", "random_dist", "network")   # a missing control comparison -> inconclusive
PERTURB = ("edge_drop50", "rewire_degree", "identity", "global_replace")
BRANCH = dict(epochs=2, effective_batch=16, lr=1e-3, grad_clip=1.0, adaptive_rank=4, adaptive_candidates=3)  # candidates: K x this
PROBES = ("own", "geo", "od", "random_dist", "network")
PROBE = dict(hidden=32, epochs=2, effective_batch=16, lr=1e-3, lags=4)
G4_SUBGROUPS = ("full", "operational", "dis_reported_affected", "dis_reported_neighbor", "rush", "offpeak", "activity_low",
                "activity_high", "local_history_missing", "origin_empty_or_full", "target_transition")

# ------------------------------------------------------------------ C5R temporal representations (standalone matched backbone)
REPS = {
    "R0": dict(kind="raw", L=96), "R0L": dict(kind="raw", L=672),
    "R1": dict(kind="fold", L=672),
    "R2": dict(kind="gaf", L=96, gadf=True, mag=True), "R2N": dict(kind="gaf", L=96, gadf=True, mag=False),
    "R3": dict(kind="rp", L=96, mag=True), "R4": dict(kind="mtf", L=96, mag=True),
    "R5": dict(kind="cwt", L=96, mag=True), "R6": dict(kind="sax", L=96, mag=True),
    "R7": dict(kind="chronos", L=96, mag=True), "R8": dict(kind="wavetoken", L=96, mag=True),
}
REP_CONTROL = {"R0": "R0", "R0L": "R0L", "R1": "R0L", "R2": "R0", "R2N": "R0", "R3": "R0", "R4": "R0", "R5": "R0",
               "R6": "R0", "R7": "R0", "R8": "R0"}            # matched-lookback control of each representation
REP = dict(d=32, width=48, emb=8, epochs=2, effective_batch=16, lr=1e-3, grad_clip=1.0, paa=32, mtf_q=8, sax_a=8, sax_seg=24,
           chronos_bins=64, wt_levels=3, wt_bins=16, cwt_scales=(1, 2, 4, 8, 16), threshold_origins=512)
SCREEN = dict(max_promote=3, max_worse=0.02, fold="F1")        # promotion on the F1 INNER holdout [16032, 17376): before every outer month
CORRUPT_EVAL = ("clean", "station_missing20_3h", "network_gap_1h")

# ------------------------------------------------------------------ C6
ROBUST = ("network_gap_1h", "contiguous_gap_6h", "station_missing20_3h", "clustered_missing_3h", "stale_status_2h")
ROBUST_MODELS = ("A1", "A2", "A3")
C6_ACCEPT = dict(flow_min_pass=4, flow_pairs=8, status_min_pass=2, max_runtime_ratio=2.0)
STATUS_TRIGGER = dict(min_horizons_b02_better=2)                # train the persistence-aware model only if the diagnosis supports it
SHARE = dict(loss_weights=(0.5, 0.5), grad_every=50)            # fixed equal weights of the two C3-normalised task losses

# ------------------------------------------------------------------ C7
CONTENDER_CAP = 6
COMPARATORS = {"departures": ("B02", "B05", "B09", "BLEND"), "arrivals": ("B02", "B05", "B09", "BLEND"), "status": ("B02", "B05", "B09")}
SELECTION_TIE = 0.0025                                          # relative score difference treated as a tie -> cheaper model
TRAIN_WINDOW_FOLD = "F4"                                        # frozen F4-fold checkpoints (train [0, 26208)) for validation and test
REFIT_ARM = "secondary"                                         # deployment refit on [0, 35040): secondary, budget-gated, never primary

# ------------------------------------------------------------------ declared schedule (priority order; mandatory = confirmatory core)
GROUPS = {
    "C5G": (("g2_matched", True), ("g1_probes", False), ("g3_interventions", False), ("g2_adaptive", False), ("g4_corruption", False)),
    "C5R": (("screen", True), ("controls", True), ("alt1", False), ("alt2", False), ("alt3", False), ("hybrid", False), ("incremental", False)),
    "C6": (("robustness", True), ("diagnosis", True), ("A3S", False), ("A3T", False), ("A3plus", False), ("seed1", False)),
    "C7": (("validation_test_primary", True), ("test_descriptive", False), ("refit_secondary", False)),
}
STORAGE = dict(min_free_gb=2.0, unit_mb=dict(C5G=2.0, C5R=3.0, C6=60.0, C7=150.0))   # conservative per-unit sizes; never delete to make space

SETTINGS = dict(stages=STAGES, folds=FOLDS, tasks=TASKS, units_per_hour=UNITS_PER_HOUR, units_before=None, stage_cu=dict(STAGE_CU),
                reserve_cu=PROTECTED_RESERVE_CU, margin=MARGIN, approved_campaign=False, approved_final_test=False,
                frozen_manifest_sha256=None, c3_dir=None, c5_dir=None, boot=N_BOOT, profile_steps=8, oof_dtype="float16",
                require_c5_checkpoints=True, refit=True, extra_seed=True, storage_extra_gb=3.0,
                balance_at_approval=BALANCE_AT_APPROVAL)   # measured spend = this - units_before (+ session); <= 28 CU total


def stage_hours(stage, S=None):
    S = S or SETTINGS
    return S["stage_cu"][stage] / S["units_per_hour"]


def code_hash(root=None):
    """Campaign code + the frozen C5 and C3 code it executes."""
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256(AC.code_hash(root).encode())
    for p in sorted((root / "src/campaign").glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def unit_key(**kw):
    return hashlib.sha256(json.dumps(kw, sort_keys=True, default=str).encode()).hexdigest()[:16]
