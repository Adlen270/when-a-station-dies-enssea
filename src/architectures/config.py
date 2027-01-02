"""UM-C5 registry (tasks/UM-C5-architecture-proposal.md, approved 2026-12-26): three architecture families, frozen C3 training
protocol, causal feature-bank constants, budget. Nothing here is tuned on outcomes."""

import hashlib
from pathlib import Path

from ..baselines import config as BC

VERSION = "UM-C5-architectures-v1"
TASKS, FLOW_TASKS, H, NH = BC.TASKS, BC.FLOW_TASKS, BC.H, BC.NH
DEV_END, INNER_STEPS = BC.DEV_END, BC.INNER_STEPS
FOLDS = ("F1", "F2", "F3", "F4")
LOOKBACK = 96                       # recent window (bins); no long sequences are materialised
R_WINDOWS = (4, 12, 24, 96)         # causal recent-window means (R bank)
LOCAL_BINS = 16                     # RASP local anomaly window and q_flow window (predeclared)
EMB_DIM = 8                         # station identity embedding (fold-training only)

# causal profile P: station x day-type x local-slot, hierarchical past-only fallback (predeclared, not tuned)
PROFILE = dict(a_key=2.0, b_station=96.0, prior_flow=0.1, prior_status=(1 / 3, 1 / 3, 1 / 3), floor=1e-3)

TRAIN = dict(BC.TRAIN)              # effective batch 16 origins, Adam 1e-3, clip 1, max 8 epochs, patience 2, fp16 AMP (fp32 loss)

# Architectures (widths chosen for cost/capacity before any metric; see experiments/UM-C5/run_config.md).
ARCHS = {
    "A1": dict(name="SeasonGRU: seasonal multi-resolution recurrent", arch="seasongru", hidden=64, width=64),
    "A2": dict(name="MS-ID Mixer: multi-scale identity mixer", arch="msid", d=28, width=48, blocks=2),
    "A3": dict(name="RASP-Net: reliability-aware seasonal profile residual (local core)", arch="rasp", width=80, local=80,
               anchor="profile", attenuation=True, graph="none"),
}
# Reduced-capacity fallback (used only if the profiled schedule exceeds the budget; all folds and stations kept).
REDUCED = {"A1": dict(hidden=32, width=48), "A2": dict(d=16, width=32), "A3": dict(width=48, local=48)}
# Prepared, NOT launched (each requires a separate approval): RASP controls.
A3_VARIANTS = {
    "A3-direct": dict(anchor="direct"),                       # constant learned intercept instead of the profile anchor
    "A3-noatt": dict(attenuation=False),                      # q_flow fixed to 1
    "A3-self": dict(graph="self"), "A3-geo": dict(graph="geo"), "A3-rdeg": dict(graph="random_deg"),
    "A3-rdist": dict(graph="random_dist"), "A3-net": dict(graph="network"),
}
PRINCIPAL = ("A1", "A2", "A3")
BASELINES = {"flows": ("B02", "B05", "B06", "B09", "BLEND"), "status": ("B02", "B06", "B09")}

SETTINGS = dict(models=PRINCIPAL, tasks=TASKS, folds=FOLDS, seeds=(0,), max_epochs=TRAIN["max_epochs"], patience=TRAIN["patience"],
                budget_gpu_hours=12.0, report_reserve_hours=0.25, profile_minutes=30.0, profile_steps=12, profile_holdout_batches=8, margin=1.25,
                session_hours=None, gate="upper", units_per_hour=2.73, units_before=None, oof_dtype="float32",
                quant_audit_dtype="float16", typical_inner_epochs=5, typical_refit_epochs=4, capacity="standard",
                c3_dir=None, approved_full=False, robustness=False, prior_unledgered_hours=0.25, storage_factor=2.0, storage_extra_gb=2.0,
                approved_config=None, require_c3_targets=True)

# Exact configuration approved for the 36 principal jobs (owner 2026-12-26 after evidence/UM-C5-independent-profile-review.md).
# MODE="full" stops unless the run settings match it exactly. Changing it requires a new approval.
APPROVED_FULL_CONFIG = dict(models=("A1", "A2", "A3"), capacity="reduced", tasks=TASKS, folds=FOLDS, seeds=(0,), max_epochs=4, patience=2,
                            budget_gpu_hours=12.0, n_stations=1200, profile_code_hash="f47828f491391f3e")

# Files and constants that determine per-step training/inference cost and numerics. A profile measured under another C5 code hash
# stays valid only if this hash is unchanged (gates, reporting, checks and bookkeeping may change without reprofiling).
PERF_FILES = ("models.py", "features.py", "train.py")

FROZEN = dict(C3="28ed78a8cd35b7d2", C3B="61b29299a4ca0988", C4="36ce623c685b2b22", C45="9f88be5886900412", C46="ed4ca33f5b8cd7a5",
              C47="fb0604a0d6c0ef84")


def arch_config(mid, capacity="standard"):
    base = mid.split("-")[0] if mid.startswith("A3-") else mid
    c = dict(ARCHS[base], id=mid, version=VERSION, lookback=LOOKBACK, family="c5")
    if mid in A3_VARIANTS:
        c.update(A3_VARIANTS[mid]); c["name"] += f" [{mid}]"
    if capacity == "reduced":
        c.update(REDUCED[base]); c["capacity"] = "reduced"
    else:
        c["capacity"] = "standard"
    c["train"] = dict(TRAIN)
    return c


def code_hash(root=None):
    """C5 code + the C3 code it executes (job keys change if either changes)."""
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256(BC.code_hash(root).encode())
    for p in sorted((root / "src/architectures").glob("*.py")):
        h.update(p.name.encode()); h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def perf_hash(root=None):
    """Hash of everything that affects measured profile cost: the C3 code executed, the C5 model/feature/training code, and the
    architecture, profile and training constants."""
    import json
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256(BC.code_hash(root).encode())
    for f in PERF_FILES:
        h.update(f.encode()); h.update((root / "src/architectures" / f).read_bytes().replace(b"\r\n", b"\n"))
    h.update(json.dumps(dict(ARCHS=ARCHS, REDUCED=REDUCED, PROFILE=PROFILE, LOOKBACK=LOOKBACK, R_WINDOWS=R_WINDOWS, LOCAL_BINS=LOCAL_BINS,
                             EMB_DIM=EMB_DIM, TRAIN=TRAIN), sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


# profile code hash -> perf_hash at that code (L4 profile 2026-12-26 under package v2, results/UM-C5/profile/).
PROFILE_COMPAT = {"f47828f491391f3e": "84585afbeaf8bceb"}   # verified: models/features/train.py and all constants identical to v2
