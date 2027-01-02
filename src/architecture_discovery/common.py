"""Shared acceptance rule and helpers for UM-C4.6 (one implementation for A, B and C)."""

import numpy as np

from ..conditional import config as CC
from . import config as C


def passes(r, min_folds, min_gain=C.MIN_REL):
    """Every registered requirement for one comparison row (dict). Flows: MAE AND RMSE (verdict, >= 1% gain, relative-gain CI
    above 0); status: macro-F1 (same) plus no deterioration of log loss and Brier (point estimates). Both: Holm-adjusted pass
    (registered_pass), favourable in >= min_folds folds, evaluated in >= min_folds folds, >= MIN_INFORMATIVE_BLOCKS blocks."""
    ok = bool(r.get("registered_pass", False)) and r.get("folds_pos", 0) >= min_folds and r.get("n_folds", 0) >= min_folds \
        and r.get("informative_blocks", 0) >= CC.MIN_INFORMATIVE_BLOCKS
    metrics = ("macro_f1",) if r.get("task") == "status" else ("mae", "rmse")
    for m in metrics:
        ok = ok and r.get(f"{m}_verdict") == "A better" and _num(r.get(f"{m}_rel")) >= min_gain and _num(r.get(f"{m}_rel_ci_lo")) > 0
    if r.get("task") == "status":
        ok = ok and _num(r.get("log_loss_rel")) >= 0 and _num(r.get("brier_rel")) >= 0
    return bool(ok)


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return -np.inf
    return x if np.isfinite(x) else -np.inf


def secondary_status(flags, worse):
    """C.SECONDARY_RULE. flags: per-comparison pass booleans; worse: per-comparison registered-loss booleans."""
    flags, worse = list(map(bool, flags)), list(map(bool, worse))
    if flags and sum(flags) * 2 >= len(flags) and not any(worse):
        return "requires_C5_confirmation"
    if any(worse) and not any(flags):
        return "rejected"
    return "inconclusive"


def key_metric(task):
    return "macro_f1" if task == "status" else "mae"
