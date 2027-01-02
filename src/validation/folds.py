"""UM-C2-A: outer splits (UM-C0-003, unchanged) and internal expanding walk-forward folds inside the original training
period, with horizon-dependent purging. Indices are UTC grid steps (15 min from 2024-11-01T00:00Z); ends exclusive.

Fold k: train [0, E_k), validate [E_k, E_{k+1}) with E = May, Jun, Jul, Aug, Sep 1st (UTC). A target belongs to a
period only if its origin and every target index lie inside it (spec.target_in_split); training targets therefore
stop h (flow) / h+1 (status) steps before the fold boundary and validation targets never reach the next period.
Validation origins may use earlier history (causally available); that is input overlap, not target leakage.
"""

import hashlib
import json

import numpy as np

from ..contract import spec

DAY = 96
MONTH_STARTS = {"2024-11": 0, "2024-12": 2880, "2025-01": 5856, "2025-02": 8832, "2025-03": 11520, "2025-04": 14496,
                "2025-05": 17376, "2025-06": 20352, "2025-07": 23232, "2025-08": 26208, "2025-09": 29184,
                "2025-10": 32064, "2025-11": 35040, "2026-01": 40896}
FOLD_TRAIN_ENDS = (17376, 20352, 23232, 26208)
FOLDS = {f"F{k + 1}": {"train": (0, e), "validation": (e, nxt)}
         for k, (e, nxt) in enumerate(zip(FOLD_TRAIN_ENDS, FOLD_TRAIN_ENDS[1:] + (29184,)))}
FOLD_MONTH = {"F1": "2025-05", "F2": "2025-06", "F3": "2025-07", "F4": "2025-08"}
# confirmation: train on the whole original training period, evaluate on the official validation split
CONFIRMATION = {"train": spec.SPLITS["train"], "validation": spec.SPLITS["validation"]}
PROTECTED = {"official_validation": spec.SPLITS["validation"], "official_test": spec.SPLITS["test"]}
VERSION = "UM-C2-splits-v1"


def validate_splits(splits, protected_from=None):
    """Raise ValueError for malformed or leaking split definitions."""
    tr, va = splits.get("train"), splits.get("validation")
    if tr is None or va is None:
        raise ValueError("splits need 'train' and 'validation'")
    for nm, (a, b) in splits.items():
        if not (isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer))) or not (0 <= a < b <= spec.T_STEPS):
            raise ValueError(f"{nm}: invalid range {(a, b)}")
    if tr[1] > va[0]:
        raise ValueError(f"train {tr} overlaps validation {va}")
    if protected_from is not None and (tr[1] > protected_from or va[1] > protected_from):
        raise ValueError(f"split extends into a protected period starting at {protected_from}")
    return True


def purged_origin_range(period, h, task):
    """Origins in `period` whose (task, h) target stays inside it: flow needs t+h-1 < b, status t+h < b."""
    a, b = period
    last = b - h if task != "status" else b - h - 1
    return a, last + 1


def boundary_table():
    rows = []
    for f, sp in FOLDS.items():
        for per in ("train", "validation"):
            for task in ("flow", "status"):
                for h in spec.HORIZONS:
                    a, b = purged_origin_range(sp[per], h, task)
                    rows.append(dict(fold=f, period=per, task=task, h=h, origin_first=a, origin_last=b - 1, n_origins=b - a,
                                     last_target_index=(b - 1) + h - (1 if task != "status" else 0), period_end_exclusive=sp[per][1]))
    return rows


def utc(k):
    return str(spec.START_UTC + np.timedelta64(15 * int(k), "m")) + "Z"


def manifest():
    for sp in FOLDS.values():
        validate_splits(sp, protected_from=spec.SPLITS["validation"][0])
    validate_splits(CONFIRMATION, protected_from=spec.SPLITS["test"][0])
    m = dict(version=VERSION, grid="15-min UTC steps from 2024-11-01T00:00Z, end exclusive",
             outer=dict({k: dict(range=list(v), utc=[utc(v[0]), utc(v[1])]) for k, v in spec.SPLITS.items()}),
             folds={f: {p: dict(range=list(r), utc=[utc(r[0]), utc(r[1])], days=(r[1] - r[0]) // DAY) for p, r in sp.items()} for f, sp in FOLDS.items()},
             confirmation={p: dict(range=list(r), utc=[utc(r[0]), utc(r[1])]) for p, r in CONFIRMATION.items()},
             horizons=list(spec.HORIZONS), target_rule="flow target bin t+h-1, status instant t+h; origin and all target indices inside the period",
             purging=boundary_table(),
             roles=dict(F1_F4="development (baselines, features, components, hyperparameters, early stopping)",
                        official_validation="confirmation of a limited number of pre-registered contenders (already partly characterised in C0 audits / trivial smoke tests)",
                        official_test="locked; frozen final candidates and pre-registered comparators only"))
    body = json.dumps({k: v for k, v in m.items()}, sort_keys=True).encode()
    m["sha256_16"] = hashlib.sha256(body).hexdigest()[:16]
    return m
