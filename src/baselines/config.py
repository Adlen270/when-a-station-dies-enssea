"""UM-C3 registry and frozen settings (tasks/UM-C3.md). Everything here is predeclared before any C3 result exists.

Tasks: departures, arrivals (counts, masked Poisson NLL), status (3 classes, unweighted masked cross-entropy).
Horizons h in (1, 2, 4, 12) steps = 15, 30, 60, 180 min, direct outputs. Independent models per task.
Folds: UM-C2 F1-F4 (train [0, E), validate the next month). Official validation/test rows are never loaded.
"""

import hashlib
import json
from pathlib import Path

from ..contract import spec

VERSION = "UM-C3-baselines-v1"
TASKS = ("departures", "arrivals", "status")
FLOW_TASKS = ("departures", "arrivals")
H = spec.HORIZONS
NH = len(H)
DEV_END = spec.SPLITS["validation"][0]          # 29184: rows >= this (official validation and test) are never loaded
INNER_DAYS = 14
INNER_STEPS = INNER_DAYS * 96                   # purged inner early-stopping holdout = last 14 days of fold training
TIME_COLS = (0, 1, 2, 3, 4, 5, 7, 8, 9)         # calendar columns used as inputs (cyclic time/day/year, weekend, holiday, workday)
EPS_MU = 1e-6                                   # softplus(.) + EPS_MU: positive Poisson mean
EPS_P = 1e-7                                    # deterministic class probabilities: one-hot clipped to [EPS_P, 1], renormalised
ALPHA_STATUS = 1.0                              # B05 Dirichlet smoothing toward the station marginal (station toward global)
FLOW_BLOCK_DAYS, STATUS_BLOCK_DAYS, N_BOOT, BOOT_SEED = 7, 3, 1000, 0
MIN_REL, ALPHA_FWER = 0.01, 0.05

# ---------------------------------------------------------------- portfolio
# family: naive | glm | xgb | neural.  Neural: node-independent global models (shared weights across stations, separate per task).
MODELS = {
    "B01": dict(name="Zero counts / majority status", family="naive", kind="zero_majority"),
    "B02": dict(name="Persistence (latest valid bin / current valid status)", family="naive", kind="persistence"),
    "B03": dict(name="Daily seasonal naive (same target slot 1 day earlier)", family="naive", kind="seasonal", lag=96),
    "B04": dict(name="Weekly seasonal naive (same target slot 1 week earlier)", family="naive", kind="seasonal", lag=672),
    "B05": dict(name="Historical station x day-type x local-slot profile", family="naive", kind="profile"),
    "B06": dict(name="Regularised Poisson / multinomial logistic GLM (IRLS on GPU)", family="glm", ridge=1e-4, max_iter=25, tol=1e-7),
    "B07": dict(name="GPU XGBoost (count:poisson / multi:softprob)", family="xgb",
                params=dict(max_depth=8, learning_rate=0.1, min_child_weight=1.0, subsample=0.8, colsample_bytree=0.8,
                            reg_lambda=1.0, max_bin=256, tree_method="hist"), max_rounds=1000, early_stop=25, chunk_origins=256),
    "B08": dict(name="Global node-independent MLP", family="neural", arch="mlp", lookback=96, hidden=256),
    "B09": dict(name="Global node-independent GRU", family="neural", arch="gru", lookback=96, hidden=64),
    "B10": dict(name="Global node-independent causal TCN", family="neural", arch="tcn", lookback=96, hidden=64, kernel=3,
                dilations=(1, 2, 4, 8, 16, 32)),
    "B11": dict(name="Node-independent multi-resolution Patch GRU", family="neural", arch="patch", lookback=672, hidden=64, patch=16),
    "B12": dict(name="GRU + single static geographic graph (kNN distance kernel)", family="neural", arch="graph", lookback=96, hidden=64,
                graph="distance"),
    "B12N": dict(name="B12 non-spatial control (identical parameters, self-only message)", family="neural", arch="graph", lookback=96,
                 hidden=64, graph="self"),
}
ORDER = ("B01", "B02", "B03", "B04", "B05", "B06", "B09", "B08", "B10", "B12", "B12N", "B11", "B07")

TRAIN = dict(effective_batch=16, lr=1e-3, weight_decay=0.0, grad_clip=1.0, max_epochs=8, patience=2, amp="fp16",
             micro_batches=(1, 2, 4, 8, 16), mem_fraction=0.80, optimizer="Adam")

# Predeclared paired comparisons (A vs comparator B). Holm within (comparison, task, metric) across the four horizons.
COMPARISONS = [("B02", "B01"), ("B03", "B01"), ("B04", "B01"), ("B05", "B01"),
               ("B05", "B02"), ("B05", "B04"),
               *[(m, "B05") for m in ("B06", "B07", "B08", "B09", "B10", "B11", "B12", "B12N")],
               *[(m, "B02") for m in ("B06", "B07", "B08", "B09", "B10", "B11", "B12", "B12N")],
               ("B07", "B06"), ("B09", "B08"), ("B10", "B09"), ("B11", "B09"), ("B09", "B07"),
               ("B12", "B09"), ("B12", "B12N"), ("B12N", "B09")]


def model_config(mid):
    c = dict(MODELS[mid], id=mid, version=VERSION)
    if c["family"] == "neural":
        c["train"] = dict(TRAIN)
    return c


def canon(o):
    return json.dumps(o, sort_keys=True, default=str, separators=(",", ":"))


def sha16_bytes(b):
    return hashlib.sha256(b).hexdigest()[:16]


CODE_FILES = ("src/baselines/*.py", "src/contract/spec.py", "src/contract/gpu_loader.py", "src/contract/loader.py",
              "src/contract/metrics.py", "src/contract/populations.py", "src/validation/folds.py", "src/validation/preprocess.py",
              "src/validation/compare.py", "src/validation/strata.py")


def code_hash(root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[2]
    h = hashlib.sha256()
    for pat in CODE_FILES:
        for p in sorted(root.glob(pat)):
            h.update(p.relative_to(root).as_posix().encode()); h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def job_key(cfg, task, fold, seed, code, data, split):
    return sha16_bytes(canon(dict(cfg=cfg, task=task, fold=fold, seed=seed, code=code, data=data, split=split)).encode())
