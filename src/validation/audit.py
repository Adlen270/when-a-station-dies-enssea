"""UM-C2-B: adversarial leakage audit utilities (used by tests on synthetic data and by run_c2 on the real cache).

Principle: a quantity is leakage-free with respect to a boundary if randomly perturbing every row at or after that
boundary leaves it bit-identical. Causal boundary at origin t: flow bins >= t and status/reliability instants >= t+1
are future. A fitting boundary E (fold training end): rows >= E are future for every fitted statistic.
"""

import copy

import numpy as np

from ..contract import spec
from ..contract.loader import ContractData, ForecastDataset

TIME_ARRAYS = ("flows", "flow_time_valid", "status", "status_class", "age_min", "trips_since", "reliability", "cls_valid", "weather")
FORBIDDEN_INPUT_KEYS = ("oos", "service", "outage", "interval", "validated", "confirmed", "retro", "tier")


def synthetic_data(T=1200, N=12, seed=0):
    """Small in-memory ContractData with realistic dtypes (for tests and fixtures)."""
    r = np.random.default_rng(seed)
    st = np.stack([r.integers(0, 20, (T, N)), r.integers(0, 20, (T, N)), np.full((T, N), 25), r.integers(0, 5, (T, N)),
                   np.ones((T, N)), np.ones((T, N))], -1).astype(np.int16)
    cls = r.choice([0, 1, 1, 1, 2], (T, N)).astype(np.int8)
    cal = np.zeros((T, 11), np.float32)
    k = np.arange(T)
    cal[:, 0], cal[:, 1] = np.sin(2 * np.pi * (k % 96) / 96), np.cos(2 * np.pi * (k % 96) / 96)
    d = ContractData.from_arrays(
        flows=r.poisson(1.5, (T, N, 2)).astype(np.int16), flow_time_valid=r.random(T) > 0.02, status=st, status_class=cls,
        age_min=r.integers(0, 120, (T, N)).astype(np.int32), trips_since=r.integers(0, 4, (T, N)).astype(np.int16),
        reliability=(r.random((T, N)) < 0.05).astype(np.uint8) * 2, cls_valid=r.random((T, N)) > 0.05, calendar=cal,
        weather=np.zeros((T, 10), np.float32), static=r.normal(size=(N, 8)).astype(np.float32),
        capacity_ref=np.full(N, 25, np.float32),
        norm=dict(log_age_mean=3.0, log_age_std=1.0, static_raw_mean=[40.7, -74.0] + [0] * 6, static_raw_std=[0.05, 0.05] + [1] * 6))
    d.adjacency = lambda name: np.eye(N, dtype=np.float32)
    return d


def perturb_after(d, flow_from, inst_from=None, seed=1, arrays=TIME_ARRAYS):
    """Copy of d with flow rows >= flow_from and instant rows >= inst_from (default flow_from) randomised (values change)."""
    inst_from = flow_from if inst_from is None else inst_from
    r = np.random.default_rng(seed)
    e = copy.copy(d)
    for k in arrays:
        if not hasattr(d, k):
            continue
        a = np.array(getattr(d, k), copy=True)
        s = flow_from if k in ("flows", "flow_time_valid", "weather") else inst_from
        if s < len(a):
            tail = a[s:]
            if a.dtype == bool:
                a[s:] = ~tail
            elif np.issubdtype(a.dtype, np.integer):
                a[s:] = (tail.astype(np.int64) + r.integers(1, 3, tail.shape)).clip(np.iinfo(a.dtype).min, np.iinfo(a.dtype).max).astype(a.dtype)
                if k == "status_class":
                    a[s:] = (tail.astype(np.int64) + 1) % 3
            else:
                a[s:] = tail + r.normal(1, 0.5, tail.shape).astype(a.dtype)
        setattr(e, k, a)
    return e


def batches_equal(b1, b2, keys=None):
    diff = []
    for k in keys or b1:
        x, y = np.asarray(b1[k]), np.asarray(b2[k])
        if x.shape != y.shape or not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
            diff.append(k)
    return diff


def split_isolation(d, splits, split, window, origins, boundary, seed=1):
    """Batches for `origins` in `split` must not change when every row >= boundary is perturbed.
    Returns list of batch keys that changed (empty = isolated)."""
    e = perturb_after(d, boundary, boundary, seed)
    b1 = next(ForecastDataset(d, split, window, origins=origins, splits=splits).batches(len(origins)))
    b2 = next(ForecastDataset(e, split, window, origins=origins, splits=splits).batches(len(origins)))
    return batches_equal(b1, b2)


def causal_probe(feature_fn, d, origins, seed=1):
    """feature_fn(data, t) -> array computed at origin t. Returns origins whose feature changes when the future
    (flow bins >= t, instants >= t+1) is perturbed: a non-empty result means the feature uses future information."""
    bad = []
    for t in origins:
        e = perturb_after(d, int(t), int(t) + 1, seed)
        if not np.array_equal(np.asarray(feature_fn(d, t)), np.asarray(feature_fn(e, t))):
            bad.append(int(t))
    return bad


def fit_isolation(fit_fn, d, boundary, seed=1):
    """fit_fn(data) -> dict/array of fitted statistics. Returns names of statistics that change when rows >= boundary
    are perturbed (non-empty = the fit uses data after its permitted range)."""
    e = perturb_after(d, boundary, boundary, seed)
    a, b = fit_fn(d), fit_fn(e)
    if not isinstance(a, dict):
        a, b = {"value": a}, {"value": b}
    out = []
    for k in a:
        x, y = a[k], b[k]
        if x is None and y is None:
            continue
        if isinstance(x, (int, float, np.floating)):
            same = x == y
        else:
            x, y = np.asarray(x), np.asarray(y)
            same = x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind == "f")
        if not same:
            out.append(k)
    return out


def forbidden_inputs(batch):
    """Input keys whose names indicate retrospective / evaluation-only information."""
    return [k for k in batch if k.startswith(("x_", "static", "m_status_in", "m_flow_in")) and any(f in k for f in FORBIDDEN_INPUT_KEYS)]


def target_boundary_violations(batch, splits, split, horizons):
    """Every unmasked target must have its target index inside the split (flow t+h-1 < b, status t+h < b)."""
    a, b = splits[split]
    t = np.asarray(batch["origin"])[:, None]
    H = np.asarray(horizons)[None, :]
    v = {}
    for name, last in (("departures", t + H - 1), ("arrivals", t + H - 1), ("status", t + H)):
        m = f"m_{name}"
        if m in batch:
            bad = np.asarray(batch[m]).any(-1) & ((last >= b) | (last < a))
            v[name] = int(bad.sum())
    return v
