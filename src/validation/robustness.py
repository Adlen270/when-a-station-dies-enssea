"""UM-C2-E: controlled corruption of HISTORICAL INPUTS only (simulated missingness), identical across models.

Scenarios act on a loader batch (numpy or torch) after window construction. Targets, target masks and evaluation
populations are never modified. A scenario is fully determined by (name, params, seed, origin): every model sees the
same corrupted cells. Simulated missingness is labelled 'simulated' and is never mixed with real closure populations.

Corrupted cell = the status feed is unavailable at that row instant: m_status_in False, x_status 0, x_age 0,
reliability 'missing' bit set (other bits cleared), x_status_class -1, x_trips_since 0. 'network_gap' also
invalidates flow-history bins (m_flow_in False, x_flow 0), which is how real feed outages appear in the contract.
Per-station flow history cannot be removed without a per-station flow-availability channel (not in the C0 contract);
this is recorded as a limitation / proposed contract extension for C3.
"""

import numpy as np

from ..contract import spec

SCENARIOS = {
    "random_missing": dict(p=(0.05, 0.10, 0.20)),
    "contiguous_gap": dict(hours=(1, 3, 6), p_station=(0.10,)),
    "station_interruption": dict(n_stations=(1, 12), hours=(24,)),
    "spatial_cluster": dict(radius_km=(0.5, 1.0), n_centres=(3,), hours=(3,)),
    "network_gap": dict(hours=(1, 3)),
}
MISSING = np.uint8(1 << spec.REL_BITS["missing"])


def _rng(name, seed, origin):
    import hashlib
    h = int(hashlib.sha256(f"{name}|{int(seed)}".encode()).hexdigest()[:8], 16)        # process-independent (no hash())
    return np.random.default_rng([h, int(origin)])


def scenario_mask(name, L, N, origin, seed=0, distance_km=None, **p):
    """(L, N) bool: True where the historical status row is corrupted, deterministic in (name, seed, origin)."""
    r = _rng(name, seed, origin)
    m = np.zeros((L, N), bool)
    if name == "random_missing":
        m = r.random((L, N)) < p["p"]
    elif name == "contiguous_gap":
        k = int(p["hours"] * 4)
        st = r.random(N) < p.get("p_station", 0.1)
        end = L - r.integers(0, max(L - k, 1), N)                     # gap position within the window
        for i in np.flatnonzero(st):
            m[max(end[i] - k, 0):end[i], i] = True
    elif name == "station_interruption":
        k = int(p["hours"] * 4)
        m[max(L - k, 0):, r.choice(N, min(p["n_stations"], N), replace=False)] = True
    elif name == "spatial_cluster":
        assert distance_km is not None, "spatial_cluster needs the distance matrix"
        k = int(p["hours"] * 4)
        cen = r.choice(N, min(p["n_centres"], N), replace=False)
        st = (np.asarray(distance_km)[cen] <= p["radius_km"]).any(0)
        m[max(L - k, 0):, st] = True
    elif name == "network_gap":
        k = int(p["hours"] * 4)
        m[max(L - k, 0):, :] = True
    else:
        raise KeyError(name)
    return m


def corrupt_batch(batch, name, seed=0, distance_km=None, **p):
    """Return a corrupted copy of a numpy batch (inputs only). Adds batch['sim_mask'] (B, L, N) for bookkeeping."""
    out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in batch.items()}
    B, L, N = out["x_status"].shape[:3]
    M = np.stack([scenario_mask(name, L, N, int(o), seed, distance_km, **p) for o in out["origin"]])
    out["m_status_in"] = out["m_status_in"] & ~M
    out["x_status"][M] = 0
    out["x_age"][M] = 0
    out["x_rel"][M] = MISSING
    out["x_status_class"][M] = -1
    out["x_trips_since"][M] = 0
    if name == "network_gap":
        tm = M.all(-1)                                                 # (B, L) rows where the whole network is dark
        out["m_flow_in"] = out["m_flow_in"] & ~tm
        out["x_flow"][tm] = 0
    out["sim_mask"] = M
    return out


def grid():
    """All registered (name, params) scenario instances."""
    import itertools
    for name, ps in SCENARIOS.items():
        keys = list(ps)
        for vals in itertools.product(*[ps[k] for k in keys]):
            yield name, dict(zip(keys, vals))
