"""UM-C0-003 forecasting contract: constants and exact indexing rules (single source of truth).

Grid: index k <-> UTC instant START + 15 min * k. Flow bin k covers [k, k+1). Status index k is the as-of state at instant k.
Origin t: the forecast is issued at instant t. Everything with time <= t is observable.

History row r in [t-L, t): flow bin r (complete at r+1 <= t) and status as-of instant r+1 (last row = status at t).
Targets for horizon h (steps):
  flow future-bin  : y_bin[t, h] = flows[t + h - 1]                (bin [t+h-1, t+h), ends at t+h)
  flow cumulative  : y_cum[t, h] = sum_{k=t}^{t+h-1} flows[k]       (all trips in (t, t+h])
  status           : c[t, h]     = status_class[t + h]              (as-of state at instant t+h)
A target belongs to split s iff the origin t is in s and every target index it uses is in s.
"""

from dataclasses import dataclass

import numpy as np

N_STATIONS = 1200
T_STEPS = 40896
STEP_MINUTES = 15
START_UTC = np.datetime64("2024-11-01T00:00:00")
START_EPOCH = 1730419200
SPLITS = {"train": (0, 29184), "validation": (29184, 35040), "test": (35040, 40896)}
HORIZONS = (1, 2, 4, 12)               # 15, 30, 60, 180 minutes
HORIZON_MINUTES = tuple(h * STEP_MINUTES for h in HORIZONS)
FLOW_CHANNELS = ("departures", "arrivals")   # flows[..., 0] departures, [..., 1] arrivals (verified UM-C0-002)
STATUS_CHANNELS = ("bikes", "free", "slots", "ebikes", "renting", "returning")
STATUS_CLASSES = ("empty", "normal", "full")  # codes 0, 1, 2; -1 unknown
FRESHNESS_MINUTES = 24 * 60            # D5 provisional label policy
FEED_INCONSISTENT_TRIPS = 3            # trips after last status change that flag a possibly stuck feed
NETWORK_GAP_FRACTION = 0.01            # < 1% of stations with a new observation in a step ...
NETWORK_GAP_MIN_STEPS = 4              # ... for >= 4 consecutive steps (1 h)
NEIGHBOR_K, NEIGHBOR_RADIUS_KM = 5, 1.0  # disruption neighbourhood (pre-registered)
PRIMARY_FLOW_TARGET = "bin"            # locked specification (STATE.md): trips in the 15-min bin ending at t+h

# reliability bit field (input-safe, computed only from information at or before the row instant)
REL_BITS = {"missing": 0, "stale": 1, "reported_closed": 2, "reported_partial": 3, "zero_capacity": 4,
            "feed_inconsistent": 5, "network_gap": 6, "unknown_state": 7}


def status_class_from_counts(bikes, free, renting, returning, known):
    """Package encoding: -1 unknown/closed/0-0; 0 empty (bikes 0, docks > 0); 2 full (bikes > 0, docks 0); 1 normal."""
    bikes, free = np.asarray(bikes), np.asarray(free)
    ok = np.asarray(known) & (np.asarray(renting) == 1) & (np.asarray(returning) == 1) & ~((bikes == 0) & (free == 0))
    c = np.where((bikes == 0) & (free > 0), 0, np.where((bikes > 0) & (free == 0), 2, 1))
    return np.where(ok, c, -1).astype(np.int8)


def split_of_index(k):
    k = np.asarray(k)
    out = np.full(k.shape, -1, np.int8)
    for j, (a, b) in enumerate(SPLITS.values()):
        out[(k >= a) & (k < b)] = j
    return out


def flow_target_index(t, h):
    return np.asarray(t) + np.asarray(h) - 1


def status_target_index(t, h):
    return np.asarray(t) + np.asarray(h)


def target_in_split(t, h, split, task):
    """True when the (origin, horizon, task) target is assigned to `split` (origin and all target indices inside)."""
    a, b = SPLITS[split]
    t = np.asarray(t); h = np.asarray(h)
    last = status_target_index(t, h) if task == "status" else flow_target_index(t, h)
    return (t >= a) & (t < b) & (last >= a) & (last < b)


def split_origins(split):
    a, b = SPLITS[split]
    return np.arange(a, b, dtype=np.int64)


@dataclass(frozen=True)
class WindowSpec:
    lookback: int = 96
    horizons: tuple = HORIZONS
    tasks: tuple = ("departures", "arrivals", "status")
    flow_target: str = PRIMARY_FLOW_TARGET    # "bin" or "cumulative"
    use_weather: bool = False                 # D4: excluded from initial baselines

    def __post_init__(self):
        assert self.lookback >= 1 and self.flow_target in ("bin", "cumulative")
        assert all(h >= 1 for h in self.horizons) and set(self.tasks) <= {"departures", "arrivals", "status"}
