"""Fixed evaluation populations and strata (UM-C0-003). EVALUATION ONLY: built from retrospective
records (service mask P1, outage intervals); never pass these arrays to a model as inputs.

All masks are origin-indexed: M[j, h_idx, i] refers to the target of origin t = origins[j], horizon H[h_idx], station i,
and already include target validity and split containment.

Populations (identical for every model):
  full         every valid recorded target (flow: flow_time_valid on all target bins; status: cls_valid at t+h)
  operational  full minus targets touching a P1 out-of-service station-day (retrospective)
  dis_reported_affected    station's feed reports it closed at the ORIGIN t (input-visible; primary disruption population)
  dis_reported_neighbor    one of the station's disruption neighbours is reported closed at t, the station itself is not
                           (neighbour relation: j is a neighbour of i if j is among i's K=5 nearest stations within 1 km; asymmetric)
  -- outcome-conditioned sensitivity tiers (validated using trips/status during and after the event) --
  dis_confirmed_affected   target overlaps a confirmed outage interval (validated 'strongly_supported') at that station
  dis_confirmed_neighbor   target overlaps a confirmed outage at one of the K=5 nearest stations within 1 km; not itself affected (any tier)
  dis_any_affected / dis_any_neighbor   same with all tiers (confirmed, contradicted, unverifiable, candidate_only)
No simulated disruptions exist at C0; simulated input-masking experiments must be labelled 'simulated' (C2).

Input-safe strata at the origin (from the reliability field at instant t):
  freshness: le1h, 1to6h, 6to24h, gt24h, missing
  condition: open, partial, closed, zero_capacity, unknown (missing or stale)
Static strata: activity quintile (training activity).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import spec

POPULATIONS = ("full", "operational", "dis_reported_affected", "dis_reported_neighbor",
               "dis_confirmed_affected", "dis_confirmed_neighbor", "dis_any_affected", "dis_any_neighbor")
FRESH = ("le1h", "1to6h", "6to24h", "gt24h", "missing")
COND = ("open", "partial", "closed", "zero_capacity", "unknown")


def neighbors(distance_km, k=spec.NEIGHBOR_K, radius=spec.NEIGHBOR_RADIUS_KM):
    d = np.array(distance_km, np.float64, copy=True)
    np.fill_diagonal(d, np.inf)
    idx = np.argsort(d, 1)[:, :k]
    ok = np.take_along_axis(d, idx, 1) <= radius
    return [idx[i][ok[i]] for i in range(len(d))]


def interval_cells(intervals, T, N, kind):
    """(T,N) bool. kind='bin': flow bin k overlaps [start,end); kind='instant': instant k in [start,end)."""
    out = np.zeros((T, N), bool)
    for s, e, i in zip(intervals.start_idx.values, intervals.end_idx.fillna(T).values, intervals.node_index.values):
        if kind == "bin":
            a, b = int(np.floor(s)), int(np.ceil(e))          # bins [k, k+1) with k+1 > s and k < e
        else:
            a, b = int(np.ceil(s)), int(np.ceil(e))           # instants k with s <= k < e
        out[max(a, 0):min(b, T), i] = True
    return out


class Populations:
    def __init__(self, cache, data=None):
        c = Path(cache)
        self.c = c
        self.oos_day = np.load(c / "retro/service_oos_day.npy")              # (N, D)
        self.intervals = pd.read_csv(c / "retro/outage_intervals.csv")
        self.dist = np.load(c / "static/distance_km.npy")
        self.nbr = neighbors(self.dist)
        self.data = data
        self.T, self.N = self.oos_day.shape[1] * 96, self.oos_day.shape[0]
        # The time length must be the length of the arrays actually indexed. With data truncated to the development rows
        # (UM-C3: T = 29184) the cache length (40896) made masks() index row 29184 for fold F4 targets. Targets at or beyond a
        # split end are excluded by `inside` either way, so this changes no eligible cell (same rule as from_arrays).
        if data is not None:
            assert data.N == self.N, (data.N, self.N)
            self.T = min(self.T, data.T)
        self._cell = {}

    @classmethod
    def from_arrays(cls, oos_day, intervals, distance_km, data):
        self = cls.__new__(cls)
        self.oos_day, self.intervals, self.dist, self.data = oos_day, intervals, distance_km, data
        self.nbr = neighbors(distance_km)
        self.T, self.N = oos_day.shape[1] * 96, oos_day.shape[0]
        self.T = min(self.T, data.T) if data is not None else self.T
        self._cell = {}
        return self

    def cells(self, tier, role, kind):
        key = (tier, role, kind)
        if key not in self._cell:
            iv = self.intervals if tier == "any" else self.intervals[self.intervals.tier == tier]
            aff = interval_cells(iv, self.T, self.N, kind)
            if role == "affected":
                self._cell[key] = aff
            else:
                any_aff = self.cells("any", "affected", kind)
                nb = np.zeros_like(aff)
                for i, js in enumerate(self.nbr):
                    if len(js):
                        nb[:, js] |= aff[:, [i]]
                self._cell[key] = nb & ~any_aff
        return self._cell[key]

    def oos_cells(self):
        if "oos" not in self._cell:
            self._cell["oos"] = np.repeat(self.oos_day.T, 96, axis=0)[: self.T]
        return self._cell["oos"]


    def masks(self, split, task, horizons=spec.HORIZONS, flow_target=spec.PRIMARY_FLOW_TARGET, origins=None, splits=None):
        """dict population -> (n_origins, H, N) bool for the given task ('departures', 'arrivals' or 'status')."""
        d = self.data
        a, b = (splits or spec.SPLITS)[split]
        t = np.arange(a, b) if origins is None else np.asarray(origins)
        H = np.asarray(horizons)
        oos = self.oos_cells()
        kind = "instant" if task == "status" else "bin"
        dis = {f"dis_{tier}_{role}": self.cells(tier, role, kind) for tier in ("confirmed", "any") for role in ("affected", "neighbor")}
        out = {p: np.zeros((len(t), len(H), self.N), bool) for p in POPULATIONS}
        closed_t = ((np.asarray(d.reliability[np.minimum(t, self.T - 1)]) >> spec.REL_BITS["reported_closed"]) & 1).astype(bool)
        nb_t = np.zeros_like(closed_t)
        for i, js in enumerate(self.nbr):
            if len(js):
                nb_t[:, js] |= closed_t[:, [i]]
        nb_t &= ~closed_t
        for hj, h in enumerate(H):
            if task == "status":
                k = t + h
                inside = k < b
                kc = np.minimum(k, self.T - 1)
                cls = np.asarray(d.status_class[kc]); full = np.asarray(d.cls_valid[kc]) & (cls >= 0) & inside[:, None]
                op = full & ~oos[kc]
                dmask = {n: m[kc] for n, m in dis.items()}
            else:
                last = t + h - 1
                inside = last < b
                if flow_target == "bin" or h == 1:
                    kc = np.minimum(last, self.T - 1)
                    full = (d.flow_time_valid[kc] & inside)[:, None] & np.ones((1, self.N), bool)
                    op = full & ~oos[kc]
                    dmask = {n: m[kc] for n, m in dis.items()}
                else:                                                             # cumulative: all bins t..t+h-1
                    ftv = np.ones(len(t), bool); bad = np.zeros((len(t), self.N), bool)
                    dmask = {n: np.zeros((len(t), self.N), bool) for n in dis}
                    for q in range(h):
                        kc = np.minimum(t + q, self.T - 1)
                        ftv &= d.flow_time_valid[kc]; bad |= oos[kc]
                        for n, m in dis.items():
                            dmask[n] |= m[kc]
                    full = (ftv & inside)[:, None] & np.ones((1, self.N), bool)
                    op = full & ~bad
            out["full"][:, hj] = full
            out["operational"][:, hj] = op
            out["dis_reported_affected"][:, hj] = closed_t & full
            out["dis_reported_neighbor"][:, hj] = nb_t & full
            for n, m in dmask.items():
                out[n][:, hj] = m & full
        return out


def origin_strata(data, origins):
    """Input-safe strata at each origin instant t: freshness and operational condition codes, (n_origins, N) int8."""
    rel = np.asarray(data.reliability[origins])
    age = np.asarray(data.age_min[origins])
    B = spec.REL_BITS
    bit = lambda name: (rel >> B[name]) & 1 > 0
    fresh = np.select([bit("missing"), age <= 60, age <= 360, age <= spec.FRESHNESS_MINUTES], [4, 0, 1, 2], 3).astype(np.int8)
    unknown = bit("missing") | bit("stale")
    cond = np.select([unknown, bit("reported_closed"), bit("reported_partial"), bit("zero_capacity")], [4, 2, 1, 3], 0).astype(np.int8)
    return fresh, cond


def activity_quintile(cache):
    import json
    norm = json.loads((Path(cache) / "static/norm_stats.json").read_text(encoding="utf-8"))
    x = np.load(Path(cache) / "static/static_features.npy")[:, norm["static_names"].index("log_train_activity")]
    q = np.quantile(x, [0.2, 0.4, 0.6, 0.8])
    return np.searchsorted(q, x, side="right").astype(np.int8)
