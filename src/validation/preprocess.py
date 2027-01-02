"""UM-C2-B: fold-local preprocessing. Every learned statistic (normalisation, capacity reference, observation-age scaling,
static station features, activity strata, seasonal reference, OD graph) is fitted on the fold's training rows [0, E)
only. The distance graph is training-free (station coordinates) and stays static.

    st = fit_fold_state(data, fold_end=17376, od=fold_od_matrix)      # data: loader.ContractData (memmaps)
    d_fold = st.apply(data)                                            # shallow copy used by ForecastDataset / DeviceContract
"""

import copy

import numpy as np

from ..contract import spec

CHUNK = 2048
STATIC_NAMES = ["lat", "lon", "log_train_activity", "log_capacity_ref", "train_empty_rate", "train_full_rate",
                "log_train_mean_departures", "log_train_mean_arrivals"]


def _chunks(a, b, n=CHUNK):
    for s in range(a, b, n):
        yield s, min(b, s + n)


def fit_fold_state(d, fold_end, od=None, lat=None, lon=None):
    """Statistics from rows [0, fold_end) only. `od`: fold-local OD counts (N, N) or None (OD graph unavailable).
    lat/lon: station coordinates (static metadata); default: taken from the cache's standardised static features."""
    E, N = int(fold_end), d.N
    s1 = np.zeros((N, 2)); s2 = np.zeros((N, 2)); n = 0
    ftv = np.asarray(d.flow_time_valid[:E])
    for a, b in _chunks(0, E):
        v = ftv[a:b]
        x = np.asarray(d.flows[a:b], np.float64)[v]
        s1 += x.sum(0); s2 += (x ** 2).sum(0); n += int(v.sum())
    mean = s1 / max(n, 1)
    std = np.sqrt(np.maximum(s2 / max(n, 1) - mean ** 2, 0))
    slots = np.asarray(d.status[:E, :, 2], np.float32)
    slots[slots < 0] = np.nan
    with np.errstate(all="ignore"):
        cap = np.nanmedian(slots, 0)
    del slots
    cap = np.where(np.isfinite(cap) & (cap > 0), cap, np.nan)
    cap = np.where(np.isnan(cap), np.nanmedian(cap), cap)
    la1 = la2 = 0.0; na = 0
    ne, nf, nv = np.zeros(N), np.zeros(N), np.zeros(N)
    for a, b in _chunks(0, E):
        age = np.asarray(d.age_min[a:b]); g = np.log1p(age[age >= 0].astype(np.float64))
        la1 += g.sum(); la2 += (g ** 2).sum(); na += g.size
        c = np.asarray(d.status_class[a:b]); cv = np.asarray(d.cls_valid[a:b]) & (c >= 0)
        ne += ((c == 0) & cv).sum(0); nf += ((c == 2) & cv).sum(0); nv += cv.sum(0)
    lam = la1 / max(na, 1); las = np.sqrt(max(la2 / max(na, 1) - lam ** 2, 1e-12))
    activity = (mean.sum(1) * n)                                                   # fold-local trips (dep + arr)
    if lat is None:
        raw = d.static.astype(np.float64) * np.asarray(d.norm["static_raw_std"]) + np.asarray(d.norm["static_raw_mean"])
        lat, lon = raw[:, 0], raw[:, 1]
    raw_static = np.column_stack([lat, lon, np.log1p(activity), np.log1p(cap), ne / np.maximum(nv, 1), nf / np.maximum(nv, 1),
                                  np.log1p(mean[:, 0]), np.log1p(mean[:, 1])])
    smu, ssd = raw_static.mean(0), raw_static.std(0)
    static = ((raw_static - smu) / np.where(ssd > 0, ssd, 1)).astype(np.float32)
    adj_od = None
    if od is not None:
        o = np.asarray(od, np.float64).copy(); np.fill_diagonal(o, 0)
        rs = o.sum(1, keepdims=True)
        adj_od = (o / np.where(rs > 0, rs, 1)).astype(np.float32)
    q = np.quantile(activity, [0.2, 0.4, 0.6, 0.8])
    return FoldState(dict(fit_range=[0, E], flow_mean=mean.astype(np.float32), flow_std=std.astype(np.float32),
                          capacity_ref=cap.astype(np.float32), log_age_mean=float(lam), log_age_std=float(las),
                          static=static, static_raw_mean=smu, static_raw_std=ssd, activity=activity,
                          activity_quintile=np.searchsorted(q, activity, side="right").astype(np.int8),
                          empty_rate=ne / np.maximum(nv, 1), full_rate=nf / np.maximum(nv, 1), adjacency_od=adj_od))


def seasonal_reference(d, fold_end, daytype_slot_key):
    """Per-station mean flow per (day-type x local slot) key over valid training bins [0, fold_end). key: (T,) int."""
    E = int(fold_end)
    K = int(daytype_slot_key.max()) + 1
    s = np.zeros((K, d.N, 2)); c = np.zeros(K)
    ftv = np.asarray(d.flow_time_valid[:E])
    for a, b in _chunks(0, E):
        k = daytype_slot_key[a:b][ftv[a:b]]
        x = np.asarray(d.flows[a:b], np.float64)[ftv[a:b]]
        np.add.at(s, k, x); np.add.at(c, k, 1)
    return (s / np.maximum(c, 1)[:, None, None]).astype(np.float32)


class FoldState:
    def __init__(self, st):
        self.st = st

    def __getitem__(self, k):
        return self.st[k]

    def apply(self, d):
        """Shallow copy of a ContractData whose learned statistics are replaced by the fold-local ones."""
        e = copy.copy(d)
        e.flow_mean = self.st["flow_mean"]
        e.flow_std = np.maximum(self.st["flow_std"], 1e-3)
        e.capacity_ref = self.st["capacity_ref"]
        e.static = self.st["static"]
        e.norm = dict(d.norm, log_age_mean=self.st["log_age_mean"], log_age_std=self.st["log_age_std"],
                      fit_range=self.st["fit_range"], fit_split="fold-local")
        od = self.st["adjacency_od"]
        base = d.adjacency

        def adjacency(name):
            if name == "od":
                if od is None:
                    raise PermissionError("OD graph not available for this fold (provenance would violate chronology)")
                return od
            return base(name)
        e.adjacency = adjacency
        return e

    def fingerprint(self):
        import hashlib
        h = hashlib.sha256()
        for k in ("flow_mean", "flow_std", "capacity_ref", "static", "activity", "adjacency_od"):
            v = self.st[k]
            if v is not None:
                h.update(np.ascontiguousarray(v).tobytes())
        h.update(repr((self.st["log_age_mean"], self.st["log_age_std"])).encode())
        return h.hexdigest()[:16]
