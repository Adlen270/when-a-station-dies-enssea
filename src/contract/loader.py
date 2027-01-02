"""Architecture-independent, lazy forecasting loader for the UM-C0-003 contract.

Windows are sliced on demand from time-major memmaps (no overlapping windows are materialised).
Inputs use only information at or before the origin t (see spec.py). Retrospective masks
(service, outages) are never returned under input keys; evaluation masks are built by populations.py.

    data = ContractData("work/UM-C0-003/cache")
    ds = ForecastDataset(data, "train", WindowSpec(lookback=96))
    for batch in ds.batches(64, shuffle=True, seed=0): ...

Batch keys (B origins, L lookback, H horizons, N stations):
  x_flow [B,L,N,2] float32  per-station z-scored departures/arrivals (training mean/std); 0 where masked
  m_flow_in [B,L] bool       history bin valid (flow_time_valid and r >= 0)
  x_status [B,L,N,5] float32 bikes/cap, free/cap, ebikes/cap, renting, returning (0 where unknown)
  m_status_in [B,L,N] bool   status observed (not missing) at row instant
  x_age [B,L,N] float32      z-scored log1p(observation age, min); 0 where missing
  x_rel [B,L,N] uint8        packed reliability bits (spec.REL_BITS) at row instant; unpack_reliability() -> [...,8] float
  x_trips_since [B,L,N] float32  log1p(trips after last status change)
  x_status_class [B,L,N] int8  status class at row instant (-1 unknown)
  x_time [B,L,11] float32    calendar at bin start r
  x_weather [B,L,10]         only if WindowSpec.use_weather (conditional input, D4)
  static [N,S], adjacency via data.adjacency(name)
  time_target [B,H,11]       calendar at target bin start t+h-1 (deterministic, known in advance)
  y_departures/y_arrivals [B,H,N] float32 raw counts (0 where masked); m_departures/m_arrivals [B,H,N] bool
  y_status [B,H,N] int8 (0 empty, 1 normal, 2 full; -1 invalid); m_status [B,H,N] bool
  origin [B] int64
"""

import json
from pathlib import Path

import numpy as np

from . import spec


class ContractData:
    def __init__(self, cache, mmap=True):
        c = Path(cache)
        self.cache = c
        mode = "r" if mmap else None
        ld = lambda p: np.load(c / p, mmap_mode=mode)
        self.flows = ld("inputs/flows.npy")
        self.flow_time_valid = np.load(c / "inputs/flow_time_valid.npy")
        self.status = ld("inputs/status.npy")
        self.status_class = ld("inputs/status_class.npy")
        self.age_min = ld("inputs/age_min.npy")
        self.trips_since = ld("inputs/trips_since_change.npy")
        self.reliability = ld("inputs/reliability.npy")
        self.cls_valid = ld("labels/cls_valid.npy")
        self.calendar = np.load(c / "inputs/calendar.npy").astype(np.float32)
        self.weather = np.load(c / "inputs/weather.npy").astype(np.float32)
        self.static = np.load(c / "static/static_features.npy")
        self.capacity_ref = np.load(c / "static/capacity_ref.npy")
        self.norm = json.loads((c / "static/norm_stats.json").read_text(encoding="utf-8"))
        self.flow_mean = np.asarray(self.norm["flow_mean"], np.float32)
        self.flow_std = np.maximum(np.asarray(self.norm["flow_std"], np.float32), 1e-3)
        self.T, self.N = self.status_class.shape

    def adjacency(self, name):
        """'distance' (static kNN Gaussian kernel) or 'od' (row-normalised training OD counts)."""
        return np.load(self.cache / f"static/adjacency_{name}.npy")

    @classmethod
    def from_arrays(cls, **arrays):
        """In-memory instance for synthetic tests (same attribute names as the cache)."""
        self = cls.__new__(cls)
        for k, v in arrays.items():
            setattr(self, k, v)
        self.T, self.N = self.status_class.shape
        self.flow_mean = np.asarray(arrays.get("flow_mean", np.zeros((self.N, 2))), np.float32)
        self.flow_std = np.maximum(np.asarray(arrays.get("flow_std", np.ones((self.N, 2))), np.float32), 1e-3)
        return self


def _window(arr, a, b, fill):
    """arr[a:b] along axis 0 with padding `fill` for indices < 0 or >= len(arr)."""
    T = arr.shape[0]
    lo, hi = max(a, 0), min(b, T)
    core = np.asarray(arr[lo:hi])
    if lo == a and hi == b:
        return core
    out = np.full((b - a,) + arr.shape[1:], fill, dtype=arr.dtype)
    out[lo - a:hi - a] = core
    return out


class ForecastDataset:
    def __init__(self, data, split, window=spec.WindowSpec(), origins=None, splits=None):
        self.d, self.w, self.split = data, window, split
        self.splits = splits or spec.SPLITS
        a, b = self.splits[split]
        self.origins = np.arange(a, b, dtype=np.int64) if origins is None else np.asarray(origins, np.int64)
        assert np.all((self.origins >= a) & (self.origins < b)), "origins must lie inside the split"
        self.H = np.asarray(window.horizons, np.int64)

    def __len__(self):
        return len(self.origins)

    # ---------------- inputs (<= t) ----------------
    def _inputs(self, t):
        d, L = self.d, self.w.lookback
        fl = _window(d.flows, t - L, t, 0).astype(np.float32)                      # bins r in [t-L, t)
        ftv = _window(d.flow_time_valid, t - L, t, False)
        x_flow = np.where(ftv[:, None, None], (fl - d.flow_mean) / d.flow_std, 0).astype(np.float32)
        si = (t - L + 1, t + 1)                                                    # status as-of instants r+1 in (t-L, t]
        st = _window(d.status, *si, -1).astype(np.float32)
        rel = _window(d.reliability, *si, 1)                                       # padding = missing
        miss = (rel & 1) > 0
        cap = d.capacity_ref[None, :]
        ok = ~miss
        xs = np.stack([st[..., 0] / cap, st[..., 1] / cap, st[..., 3] / cap, st[..., 4], st[..., 5]], -1)
        xs = np.where(ok[..., None] & (st[..., [0, 1, 3, 4, 5]] >= 0), xs, 0).astype(np.float32)
        age = _window(d.age_min, *si, -1).astype(np.float32)
        x_age = np.where(age >= 0, (np.log1p(np.maximum(age, 0)) - d.norm["log_age_mean"]) / d.norm["log_age_std"], 0)
        out = dict(x_flow=x_flow, m_flow_in=ftv, x_status=xs, m_status_in=ok, x_age=x_age.astype(np.float32), x_rel=rel,
                   x_trips_since=np.log1p(_window(d.trips_since, *si, 0).astype(np.float32)),
                   x_status_class=_window(d.status_class, *si, -1), x_time=_window(d.calendar, t - L, t, 0))
        if self.w.use_weather:
            out["x_weather"] = _window(d.weather, t - L, t, 0)
        return out

    # ---------------- targets (> t) ----------------
    def _targets(self, t):
        d, H = self.d, self.H
        a, b = self.splits[self.split]
        hmax = int(H.max())
        fl = _window(d.flows, t, t + hmax, 0).astype(np.float32)                   # bins t .. t+hmax-1
        fv = _window(d.flow_time_valid, t, t + hmax, False)
        inside_f = (np.arange(t, t + hmax) < b)
        out = {}
        if self.w.flow_target == "bin":
            y = fl[H - 1]                                                          # (H, N, 2)
            m = (fv & inside_f)[H - 1]
        else:
            c = np.cumsum(fl, 0); y = c[H - 1]
            m = np.cumprod(fv & inside_f)[H - 1].astype(bool)
        for j, name in enumerate(spec.FLOW_CHANNELS):
            if name in self.w.tasks:
                mm = np.broadcast_to(m[:, None], y[..., j].shape).copy()
                out[f"y_{name}"] = np.where(mm, y[..., j], 0).astype(np.float32)   # sanitised: masked targets are 0
                out[f"m_{name}"] = mm
        if "status" in self.w.tasks:
            idx = t + H
            inside = idx < b
            idc = np.minimum(idx, d.T - 1)
            cls = np.asarray(d.status_class[idc]).astype(np.int8)
            valid = np.asarray(d.cls_valid[idc]) & inside[:, None] & (cls >= 0)
            out["y_status"] = np.where(valid, cls, -1).astype(np.int8)
            out["m_status"] = valid
        out["time_target"] = d.calendar[np.minimum(t + H - 1, d.T - 1)]          # flow target bin start t+h-1
        out["time_target_status"] = d.calendar[np.minimum(t + H, d.T - 1)]       # status target instant t+h
        return out

    def __getitem__(self, i):
        t = int(self.origins[i])
        s = self._inputs(t); s.update(self._targets(t)); s["origin"] = np.int64(t)
        return s

    def batches(self, batch_size, shuffle=False, seed=0, drop_last=False):
        order = np.arange(len(self))
        if shuffle:
            np.random.default_rng(seed).shuffle(order)
        for k in range(0, len(order), batch_size):
            ids = order[k:k + batch_size]
            if drop_last and len(ids) < batch_size:
                break
            items = [self[i] for i in ids]
            yield {key: np.stack([it[key] for it in items]) for key in items[0]}


def unpack_reliability(rel):
    """packed uint8 [...] -> float32 [..., 8] in spec.REL_BITS order (works on numpy; torch: (rel[...,None] >> ar) & 1)."""
    return ((np.asarray(rel)[..., None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float32)


def node_rows(batch, keys=("x_flow", "x_status", "x_age", "x_rel")):
    """Flatten a batch to station rows for node-level (non-graph) models: [B*N, L*F] plus static."""
    B, L, N = batch["x_flow"].shape[:3]
    parts = []
    for k in keys:
        a = unpack_reliability(batch[k]) if k == "x_rel" else batch[k]
        a = a.reshape(B, L, N, -1)
        parts.append(np.transpose(a, (0, 2, 1, 3)).reshape(B * N, -1))
    return np.concatenate(parts, 1)


def to_torch(batch, device="cpu"):
    import torch
    return {k: torch.as_tensor(np.ascontiguousarray(v)).to(device, non_blocking=True) for k, v in batch.items()}
