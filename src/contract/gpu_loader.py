"""Device-resident window construction for the UM-C0-003 contract (Colab L4; also runs on CPU for tests).

All time-major arrays are copied once to the device, padded with PAD_FRONT rows before t=0 and PAD_END rows after T-1
so that every window is a pure index gather (no Python loop over origins, no host copies per batch).
Outputs are identical to loader.ForecastDataset (verified by tests/test_gpu_loader.py and the L4 pilot), except
that targets are SANITISED: masked flow targets are 0 and masked status targets are -1, so outcomes outside the
assigned split (or invalid bins) never appear in a batch even if a mask is ignored.

    dev = DeviceContract.from_cache("work/UM-C0-003/cache", device="cuda")
    b = dev.batch(torch.tensor(origins), "train", WindowSpec(lookback=96))
"""

import json
from pathlib import Path

import numpy as np
import torch

from . import spec

PAD_FRONT, PAD_END = 2016, 16          # supports lookbacks up to 3 weeks and horizons up to 16 steps


class DeviceContract:
    @classmethod
    def from_cache(cls, cache, device="cuda", chunk=4096):
        c = Path(cache)
        norm = json.loads((c / "static/norm_stats.json").read_text(encoding="utf-8"))
        arrays = {k: np.load(c / p, mmap_mode="r") for k, p in (
            ("flows", "inputs/flows.npy"), ("status", "inputs/status.npy"), ("status_class", "inputs/status_class.npy"),
            ("age_min", "inputs/age_min.npy"), ("trips_since", "inputs/trips_since_change.npy"),
            ("reliability", "inputs/reliability.npy"), ("cls_valid", "labels/cls_valid.npy"))}
        arrays["flow_time_valid"] = np.load(c / "inputs/flow_time_valid.npy")
        arrays["calendar"] = np.load(c / "inputs/calendar.npy").astype(np.float32)
        arrays["weather"] = np.load(c / "inputs/weather.npy").astype(np.float32)
        return cls(arrays, np.asarray(norm["flow_mean"], np.float32), np.asarray(norm["flow_std"], np.float32),
                   np.load(c / "static/capacity_ref.npy"), norm["log_age_mean"], norm["log_age_std"],
                   np.load(c / "static/static_features.npy"), device, chunk)

    @classmethod
    def from_data(cls, d, device="cpu"):
        """From a loader.ContractData (real or synthetic) instance."""
        arrays = {k: getattr(d, k) for k in ("flows", "status", "status_class", "age_min", "trips_since", "reliability",
                                             "cls_valid", "flow_time_valid", "calendar", "weather")}
        return cls(arrays, d.flow_mean, d.flow_std, d.capacity_ref, d.norm["log_age_mean"], d.norm["log_age_std"],
                   d.static, device)

    def __init__(self, a, flow_mean, flow_std, capacity_ref, log_age_mean, log_age_std, static, device, chunk=4096):
        self.device = torch.device(device)
        self.T, self.N = a["status_class"].shape
        T = self.T
        fill = dict(flows=0, status=-1, status_class=-1, age_min=-1, trips_since=0, reliability=1, cls_valid=False,
                    flow_time_valid=False, calendar=0.0, weather=0.0)
        self.t = {}
        for k, arr in a.items():
            dt = torch.from_numpy(np.asarray(arr[:1])).dtype
            out = torch.full((PAD_FRONT + T + PAD_END,) + tuple(arr.shape[1:]), fill[k], dtype=dt, device=self.device)
            for s in range(0, T, chunk):
                out[PAD_FRONT + s:PAD_FRONT + min(T, s + chunk)] = torch.from_numpy(np.ascontiguousarray(arr[s:s + chunk])).to(self.device)
            self.t[k] = out
        # CPU loader clamps target-time calendar to T-1: replicate by edge padding the calendar end
        self.t["calendar_tt"] = self.t["calendar"].clone()
        self.t["calendar_tt"][PAD_FRONT + T:] = self.t["calendar"][PAD_FRONT + T - 1]
        f32 = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.device)
        self.flow_mean, self.flow_std = f32(flow_mean), torch.clamp(f32(flow_std), min=1e-3)
        self.cap = f32(capacity_ref)
        self.log_age_mean, self.log_age_std = float(log_age_mean), float(log_age_std)
        self.static = f32(static)
        self.bits = torch.arange(8, device=self.device, dtype=torch.uint8)

    def nbytes(self):
        return sum(v.numel() * v.element_size() for v in self.t.values())

    @torch.no_grad()
    def batch(self, origins, split, window=spec.WindowSpec(), splits=None):
        t = torch.as_tensor(origins, dtype=torch.long, device=self.device)
        a, b = (splits or spec.SPLITS)[split]
        assert bool(((t >= a) & (t < b)).all()), "origins must lie inside the split"
        L = window.lookback
        assert L <= PAD_FRONT and max(window.horizons) <= PAD_END
        X = self.t
        r = t[:, None] + torch.arange(-L, 0, device=self.device) + PAD_FRONT                     # flow rows (B, L)
        si = r + 1                                                                                # status instants r+1
        ftv = X["flow_time_valid"][r]
        fl = X["flows"][r].float()
        x_flow = torch.where(ftv[..., None, None], (fl - self.flow_mean) / self.flow_std, torch.zeros((), device=self.device))
        st = X["status"][si].float()
        rel = X["reliability"][si]
        ok = (rel & 1) == 0
        cap = self.cap
        xs = torch.stack([st[..., 0] / cap, st[..., 1] / cap, st[..., 3] / cap, st[..., 4], st[..., 5]], -1)
        good = ok[..., None] & (st[..., [0, 1, 3, 4, 5]] >= 0)
        xs = torch.where(good, xs, torch.zeros((), device=self.device))
        age = X["age_min"][si].float()
        x_age = torch.where(age >= 0, (torch.log1p(torch.clamp(age, min=0)) - self.log_age_mean) / self.log_age_std,
                            torch.zeros((), device=self.device))
        out = dict(x_flow=x_flow, m_flow_in=ftv, x_status=xs, m_status_in=ok, x_age=x_age, x_rel=rel,
                   x_trips_since=torch.log1p(X["trips_since"][si].float()), x_status_class=X["status_class"][si],
                   x_time=X["calendar"][r])
        if window.use_weather:
            out["x_weather"] = X["weather"][r]
        # ---- targets (sanitised) ----
        H = torch.as_tensor(window.horizons, device=self.device)
        hmax = int(H.max())
        k = t[:, None] + torch.arange(hmax, device=self.device)                                  # bins t .. t+hmax-1 (B, hmax)
        fv = X["flow_time_valid"][k + PAD_FRONT] & (k < b)
        tfl = X["flows"][k + PAD_FRONT].float()                                                  # (B, hmax, N, 2)
        if window.flow_target == "bin":
            y = tfl[:, H - 1]; m = fv[:, H - 1]
        else:
            y = torch.cumsum(tfl, 1)[:, H - 1]; m = torch.cumprod(fv.int(), 1)[:, H - 1].bool()
        m = m[:, :, None].expand(-1, -1, self.N)
        for j, name in enumerate(spec.FLOW_CHANNELS):
            if name in window.tasks:
                out[f"y_{name}"] = torch.where(m, y[..., j], torch.zeros((), device=self.device))
                out[f"m_{name}"] = m.clone()
        if "status" in window.tasks:
            idx = t[:, None] + H                                                                  # (B, H)
            cls = X["status_class"][idx + PAD_FRONT]
            valid = X["cls_valid"][idx + PAD_FRONT] & (idx < b)[..., None] & (cls >= 0)
            out["y_status"] = torch.where(valid, cls, torch.full((), -1, dtype=cls.dtype, device=self.device))
            out["m_status"] = valid
        out["time_target"] = X["calendar_tt"][t[:, None] + H - 1 + PAD_FRONT]
        out["time_target_status"] = X["calendar_tt"][t[:, None] + H + PAD_FRONT]
        out["origin"] = t
        return out

    def unpack_reliability(self, rel):
        return ((rel[..., None] >> self.bits) & 1).float()

    def batches(self, split, window, batch_size, origins=None, shuffle=False, seed=0, splits=None):
        a, b = (splits or spec.SPLITS)[split]
        o = torch.arange(a, b) if origins is None else torch.as_tensor(origins)
        if shuffle:
            o = o[torch.randperm(len(o), generator=torch.Generator().manual_seed(seed))]
        for s in range(0, len(o), batch_size):
            yield self.batch(o[s:s + batch_size], split, window, splits)


def compare(cpu_batch, dev_batch, atol=1e-5):
    """Max abs difference per key. Targets compared where valid; masked GPU targets must be sanitised."""
    res = {}
    for k, v in cpu_batch.items():
        g = dev_batch[k].detach().cpu().numpy()
        c = np.asarray(v)
        if k.startswith("y_"):
            mk = "m_" + k[2:]
            m = np.asarray(cpu_batch[mk])
            diff = float(np.abs(g[m].astype(np.float64) - c[m].astype(np.float64)).max()) if m.any() else 0.0
            san = float(np.abs(g[~m]).max()) if (~m).any() and k != "y_status" else 0.0
            if k == "y_status" and (~m).any():
                san = float((g[~m] != -1).sum())
            res[k] = dict(max_abs_diff=diff, sanitise_violation=san, shape_ok=g.shape == c.shape)
        else:
            diff = float(np.abs(g.astype(np.float64) - c.astype(np.float64)).max()) if c.size else 0.0
            res[k] = dict(max_abs_diff=diff, shape_ok=g.shape == c.shape)
    ok = all(r["shape_ok"] and r["max_abs_diff"] <= atol and r.get("sanitise_violation", 0) == 0 for r in res.values())
    return ok, res
