"""Device-resident development data, fold-local views, targets, neural inputs and leakage-free tabular features.

Integrity rules (tested in tests/test_baselines.py and re-checked on the L4 by the pilot):
  * only rows [0, DEV_END) = original training period are loaded; official validation/test outcomes never reach memory;
  * the base DeviceContract carries NaN statistics: every use goes through `view(fold_state)` (fold/inner-local stats);
  * inputs at origin t use flow bins <= t-1 and status instants <= t; targets are sanitised outside the assigned split;
  * tabular "seasonal" features are causal anchors (same target slot 1 day / 1-4 weeks earlier), never fitted target
    encodings, so training rows carry no in-sample target information;
  * flow-availability extension: x_flow_avail[b, r, i] = flow_time_valid[r] AND station_flow_mask[b, r, i] (default all True).
"""

import copy

import numpy as np
import torch

from ..contract import spec
from ..contract.gpu_loader import PAD_FRONT, DeviceContract
from ..validation.c2 import calendar_keys
from . import config as C

P0 = PAD_FRONT
STATUS_KEYS = ("flows", "status", "status_class", "age_min", "trips_since", "reliability", "cls_valid", "flow_time_valid")


def truncate(cd, end=C.DEV_END):
    """Shallow copy of a ContractData restricted to rows [0, end) (memmap views; protected rows never read)."""
    e = copy.copy(cd)
    for k in STATUS_KEYS + ("calendar", "weather"):
        setattr(e, k, getattr(cd, k)[:end])
    e.T = end
    return e


class DevData:
    def __init__(self, cd, device="cuda", cal_full=None):
        """cd: loader.ContractData (real cache or synthetic). cal_full: deterministic calendar for all T (keys beyond DEV_END)."""
        self.device = torch.device(device)
        self.cd = cd if cd.T <= C.DEV_END else truncate(cd)
        self.T, self.N = self.cd.T, self.cd.N
        assert self.T <= C.DEV_END
        base = DeviceContract.from_data(self.cd, device)
        nan = torch.tensor(float("nan"), device=self.device)
        base.flow_mean = base.flow_mean * nan; base.flow_std = base.flow_std * nan; base.static = base.static * nan
        base.log_age_mean = base.log_age_std = float("nan")
        self.base = base
        cal = np.asarray(cd.calendar if cal_full is None else cal_full, np.float32)
        kk = calendar_keys(cal)["key"]
        Lp = base.t["flows"].shape[0]                                              # PAD_FRONT + T + PAD_END
        key = np.zeros(Lp, np.int64)
        n = min(len(kk), Lp - P0)
        key[P0:P0 + n] = kk[:n]
        self.key = torch.as_tensor(key, device=self.device)                         # padded index -> day-type x local slot
        self.time_cols = torch.as_tensor(C.TIME_COLS, device=self.device)

    def view(self, st):
        """DeviceContract sharing the device arrays, with the fold-local statistics of FoldState `st`."""
        v = copy.copy(self.base)
        f32 = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=self.device)
        v.flow_mean, v.flow_std = f32(st["flow_mean"]), torch.clamp(f32(st["flow_std"]), min=1e-3)
        v.cap, v.static = f32(st["capacity_ref"]), f32(st["static"])
        v.log_age_mean, v.log_age_std = float(st["log_age_mean"]), float(st["log_age_std"])
        v.fit_range = tuple(st["fit_range"])
        return v


# ---------------------------------------------------------------- targets (light; identical to DeviceContract.batch targets)
@torch.no_grad()
def targets(v, t, period_end, task):
    """y (B,H,N) float32 counts or int64 classes (-1 invalid); m (B,H,N) bool. Targets with index >= period_end are masked."""
    X = v.t
    H = torch.as_tensor(C.H, device=t.device)
    if task == "status":
        idx = t[:, None] + H
        cls = X["status_class"][idx + P0].long()
        m = X["cls_valid"][idx + P0] & (idx < period_end)[..., None] & (cls >= 0)
        return torch.where(m, cls, torch.full_like(cls, -1)), m
    j = spec.FLOW_CHANNELS.index(task)
    k = t[:, None] + H - 1
    fv = X["flow_time_valid"][k + P0] & (k < period_end)
    m = fv[..., None].expand(-1, -1, v.N)
    y = X["flows"][k + P0][..., j].float()
    return torch.where(m, y, torch.zeros((), device=t.device)), m


# ---------------------------------------------------------------- neural inputs
def neural_inputs(v, t, lookback, period, task, station_flow_mask=None):
    """Returns x (B,N,L,F), ctx (B,N,Cx), y (B,H,N), m (B,H,N). F = 32 per-station-step channels:
    flow z (2), flow availability (1), status fractions/flags (5), status observed (1), log-age z (1), reliability bits (8),
    log1p trips since change (1), status class one-hot incl. unknown (4), calendar (9). ctx = static (8) + target calendar (4x9)."""
    w = spec.WindowSpec(lookback=lookback, tasks=(task,))
    b = v.batch(t, "p", w, splits={"p": period})
    B, L, N = b["x_flow"].shape[:3]
    avail = b["m_flow_in"][:, :, None].expand(B, L, N)
    if station_flow_mask is not None:
        avail = avail & station_flow_mask
    xf = torch.where(avail[..., None], b["x_flow"], torch.zeros((), device=t.device))
    rel = v.unpack_reliability(b["x_rel"])
    cls = torch.nn.functional.one_hot((b["x_status_class"].long() + 1).clamp(0, 3), 4).float()
    tm = b["x_time"][..., C.TIME_COLS][:, :, None].expand(B, L, N, len(C.TIME_COLS))
    x = torch.cat([xf, avail[..., None].float(), b["x_status"], b["m_status_in"][..., None].float(), b["x_age"][..., None], rel,
                   b["x_trips_since"][..., None], cls, tm], -1).permute(0, 2, 1, 3)
    tt = b["time_target_status" if task == "status" else "time_target"][..., C.TIME_COLS].reshape(B, -1)
    ctx = torch.cat([v.static[None].expand(B, N, -1), tt[:, None].expand(B, N, tt.shape[-1])], -1)
    if task == "status":
        y, m = b["y_status"].long(), b["m_status"]
    else:
        y, m = b[f"y_{task}"], b[f"m_{task}"]
    return x.contiguous(), ctx, y, m


N_X, N_CTX = 32, 8 + C.NH * len(C.TIME_COLS)


# ---------------------------------------------------------------- tabular features (B06 GLM, B07 XGBoost)
TAB_NAMES = ([f"log1p_{c}_{w}" for w in ("lag1", "lag2", "sum4", "sum12", "sum96") for c in ("dep", "arr")]
             + ["flow_valid_lag1", "flow_valid_frac96"]
             + ["log1p_dep_day", "log1p_arr_day", "day_anchor_valid", "log1p_dep_week", "log1p_arr_week", "week_anchor_valid",
                "log1p_dep_week4mean", "log1p_arr_week4mean", "week4_valid_frac"]
             + ["bikes_frac", "free_frac", "ebikes_frac", "renting", "returning", "status_observed", "log_age_z"]
             + [f"rel_{k}" for k in spec.REL_BITS] + ["log1p_trips_since", "cls_unknown", "cls_empty", "cls_normal", "cls_full"]
             + ["day_cls_empty", "day_cls_normal", "day_cls_full", "week4_freq_empty", "week4_freq_normal", "week4_freq_full"]
             + [f"tt_cal{c}" for c in C.TIME_COLS] + [f"static_{k}" for k in range(8)])
N_TAB = len(TAB_NAMES)


def tab_source_offsets(h):
    """Grid offsets (relative to the origin t) of every source row read by tab_features for horizon h: flow bins must be <= t-1
    (offset <= -1), status instants <= t (offset <= 0). The calendar of the target time is deterministic and allowed."""
    kt, ks = h - 1, h                                                   # flow target bin t+h-1, status target instant t+h
    flow = dict(lags=list(range(-96, 0)), day_anchor=[kt - 96], week_anchor=[kt - 672], week4_mean=[kt - 672 * q for q in range(1, 5)])
    status = dict(at_origin=[0], day_class=[ks - 96], week4_class=[ks - 672 * q for q in range(1, 5)])
    return flow, status


def assert_tab_causal(horizons=C.H):
    for h in horizons:
        flow, status = tab_source_offsets(h)
        bad = {k: max(v) for k, v in flow.items() if max(v) > -1} | {k: max(v) for k, v in status.items() if max(v) > 0}
        if bad:
            raise AssertionError(f"tabular features for h={h} read rows after the forecast origin: {bad}")
    return True


@torch.no_grad()
def tab_features(v, t, h, task):
    """(B, N, N_TAB) float32 features for origins t (B,) and horizon h; all inputs <= t (flow bins <= t-1, instants <= t)."""
    assert 1 <= h <= 95
    assert_tab_causal((h,))
    X, dev = v.t, t.device
    B, N = len(t), v.N
    z = torch.zeros((), device=dev)
    r = t[:, None] + torch.arange(-96, 0, device=dev) + P0
    fv = X["flow_time_valid"][r]
    fl = X["flows"][r].float() * fv[..., None, None]
    lg = torch.log1p
    parts = [lg(fl[:, -1]), lg(fl[:, -2]), lg(fl[:, -4:].sum(1)), lg(fl[:, -12:].sum(1)), lg(fl.sum(1))]
    parts = [p.reshape(B, N, 2) for p in parts]
    parts.append(torch.stack([fv[:, -1].float(), fv.float().mean(1)], -1)[:, None].expand(B, N, 2))

    def flow_at(k):                                                    # k (B,) grid index <= t-1
        assert bool((k <= t - 1).all()), "seasonal flow anchor after the forecast origin"
        i = k + P0
        inb = i >= 0                                                   # never let a negative index wrap to the array end
        i = i.clamp(min=0)
        ok = X["flow_time_valid"][i] & inb
        return X["flows"][i].float() * ok[:, None, None], ok
    kt = t + h - 1                                                     # flow target bin
    a, ok = flow_at(kt - 96)
    parts += [lg(a), ok.float()[:, None, None].expand(B, N, 1)]
    a, ok = flow_at(kt - 672)
    parts += [lg(a), ok.float()[:, None, None].expand(B, N, 1)]
    s = torch.zeros(B, N, 2, device=dev); c = torch.zeros(B, device=dev)
    for q in range(1, 5):
        a, ok = flow_at(kt - 672 * q)
        s += a; c += ok.float()
    parts += [lg(s / c.clamp(min=1)[:, None, None]), (c / 4)[:, None, None].expand(B, N, 1)]
    si = t + P0                                                        # status as-of instant t
    st = X["status"][si].float(); rel = X["reliability"][si]
    okk = (rel & 1) == 0
    xs = torch.stack([st[..., 0] / v.cap, st[..., 1] / v.cap, st[..., 3] / v.cap, st[..., 4], st[..., 5]], -1)
    xs = torch.where(okk[..., None] & (st[..., [0, 1, 3, 4, 5]] >= 0), xs, z)
    age = X["age_min"][si].float()
    xa = torch.where(age >= 0, (torch.log1p(age.clamp(min=0)) - v.log_age_mean) / v.log_age_std, z)
    cls = X["status_class"][si].long()
    parts += [xs, okk[..., None].float(), xa[..., None], v.unpack_reliability(rel), torch.log1p(X["trips_since"][si].float())[..., None],
              torch.nn.functional.one_hot((cls + 1).clamp(0, 3), 4).float()]
    ks = t + h                                                         # status target instant

    def cls_at(k):                                                     # k (B,) instant <= t
        assert bool((k <= t).all()), "seasonal status anchor after the forecast origin"
        i = k + P0
        inb = (i >= 0)[:, None]
        i = i.clamp(min=0)
        c_ = X["status_class"][i].long(); ok_ = ((X["reliability"][i] & 1) == 0) & (c_ >= 0) & inb
        return torch.nn.functional.one_hot(c_.clamp(0, 2), 3).float() * ok_[..., None]
    parts.append(cls_at(ks - 96))
    f = torch.zeros(B, N, 3, device=dev)
    for q in range(1, 5):
        f += cls_at(ks - 672 * q)
    parts.append(f / f.sum(-1, keepdim=True).clamp(min=1))
    tcal = X["calendar_tt"][(ks if task == "status" else kt) + P0][:, C.TIME_COLS]
    parts += [tcal[:, None].expand(B, N, len(C.TIME_COLS)), v.static[None].expand(B, N, 8)]
    out = torch.cat(parts, -1)
    assert out.shape[-1] == N_TAB, out.shape
    return out


def origin_chunks(a, b, n, device):
    for s in range(a, b, n):
        yield torch.arange(s, min(b, s + n), device=device)
