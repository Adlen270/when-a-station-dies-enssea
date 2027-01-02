"""Campaign input builders on top of the frozen C5 feature bank (src/architectures/features.py is not modified).

* bank_features_st: the C5 feature bank with a per-station flow-availability mask (B, L, N) instead of the C5 per-origin
  (B, L) mask; identical to features.bank_features when the mask is the same for every station (tested).
* c5_inputs_st: C5 model input dict + targets with station-level masks (C3 neural_inputs station_flow_mask).
* stale_view: status inputs delayed by k steps (status, class, age + 15k min, trips since change, reliability, validity);
  targets are always read from the clean view by the callers.
* scenario masks for corrupted-input evaluation (simulated; never presented as real outage evidence).
* history: own-station flow window (B, N, L, 2) scaled by fold-local station means, plus availability (C5R and probes).
"""

import copy

import numpy as np
import torch

from ..architectures import config as AC
from ..architectures import features as FT
from ..baselines.data import P0, neural_inputs, tab_features

LOOKBACK = AC.LOOKBACK
STATUS_ARRAYS = ("status", "status_class", "age_min", "trips_since", "reliability", "cls_valid")


@torch.no_grad()
def bank_features_st(v, dd, banks, t, task, freeze, avail_extra=None):
    """As features.bank_features with avail_extra (B, L, N) bool (True = available) or None."""
    dev = t.device
    B, N = len(t), v.N
    X = v.t
    L = LOOKBACK
    freeze = torch.as_tensor(freeze, device=dev)
    c_flow = torch.minimum(t, freeze)
    c_inst = torch.minimum(t + 1, freeze)
    r = t[:, None] + torch.arange(-L, 0, device=dev)
    fl = X["flows"][r + P0].float()                                                          # (B, L, N, 2)
    av = (X["flow_time_valid"][r + P0].bool() & (r >= 0))[..., None].expand(B, L, N)
    if avail_extra is not None:
        av = av & avail_extra
    fl = torch.where(av[..., None], fl, torch.zeros((), device=dev))
    Pr, _ = banks["flow"].query(dd.key[r + P0].long(), c_flow[:, None].expand(B, L))       # (B, L, N, 2)
    feats = []
    for w in AC.R_WINDOWS:
        a = av[:, -w:].float()                                                               # (B, w, N)
        cnt = a.sum(1)                                                                       # (B, N)
        m_rec = (fl[:, -w:] * a[..., None]).sum(1) / cnt.clamp(min=1)[..., None]
        m_pro = (Pr[:, -w:] * a[..., None]).sum(1) / cnt.clamp(min=1)[..., None]
        lr, lp = torch.log1p(m_rec), torch.log1p(m_pro)
        feats += [lr, (cnt / w)[..., None], lp, (lr - lp) * (cnt > 0)[..., None]]
    R = torch.cat(feats, -1)
    k = AC.LOCAL_BINS
    a16 = av[:, -k:]                                                                         # (B, k, N)
    z = (torch.log1p(fl[:, -k:]) - torch.log1p(Pr[:, -k:])) * a16[..., None]
    loc = torch.cat([z, a16[..., None].float()], -1).permute(0, 2, 1, 3)                    # (B, N, k, 3)
    q = a16.float().mean(1)                                                                  # (B, N)
    H = torch.as_tensor(AC.H, device=dev)
    tab = torch.stack([tab_features(v, t, h, task)[..., FT.N_TAB_RECENT:] for h in AC.H], 2)
    if task == "status":
        ks = t[:, None] + H
        fr, n = banks["status"].query(dd.key[ks + P0].long(), c_inst[:, None].expand(B, len(AC.H)))
        fr = fr.permute(0, 2, 1, 3); n = n.permute(0, 2, 1)
        prof = torch.cat([fr, torch.log1p(n)[..., None], (n == 0).float()[..., None]], -1)
        p0 = torch.log(fr.clamp(min=1e-4))
    else:
        kt = t[:, None] + H - 1
        Pt, n = banks["flow"].query(dd.key[kt + P0].long(), c_flow[:, None].expand(B, len(AC.H)))
        Pt = Pt.permute(0, 2, 1, 3)
        nn_ = n[:, None, :, None].expand(B, N, len(AC.H), 1)
        prof = torch.cat([torch.log1p(Pt), torch.log1p(nn_), (nn_ == 0).float()], -1)
        p0 = Pt[..., AC.FLOW_TASKS.index(task)].clamp(min=AC.PROFILE["floor"])
    hb = torch.cat([tab, prof], -1)
    return dict(hb=hb.float(), r=R.float(), loc=loc.float(), q=q.float(), p0=p0.float())


def c5_inputs_st(v, dd, banks, t, period, task, freeze, avail_extra=None):
    x, ctx, y, m = neural_inputs(v, t, LOOKBACK, period, task, station_flow_mask=avail_extra)
    b = bank_features_st(v, dd, banks, t, task, freeze, avail_extra)
    b.update(x=x, ctx=ctx)
    return b, y, m


def stale_view(v, k):
    """Shallow copy of a DeviceContract view whose status-derived arrays at padded row p hold the clean values of row p - k
    (the status feed is k steps old). Rows that would come from before the padded start keep their fill values."""
    if k <= 0:
        return v
    w = copy.copy(v)
    w.t = dict(v.t)
    for name in STATUS_ARRAYS:
        a = v.t[name]
        s = a.clone()
        s[k:] = a[:-k]
        if name == "age_min":
            s[k:] = torch.where(a[:-k] >= 0, a[:-k] + 15 * k, a[:-k])
        w.t[name] = s
    return w


# ------------------------------------------------------------------ simulated corruption scenarios
def scenario_mask(name, t, N, L, geo_comm=None, seed=0):
    """(B, L, N) bool availability for flow inputs (True = kept) and status delay k. Fixed seeds; never data-dependent."""
    dev = t.device
    B = len(t)
    keep = torch.ones(B, L, N, dtype=torch.bool, device=dev)
    k_stale = 0
    pos = torch.arange(L, device=dev)
    if name in ("clean", None):
        pass
    elif name == "network_gap_1h":
        keep[:, pos >= L - 4] = False
    elif name == "contiguous_gap_6h":
        keep[:, pos >= L - 24] = False
    elif name in ("station_missing20_3h", "clustered_missing_3h"):
        g = np.random.default_rng(seed)
        if name == "station_missing20_3h":
            hit = g.random(N) < 0.2
        else:
            comm = np.asarray(geo_comm) if geo_comm is not None else np.zeros(N, np.int64)
            order = g.permutation(np.unique(comm))
            hit = np.zeros(N, bool)
            for c in order:
                if hit.mean() >= 0.2:
                    break
                hit |= comm == c
        hit_t = torch.as_tensor(hit, device=dev)
        keep[:, (pos >= L - 12)[:, None] & hit_t[None, :]] = False
    elif name == "stale_status_2h":
        k_stale = 8
    else:
        raise ValueError(name)
    return keep, k_stale


# ------------------------------------------------------------------ own-station history (C5R, probes)
def flow_scale(v):
    """Fold-local station scale (N, 2): log1p of the fold-training mean count per bin (view statistics, rows < fit end)."""
    return torch.log1p(v.flow_mean.clamp(min=0))


@torch.no_grad()
def history(v, t, L, avail_extra=None):
    """z (B, N, L, 2) = log1p(count) - log1p(fold-local station mean), 0 where unavailable; a (B, N, L) availability."""
    dev = t.device
    B, N = len(t), v.N
    r = t[:, None] + torch.arange(-L, 0, device=dev)
    rr = (r + P0).clamp(min=0)
    av = (v.t["flow_time_valid"][rr].bool() & (r + P0 >= 0) & (r >= 0))[..., None].expand(B, L, N)
    if avail_extra is not None:
        av = av & avail_extra
    fl = v.t["flows"][rr].float()
    z = torch.log1p(fl) - flow_scale(v)[None, None]
    z = torch.where(av[..., None], z, torch.zeros((), device=dev))
    return z.permute(0, 2, 1, 3).contiguous(), av.permute(0, 2, 1).contiguous()


def ctx_inputs(v, t, task):
    """(B, N, 8 + 4 x 9): fold-local static features + target-time calendar (as the C3 ctx, without the recent window)."""
    from ..baselines import config as BC
    H = torch.as_tensor(BC.H, device=t.device)
    off = H if task == "status" else H - 1
    tt = v.t["calendar_tt"][t[:, None] + off + P0][..., list(BC.TIME_COLS)].reshape(len(t), -1).float()
    return torch.cat([v.static[None].expand(len(t), -1, -1), tt[:, None].expand(len(t), v.N, tt.shape[-1])], -1)


def profile_anchor(dd, banks, t, task, freeze):
    """C5 profile anchor p0: flows (B, N, H) rate at the target slot; status (B, N, H, 3) log frequencies (cutoffs as C5)."""
    dev = t.device
    freeze = torch.as_tensor(freeze, device=dev)
    H = torch.as_tensor(AC.H, device=dev)
    B = len(t)
    if task == "status":
        fr, _ = banks["status"].query(dd.key[t[:, None] + H + P0].long(), torch.minimum(t + 1, freeze)[:, None].expand(B, len(AC.H)))
        return torch.log(fr.permute(0, 2, 1, 3).clamp(min=1e-4))
    Pt, _ = banks["flow"].query(dd.key[t[:, None] + H - 1 + P0].long(), torch.minimum(t, freeze)[:, None].expand(B, len(AC.H)))
    return Pt.permute(0, 2, 1, 3)[..., AC.FLOW_TASKS.index(task)].clamp(min=AC.PROFILE["floor"])
