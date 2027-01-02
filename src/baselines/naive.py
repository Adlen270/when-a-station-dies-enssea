"""B01-B05 naive and climatological references (deterministic, fitted on the full fold training slice when needed).

Flow target bin k = t+h-1; status target instant k = t+h. Fallback hierarchy (train-only, never label-conditioned):
  B02 flow   : latest valid flow bin in [t-96, t-1]  -> B05 profile
  B02 status : as-of class at t (observed, known)    -> B05 profile probabilities
  B03/B04    : same target slot `lag` steps earlier (valid bin / observed known class) -> B05 profile
  B05 flows  : station x day-type x local slot mean  -> station x slot (all day-types) -> station mean -> global mean
  B05 status : (counts + a * station marginal) / (n + a), station marginal = (counts + a * global) / (n + a), a = 1
Deterministic class predictions use one-hot probabilities clipped to [EPS_P, 1] and renormalised (predeclared; no smoothing).
"""

import torch

from ..contract import spec
from . import config as C
from .data import P0

DAY_SLOTS = 3 * 96


@torch.no_grad()
def fit_profile(v, key, fit_end, chunk=2048):
    """Train-only profile on rows [0, fit_end): flow bins k < fit_end, status labels at instants k < fit_end."""
    X, dev, N = v.t, key.device, v.N
    S = torch.zeros(DAY_SLOTS, N, 2, dtype=torch.float64, device=dev); Cn = torch.zeros(DAY_SLOTS, dtype=torch.float64, device=dev)
    Q = torch.zeros(DAY_SLOTS, N, 3, dtype=torch.float64, device=dev)
    for a in range(0, fit_end, chunk):
        k = torch.arange(a, min(fit_end, a + chunk), device=dev) + P0
        kk = key[k]
        fv = X["flow_time_valid"][k]
        S.index_add_(0, kk[fv], X["flows"][k][fv].double()); Cn.index_add_(0, kk[fv], torch.ones(int(fv.sum()), dtype=torch.float64, device=dev))
        c = X["status_class"][k].long(); ok = X["cls_valid"][k] & (c >= 0)
        oh = torch.nn.functional.one_hot(c.clamp(0, 2), 3).double() * ok[..., None]
        Q.index_add_(0, kk, oh)
    # flows with fallback hierarchy
    slot = torch.arange(DAY_SLOTS, device=dev) % 96
    S2 = torch.zeros(96, N, 2, dtype=torch.float64, device=dev).index_add_(0, slot, S)
    C2 = torch.zeros(96, dtype=torch.float64, device=dev).index_add_(0, slot, Cn)
    st_mean = S.sum(0) / Cn.sum().clamp(min=1)
    glob = st_mean.mean(0)
    lvl1 = S / Cn.clamp(min=1)[:, None, None]
    lvl2 = (S2 / C2.clamp(min=1)[:, None, None])[slot]
    fb3 = st_mean if Cn.sum() > 0 else glob[None].expand(N, 2)
    flow = torch.where((Cn > 0)[:, None, None], lvl1, torch.where((C2[slot] > 0)[:, None, None], lvl2, fb3[None]))
    # status with hierarchical Dirichlet smoothing
    a = C.ALPHA_STATUS
    tot = Q.sum((0, 1))
    g = tot / tot.sum() if tot.sum() > 0 else torch.full((3,), 1 / 3, dtype=torch.float64, device=dev)
    qs = Q.sum(0)
    marg = (qs + a * g) / (qs.sum(-1, keepdim=True) + a)
    prob = (Q + a * marg[None]) / (Q.sum(-1, keepdim=True) + a)
    majority = int(torch.argmax(tot))
    stats = dict(flow_keys_without_data=int((Cn == 0).sum()), flow_keys_fallback_slot=int(((Cn == 0) & (C2[slot] > 0)).sum()),
                 status_label_count=int(tot.sum()), status_class_counts=tot.long().tolist(), majority_class=majority, fit_end=int(fit_end))
    return dict(flow=flow.float(), status=prob.float(), majority=majority, stats=stats)


def onehot_prob(cls, k=3):
    p = torch.nn.functional.one_hot(cls.clamp(0, k - 1), k).float().clamp(min=C.EPS_P)
    return p / p.sum(-1, keepdim=True)


@torch.no_grad()
def predict(mid, v, key, prof, t, task):
    """Returns predictions for origins t: flows (B,H,N) mean counts or status (B,H,N,3) probabilities, plus fallback mask (B,H,N)."""
    kind = C.MODELS[mid]["kind"]
    X, dev = v.t, t.device
    B, N = len(t), v.N
    H = torch.as_tensor(C.H, device=dev)
    status = task == "status"
    k = t[:, None] + (H if status else H - 1)                           # target index (B,H)
    if status:
        base = prof["status"][key[k + P0]]                              # (B,H,N,3)
    else:
        base = prof["flow"][key[k + P0]][..., spec.FLOW_CHANNELS.index(task)]   # (B,H,N)
    fb = torch.zeros(B, len(H), N, dtype=torch.bool, device=dev)
    if kind == "profile":
        return base, fb
    if kind == "zero_majority":
        if status:
            return onehot_prob(torch.full((B, len(H), N), prof["majority"], dtype=torch.long, device=dev)), fb
        return torch.zeros(B, len(H), N, device=dev), fb
    j = None if status else spec.FLOW_CHANNELS.index(task)
    if kind == "persistence":
        if status:
            c = X["status_class"][t + P0].long(); ok = ((X["reliability"][t + P0] & 1) == 0) & (c >= 0)   # (B,N)
            ok = ok[:, None].expand(B, len(H), N); c = c[:, None].expand(B, len(H), N)
            return torch.where(ok[..., None], onehot_prob(c), base), ~ok
        r = t[:, None] + torch.arange(-96, 0, device=dev) + P0
        fv = X["flow_time_valid"][r]                                     # (B,96)
        has = fv.any(1)
        last = 95 - torch.argmax(fv.flip(1).int(), 1)                   # last valid position
        val = X["flows"][r[torch.arange(B, device=dev), last]][..., j].float()   # (B,N)
        ok = has[:, None, None].expand(B, len(H), N)
        return torch.where(ok, val[:, None].expand(B, len(H), N), base), ~ok
    lag = C.MODELS[mid]["lag"]
    ks = k - lag                                                        # <= t (status) or <= t-1 (flow) because h <= 12 < lag
    assert int(H.max()) < lag
    if status:
        c = X["status_class"][ks + P0].long(); ok = ((X["reliability"][ks + P0] & 1) == 0) & (c >= 0)
        return torch.where(ok[..., None], onehot_prob(c), base), ~ok
    ok = X["flow_time_valid"][ks + P0][..., None].expand(B, len(H), N)
    val = X["flows"][ks + P0][..., j].float()
    return torch.where(ok, val, base), ~ok
