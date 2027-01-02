"""UM-C5 causal feature bank on top of the verified C3 inputs.

Per batch of origins t (B,) the model receives
  x   (B, N, 96, 32)  C3 recent window (flow bins <= t-1, status instants <= t)            [C3 neural_inputs, unchanged]
  ctx (B, N, 44)      C3 static + target calendar                                         [C3 neural_inputs, unchanged]
  hb  (B, N, H, Fh)   per horizon: C3 causal anchors (day, week, 4-week mean; status day / 4-week frequencies; status state,
                      calendar, static) WITHOUT the C3 recent-flow columns, plus the causal profile P at the target slot
  r   (B, N, 28)      R bank: masked recent means over 4/12/24/96 bins, coverage, matching profile means, log deviations
  loc (B, N, 16, 3)   last 16 bins: anomaly log1p(y) - log1p(P) for both flow channels (0 where unavailable) + availability
  q   (B, N)          fraction of available flow bins among the last 16 (RASP attenuation)
  p0  (B, N, H) flows: profile rate of the task channel at the target slot; status: (B, N, H, 3) log profile frequencies

Profile P (station x day-type x local slot, keys from the deterministic calendar) is read from prefix sums with a cutoff
  flows:   rows r < min(t, freeze)        (flow bins up to t-1)
  status:  instants r < min(t + 1, freeze) (instants up to t)
freeze = end of the fitting window: training rows use their own causal prefix (never their target or later rows); inner holdout
rows are frozen at the inner fit end; outer evaluation rows at the full fold end. Past-only hierarchical fallback:
station x key -> station -> network -> fixed prior (config.PROFILE). Recent-flow features use the availability mask (optionally
intersected with a corruption mask), never imputed values; a real zero count with availability 1 stays a zero.
"""

import torch

from ..baselines import data as BD
from ..baselines.data import P0, neural_inputs, tab_features
from . import config as C

N_TAB_RECENT = 12                                   # C3 tab columns 0..11 = recent-flow lags/sums + flow validity (rebuilt here)
assert BD.TAB_NAMES[N_TAB_RECENT - 1] == "flow_valid_frac96" and BD.TAB_NAMES[N_TAB_RECENT] == "log1p_dep_day"
N_TAB_KEEP = BD.N_TAB - N_TAB_RECENT
N_R = 7 * len(C.R_WINDOWS)
N_LOC = 3
N_HB = {"flow": N_TAB_KEEP + 4, "status": N_TAB_KEEP + 5}


def n_hb(task):
    return N_HB["status" if task == "status" else "flow"]


class ProfileBank:
    """Prefix sums sorted by (calendar key, time): profile(key, cutoff) in O(log T) per query, exact integer arithmetic,
    no fitted statistic crosses a cutoff (invariant to every row >= cutoff)."""

    def __init__(s, dd, kind):
        X, T, dev = dd.base.t, dd.T, dd.device
        s.kind, s.T, s.N = kind, T, dd.N
        key = dd.key[P0:P0 + T].long()
        comp = key * T + torch.arange(T, device=dev)
        order = torch.argsort(comp)
        s.comp = comp[order].contiguous()
        z1 = lambda a: torch.cat([torch.zeros((1,) + a.shape[1:], dtype=a.dtype, device=dev), a])
        if kind == "flow":
            fv = X["flow_time_valid"][P0:P0 + T].bool()
            w = X["flows"][P0:P0 + T].int() * fv[:, None, None].int()                       # (T, N, 2), zeros where unavailable
            s.cs_key = z1(torch.cumsum(w[order], 0, dtype=torch.int32))
            s.cn_key = z1(torch.cumsum(fv[order].int(), 0, dtype=torch.int32))               # (T+1,)
            s.cs_t = z1(torch.cumsum(w, 0, dtype=torch.int32))
            s.cn_t = z1(torch.cumsum(fv.int(), 0, dtype=torch.int32))
        else:
            cls = X["status_class"][P0:P0 + T].long()
            ok = (cls >= 0) & ((X["reliability"][P0:P0 + T] & 1) == 0)                       # observed at the instant (as C3 inputs)
            oh = torch.nn.functional.one_hot(cls.clamp(0, 2), 3).int() * ok[..., None].int()  # (T, N, 3)
            s.cs_key = z1(torch.cumsum(oh[order], 0, dtype=torch.int32))
            s.cn_key = z1(torch.cumsum(ok[order].int(), 0, dtype=torch.int32))               # (T+1, N)
            s.cs_t = z1(torch.cumsum(oh, 0, dtype=torch.int32))
            s.cn_t = z1(torch.cumsum(ok.int(), 0, dtype=torch.int32))

    def nbytes(s):
        return sum(a.numel() * a.element_size() for a in (s.comp, s.cs_key, s.cn_key, s.cs_t, s.cn_t))

    def query(s, keys, cut):
        """keys, cut: same-shape int64 tensors (S). Returns flows: (P (S, N, 2) mean counts per bin, n (S,) support);
        status: (freq (S, N, 3), n (S, N))."""
        P = C.PROFILE
        cut = cut.clamp(0, s.T)
        idx = torch.searchsorted(s.comp, keys * s.T + cut)
        st = torch.searchsorted(s.comp, keys * s.T)
        S_ = (s.cs_key[idx] - s.cs_key[st]).float()
        n = (s.cn_key[idx] - s.cn_key[st]).float()
        Sst, nst = s.cs_t[cut].float(), s.cn_t[cut].float()
        if s.kind == "flow":
            G = (Sst.sum(-2) + P["prior_flow"]) / (nst[..., None] * s.N + 1)                  # network rate (S, 2)
            mst = (Sst + P["b_station"] * G[..., None, :]) / (nst[..., None, None] + P["b_station"])
            return (S_ + P["a_key"] * mst) / (n[..., None, None] + P["a_key"]), n
        pr = torch.as_tensor(P["prior_status"], device=Sst.device)
        G = (Sst.sum(-2) + pr) / (nst.sum(-1)[..., None] + 1)                                 # network frequencies (S, 3)
        mst = (Sst + P["b_station"] * G[..., None, :]) / (nst[..., None] + P["b_station"])
        return (S_ + P["a_key"] * mst) / (n[..., None] + P["a_key"]), n


def make_banks(dd, tasks):
    out = {"flow": ProfileBank(dd, "flow")}
    if "status" in tasks:
        out["status"] = ProfileBank(dd, "status")
    return out


@torch.no_grad()
def bank_features(v, dd, banks, t, task, freeze, flow_mask=None):
    """Feature bank (see module doc) for origins t (B,). flow_mask: optional (B, 96) bool extra availability (corruption)."""
    dev = t.device
    B, N = len(t), v.N
    X = v.t
    L = C.LOOKBACK
    freeze = torch.as_tensor(freeze, device=dev)
    c_flow = torch.minimum(t, freeze)
    c_inst = torch.minimum(t + 1, freeze)
    r = t[:, None] + torch.arange(-L, 0, device=dev)                                         # flow bins t-96 .. t-1
    fl = X["flows"][r + P0].float()                                                          # (B, L, N, 2)
    av = X["flow_time_valid"][r + P0].bool() & (r >= 0)
    if flow_mask is not None:
        av = av & flow_mask
    fl = fl * av[..., None, None]
    Pr, _ = banks["flow"].query(dd.key[r + P0].long(), c_flow[:, None].expand(B, L))       # (B, L, N, 2)
    feats = []
    for w in C.R_WINDOWS:
        a = av[:, -w:].float()
        cnt = a.sum(1)
        m_rec = (fl[:, -w:] * a[..., None, None]).sum(1) / cnt.clamp(min=1)[:, None, None]
        m_pro = (Pr[:, -w:] * a[..., None, None]).sum(1) / cnt.clamp(min=1)[:, None, None]
        lr, lp = torch.log1p(m_rec), torch.log1p(m_pro)
        feats += [lr, (cnt / w)[:, None, None].expand(B, N, 1), lp, (lr - lp) * (cnt > 0)[:, None, None]]
    R = torch.cat(feats, -1)
    k = C.LOCAL_BINS
    a16 = av[:, -k:]
    z = (torch.log1p(fl[:, -k:]) - torch.log1p(Pr[:, -k:])) * a16[..., None, None]           # (B, k, N, 2)
    loc = torch.cat([z, a16[..., None, None].float().expand(B, k, N, 1)], -1).permute(0, 2, 1, 3)
    q = a16.float().mean(1)[:, None].expand(B, N)
    H = torch.as_tensor(C.H, device=dev)
    tab = torch.stack([tab_features(v, t, h, task)[..., N_TAB_RECENT:] for h in C.H], 2)      # (B, N, H, N_TAB_KEEP)
    if task == "status":
        ks = t[:, None] + H                                                                  # target instants
        fr, n = banks["status"].query(dd.key[ks + P0].long(), c_inst[:, None].expand(B, len(C.H)))   # (B, H, N, 3), (B, H, N)
        fr = fr.permute(0, 2, 1, 3); n = n.permute(0, 2, 1)
        prof = torch.cat([fr, torch.log1p(n)[..., None], (n == 0).float()[..., None]], -1)
        p0 = torch.log(fr.clamp(min=1e-4))
    else:
        kt = t[:, None] + H - 1                                                              # flow target bins
        Pt, n = banks["flow"].query(dd.key[kt + P0].long(), c_flow[:, None].expand(B, len(C.H)))       # (B, H, N, 2), (B, H)
        Pt = Pt.permute(0, 2, 1, 3)
        nn_ = n[:, None, :, None].expand(B, N, len(C.H), 1)
        prof = torch.cat([torch.log1p(Pt), torch.log1p(nn_), (nn_ == 0).float()], -1)
        p0 = Pt[..., C.FLOW_TASKS.index(task)].clamp(min=C.PROFILE["floor"])
    hb = torch.cat([tab, prof], -1)
    return dict(hb=hb.float(), r=R.float(), loc=loc.float(), q=q.float(), p0=p0.float())


def c5_inputs(v, dd, banks, t, period, task, freeze, flow_mask=None):
    """Full model input dict + targets. period: target window (targets >= period end masked, as C3)."""
    sfm = None if flow_mask is None else flow_mask[:, :, None].expand(len(t), C.LOOKBACK, v.N)
    x, ctx, y, m = neural_inputs(v, t, C.LOOKBACK, period, task, station_flow_mask=sfm)
    b = bank_features(v, dd, banks, t, task, freeze, flow_mask)
    b.update(x=x, ctx=ctx)
    return b, y, m
