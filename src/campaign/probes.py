"""G1 conditional spatial dependence: lightweight nonlinear probes on the residuals of the frozen RASP-Net core (flows).

All probe inputs are observable at the forecast origin t:
  own:       Pearson residuals of the frozen core's 15-min forecasts for bins t-1..t-4 (residual of bin b = (y_b - mu_b)/sqrt(mu_b),
             mu_b = h=1 forecast issued at origin b, observed at b+1 <= t), own departures/arrivals log-anomalies for bins t-1..t-4
             (log1p count - log1p fold-training station mean), availability, own status class at instant t;
  neighbour: weighted means over the graph neighbours of the same residual / anomaly lags, and the neighbour empty / full
             fractions at instant t.
The probe (2-layer MLP, 32 hidden, small initial output) adds a per-horizon correction to the frozen core score. The 'own'
probe has the identical architecture with the neighbour block set to zero (matched capacity). Graphs: geo, fold-local OD,
distance-matched random, network mean. Lag dependence: neighbour lag k removed at inference only (descriptive).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..architectures import models as M
from ..baselines.data import P0
from . import config as C
from .inputs import flow_scale

N_OWN, N_NB = 4 + 8 + 4 + 3, 4 + 8 + 2


class ResidualBank:
    """Per-bin Pearson residuals of the frozen core (h = 1) and own anomalies, for bins [0, outer end)."""

    @torch.no_grad()
    def __init__(s, cache, v, task):
        dev = cache.score.device
        o0, o1 = cache.meta["origins"]
        b = torch.arange(o0, o1, device=dev)
        y = v.t["flows"][b + P0][..., C.FLOW_TASKS.index(task)].float()                # (T, N) bin b counts
        av = v.t["flow_time_valid"][b + P0].bool()
        mu = F.softplus(cache.score[:, :, 0]) + 1e-6                                     # forecast of bin b from origin b
        s.res = torch.where(av[:, None], ((y - mu) / mu.sqrt()).clamp(-10, 10), torch.zeros((), device=dev)).half()
        z = torch.log1p(v.t["flows"][b + P0].float()) - flow_scale(v)[None]
        s.z = torch.where(av[:, None, None], z, torch.zeros((), device=dev)).half()       # (T, N, 2)
        s.av = av
        s.cls = v.t["status_class"][b + P0 + 1].long()                                  # instant b + 1 (status at the origin b+1)
        s.o0 = o0

    def lags(s, o, L=4):
        idx = o[:, None] - torch.arange(1, L + 1, device=o.device) - s.o0                # bins t-1..t-L
        ok = idx >= 0
        ii = idx.clamp(min=0)
        res = torch.where(ok[..., None], s.res[ii].float(), torch.zeros((), device=o.device))          # (B, L, N)
        z = torch.where(ok[..., None, None], s.z[ii].float(), torch.zeros((), device=o.device))        # (B, L, N, 2)
        av = (s.av[ii] & ok).float()                                                                    # (B, L)
        j = o - 1 - s.o0
        cls = torch.where((j >= 0)[:, None], s.cls[j.clamp(min=0)], torch.full_like(s.cls[0], -1)[None].expand(len(o), -1))  # instant t
        return res, z, av, cls


def features(bank, o, graph):
    """own (B, N, N_OWN), nb (B, N, N_NB); graph: ('sparse', idx, w) | ('network',) | ('own',)."""
    res, z, av, cls = bank.lags(o)
    B, L, N = res.shape
    oh = F.one_hot((cls + 1).clamp(0, 3), 4)[..., 1:].float()                                         # (B, N, 3) known classes
    own = torch.cat([res.permute(0, 2, 1), z.permute(0, 2, 1, 3).reshape(B, N, -1), av[:, None].expand(B, N, L), oh], -1)
    lagged = torch.cat([res[..., None], z], -1)                                                         # (B, L, N, 3)
    st = torch.stack([(cls == 0).float(), (cls == 2).float()], -1)                                      # (B, N, 2)
    kind = graph[0]
    if kind == "own":
        nb = torch.zeros(B, N, N_NB, device=o.device)
    elif kind == "network":
        nb = torch.cat([lagged.mean(2, keepdim=True).expand(B, L, N, 3).permute(0, 2, 1, 3).reshape(B, N, -1),
                        st.mean(1, keepdim=True).expand(B, N, 2)], -1)
    else:
        idx, w = graph[1], graph[2]
        agg = (lagged[:, :, idx] * w[None, None, :, :, None]).sum(3)                                    # (B, L, N, 3)
        nb = torch.cat([agg.permute(0, 2, 1, 3).reshape(B, N, -1), (st[:, idx] * w[None, :, :, None]).sum(2)], -1)
    return own, nb


class Probe(nn.Module):
    def __init__(s, kout=1, hidden=C.PROBE["hidden"]):
        super().__init__()
        s.f1 = nn.Linear(N_OWN + N_NB, hidden)
        s.f2 = M.small_init(nn.Linear(hidden, C.NH * kout))
        s.kout = kout

    def forward(s, a, q, own, nb):
        B, N, _ = own.shape
        return s.f2(F.gelu(s.f1(torch.cat([own, nb], -1)))).reshape(B, N, C.NH, s.kout)


def extra_fn(bank, graph, drop_lag=None):
    def f(o):
        own, nb = features(bank, o, graph)
        if drop_lag is not None:                                       # neighbour lag k removed (inference-only importance)
            nb = nb.clone()
            k = drop_lag - 1
            nb[..., 3 * k:3 * k + 3] = 0                                 # [residual, dep, arr] of lag k
        return dict(own=own, nb=nb)
    return f


def graph_spec(kind, graphs, dev):
    if kind in ("own", "network"):
        return (kind,)
    idx, w = graphs[kind]
    return ("sparse", torch.as_tensor(idx, device=dev), torch.as_tensor(w, dtype=torch.float32, device=dev))
