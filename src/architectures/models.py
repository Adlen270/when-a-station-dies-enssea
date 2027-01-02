"""UM-C5 architectures. All are global (weights shared across stations), independent per task, direct four-horizon outputs
(B, N, H, K): K = 1 raw count score (mean = softplus(score) + 1e-6, the C3 convention) or K = 3 status logits.

A1 SeasonGRU  : GRU over the C3 96 x 32 window -> last state, fused with R, station embedding, static/target calendar; per
                horizon a residual MLP also reads the horizon's causal anchors and profile (hb) and a horizon one-hot.
A2 MS-ID Mixer: three mask-aware scales of the same window (16 x 15 min, 24 x 1 h, 8 x 3 h), per-scale projection and two
                residual token/feature mixing blocks (LayerNorm, GELU), mean-pooled summaries; same fusion/head as A1.
A3 RASP-Net   : flows: score = invsoftplus(p0) + delta_season + q_flow * delta_local + delta_graph (delta_graph = 0 in the core);
                status: logits = log profile frequencies + delta_season + delta_local (independent model, no q, no graph).
                Final correction layers start near zero (std 1e-3, recorded); nothing is frozen.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baselines.data import N_CTX, N_X
from . import config as C
from .features import N_LOC, N_R, n_hb

STATE_CH = list(range(3, N_X))           # C3 per-step channels after flow z (2) and flow availability (1): status, age, reliability, ...
INIT_STD = 1e-3


def inv_softplus(x):
    """Stable inverse softplus in float32: x + log(-expm1(-x)) (x > 0)."""
    x = x.float()
    return x + torch.log(-torch.expm1(-x))


def small_init(lin):
    nn.init.normal_(lin.weight, 0.0, INIT_STD); nn.init.zeros_(lin.bias)
    return lin


class ResMLP(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.ln, s.f1, s.f2 = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, d)

    def forward(s, z):
        return z + s.f2(F.gelu(s.f1(s.ln(z))))


class HorizonHead(nn.Module):
    """shared (B,N,d) + hb (B,N,H,Fh) + horizon one-hot -> (B,N,H,K): Linear -> 2 residual MLP blocks -> Linear."""

    def __init__(s, d_shared, fh, width, k):
        super().__init__()
        s.inp = nn.Linear(d_shared + fh + C.NH, width)
        s.blocks = nn.Sequential(ResMLP(width), ResMLP(width))
        s.out = nn.Linear(width, k)
        s.register_buffer("oh", torch.eye(C.NH), persistent=False)

    def forward(s, shared, hb):
        B, N, H, _ = hb.shape
        z = torch.cat([shared[:, :, None].expand(B, N, H, shared.shape[-1]), hb.to(shared.dtype),
                       s.oh[None, None].expand(B, N, H, H).to(shared.dtype)], -1)
        return s.out(s.blocks(F.gelu(s.inp(z))))


class Embed(nn.Module):
    def __init__(s, n_stations):
        super().__init__()
        s.emb = nn.Embedding(n_stations, C.EMB_DIM)

    def forward(s, B):
        return s.emb.weight[None].expand(B, -1, -1)


class SeasonGRU(nn.Module):
    def __init__(s, cfg, task, N):
        super().__init__()
        hid, w = cfg["hidden"], cfg["width"]
        s.k = 3 if task == "status" else 1
        s.gru = nn.GRU(N_X, hid, batch_first=True)
        s.emb = Embed(N)
        s.fuse = nn.Sequential(nn.Linear(hid + N_R + C.EMB_DIM + N_CTX, w), nn.GELU())
        s.head = HorizonHead(w, n_hb(task), w, s.k)

    def forward(s, b):
        x = b["x"]
        B, N, L, Fi = x.shape
        _, h = s.gru(x.reshape(B * N, L, Fi))
        h = h[-1].reshape(B, N, -1)
        z = s.fuse(torch.cat([h, b["r"].to(h.dtype), s.emb(B).to(h.dtype), b["ctx"].to(h.dtype)], -1))
        return s.head(z, b["hb"])


def masked_pool(x, size):
    """(B, N, L, F) -> (B, N, L/size, F): flow channels (0, 1) averaged over available steps only (channel 2 = availability),
    availability -> fraction available, every other channel the plain mean."""
    B, N, L, Fi = x.shape
    z = x.reshape(B, N, L // size, size, Fi)
    av = z[..., 2:3]
    fl = (z[..., 0:2] * av).sum(3) / av.sum(3).clamp(min=1)
    return torch.cat([fl, av.mean(3), z[..., 3:].mean(3)], -1)


class MixBlock(nn.Module):
    """Token mixing (across time tokens) then feature mixing, both residual MLPs with LayerNorm and GELU."""

    def __init__(s, n_tok, d, width):
        super().__init__()
        s.ln1, s.t1, s.t2 = nn.LayerNorm(d), nn.Linear(n_tok, width), nn.Linear(width, n_tok)
        s.ln2, s.f1, s.f2 = nn.LayerNorm(d), nn.Linear(d, width), nn.Linear(width, d)

    def forward(s, z):                                                  # (..., n_tok, d)
        z = z + s.t2(F.gelu(s.t1(s.ln1(z).transpose(-1, -2)))).transpose(-1, -2)
        return z + s.f2(F.gelu(s.f1(s.ln2(z))))


class MSIDMixer(nn.Module):
    SCALES = ((1, 16), (4, 24), (12, 8))                                # (pool size, tokens): 16 x 15 min, 24 x 1 h, 8 x 3 h

    def __init__(s, cfg, task, N):
        super().__init__()
        d, w = cfg["d"], cfg["width"]
        s.k = 3 if task == "status" else 1
        s.proj = nn.ModuleList([nn.Linear(N_X, d) for _ in s.SCALES])
        s.mix = nn.ModuleList([nn.Sequential(*[MixBlock(n, d, w) for _ in range(cfg["blocks"])]) for _, n in s.SCALES])
        s.emb = Embed(N)
        s.fuse = nn.Sequential(nn.Linear(3 * d + N_R + C.EMB_DIM + N_CTX, w), nn.GELU())
        s.head = HorizonHead(w, n_hb(task), w, s.k)

    def forward(s, b):
        x = b["x"]
        B, N, L, _ = x.shape
        summ = []
        for (size, n), proj, mix in zip(s.SCALES, s.proj, s.mix):
            xs = x[:, :, -n:] if size == 1 else masked_pool(x, size)[:, :, -n:]
            summ.append(mix(proj(xs)).mean(2).float())
        z = s.fuse(torch.cat(summ + [b["r"], s.emb(B), b["ctx"]], -1))
        return s.head(z, b["hb"])


class RASPNet(nn.Module):
    """Flow model. Season route: [R, hb_h, embedding, ctx, horizon] -> delta_s. Local route: [anomaly window (16 x 3), R,
    origin state (C3 channels 3..31 at the last step), embedding, ctx] -> representation a -> per horizon delta_l.
    Optional sparse late spatial route on a (prepared controls; graph='none' in the principal run)."""

    def __init__(s, cfg, task, N, graph=None):
        super().__init__()
        assert task != "status"
        w, wl = cfg["width"], cfg["local"]
        s.anchor, s.att, s.graph = cfg["anchor"], cfg["attenuation"], cfg["graph"]
        s.emb = Embed(N)
        s.season = nn.Sequential(nn.Linear(N_R + n_hb(task) + C.EMB_DIM + N_CTX + C.NH, w), nn.GELU(), ResMLP(w))
        s.season_out = small_init(nn.Linear(w, 1))
        s.local = nn.Sequential(nn.Linear(C.LOCAL_BINS * N_LOC + N_R + len(STATE_CH) + C.EMB_DIM + N_CTX, wl), nn.GELU(),
                                nn.Linear(wl, wl), nn.GELU())
        s.local_h = nn.Sequential(nn.Linear(wl + C.NH, wl), nn.GELU())
        s.local_out = small_init(nn.Linear(wl, 1))
        if s.anchor == "direct":
            s.intercept = nn.Parameter(torch.zeros(()))
        if s.graph != "none":
            s.msg = nn.Sequential(nn.Linear(wl + 1 + C.NH, wl), nn.GELU())
            s.msg_out = small_init(nn.Linear(wl, 1))
            if s.graph not in ("self", "network"):
                idx, wt = graph
                s.register_buffer("nidx", torch.as_tensor(idx, dtype=torch.long), persistent=False)
                s.register_buffer("nw", torch.as_tensor(wt, dtype=torch.float32), persistent=False)
        s.register_buffer("oh", torch.eye(C.NH), persistent=False)

    def forward(s, b):
        hb = b["hb"]
        B, N, H, _ = hb.shape
        oh = s.oh[None, None].expand(B, N, H, H)
        e, ctx, r = s.emb(B), b["ctx"], b["r"]
        zs = torch.cat([r[:, :, None].expand(B, N, H, r.shape[-1]), hb, e[:, :, None].expand(B, N, H, C.EMB_DIM),
                        ctx[:, :, None].expand(B, N, H, ctx.shape[-1]), oh], -1)
        d_s = s.season_out(s.season(zs))[..., 0]                                          # (B, N, H)
        st = b["x"][:, :, -1, STATE_CH]
        a = s.local(torch.cat([b["loc"].reshape(B, N, -1), r, st, e, ctx], -1))          # (B, N, wl)
        d_l = s.local_out(s.local_h(torch.cat([a[:, :, None].expand(B, N, H, a.shape[-1]), oh.to(a.dtype)], -1)))[..., 0]
        q = b["q"] if s.att else torch.ones_like(b["q"])
        base = inv_softplus(b["p0"]) if s.anchor == "profile" else s.intercept.float().expand(B, N, H)
        score = base + d_s.float() + q[..., None] * d_l.float()
        if s.graph != "none":
            score = score + s.spatial(a, b["q"], oh).float()
        return score[..., None]                                                          # (B, N, H, 1)

    def spatial(s, a, q, oh):
        """One late aggregation of anomaly representations; neighbour weight A_ij * q_j renormalised (eps), zero support -> 0
        with a coverage indicator. 'self' substitutes the station's own state through the identical branch."""
        B, N, _ = a.shape
        H = oh.shape[2]
        if s.graph == "self":
            agg, cov = a, q
        elif s.graph == "network":
            w = q                                                                           # (B, N)
            tot = w.sum(1, keepdim=True)
            agg = ((a * w[..., None]).sum(1, keepdim=True) / tot.clamp(min=1e-6)[..., None]).expand(B, N, a.shape[-1])
            cov = (tot / N).expand(B, N)
        else:
            w = s.nw[None] * q[:, s.nidx]                                                   # (B, N, K)
            tot = w.sum(-1)
            agg = (a[:, s.nidx] * w[..., None].to(a.dtype)).sum(2) / tot.clamp(min=1e-6)[..., None].to(a.dtype)
            cov = tot
        z = torch.cat([agg[:, :, None].expand(B, N, H, agg.shape[-1]), cov[:, :, None, None].expand(B, N, H, 1).to(agg.dtype),
                       oh.to(agg.dtype)], -1)
        return s.msg_out(s.msg(z))[..., 0]


class RASPStatus(nn.Module):
    """Independent status model of the RASP family: log profile frequencies + season correction + local correction."""

    def __init__(s, cfg, task, N):
        super().__init__()
        w, wl = cfg["width"], cfg["local"]
        s.anchor = cfg["anchor"]
        s.emb = Embed(N)
        s.season = nn.Sequential(nn.Linear(N_R + n_hb(task) + C.EMB_DIM + N_CTX + C.NH, w), nn.GELU(), ResMLP(w))
        s.season_out = small_init(nn.Linear(w, 3))
        s.local = nn.Sequential(nn.Linear(C.LOCAL_BINS * N_LOC + N_R + len(STATE_CH) + C.EMB_DIM + N_CTX, wl), nn.GELU(),
                                nn.Linear(wl, wl), nn.GELU())
        s.local_h = nn.Sequential(nn.Linear(wl + C.NH, wl), nn.GELU())
        s.local_out = small_init(nn.Linear(wl, 3))
        if s.anchor == "direct":
            s.intercept = nn.Parameter(torch.zeros(3))
        s.register_buffer("oh", torch.eye(C.NH), persistent=False)

    def forward(s, b):
        hb = b["hb"]
        B, N, H, _ = hb.shape
        oh = s.oh[None, None].expand(B, N, H, H)
        e, ctx, r = s.emb(B), b["ctx"], b["r"]
        zs = torch.cat([r[:, :, None].expand(B, N, H, r.shape[-1]), hb, e[:, :, None].expand(B, N, H, C.EMB_DIM),
                        ctx[:, :, None].expand(B, N, H, ctx.shape[-1]), oh], -1)
        d_s = s.season_out(s.season(zs))
        a = s.local(torch.cat([b["loc"].reshape(B, N, -1), r, b["x"][:, :, -1, STATE_CH], e, ctx], -1))
        d_l = s.local_out(s.local_h(torch.cat([a[:, :, None].expand(B, N, H, a.shape[-1]), oh.to(a.dtype)], -1)))
        base = b["p0"] if s.anchor == "profile" else s.intercept.float().expand(B, N, H, 3)
        return base.float() + d_s.float() + d_l.float()                                  # (B, N, H, 3)


# ------------------------------------------------------------------ graph controls (prepared; not launched in the principal run)
def graph_controls(adj, dist, kind, seed=0):
    """(idx (N, K), w (N, K)). geo: the registered C3 kNN distance graph. random_deg: same K and weights per row, uniformly random
    neighbours. random_dist: for each geo neighbour j of i, the non-neighbour k whose distance to i is closest to d_ij."""
    from ..baselines.nets import sparse_neighbours
    idx, w = sparse_neighbours(adj)
    if kind == "geo":
        return idx, w
    rng = np.random.default_rng(seed)
    N, K = idx.shape
    out = np.zeros_like(idx)
    for i in range(N):
        excl = set(idx[i].tolist()) | {i}
        cand = np.array([j for j in range(N) if j not in excl])
        if kind == "random_deg":
            out[i] = rng.choice(cand, K, replace=False)
        elif kind == "random_dist":
            used = set()
            for k, j in enumerate(idx[i]):
                order = cand[np.argsort(np.abs(dist[i, cand] - dist[i, j]) + rng.random(len(cand)) * 1e-9)]
                pick = next(c for c in order if c not in used); used.add(pick); out[i, k] = pick
        else:
            raise ValueError(kind)
    return out, w


def build(cfg, task, N, adj=None, dist=None):
    a = cfg["arch"]
    if a == "seasongru":
        return SeasonGRU(cfg, task, N)
    if a == "msid":
        return MSIDMixer(cfg, task, N)
    if a == "rasp":
        if task == "status":
            return RASPStatus(cfg, task, N)
        g = cfg["graph"]
        graph = graph_controls(adj, dist, g) if g not in ("none", "self", "network") else None
        return RASPNet(cfg, task, N, graph)
    raise ValueError(a)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))
