"""B08-B12 neural baselines: global node-independent encoders (weights shared across stations, one model per task) with
direct four-horizon heads. Only B12 exchanges information between stations (static geographic kNN graph); B12N is its
parameter-identical non-spatial control (the neighbour aggregation is replaced by the station's own state).

Input x (B, N, L, F=32), ctx (B, N, 44); output (B, N, H, K) with K = 1 (counts: raw score -> softplus mean) or 3 (logits).
"""

import numpy as np
import torch
import torch.nn as nn

from . import config as C
from .data import N_CTX, N_X


class Head(nn.Module):
    def __init__(s, d_in, k, hid=128):
        super().__init__()
        s.k = k
        s.net = nn.Sequential(nn.Linear(d_in + N_CTX, hid), nn.ReLU(), nn.Linear(hid, C.NH * k))

    def forward(s, h, ctx):
        B, N = h.shape[:2]
        return s.net(torch.cat([h, ctx.to(h.dtype)], -1)).reshape(B, N, C.NH, s.k)


class MLP(nn.Module):
    def __init__(s, cfg, k):
        super().__init__()
        L, hid = cfg["lookback"], cfg["hidden"]
        s.enc = nn.Sequential(nn.Linear(L * N_X, hid), nn.ReLU(), nn.Linear(hid, 128), nn.ReLU())
        s.head = Head(128, k)

    def forward(s, x, ctx):
        B, N = x.shape[:2]
        return s.head(s.enc(x.reshape(B, N, -1)), ctx)


class GRUEnc(nn.Module):
    def __init__(s, d_in, hid):
        super().__init__()
        s.gru = nn.GRU(d_in, hid, batch_first=True)

    def forward(s, x):                                                  # (B, N, L, F) -> (B, N, hid)
        B, N, L, Fi = x.shape
        _, h = s.gru(x.reshape(B * N, L, Fi))
        return h[-1].reshape(B, N, -1)


class GRU(nn.Module):
    def __init__(s, cfg, k):
        super().__init__()
        s.enc = GRUEnc(N_X, cfg["hidden"]); s.head = Head(cfg["hidden"], k)

    def forward(s, x, ctx):
        return s.head(s.enc(x), ctx)


class TCN(nn.Module):
    """Causal dilated residual convolutions; the representation at the last step (origin) feeds the head."""

    def __init__(s, cfg, k):
        super().__init__()
        hid, ks = cfg["hidden"], cfg["kernel"]
        s.inp = nn.Conv1d(N_X, hid, 1)
        s.blocks = nn.ModuleList([nn.Conv1d(hid, hid, ks, dilation=d) for d in cfg["dilations"]])
        s.pads = [(ks - 1) * d for d in cfg["dilations"]]
        s.head = Head(hid, k)

    def receptive_field(s):
        return 1 + sum(s.pads)

    def forward(s, x, ctx):
        B, N, L, Fi = x.shape
        z = s.inp(x.reshape(B * N, L, Fi).transpose(1, 2))
        for conv, p in zip(s.blocks, s.pads):
            z = z + torch.relu(conv(nn.functional.pad(z, (p, 0))))
        return s.head(z[:, :, -1].reshape(B, N, -1), ctx)


class PatchGRU(nn.Module):
    """Multi-resolution: compressed one-week history (patches of 16 steps -> GRU over 42 tokens), the most recent patch at full
    resolution, and seasonal anchors read from the window (target slot 1 day and 1 week earlier, every horizon)."""

    def __init__(s, cfg, k):
        super().__init__()
        s.L, s.P, hid = cfg["lookback"], cfg["patch"], cfg["hidden"]
        assert s.L % s.P == 0 and s.L >= 672
        s.proj = nn.Linear(s.P * N_X, hid)
        s.gru = nn.GRU(hid, hid, batch_first=True)
        s.recent = nn.Sequential(nn.Linear(s.P * N_X, hid), nn.ReLU())
        n_anchor = C.NH * 2 * 8                                         # per horizon, day/week anchor rows: flow z (2), avail (1), class one-hot (4), observed (1)
        s.anchor = nn.Sequential(nn.Linear(n_anchor, hid), nn.ReLU())
        s.head = Head(3 * hid, k)
        H = np.asarray(C.H)
        # window row r holds flow bin t-L+r and status instant t-L+r+1. Flow anchor bin t+h-1-lag -> row L-1+h-lag;
        # status anchor instant t+h-lag -> the same row. Both are <= L-1 (causal) because h <= 12 < 96.
        rows = np.concatenate([s.L - 1 + H - 96, s.L - 1 + H - 672])
        assert rows.min() >= 0 and rows.max() <= s.L - 1
        s.register_buffer("rows", torch.as_tensor(rows, dtype=torch.long), persistent=False)
        s.register_buffer("ch", torch.as_tensor([0, 1, 2, 8, 19, 20, 21, 22], dtype=torch.long), persistent=False)

    def forward(s, x, ctx):
        B, N, L, Fi = x.shape
        tok = s.proj(x.reshape(B * N, L // s.P, s.P * Fi))
        _, h = s.gru(tok)
        rec = s.recent(x[:, :, -s.P:].reshape(B, N, -1))
        anc = s.anchor(x[:, :, s.rows][..., s.ch].reshape(B, N, -1))
        return s.head(torch.cat([h[-1].reshape(B, N, -1), rec, anc], -1), ctx)


class GraphGRU(nn.Module):
    """B09 encoder + one residual message layer h + relu(W_s h + W_n sum_j a_ij h_j) on a sparse kNN graph (k neighbours/row).
    graph='self' (B12N): a_ij replaced by the identity, same parameters and FLOPs order, no cross-station information."""

    def __init__(s, cfg, k, nbr_idx=None, nbr_w=None):
        super().__init__()
        hid = cfg["hidden"]
        s.enc = GRUEnc(N_X, hid)
        s.ws, s.wn = nn.Linear(hid, hid), nn.Linear(hid, hid, bias=False)
        s.head = Head(hid, k)
        s.spatial = cfg["graph"] != "self"
        if s.spatial:
            s.register_buffer("idx", torch.as_tensor(nbr_idx, dtype=torch.long), persistent=False)
            s.register_buffer("w", torch.as_tensor(nbr_w, dtype=torch.float32), persistent=False)

    def forward(s, x, ctx):
        h = s.enc(x)
        agg = (h[:, s.idx] * s.w[None, :, :, None].to(h.dtype)).sum(2) if s.spatial else h
        h = h + torch.relu(s.ws(h) + s.wn(agg))
        return s.head(h, ctx)


def sparse_neighbours(adj, k=None):
    """Dense row-normalised adjacency (N, N) -> (idx (N, K), w (N, K)) with K = max non-zeros per row (self excluded)."""
    a = np.asarray(adj, np.float64).copy()
    np.fill_diagonal(a, 0)
    nz = (a > 0).sum(1)
    K = int(nz.max()) if k is None else int(k)
    idx = np.argsort(-a, 1)[:, :K]
    w = np.take_along_axis(a, idx, 1)
    rs = w.sum(1, keepdims=True)
    w = np.where(rs > 0, w / np.where(rs > 0, rs, 1), 0)
    return idx, w.astype(np.float32)


def build(cfg, task, graph=None):
    k = 3 if task == "status" else 1
    arch = cfg["arch"]
    if arch == "mlp":
        return MLP(cfg, k)
    if arch == "gru":
        return GRU(cfg, k)
    if arch == "tcn":
        m = TCN(cfg, k); assert m.receptive_field() >= cfg["lookback"]; return m
    if arch == "patch":
        return PatchGRU(cfg, k)
    if arch == "graph":
        return GraphGRU(cfg, k, *(graph if cfg["graph"] != "self" else (None, None)))
    raise ValueError(arch)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))       # trainable parameters
