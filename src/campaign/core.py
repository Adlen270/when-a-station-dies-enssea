"""C5G backbone: the verified C5 RASP-Net (A3) final model of each fold/task, frozen, plus one matched late spatial branch.

CoreCache runs the frozen A3 model once over origins [0, outer end) (inputs exactly as C5: profile frozen at the fold end E,
training rows on their own causal prefix) and keeps on the GPU: the core score (flows: Poisson score; status: logits), the
local anomaly representation a (the input of the C5 spatial route) and the availability ratio q. The cached core reproduces
the stored C5 OOF predictions (checked before use; failure stops the stage).

Branch = RASPNet.spatial (same layers, same small initialisation): delta = msg_out(msg([agg(a, q; graph), coverage, horizon])).
Every graph variant trains the SAME branch with the SAME optimiser, epochs, batches and seed on [0, E) (targets < E) on top of the
same frozen core; only the neighbour information differs. 'self' feeds the station's own representation through the identical
branch (own-history control); 'network' the availability-weighted network mean. Perturbations act on a trained branch at
inference only (frozen-checkpoint interventions, never retrained).
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..architectures import config as AC
from ..architectures import models as M
from ..baselines.data import targets
from ..baselines.nets import sparse_neighbours
from ..baselines.train import masked_loss, to_output
from . import config as C
from .inputs import c5_inputs_st


def _amp(dev):
    return torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda")


# ------------------------------------------------------------------ frozen core
@torch.no_grad()
def core_forward(model, b):
    """RASPNet / RASPStatus forward split into (score without spatial route, a, q). Equals model(b) for graph='none'."""
    hb = b["hb"]
    B, N, Hn, _ = hb.shape
    oh = model.oh[None, None].expand(B, N, Hn, Hn)
    e, ctx, r = model.emb(B), b["ctx"], b["r"]
    zs = torch.cat([r[:, :, None].expand(B, N, Hn, r.shape[-1]), hb, e[:, :, None].expand(B, N, Hn, AC.EMB_DIM),
                    ctx[:, :, None].expand(B, N, Hn, ctx.shape[-1]), oh], -1)
    d_s = model.season_out(model.season(zs))
    st = b["x"][:, :, -1, M.STATE_CH]
    a = model.local(torch.cat([b["loc"].reshape(B, N, -1), r, st, e, ctx], -1))
    d_l = model.local_out(model.local_h(torch.cat([a[:, :, None].expand(B, N, Hn, a.shape[-1]), oh.to(a.dtype)], -1)))
    if isinstance(model, M.RASPStatus):
        base = b["p0"] if model.anchor == "profile" else model.intercept.float().expand(B, N, Hn, 3)
        return base.float() + d_s.float() + d_l.float(), a, b["q"]
    q = b["q"] if model.att else torch.ones_like(b["q"])
    base = M.inv_softplus(b["p0"]) if model.anchor == "profile" else model.intercept.float().expand(B, N, Hn)
    return base + d_s[..., 0].float() + q[..., None] * d_l[..., 0].float(), a, b["q"]


class CoreCache:
    def __init__(s, score, a, q, E, val, task, fold, meta):
        s.score, s.a, s.q, s.E, s.val, s.task, s.fold, s.meta = score, a, q, E, val, task, fold, meta

    def nbytes(s):
        return sum(x.numel() * x.element_size() for x in (s.score, s.a, s.q))

    def take(s, o):
        return s.score[o].float(), s.a[o].float(), s.q[o].float()


def load_core(runner, fold, task, ckpt):
    cfg = AC.arch_config("A3", C.C5_CAPACITY)
    cfg["train"].update(max_epochs=C.C5_EPOCHS, patience=C.C5_PATIENCE)
    model = M.build(cfg, task, runner.cd.N).to(runner.dd.device)
    model.load_state_dict(torch.load(ckpt, map_location=runner.dd.device, weights_only=True))
    return model.eval(), cfg


@torch.no_grad()
def build_cache(runner, fold, task, model, avail_fn=None, origins=None, chunk=32):
    """Cache of the frozen core over `origins` (default [0, outer end)). avail_fn(o) -> (B, L, N) bool or None (corruption)."""
    dev = runner.dd.device
    E = runner.folds[fold]["train"][1]; val = tuple(runner.folds[fold]["validation"])
    v = runner.dd.view(runner.fold_state(E))
    banks = runner.banks()
    o_all = torch.arange(0, val[1], device=dev) if origins is None else torch.as_tensor(origins, device=dev)
    T = len(o_all)
    N = runner.cd.N
    k = 3 if task == "status" else None
    score = torch.empty((T, N, C.NH) + ((3,) if k else ()), dtype=torch.float32, device=dev)
    a = torch.empty((T, N, model.local[2].out_features), dtype=torch.float16, device=dev)
    q = torch.empty((T, N), dtype=torch.float16, device=dev)
    lo = int(o_all.min()) if T else 0
    period = (min(lo, 0), val[1])
    for i in range(0, T, chunk):
        o = o_all[i:i + chunk]
        b, _, _ = c5_inputs_st(v, runner.dd, banks, o, period, task, E, None if avail_fn is None else avail_fn(o))
        with _amp(dev):
            sc, aa, qq = core_forward(model, b)
        score[i:i + len(o)] = sc.float(); a[i:i + len(o)] = aa.half(); q[i:i + len(o)] = qq.half()
    return CoreCache(score, a, q, E, val, task, fold, dict(origins=(int(o_all[0]) if T else 0, int(o_all[-1]) + 1 if T else 0)))


def core_pred(cache, o_idx, task):
    sc = cache.score[o_idx]
    out = sc[..., None] if task != "status" else sc
    return to_output(out, task)                                              # (B, H, N) or (B, H, N, 3)


def reproduce_check(cache, stored, task, n=96):
    """Cached core predictions on the first n outer origins vs the stored C5 OOF values."""
    a, _ = cache.val
    off = a - cache.meta["origins"][0]
    p = core_pred(cache, torch.arange(off, off + n, device=cache.score.device), task).cpu().numpy()
    s = np.asarray(stored, np.float32)[:n]
    d = np.abs(p - s)
    rel = d / (np.abs(s) + 1e-3)
    return dict(max_abs=float(d.max()), p99_rel=float(np.quantile(rel, 0.99)), ok=bool(np.quantile(rel, 0.99) <= 5e-3 and d.max() <= 0.05))


# ------------------------------------------------------------------ graphs (all fitted on fold-training information only)
def topk_graph(score_mat, K):
    s = np.asarray(score_mat, np.float64).copy()
    np.fill_diagonal(s, -np.inf)
    idx = np.argsort(-s, 1)[:, :K]
    w = np.take_along_axis(s, idx, 1)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
    return idx.astype(np.int64), w.astype(np.float32)


def graphs_for_fold(adj_geo, dist, od, func_corr, seed=0):
    """dict kind -> (idx (N, K), w (N, K)) for sparse kinds; K = the registered C3 kNN degree."""
    geo = sparse_neighbours(adj_geo)
    K = geo[0].shape[1]
    out = {"geo": geo, "random_deg": M.graph_controls(adj_geo, dist, "random_deg", seed),
           "random_dist": M.graph_controls(adj_geo, dist, "random_dist", seed)}
    if od is not None:
        o = np.asarray(od, np.float64)
        out["od"] = topk_graph(o + o.T, K)                                 # trips in both directions, fold-local raw trips
    if func_corr is not None:
        out["func"] = topk_graph(func_corr, K)
    cand = [out[k][0] for k in ("geo", "od", "func") if k in out]
    out["adaptive"] = (np.concatenate(cand, 1), None)
    return out


def residual_corr(cache, runner, task, max_rows=8192):
    """Functional graph: correlation of Pearson residuals of the frozen core at h=1 over training origins (< E - 1, targets < E)."""
    if task == "status":
        return None
    dev = runner.dd.device
    v = runner.dd.view(runner.fold_state(cache.E))
    hi = cache.E - 1 - cache.meta["origins"][0]
    rows = torch.arange(max(0, hi - max_rows), hi, device=dev)
    y, m = targets(v, rows + cache.meta["origins"][0], cache.E, task)            # (n, H, N)
    mu = F.softplus(cache.score[rows][..., 0]) + 1e-6                            # (n, N) at h = 1
    r = torch.where(m[:, 0], (y[:, 0] - mu) / mu.sqrt(), torch.zeros((), device=dev)).clamp(-10, 10).double()
    r = r - r.mean(0, keepdim=True)
    cov = r.T @ r
    sd = cov.diag().clamp(min=1e-12).sqrt()
    return (cov / sd[:, None] / sd[None]).cpu().numpy()


def perturb(kind, graph, seed=0):
    """Frozen-checkpoint interventions on a trained sparse branch: (branch_kind, idx, w)."""
    idx, w = graph
    g = np.random.default_rng(seed)
    if kind == "edge_drop50":
        keep = g.random(w.shape) >= 0.5
        w2 = np.where(keep, w, 0.0)
        return "sparse", idx, (w2 / np.maximum(w2.sum(1, keepdims=True), 1e-12)).astype(np.float32)
    if kind == "rewire_degree":                                            # out-degree K and weights kept; in-degree multiset kept
        flat = idx.ravel().copy()
        g.shuffle(flat)
        return "sparse", flat.reshape(idx.shape), w
    if kind == "identity":
        return "self", None, None
    if kind == "global_replace":
        return "network", None, None
    raise ValueError(kind)


# ------------------------------------------------------------------ branch
class Branch(nn.Module):
    def __init__(s, wl, kout, kind, N, idx=None, w=None, rank=4):
        super().__init__()
        s.kind, s.kout = kind, kout
        s.msg = nn.Sequential(nn.Linear(wl + 1 + C.NH, wl), nn.GELU())
        s.msg_out = M.small_init(nn.Linear(wl, kout))
        s.register_buffer("oh", torch.eye(C.NH), persistent=False)
        s.set_graph(kind, idx, w)
        if kind == "adaptive":
            s.u = nn.Parameter(torch.randn(N, rank) * 0.01); s.vv = nn.Parameter(torch.randn(N, rank) * 0.01)

    def set_graph(s, kind, idx=None, w=None):
        s.kind = kind if kind in ("self", "network", "adaptive") else "sparse"
        dev = s.oh.device                                                      # buffers follow .to(device) (GPU-safe)
        s.register_buffer("nidx", None if idx is None else torch.as_tensor(idx, dtype=torch.long, device=dev), persistent=False)
        s.register_buffer("nw", None if w is None else torch.as_tensor(w, dtype=torch.float32, device=dev), persistent=False)

    def aggregate(s, a, q):
        B, N, _ = a.shape
        if s.kind == "self":
            return a, q
        if s.kind == "network":
            tot = q.sum(1, keepdim=True)
            agg = ((a * q[..., None]).sum(1, keepdim=True) / tot.clamp(min=1e-6)[..., None]).expand(B, N, a.shape[-1])
            return agg, (tot / N).expand(B, N)
        if s.kind == "adaptive":
            logit = (s.u[:, None, :] * s.vv[s.nidx]).sum(-1)                  # (N, Kc)
            wt = torch.softmax(logit, -1)[None] * q[:, s.nidx]
        else:
            wt = s.nw[None] * q[:, s.nidx]                                     # (B, N, K)
        tot = wt.sum(-1)
        agg = (a[:, s.nidx] * wt[..., None]).sum(2) / tot.clamp(min=1e-6)[..., None]
        return agg, tot

    def forward(s, a, q):
        B, N, _ = a.shape
        agg, cov = s.aggregate(a, q)
        oh = s.oh[None, None].expand(B, N, C.NH, C.NH)
        z = torch.cat([agg[:, :, None].expand(B, N, C.NH, agg.shape[-1]), cov[:, :, None, None].expand(B, N, C.NH, 1), oh], -1)
        d = s.msg_out(s.msg(z))                                                # (B, N, H, kout)
        return d


def combine(score, delta, task):
    """(B, N, H[, 3]) core score + branch delta -> model output (B, N, H, K)."""
    return (score[..., None] + delta) if task != "status" else (score + delta)


def train_branch(make, cache, v, task, seed=0, epochs=None, log=print, check=None, extra=None):
    """Fixed-budget training on [0, E): Adam, effective batch 16 origins (one pass), clip 1, fp32. extra(o) -> dict of extra
    tensors for probes. Returns (model, history)."""
    dev = cache.score.device
    P = C.BRANCH
    torch.manual_seed(seed)
    model = make().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"])
    o0 = cache.meta["origins"][0]
    org = torch.arange(o0, cache.E, device=dev)
    hist = []
    for ep in range(epochs or P["epochs"]):
        t0 = time.time()
        g = torch.Generator().manual_seed(int(seed) * 100003 + ep)
        order = org[torch.randperm(len(org), generator=g).to(dev)]
        tot, steps = 0.0, 0
        model.train()
        for i in range(0, len(order), P["effective_batch"]):
            o = order[i:i + P["effective_batch"]]
            y, m = targets(v, o, cache.E, task)
            cnt = m.sum((0, 2)).float()
            if cnt.sum() == 0:
                continue
            sc, a, q = cache.take(o - o0)
            d = model(a, q) if extra is None else model(a, q, **extra(o))
            loss = masked_loss(combine(sc, d, task), y, m, task, cnt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), P["grad_clip"])
            opt.step()
            tot += float(loss.detach()); steps += 1
        tl = tot / max(steps, 1)
        if not math.isfinite(tl):
            raise FloatingPointError(f"non-finite branch training loss at epoch {ep + 1}")
        hist.append(dict(epoch=ep + 1, train_loss=tl, steps=steps, seconds=round(time.time() - t0, 2)))
        if check is not None:
            check()
    return model.eval(), hist


@torch.no_grad()
def predict_branch(model, cache, v, task, extra=None, chunk=64, core_only=False):
    """Outer-month predictions (n, H, N[, 3]) + targets (torch, on device)."""
    a_, b_ = cache.val
    o0 = cache.meta["origins"][0]
    P, Y, Mk = [], [], []
    for s in range(a_, b_, chunk):
        o = torch.arange(s, min(b_, s + chunk), device=cache.score.device)
        y, m = targets(v, o, b_, task)
        sc, a, q = cache.take(o - o0)
        if core_only:
            out = sc[..., None] if task != "status" else sc
        else:
            d = model(a, q) if extra is None else model(a, q, **extra(o))
            out = combine(sc, d, task)
        P.append(to_output(out, task)); Y.append(y); Mk.append(m)
    return torch.cat(P), torch.cat(Y), torch.cat(Mk)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))
