"""Per-job diagnostic artifacts for C4 (preparation only; no interpretation here).

* Representation sample: DIAG_SLOTS x evenly spaced days of the outer month (documented, deterministic), all 1,200 stations;
  selected layer outputs at the forecast origin stored in float16, plus oversmoothing indicators per layer.
* Learned graph: adaptive adjacency (float16) and node embeddings at the selected and the last epoch, graph statistics,
  distance profile; embedding similarity versus geography.
* Outcome subgroups: zero / positive / peak (top 5% positive targets of the evaluation population) errors and signed bias.
"""

import numpy as np
import torch

from ..baselines.data import neural_inputs
from . import graph as G

DIAG_SLOTS = (32, 72)          # grid slots (15-min index within the day) sampled on each selected day


def sample_origins(period, n=16, slots=DIAG_SLOTS):
    a, b = period
    days = (b - a) // 96
    k = max(n // len(slots), 1)
    sel = np.unique(np.linspace(0, days - 2, k).round().astype(int))
    o = np.array([a + 96 * d + s for d in sel for s in slots])
    return o[(o >= a) & (o < b)]


def rep_metrics(R, nbr=None):
    """R (B, N, C) float32 tensor -> oversmoothing / collapse indicators averaged over the B origins."""
    R = R.double()
    B, N, C = R.shape
    tot = R.var(dim=(1,), unbiased=False).sum(-1)                         # across-station variance, summed over channels
    u = torch.nn.functional.normalize(R, dim=-1)
    s = u.sum(1)
    mean_cos = ((s * s).sum(-1) - N) / (N * (N - 1))
    Rc = R - R.mean(1, keepdim=True)
    sv = torch.linalg.svdvals(Rc)
    p = sv / sv.sum(-1, keepdim=True).clamp(min=1e-12)
    erank = torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum(-1))
    out = dict(mean_pairwise_cosine=float(mean_cos.mean()), mad=float(1 - mean_cos.mean()),
               across_station_variance=float(tot.mean()), norm_mean=float(R.norm(dim=-1).mean()),
               effective_rank=float(erank.mean()), channels=C)
    if nbr is not None:                                                  # (idx, w): geographic neighbours with w > 0
        idx = torch.as_tensor(nbr[0], device=u.device); wm = torch.as_tensor(np.asarray(nbr[1]) > 0, device=u.device).double()
        nb = ((u[:, :, None, :] * u[:, idx]).sum(-1) * wm).sum() / (wm.sum() * B)
        out["neighbour_cosine"] = float(nb)
        out["neighbour_minus_mean_cosine"] = float(nb - mean_cos.mean())
    return out


@torch.no_grad()
def representations(model, v, task, cfg, period, origins, mb, nbr):
    model.eval()
    keep, rows = {}, []
    for q in range(0, len(origins), mb):
        o = torch.as_tensor(origins[q:q + mb], device=v.device)
        x, ctx, _, _ = neural_inputs(v, o, cfg["lookback"], period, task)
        with torch.autocast(v.device.type, dtype=torch.float16, enabled=v.device.type == "cuda"):
            cap = model.representations(x, ctx)
        for k, t in cap.items():
            keep.setdefault(k, []).append(t.cpu())
    reps = {k: torch.cat(t) for k, t in keep.items()}
    for k, R in reps.items():
        rows.append(dict(layer=k, **rep_metrics(R, nbr)))
    model.train()
    return {k: r.numpy().astype(np.float16) for k, r in reps.items()}, rows


def embedding_stats(E, dist_km):
    E = np.asarray(E, np.float64)
    u = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    S = u @ u.T
    off = ~np.eye(len(E), dtype=bool)
    d = np.asarray(dist_km)[off]
    s = S[off]
    rk = lambda z: np.argsort(np.argsort(z)).astype(np.float64)
    rho = float(np.corrcoef(rk(s), rk(d))[0, 1]) if len(s) > 2 else float("nan")
    return dict(cos_mean=float(s.mean()), cos_q05=float(np.quantile(s, .05)), cos_q95=float(np.quantile(s, .95)),
                spearman_cos_vs_distance=rho, norm_mean=float(np.linalg.norm(E, axis=1).mean()), dim=int(E.shape[1]))


def learned_graph(model, dist_km, geo_adj):
    """Adaptive adjacency + embeddings (numpy) and their statistics; {} for models without learned graph quantities."""
    if not hasattr(model, "adaptive_adjacency"):
        return {}, {}
    A = model.adaptive_adjacency()
    emb = model.embeddings()
    st = dict(graph=G.graph_stats(A, dist_km, geo_adj), distance_profile=G.distance_profile(A, dist_km),
              embeddings={k: embedding_stats(e, dist_km) for k, e in emb.items()})
    return dict(A=A.astype(np.float16), **{f"emb_{k}": e.astype(np.float32) for k, e in emb.items()}), st


def subgroups(pred, y, m, q=0.95):
    """Outcome-defined diagnostic subgroups on the evaluation population, per horizon: zero targets, positive targets, peak
    (target >= q-quantile of the positive targets). Signed error = prediction - truth (negative = underprediction)."""
    rows = []
    for hi in range(y.shape[1]):
        yh, ph, mk = y[:, hi], pred[:, hi], m[:, hi]
        pos = mk & (yh > 0)
        thr = float(np.quantile(yh[pos], q)) if pos.any() else np.inf
        for name, sel in (("zero", mk & (yh == 0)), ("positive", pos), ("peak", mk & (yh >= thr) & (yh > 0)), ("all", mk)):
            n = int(sel.sum())
            e = (ph - yh)[sel]
            rows.append(dict(h_index=hi, subgroup=name, n=n, threshold=thr if name == "peak" else None,
                             mae=float(np.abs(e).mean()) if n else None, bias=float(e.mean()) if n else None,
                             rmse=float(np.sqrt((e ** 2).mean())) if n else None,
                             under_share=float((e < 0).mean()) if n else None))
    return rows
