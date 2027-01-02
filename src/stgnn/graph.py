"""Fixed graph supports (precomputed once per run) and graph statistics for fixed and learned adjacencies.

Orientation convention everywhere: out[i] = sum_j S[i, j] x[j]  (row i aggregates from its neighbours j).
  * STGCN: scaled Laplacian L~ = 2 L / lambda_max - I with L = I - D^-1/2 A D^-1/2 (symmetric), lambda_max exact.
  * Graph WaveNet: forward transition P = D_out^-1 A (row-stochastic); backward D_in^-1 A^T equals P for a symmetric A.
"""

import numpy as np
import torch


def scaled_laplacian(adj):
    a = np.asarray(adj, np.float64).copy()
    np.fill_diagonal(a, 0)
    assert np.allclose(a, a.T), "STGCN Chebyshev support expects a symmetric adjacency"
    d = a.sum(1)
    assert (d > 0).all(), "isolated station in the fixed graph"
    dm = 1 / np.sqrt(d)
    lap = np.eye(len(a)) - dm[:, None] * a * dm[None, :]
    lmax = float(np.linalg.eigvalsh(lap).max())
    return (2 * lap / lmax - np.eye(len(a))).astype(np.float32), lmax


def transitions(adj):
    a = np.asarray(adj, np.float64).copy()
    np.fill_diagonal(a, 0)
    fwd = a / a.sum(1, keepdims=True)
    bwd = a.T / a.T.sum(1, keepdims=True)
    return fwd.astype(np.float32), bwd.astype(np.float32), bool(np.allclose(fwd, bwd))


def sparse_lists(S, tol=0.0):
    """Exact padded neighbour lists of a (N, N) support including the diagonal: idx (N, K), w (N, K) (zeros pad)."""
    S = np.asarray(S, np.float32)
    nz = np.abs(S) > tol
    K = int(nz.sum(1).max())
    idx = np.argsort(~nz, 1, kind="stable")[:, :K]
    w = np.take_along_axis(S, idx, 1) * np.take_along_axis(nz, idx, 1)
    return idx.astype(np.int64), w.astype(np.float32)


def supports(adj):
    """All fixed supports and their metadata (stored once per run as graph/fixed_supports.npz)."""
    lt, lmax = scaled_laplacian(adj)
    fwd, bwd, same = transitions(adj)
    a = np.asarray(adj, np.float64)
    meta = dict(n=len(a), symmetric=bool(np.allclose(a, a.T)), nnz_offdiag=int(((a > 0) & ~np.eye(len(a), dtype=bool)).sum()),
                degree_min=int((a > 0).sum(1).min()), degree_max=int((a > 0).sum(1).max()), lambda_max=lmax,
                transition_fwd_equals_bwd=same, weight_quantiles=np.quantile(a[a > 0], [0, .05, .25, .5, .75, .95, 1]).tolist())
    return dict(cheb=lt, trans=fwd, trans_bwd=bwd), meta


def propagate(S, x, sparse=None):
    """x (B, C, N, T) -> S x along the station axis. Dense: one batched matmul (tensor cores). Sparse: exact gather over the
    padded neighbour lists (idx, w) -- same operator, chosen by profiling."""
    with torch.profiler.record_function("graph_prop"):
        if sparse is None:
            return torch.matmul(S.to(x.dtype), x)
        idx, w = sparse
        out = x.index_select(2, idx[:, 0]) * w[:, 0, None].to(x.dtype)
        for k in range(1, idx.shape[1]):
            out = out + x.index_select(2, idx[:, k]) * w[:, k, None].to(x.dtype)
        return out


# ---------------------------------------------------------------------------------------------------- statistics
def graph_stats(A, dist_km=None, geo_adj=None, ks=(5, 10)):
    """Summary of a (row-stochastic or weighted) adjacency for C4: density, edge weights, strength, entropy, distance profile,
    overlap with the geographic graph. Pure numpy, float64."""
    A = np.asarray(A, np.float64)
    N = len(A)
    off = ~np.eye(N, dtype=bool)
    w = A[off]
    row = A.sum(1)
    P = A / np.where(row > 0, row, 1)[:, None]
    ent = -(np.where(P > 0, P * np.log(np.where(P > 0, P, 1)), 0)).sum(1)
    out = dict(n=N, self_weight_mean=float(np.diag(P).mean()), density_gt_uniform=float((A[off] > 1.0 / N).mean()),
               density_gt_1e3=float((P[off] > 1e-3).mean()), weight_quantiles=np.quantile(w, [0, .5, .9, .99, .999, 1]).tolist(),
               row_entropy_mean=float(ent.mean()), effective_neighbours_median=float(np.median(np.exp(ent))),
               in_strength_cv=float(A.sum(0).std() / max(A.sum(0).mean(), 1e-12)),
               in_strength_max_over_mean=float(A.sum(0).max() / max(A.sum(0).mean(), 1e-12)),
               symmetry=float(np.abs(P - P.T).sum() / max(2 * np.abs(P).sum(), 1e-12)))
    order = np.argsort(-np.where(off, P, -np.inf), 1)
    for k in ks:
        out[f"top{k}_mass"] = float(np.take_along_axis(P, order[:, :k], 1).sum(1).mean())
    if dist_km is not None:
        d = np.asarray(dist_km, np.float64)
        out["mass_weighted_distance_km"] = float((P * d * off).sum() / max((P * off).sum(), 1e-12))
        out["top10_median_distance_km"] = float(np.median(np.take_along_axis(d, order[:, :10], 1)))
        out["all_pairs_median_distance_km"] = float(np.median(d[off]))
    if geo_adj is not None:
        g = (np.asarray(geo_adj) > 0) & off
        out["mass_on_geographic_edges"] = float((P * g).sum(1).mean())
        top = np.zeros_like(g); np.put_along_axis(top, order[:, :10], True, 1)
        out["top10_overlap_with_geographic"] = float((top & g).sum() / max(top.sum(), 1))
    return out


def distance_profile(A, dist_km, bins=(0, .25, .5, 1, 2, 4, 8, 16, 1e9)):
    """Share of (off-diagonal) row-normalised mass and of station pairs per distance band."""
    A = np.asarray(A, np.float64); d = np.asarray(dist_km, np.float64)
    N = len(A); off = ~np.eye(N, dtype=bool)
    P = A / np.maximum(A.sum(1, keepdims=True), 1e-12)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = off & (d >= lo) & (d < hi)
        rows.append(dict(band_km=f"[{lo},{hi if hi < 1e8 else 'inf'})", mass_share=float(P[sel].sum() / max(P[off].sum(), 1e-12)),
                         pair_share=float(sel.sum() / off.sum())))
    return rows
