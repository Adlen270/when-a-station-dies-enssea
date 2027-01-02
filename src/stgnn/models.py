"""B13 STGCN, B14 Graph WaveNet, B15 AGCRN on the C3 interface: x (B, N, L, F=32), ctx (B, N, 44) -> (B, N, H=4, K)
(K = 1 count score -> softplus mean in train.to_output / masked_loss; K = 3 logits). Internal layout (B, C, N, T) for the
convolutional models, (B, N, C) per step for AGCRN. Graph propagation: out[i] = sum_j S[i, j] x[j] (see graph.py).

Diagnostics: `representations(x, ctx)` returns selected node representations at the forecast origin (no gradient);
`adaptive_adjacency()` / `embeddings()` expose the learned graph quantities. Nothing trainable is cached across calls.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..baselines.data import N_X
from ..baselines.nets import Head, n_params  # noqa: F401  (n_params re-exported)
from . import graph as G


class _Capture(nn.Module):
    def __init__(s):
        super().__init__()
        s._cap = None

    def _keep(s, name, t):
        if s._cap is not None:
            s._cap[name] = t.detach().float()

    @torch.no_grad()
    def representations(s, x, ctx):
        s._cap = {}
        try:
            s(x, ctx)
            return s._cap
        finally:
            s._cap = None


# ================================================================================================ B13 STGCN
class TemporalConv(nn.Module):
    """Yu et al. (2018) temporal gated convolution: kernel (1, Kt), no padding (T -> T-Kt+1), input aligned by 1x1 conv
    (c_in > c_out) or zero padding (c_in < c_out) and cropped; GLU: (P + x_in) * sigmoid(Q); 'relu': relu(conv + x_in)."""

    def __init__(s, c_in, c_out, kt, act="glu"):
        super().__init__()
        s.c_in, s.c_out, s.kt, s.act = c_in, c_out, kt, act
        s.conv = nn.Conv2d(c_in, 2 * c_out if act == "glu" else c_out, (1, kt))
        s.align = nn.Conv2d(c_in, c_out, 1) if c_in > c_out else None

    def _aligned(s, x):
        if s.align is not None:
            x = s.align(x)
        elif s.c_in < s.c_out:
            x = F.pad(x, (0, 0, 0, 0, 0, s.c_out - s.c_in))
        return x[..., s.kt - 1:]

    def forward(s, x):
        xi, z = s._aligned(x), s.conv(x)
        if s.act == "glu":
            return (z[:, :s.c_out] + xi) * torch.sigmoid(z[:, s.c_out:])
        return torch.relu(z + xi)


class ChebConv(nn.Module):
    """Spatial graph convolution: theta applied to [T0 x, T1 x, ..., T_{Ks-1} x] with T_k Chebyshev polynomials of the scaled
    Laplacian (fixed, precomputed); residual on the aligned input, ReLU (official STGCN code)."""

    def __init__(s, c_in, c_out, ks):
        super().__init__()
        s.ks = ks
        s.theta = nn.Conv2d(ks * c_in, c_out, 1)
        s.align = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else None

    def forward(s, x, L, sparse=None):
        terms = [x]
        if s.ks > 1:
            terms.append(G.propagate(L, x, sparse))
        for _ in range(2, s.ks):
            terms.append(2 * G.propagate(L, terms[-1], sparse) - terms[-2])
        xi = s.align(x) if s.align is not None else x
        return torch.relu(s.theta(torch.cat(terms, 1)) + xi)


class NodeLayerNorm(nn.Module):
    """LayerNorm over (stations, channels) per time step, as in the official STGCN code."""

    def __init__(s, n, c):
        super().__init__()
        s.ln = nn.LayerNorm([n, c])

    def forward(s, x):                                                   # (B, C, N, T)
        return s.ln(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)


class STGCN(_Capture):
    def __init__(s, cfg, k, n, cheb, sparse=None):
        super().__init__()
        kt, ks, L = cfg["kt"], cfg["ks"], cfg["lookback"]
        s.blocks = nn.ModuleList()
        c = N_X
        for (ct, cs, co) in cfg["blocks"]:
            s.blocks.append(nn.ModuleDict(dict(t1=TemporalConv(c, ct, kt, "glu"), sp=ChebConv(ct, cs, ks),
                                               t2=TemporalConv(cs, co, kt, "relu"), ln=NodeLayerNorm(n, co))))
            c = co
        s.ko = L - len(cfg["blocks"]) * 2 * (kt - 1)
        assert s.ko >= 1, "window too short for the ST-Conv blocks"
        s.out_t = TemporalConv(c, c, s.ko, "glu")
        s.out_ln = NodeLayerNorm(n, c)
        s.head = Head(c, k)
        s.register_buffer("L", torch.as_tensor(cheb), persistent=False)
        s.use_sparse = sparse is not None
        if s.use_sparse:
            s.register_buffer("sp_idx", torch.as_tensor(sparse[0]), persistent=False)
            s.register_buffer("sp_w", torch.as_tensor(sparse[1]), persistent=False)

    def forward(s, x, ctx):
        z = x.permute(0, 3, 1, 2)                                        # (B, F, N, L)
        sp = (s.sp_idx, s.sp_w) if s.use_sparse else None
        for i, b in enumerate(s.blocks):
            z = b["ln"](b["t2"](b["sp"](b["t1"](z), s.L, sp)))
            s._keep(f"block{i + 1}", z[..., -1].transpose(1, 2))
        z = s.out_ln(s.out_t(z))                                         # (B, C, N, 1): whole window -> one step
        h = z[..., -1].transpose(1, 2)                                   # (B, N, C)
        s._keep("output", h)
        return s.head(h, ctx)


# ================================================================================================ B14 Graph WaveNet
class GWN(_Capture):
    """Wu et al. (2019): gated dilated causal convolutions (no padding, T shrinks by the dilation), skip connections, diffusion
    graph convolution of order K over [fixed transition P, adaptive A = softmax(relu(E1 E2^T))] after every layer, residual
    connection. A is generated once per forward pass and shared by all layers."""

    def __init__(s, cfg, k, n, trans, sparse=None):
        super().__init__()
        R, D, S, Ed, ks = cfg["residual"], cfg["dilation_ch"], cfg["skip"], cfg["end"], cfg["kernel"]
        s.dil, s.order, s.ks = tuple(cfg["dilations"]), cfg["order"], ks
        s.rf = 1 + (ks - 1) * sum(s.dil)
        assert s.rf <= cfg["lookback"], "receptive field longer than the window"
        s.start = nn.Conv2d(N_X, R, 1)
        s.filt = nn.ModuleList([nn.Conv2d(R, D, (1, ks), dilation=(1, d)) for d in s.dil])
        s.gate = nn.ModuleList([nn.Conv2d(R, D, (1, ks), dilation=(1, d)) for d in s.dil])
        s.skipc = nn.ModuleList([nn.Conv2d(D, S, 1) for _ in s.dil])
        n_sup = 2                                                         # fixed transition + adaptive
        s.mix = nn.ModuleList([nn.Conv2d((1 + n_sup * s.order) * D, R, 1) for _ in s.dil[:-1]])
        s.norm = nn.ModuleList([nn.LayerNorm(R) for _ in s.dil[:-1]])
        s.end = nn.Linear(S, Ed)
        s.head = Head(Ed, k)
        s.E1 = nn.Parameter(torch.randn(n, cfg["emb"]))
        s.E2 = nn.Parameter(torch.randn(n, cfg["emb"]))
        s.register_buffer("P", torch.as_tensor(trans), persistent=False)
        s.use_sparse = sparse is not None
        if s.use_sparse:
            s.register_buffer("sp_idx", torch.as_tensor(sparse[0]), persistent=False)
            s.register_buffer("sp_w", torch.as_tensor(sparse[1]), persistent=False)

    def adaptive(s):
        with torch.autocast(s.E1.device.type, enabled=False):
            return torch.softmax(torch.relu(s.E1.float() @ s.E2.float().T), 1)

    def adaptive_adjacency(s):
        with torch.no_grad():
            return s.adaptive().cpu().numpy()

    def embeddings(s):
        return dict(E1=s.E1.detach().float().cpu().numpy(), E2=s.E2.detach().float().cpu().numpy())

    def forward(s, x, ctx):
        z = s.start(x.permute(0, 3, 1, 2))                               # (B, R, N, L)
        A = s.adaptive()
        sp = (s.sp_idx, s.sp_w) if s.use_sparse else None
        skip = 0
        for i, d in enumerate(s.dil):
            res = z
            z = torch.tanh(s.filt[i](z)) * torch.sigmoid(s.gate[i](z))   # T -> T - d (kernel 2)
            sk = s.skipc[i](z)
            skip = sk + (skip[..., -sk.shape[-1]:] if torch.is_tensor(skip) else 0)
            if i == len(s.dil) - 1:
                break                         # the last layer's graph conv/residual output is never used (dead in the official code)
            terms = [z]
            for sup, spl in ((s.P, sp), (A, None)):
                y = z
                for _ in range(s.order):
                    y = G.propagate(sup, y, spl)
                    terms.append(y)
            z = s.mix[i](torch.cat(terms, 1)) + res[..., -z.shape[-1]:]
            z = s.norm[i](z.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            if i in (1, 3, len(s.dil) - 2):
                s._keep(f"layer{i + 1}", z[..., -1].transpose(1, 2))
        h = torch.relu(s.end(torch.relu(skip[..., -1]).transpose(1, 2)))  # (B, N, End) from the last step's skip sum
        s._keep("output", h)
        return s.head(h, ctx)


# ================================================================================================ B15 AGCRN
class AVWGCN(nn.Module):
    """Node-adaptive weights and bias: W_n = E_n . W_pool (d, K, Cin, Cout), b_n = E_n . b_pool; graph convolution over the
    supports [I, S] (Chebyshev order K=2 as in the official code)."""

    def __init__(s, c_in, c_out, emb, cheb_k):
        super().__init__()
        assert cheb_k == 2, "AGCRN with Chebyshev order 2 (supports I and S)"
        s.c_in, s.c_out, s.K = c_in, c_out, cheb_k
        s.pool = nn.Parameter(torch.randn(emb, cheb_k, c_in, c_out) * (1.0 / (emb * cheb_k * c_in)) ** 0.5)
        s.bias = nn.Parameter(torch.zeros(emb, c_out))

    def generate(s, E):
        """(N, K*Cin, Cout) node weights and (N, Cout) node biases; generated once per forward pass."""
        W = torch.einsum("nd,dkio->nkio", E, s.pool).reshape(E.shape[0], s.K * s.c_in, s.c_out)
        return W, E @ s.bias

    @staticmethod
    def apply(xg, W, b):
        """xg (B, N, K*Cin) -> (B, N, Cout) with node-specific weights: one batched matmul over stations."""
        return torch.bmm(xg.transpose(0, 1), W.to(xg.dtype)).transpose(0, 1) + b.to(xg.dtype)


class AGCRN(_Capture):
    def __init__(s, cfg, k, n):
        super().__init__()
        s.hid, emb, K = cfg["hidden"], cfg["emb"], cfg["cheb_k"]
        s.E = nn.Parameter(torch.randn(n, emb))
        s.gate = AVWGCN(N_X + s.hid, 2 * s.hid, emb, K)
        s.update = AVWGCN(N_X + s.hid, s.hid, emb, K)
        s.head = Head(s.hid, k)

    def adaptive(s):
        with torch.autocast(s.E.device.type, enabled=False):
            return torch.softmax(torch.relu(s.E.float() @ s.E.float().T), 1)

    def adaptive_adjacency(s):
        with torch.no_grad():
            return s.adaptive().cpu().numpy()

    def embeddings(s):
        return dict(E=s.E.detach().float().cpu().numpy())

    def node_weights(s):
        with torch.no_grad():
            return s.gate.generate(s.E)[0]

    def forward(s, x, ctx):
        B, N, L, Fi = x.shape
        S = s.adaptive()
        Wg, bg = s.gate.generate(s.E)                                    # node-specific parameters, reused at every step
        Wu, bu = s.update.generate(s.E)
        with torch.profiler.record_function("graph_prop"):
            Sx = torch.matmul(S.to(x.dtype), x.permute(0, 2, 1, 3))       # S x_t for all steps at once: (B, L, N, F)
        h = x.new_zeros(B, N, s.hid)
        Sd = S.to(x.dtype)
        for t in range(L):
            xt, sxt = x[:, :, t], Sx[:, t]
            with torch.profiler.record_function("graph_prop"):
                sh = torch.matmul(Sd.to(h.dtype), h)
            dt = sh.dtype                                                # autocast dtype of the graph products (fp16 on the L4)
            zr = torch.sigmoid(AVWGCN.apply(torch.cat([xt.to(dt), h.to(dt), sxt.to(dt), sh], -1), Wg, bg))
            z, r = zr[..., :s.hid], zr[..., s.hid:]
            zh = z * h
            with torch.profiler.record_function("graph_prop"):
                szh = torch.matmul(Sd.to(zh.dtype), zh)
            dt = szh.dtype
            hc = torch.tanh(AVWGCN.apply(torch.cat([xt.to(dt), zh.to(dt), sxt.to(dt), szh], -1), Wu, bu))
            h = r.float() * h + (1 - r.float()) * hc.float()                # recurrent state kept in float32
            if t == L // 2 - 1:
                s._keep("h_mid", h)
        s._keep("output", h)
        return s.head(h, ctx)


# ================================================================================================ factory
def build(cfg, task, sup, n):
    """sup: dict from graph.supports() (numpy). Sparse neighbour lists are derived exactly when cfg['prop'] == 'sparse'."""
    k = 3 if task == "status" else 1
    arch = cfg["arch"]
    sparse = cfg.get("prop") == "sparse"
    if arch == "stgcn":
        return STGCN(cfg, k, n, sup["cheb"], G.sparse_lists(sup["cheb"]) if sparse else None)
    if arch == "gwn":
        return GWN(cfg, k, n, sup["trans"], G.sparse_lists(sup["trans"]) if sparse else None)
    if arch == "agcrn":
        return AGCRN(cfg, k, n)
    raise ValueError(arch)


def complexity(cfg, n=1200, L=None):
    """Analytic forward multiply-accumulates per origin (dominant terms), for architecture_complexity.csv."""
    L = L or cfg["lookback"]
    if cfg["arch"] == "stgcn":
        T, mac_g, mac_c = L, 0, 0
        c = N_X
        for (ct, cs, co) in cfg["blocks"]:
            T1 = T - (cfg["kt"] - 1); mac_c += n * T1 * c * 2 * ct * cfg["kt"]
            mac_g += (cfg["ks"] - 1) * n * n * ct * T1 if cfg.get("prop", "dense") == "dense" else 0
            mac_c += n * T1 * cfg["ks"] * ct * cs
            T2 = T1 - (cfg["kt"] - 1); mac_c += n * T2 * cs * co * cfg["kt"]
            T, c = T2, co
        return dict(graph_macs=mac_g, conv_macs=mac_c)
    if cfg["arch"] == "gwn":
        T, mac_g, mac_c = L, 0, 0
        for i, d in enumerate(cfg["dilations"]):
            T -= d * (cfg["kernel"] - 1)
            mac_c += n * T * cfg["residual"] * cfg["dilation_ch"] * 2 * cfg["kernel"]
            if i < len(cfg["dilations"]) - 1:                            # no graph conv in the last layer (unused output)
                mac_g += 2 * cfg["order"] * n * n * cfg["dilation_ch"] * T
                mac_c += n * T * (1 + 4) * cfg["dilation_ch"] * cfg["residual"]
        return dict(graph_macs=mac_g, conv_macs=mac_c)
    if cfg["arch"] == "agcrn":
        h, ci = cfg["hidden"], N_X + cfg["hidden"]
        mac_g = n * n * (N_X + 2 * h) * L
        mac_c = n * 2 * ci * 3 * h * L
        return dict(graph_macs=mac_g, conv_macs=mac_c)
    return {}


def count(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


__all__ = ["STGCN", "GWN", "AGCRN", "build", "complexity", "count", "np"]
