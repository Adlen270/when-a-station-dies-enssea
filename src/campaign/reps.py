"""C5R: alternative representations of the same causal own-station flow history (simplified adaptations, see tasks/UM-FINAL.md).

Matched backbone (RepNet, flows): score = invsoftplus(p0) + head([z, station embedding, ctx, horizon]), with p0 the C5 causal
profile anchor at the target slot and ctx the fold-local static features + target calendar. Only the history encoder differs:
every representation is computed on the GPU, per batch, from the SAME window of departures/arrivals bins t-L..t-1 (log1p count
minus log1p fold-training station mean; unavailable bins zero) and the SAME availability mask (always an explicit input). No
image dataset is materialised. Fitted quantities (MTF bins, Chronos range, WaveToken bins) come from training windows < E only.

R0 raw 1D CNN (L=96) | R0L raw (L=672, matched-lookback control of R1) | R1 TimesNet-style daily folding (7 x 96) | R2 GASF+GADF
| R3 recurrence plot (unthresholded distance) | R4 Markov transition field | R5 Ricker-wavelet scalogram | R6 SAX | R7 Chronos-
style mean-scaled uniform tokens | R8 WaveToken-style Haar coefficient tokens | R9 hybrid R0 + promoted alternative.
Normalised representations (R2-R8) receive the window mean/std (magnitude) unless mag=False (R2N tests the loss of magnitude).
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..architectures import models as M
from ..baselines.data import N_CTX, P0, targets
from ..baselines.train import masked_loss, to_output
from . import config as C
from .inputs import ctx_inputs, flow_scale, profile_anchor

P = C.REP
SAX_BP = torch.tensor([-1.15, -0.67, -0.32, 0.0, 0.32, 0.67, 1.15])


@torch.no_grad()
def hist_inputs(v, t, L, avail_extra=None):
    """z (B, N, L, 2), a (B, N, L) bool, counts (B, N, L, 2); avail_extra (B, L, N) optional corruption."""
    dev = t.device
    B, N = len(t), v.N
    r = t[:, None] + torch.arange(-L, 0, device=dev)
    rr = (r + P0).clamp(min=0)
    av = (v.t["flow_time_valid"][rr].bool() & (r >= 0))[..., None].expand(B, L, N)
    if avail_extra is not None:
        av = av & avail_extra
    cnt = torch.where(av[..., None], v.t["flows"][rr].float(), torch.zeros((), device=dev))
    z = torch.where(av[..., None], torch.log1p(cnt) - flow_scale(v)[None, None], torch.zeros((), device=dev))
    return z.permute(0, 2, 1, 3).contiguous(), av.permute(0, 2, 1).contiguous(), cnt.permute(0, 2, 1, 3).contiguous()


def masked_paa(x, a, n):
    """x (M, L, C), a (M, L) -> (M, n, C) masked segment means, (M, n) segment availability fraction."""
    Mn, L, Cc = x.shape
    s = L // n
    xa = (x * a[..., None]).reshape(Mn, n, s, Cc).sum(2)
    cnt = a.reshape(Mn, n, s).sum(2)
    return xa / cnt.clamp(min=1)[..., None], cnt / s


def magnitude(x, a):
    cnt = a.sum(1, keepdim=True).clamp(min=1)
    mean = (x * a[..., None]).sum(1) / cnt
    var = (((x - mean[:, None]) ** 2) * a[..., None]).sum(1) / cnt
    return torch.cat([mean, var.clamp(min=0).sqrt()], -1)                                # (M, 4)


def haar(x, levels):
    """x (M, L) -> list of coefficient tensors [d1, d2, ..., dJ, aJ] (orthonormal Haar)."""
    out, a = [], x
    for _ in range(levels):
        e, o = a[:, 0::2], a[:, 1::2]
        out.append((e - o) / math.sqrt(2)); a = (e + o) / math.sqrt(2)
    return out + [a]


class CNN2d(nn.Module):
    def __init__(s, cin, cout=32):
        super().__init__()
        s.c1, s.c2 = nn.Conv2d(cin, 16, 3, padding=1), nn.Conv2d(16, cout, 3, padding=1)

    def forward(s, img):
        h = F.gelu(s.c1(img))
        if min(h.shape[-2:]) >= 8:
            h = F.max_pool2d(h, 2)
        return F.gelu(s.c2(h)).mean((-1, -2))


class CNN1d(nn.Module):
    def __init__(s, cin, cout=32, k=5):
        super().__init__()
        s.c1 = nn.Conv1d(cin, 16, k, padding=k // 2)
        s.c2 = nn.Conv1d(16, 16, k, padding=2 * (k // 2), dilation=2)
        s.c3 = nn.Conv1d(16, cout, k, padding=4 * (k // 2), dilation=4)

    def forward(s, x, a):                                            # x (M, C, L), a (M, L)
        h = F.gelu(s.c3(F.gelu(s.c2(F.gelu(s.c1(x))))))
        w = a[:, None]
        return torch.cat([(h * w).sum(-1) / w.sum(-1).clamp(min=1), h[..., -1]], -1)    # masked mean + last position


class Encoder(nn.Module):
    """(z (M, L, 2), a (M, L) bool, counts (M, L, 2)) -> (M, d)."""

    def __init__(s, rep, th):
        super().__init__()
        s.kind, s.L, s.mag = rep["kind"], rep["L"], rep.get("mag", False)
        d, n = P["d"], P["paa"]
        s.register_buffer("th_mtf", torch.as_tensor(th.get("mtf", np.zeros((2, P["mtf_q"] - 1))), dtype=torch.float32))
        s.register_buffer("th_chr", torch.as_tensor(th.get("chronos", np.ones(2)), dtype=torch.float32))
        s.register_buffer("th_wt", torch.as_tensor(th.get("wavetoken", np.zeros((P["wt_levels"] + 1, 2, P["wt_bins"] - 1))), dtype=torch.float32))
        s.register_buffer("bp", SAX_BP.clone())
        k = s.kind
        if k == "raw":
            s.net, feat = CNN1d(3), 64
        elif k == "fold":
            s.net, feat = CNN2d(3), 32
        elif k == "gaf":
            s.net, feat = CNN2d(5 if rep.get("gadf") else 3), 32
        elif k in ("rp", "mtf"):
            s.net, feat = CNN2d(3), 32
        elif k == "cwt":
            sc = P["cwt_scales"]
            s.filters = [_ricker(x) for x in sc]
            s.net, feat = CNN2d(3), 32
        elif k == "sax":
            s.emb = nn.Embedding(P["sax_a"], 8)
            s.net, feat = CNN1d(17, k=3), 64
        elif k == "chronos":
            s.emb = nn.Embedding(P["chronos_bins"] + 1, 8)
            s.net, feat = CNN1d(16), 64
        elif k == "wavetoken":
            s.emb = nn.Embedding(P["wt_bins"], 8)
            s.lev = nn.Embedding(P["wt_levels"] + 1, 16)
            s.net, feat = CNN1d(16, k=3), 64
        else:
            raise ValueError(k)
        extra = 4 if (s.mag and k not in ("raw", "fold", "chronos")) else (2 if k == "chronos" else 0)
        s.proj = nn.Linear(feat + extra, d)

    def forward(s, z, a, cnt):
        k, Mn = s.kind, z.shape[0]
        af = a.float()
        n = P["paa"]
        if k == "raw":
            x, aa = (z, af) if s.L <= 96 else _pool(z, af, 4)
            f = s.net(torch.cat([x, aa[..., None]], -1).transpose(1, 2), aa)
        elif k == "fold":
            img = torch.cat([z, af[..., None]], -1).reshape(Mn, s.L // 96, 96, 3).permute(0, 3, 1, 2)
            f = s.net(img)
        elif k in ("gaf", "rp", "mtf"):
            x, sa = masked_paa(z, af, n)                                           # (M, n, 2), (M, n)
            avi = (sa[:, :, None] * sa[:, None, :])[:, None]
            if k == "gaf":
                lo = torch.where(sa[..., None] > 0, x, torch.full_like(x, 1e9)).amin(1, keepdim=True)
                hi = torch.where(sa[..., None] > 0, x, torch.full_like(x, -1e9)).amax(1, keepdim=True)
                rng = (hi - lo)
                xt = torch.where((rng > 1e-6) & (sa[..., None] > 0), 2 * (x - lo) / rng.clamp(min=1e-6) - 1, torch.zeros_like(x)).clamp(-1, 1)
                sn = (1 - xt ** 2).clamp(min=0).sqrt()
                gasf = xt[:, :, None] * xt[:, None] - sn[:, :, None] * sn[:, None]          # (M, n, n, 2)
                chans = [gasf.permute(0, 3, 1, 2)]
                if s.net.c1.in_channels == 5:
                    chans.append((sn[:, :, None] * xt[:, None] - xt[:, :, None] * sn[:, None]).permute(0, 3, 1, 2))
                img = torch.cat(chans + [avi], 1)
            elif k == "rp":
                img = torch.cat([(x[:, :, None] - x[:, None]).abs().permute(0, 3, 1, 2), avi], 1)
            else:
                q = torch.stack([torch.bucketize(x[..., c].contiguous(), s.th_mtf[c].contiguous()) for c in range(2)], -1)   # (M, n, 2)
                oh = F.one_hot(q, P["mtf_q"]).float() * sa[..., None, None]                 # (M, n, 2, Q)
                W = torch.einsum("mtcq,mtcr->mcqr", oh[:, :-1], oh[:, 1:])
                W = W / W.sum(-1, keepdim=True).clamp(min=1)
                mtf = torch.einsum("micq,mcqr,mjcr->mcij", oh, W, oh)
                img = torch.cat([mtf, avi], 1)
            f = s.net(img)
        elif k == "cwt":
            rows = []
            for flt in s.filters:
                fl = flt.to(z.device, z.dtype)
                y = F.conv1d(z.transpose(1, 2).reshape(Mn * 2, 1, -1), fl[None, None], padding=len(fl) // 2)
                rows.append(y.reshape(Mn, 2, -1)[..., :s.L].abs())
            sc = torch.stack(rows, 2)                                                  # (M, 2, S, L)
            sc = F.avg_pool1d(sc.reshape(Mn, -1, s.L), s.L // n).reshape(Mn, 2, len(s.filters), n)
            av = F.avg_pool1d(af[:, None], s.L // n)[:, None].expand(Mn, 1, len(s.filters), n)
            f = s.net(torch.cat([sc, av], 1))
        elif k == "sax":
            cnt_ = af.sum(1, keepdim=True).clamp(min=1)
            mu = (z * af[..., None]).sum(1, keepdim=True) / cnt_[..., None]
            sd = ((((z - mu) ** 2) * af[..., None]).sum(1, keepdim=True) / cnt_[..., None]).sqrt().clamp(min=1e-3)
            x, sa = masked_paa((z - mu) / sd * af[..., None], af, P["sax_seg"])
            sym = torch.bucketize(x.contiguous(), s.bp)                                 # (M, seg, 2) in [0, 8)
            e = s.emb(sym).reshape(Mn, P["sax_seg"], -1)
            f = s.net(torch.cat([e, sa[..., None]], -1).transpose(1, 2), sa)
        elif k == "chronos":
            cnt_ = af.sum(1).clamp(min=1)
            scale = (cnt * af[..., None]).sum(1) / cnt_[:, None] + 1e-3                  # (M, 2) mean scaling
            x = cnt / scale[:, None]
            tok = (x / s.th_chr[None, None] * P["chronos_bins"]).floor().clamp(0, P["chronos_bins"] - 1).long()
            tok = torch.where(a[..., None], tok, torch.full_like(tok, P["chronos_bins"]))   # missing token
            e = s.emb(tok).reshape(Mn, s.L, -1)
            f = torch.cat([s.net(e.transpose(1, 2), af), torch.log1p(scale)], -1)
        else:                                                                            # wavetoken
            toks, levs, aas = [], [], []
            for c in range(2):
                co = haar(z[..., c], P["wt_levels"])
                tk = [torch.bucketize(x.contiguous(), s.th_wt[j, c].contiguous()) for j, x in enumerate(co)]
                toks.append(torch.cat(tk, 1))
            for j in range(P["wt_levels"] + 1):
                w = 2 ** min(j + 1, P["wt_levels"])                                       # bins covered by one coefficient
                av = F.avg_pool1d(af[:, None], w)[:, 0]
                levs.append(torch.full((av.shape[1],), j, device=z.device, dtype=torch.long)); aas.append((av > 0).float())
            e = torch.cat([s.emb(toks[0]), s.emb(toks[1])], -1) + s.lev(torch.cat(levs))[None]
            aw = torch.cat(aas, 1)
            f = s.net(e.transpose(1, 2), aw)
        if s.mag and k not in ("raw", "fold", "chronos"):
            f = torch.cat([f, magnitude(z, af)], -1)
        return s.proj(f)


def _pool(z, af, k):
    Mn, L, _ = z.shape
    x, sa = masked_paa(z, af, L // k)
    return x, sa


def _ricker(s):
    n = min(8 * s + 1, 95)
    t = torch.arange(n, dtype=torch.float32) - n // 2
    w = (1 - (t / s) ** 2) * torch.exp(-0.5 * (t / s) ** 2)
    return w / w.abs().sum()


class RepNet(nn.Module):
    """Standalone matched backbone. b: hist z/a/cnt (B, N, L, .), p0 (B, N, H), ctx (B, N, N_CTX)."""

    def __init__(s, reps, task, N, th):
        super().__init__()
        s.encs = nn.ModuleList([Encoder(r, th) for r in reps])
        d, w = P["d"] * len(reps), P["width"]
        s.emb = nn.Embedding(N, P["emb"])
        s.f1 = nn.Linear(d + P["emb"] + N_CTX + C.NH, w)
        s.f2 = nn.Linear(w, w)
        s.out = M.small_init(nn.Linear(w, 1))
        s.register_buffer("oh", torch.eye(C.NH), persistent=False)
        s.Ls = [r["L"] for r in reps]

    def encode(s, b):
        B, N = b["p0"].shape[:2]
        zs = []
        for enc in s.encs:
            L = enc.L
            z, a, c = b["z"][:, :, -L:], b["a"][:, :, -L:], b["cnt"][:, :, -L:]
            zs.append(enc(z.reshape(B * N, L, 2), a.reshape(B * N, L), c.reshape(B * N, L, 2)).reshape(B, N, -1))
        return torch.cat(zs, -1)

    def forward(s, b):
        B, N, Hn = b["p0"].shape
        z = s.encode(b)
        e = s.emb.weight[None].expand(B, -1, -1)
        u = torch.cat([z, e.to(z.dtype), b["ctx"].to(z.dtype)], -1)
        u = torch.cat([u[:, :, None].expand(B, N, Hn, u.shape[-1]), s.oh[None, None].expand(B, N, Hn, Hn).to(z.dtype)], -1)
        d = s.out(F.gelu(s.f2(F.gelu(s.f1(u)))))[..., 0]
        return (M.inv_softplus(b["p0"]) + d.float())[..., None]                        # (B, N, H, 1)


class RepBranch(nn.Module):
    """Representation branch on the frozen RASP-Net core (C5R incremental test): delta from the encoder only."""

    def __init__(s, reps, th):
        super().__init__()
        s.encs = nn.ModuleList([Encoder(r, th) for r in reps])
        s.f1 = nn.Linear(P["d"] * len(reps) + C.NH, P["width"])
        s.out = M.small_init(nn.Linear(P["width"], 1))
        s.register_buffer("oh", torch.eye(C.NH), persistent=False)

    def forward(s, a_, q_, z, a, cnt):
        B, N = z.shape[:2]
        zs = []
        for enc in s.encs:
            L = enc.L
            zs.append(enc(z[:, :, -L:].reshape(B * N, L, 2), a[:, :, -L:].reshape(B * N, L), cnt[:, :, -L:].reshape(B * N, L, 2)).reshape(B, N, -1))
        u = torch.cat(zs, -1)
        u = torch.cat([u[:, :, None].expand(B, N, C.NH, u.shape[-1]), s.oh[None, None].expand(B, N, C.NH, C.NH)], -1)
        return s.out(F.gelu(s.f1(u)))


# ------------------------------------------------------------------ fold-local thresholds (training windows only)
@torch.no_grad()
def thresholds(v, E, seed=0, per_batch=50000):
    """MTF quantile bins (PAA values), Chronos range (99.5% of mean-scaled counts), WaveToken quantile bins per Haar level, from
    windows of randomly drawn training origins < E (seeded); values subsampled per batch."""
    dev = v.flow_mean.device
    g = torch.Generator().manual_seed(seed)
    n = P["threshold_origins"]
    o = (96 + torch.randint(0, max(1, E - 96), (n,), generator=g)).clamp(max=max(E - 1, 0)).to(dev)
    sub = lambda x: x[torch.randint(0, len(x), (min(per_batch, len(x)),), generator=g)] if len(x) else x
    mtf, chrn, wt = [[], []], [[], []], [[[], []] for _ in range(P["wt_levels"] + 1)]
    for i in range(0, n, 32):
        z, a, cnt = hist_inputs(v, o[i:i + 32], 96)
        B, N = z.shape[:2]
        zz, aa, cc = z.reshape(B * N, 96, 2), a.reshape(B * N, 96).float(), cnt.reshape(B * N, 96, 2)
        x, sa = masked_paa(zz, aa, P["paa"])
        sc = (cc * aa[..., None]).sum(1) / aa.sum(1).clamp(min=1)[:, None] + 1e-3
        xs = cc / sc[:, None]
        for c in range(2):
            mtf[c].append(sub(x[..., c][sa > 0].cpu())); chrn[c].append(sub(xs[..., c][aa > 0].cpu()))
            for j, co in enumerate(haar(zz[..., c], P["wt_levels"])):
                wt[j][c].append(sub(co.reshape(-1).cpu()))
    qs = lambda x, k: np.quantile(x.numpy(), np.linspace(0, 1, k + 1)[1:-1]) if len(x) else np.zeros(k - 1)
    cat = lambda L: torch.cat(L) if L else torch.zeros(0)
    return dict(mtf=np.stack([qs(cat(mtf[c]), P["mtf_q"]) for c in range(2)]),
                chronos=np.array([max(1.0, float(np.quantile(cat(chrn[c]).numpy(), 0.995))) if len(cat(chrn[c])) else 1.0 for c in range(2)]),
                wavetoken=np.stack([np.stack([qs(cat(wt[j][c]), P["wt_bins"]) for c in range(2)]) for j in range(P["wt_levels"] + 1)]))


# ------------------------------------------------------------------ batches, training, prediction
def batch(v, dd, banks, o, task, freeze, L, avail_extra=None):
    z, a, cnt = hist_inputs(v, o, L, avail_extra)
    return dict(z=z, a=a, cnt=cnt, p0=profile_anchor(dd, banks, o, task, freeze), ctx=ctx_inputs(v, o, task))


def train_rep(make, v, dd, banks, task, train_end, freeze, L, seed=0, epochs=None, log=print, check=None, max_steps=None):
    dev = v.flow_mean.device
    cuda = dev.type == "cuda"
    torch.manual_seed(seed)
    model = make().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    org = torch.arange(0, train_end, device=dev)
    hist, steps_all = [], 0
    for ep in range(epochs or P["epochs"]):
        t0 = time.time()
        g = torch.Generator().manual_seed(int(seed) * 100003 + ep)
        order = org[torch.randperm(len(org), generator=g).to(dev)]
        tot, steps = 0.0, 0
        model.train()
        for i in range(0, len(order), P["effective_batch"]):
            if max_steps is not None and steps >= max_steps:
                break
            o = order[i:i + P["effective_batch"]]
            y, m = targets(v, o, train_end, task)
            cnt = m.sum((0, 2)).float()
            if cnt.sum() == 0:
                continue
            b = batch(v, dd, banks, o, task, freeze, L)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=cuda):
                out = model(b)
            loss = masked_loss(out, y, m, task, cnt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), P["grad_clip"])
            scaler.step(opt); scaler.update()
            tot += float(loss.detach()); steps += 1
        if cuda:
            torch.cuda.synchronize()
        tl = tot / max(steps, 1)
        if not math.isfinite(tl):
            raise FloatingPointError(f"non-finite representation training loss at epoch {ep + 1}")
        hist.append(dict(epoch=ep + 1, train_loss=tl, steps=steps, seconds=round(time.time() - t0, 2)))
        steps_all += steps
        if check is not None:
            check()
        if max_steps is not None:
            break
    return model.eval(), hist


@torch.no_grad()
def predict_rep(model, v, dd, banks, task, period, freeze, L, avail_fn=None, chunk=32):
    dev = v.flow_mean.device
    a_, b_ = period
    Pp, Y, Mk = [], [], []
    for s in range(a_, b_, chunk):
        o = torch.arange(s, min(b_, s + chunk), device=dev)
        y, m = targets(v, o, b_, task)
        b = batch(v, dd, banks, o, task, freeze, L, None if avail_fn is None else avail_fn(o))
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            out = model(b)
        Pp.append(to_output(out, task)); Y.append(y); Mk.append(m)
    return torch.cat(Pp), torch.cat(Y), torch.cat(Mk)


@torch.no_grad()
def holdout_nll(pred, y, m):
    mu = pred.double()
    nll = (mu - y.double() * torch.log(mu)) * m
    mae = ((mu - y.double()).abs() * m)
    n = m.sum().clamp(min=1)
    return float(nll.sum() / n), float(mae.sum() / n)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))
