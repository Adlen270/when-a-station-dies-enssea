"""Shared C1 infrastructure: training-only device data, calendar keys, seasonal references, masked FFT
auto/cross-covariances, closed-form linear-information engine, bootstrap/FDR helpers, figure and result I/O.

Integrity rules enforced here:
  * only grid indices [0, TRAIN_END) are ever read (validation/test rows are never loaded);
  * learned references are fitted on an explicit period (default: discovery) and applied elsewhere;
  * missing status is never treated as zero (status arrays keep -1 and every analysis uses explicit masks).
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..contract import spec

N_ALL = spec.N_STATIONS
TRAIN_END = spec.SPLITS["train"][1]                 # 29184 = 304 days
DAY = 96
DISC_END = 203 * DAY                                # discovery = first 203 days, confirmation = last 101 days
PERIODS = {"discovery": (0, DISC_END), "confirmation": (DISC_END, TRAIN_END)}
BLOCKS = {f"B{i + 1}": (i * 76 * DAY, (i + 1) * 76 * DAY) for i in range(4)}   # 4 x 76 days
REL = spec.REL_BITS
OP_BITS = (1 << REL["missing"]) | (1 << REL["stale"]) | (1 << REL["reported_closed"]) | (1 << REL["reported_partial"])
HORIZONS = spec.HORIZONS
N_KEYS = 3 * DAY                                     # daytype (workday / Saturday / Sunday+holiday) x local slot
SEED = 0
START = pd.Timestamp("2024-11-01T00:00:00Z")


def step_time(k):
    return START + pd.to_timedelta(np.asarray(k) * 15, unit="min")


def require_l4():
    """Stop unless the physical GPU is an NVIDIA L4 (C1_ALLOW_CPU=1 only for local code tests)."""
    if os.environ.get("C1_ALLOW_CPU") == "1":
        return "cpu", "CPU (local code test only; not a C1 execution)"
    if not torch.cuda.is_available():
        raise SystemExit("STOP: CUDA is not available; C1 must run on an NVIDIA L4.")
    name = torch.cuda.get_device_name(0)
    if "L4" not in name:
        raise SystemExit(f"STOP: physical GPU is '{name}', not an NVIDIA L4.")
    torch.backends.cuda.matmul.allow_tf32 = False      # exact fp32 statistics
    return "cuda", name


class C1Data:
    """Training rows [0, TRAIN_END) of the UM-C0-003 cache, resident on `device`."""

    def __init__(self, cache, root, device="cuda", stations=None):
        cache, root = Path(cache), Path(root)
        self.cache, self.root, self.device = cache, root, device
        st = np.arange(N_ALL) if stations is None else np.sort(np.asarray(stations))
        self.st, self.N, self.T = st, len(st), TRAIN_END
        sub = stations is not None
        g = lambda p: np.load(cache / p, mmap_mode="r")

        def take(arr, ch=None):
            out = []
            for a in range(0, TRAIN_END, 4096):
                blk = np.asarray(arr[a:min(TRAIN_END, a + 4096)])
                if sub:
                    blk = blk[:, st]
                if ch is not None:
                    blk = blk[..., ch]
                out.append(np.ascontiguousarray(blk))
            return np.concatenate(out)

        dv = lambda x: torch.as_tensor(x, device=device)
        self.flows = dv(take(g("inputs/flows.npy")).astype(np.float32))           # (T,N,2) departures, arrivals
        self.fv = dv(np.asarray(g("inputs/flow_time_valid.npy")[:TRAIN_END]))     # (T,)
        stt = g("inputs/status.npy")
        self.bikes = dv(take(stt, 0).astype(np.float32))                          # -1 = unknown
        self.docks = dv(take(stt, 1).astype(np.float32))
        self.cls = dv(take(g("inputs/status_class.npy")))                         # int8, -1 unknown
        self.cv = dv(take(g("labels/cls_valid.npy")))
        self.rel = dv(take(g("inputs/reliability.npy")))
        self.age = dv(take(g("inputs/age_min.npy")))
        cal = np.asarray(g("inputs/calendar.npy")[:TRAIN_END])
        k = np.arange(TRAIN_END)
        off = cal[:, 10].astype(np.int64)
        lm = k * 15 + off * 60                                                    # local minutes since START (UTC 00:00)
        local_days_epoch = (spec.START_EPOCH + k * 900 + off * 3600) // 86400
        dow = (local_days_epoch + 3) % 7                                          # Monday = 0
        hol = cal[:, 8] > 0.5
        daytype = np.where(hol | (dow == 6), 2, np.where(dow == 5, 1, 0))
        self.np_slot = (np.mod(lm, 1440) // 15).astype(np.int64)
        self.np_lday = (local_days_epoch - local_days_epoch[0]).astype(np.int64)
        self.np_dow, self.np_daytype, self.np_month = dow, daytype, cal[:, 6].astype(np.int64)
        self.np_hour = self.np_slot // 4
        self.np_hol = hol
        self.key = dv(daytype * DAY + self.np_slot)
        self.slot, self.lday, self.daytype = dv(self.np_slot), dv(self.np_lday), dv(daytype)
        self.hour = dv(self.np_hour)
        sel = pd.read_csv(root / "selected_stations_1200.csv").sort_values("node_index").reset_index(drop=True)
        sel = sel.iloc[st].reset_index(drop=True)
        self.lat, self.lon = sel.latitude.values, sel.longitude.values
        self.activity = sel.total_activity.values.astype(float)
        self.cap = np.asarray(np.load(cache / "static/capacity_ref.npy"))[st]
        self.dist = np.asarray(np.load(cache / "static/distance_km.npy", mmap_mode="r"))[np.ix_(st, st)]
        od = np.load(root / "processed_flows/OD_training_counts.npy", mmap_mode="r")
        self.od = np.asarray(od)[np.ix_(st, st)].astype(np.float64)
        np.fill_diagonal(self.od, 0)
        self._cache = {}

    # ---- masks ----
    def op_mask(self):
        """Operational at instant t: status known, fresh (<= 24 h), renting and returning."""
        return (self.rel & OP_BITS) == 0

    def bit(self, name):
        return ((self.rel >> REL[name]) & 1).bool()

    def flow_mask(self, operational=False):
        m = self.fv[:, None].expand(-1, self.N)
        return m & self.op_mask() if operational else m

    # ---- seasonal reference ----
    def seasonal_ref(self, x, period, mask=None):
        """Per-station mean of x (T,N,C) by daytype x local slot, fitted on `period` (a, b) using `mask` (T,N)."""
        a, b = period
        m = (self.flow_mask() if mask is None else mask)[a:b]
        w = m.unsqueeze(-1).float()
        kk = self.key[a:b]
        S = torch.zeros((N_KEYS,) + tuple(x.shape[1:]), device=x.device).index_add_(0, kk, x[a:b] * w)
        C = torch.zeros((N_KEYS, x.shape[1], 1), device=x.device).index_add_(0, kk, w)
        glob = (x[a:b] * w).sum(0) / w.sum(0).clamp(min=1)
        return torch.where(C > 0, S / C.clamp(min=1), glob.unsqueeze(0))

    def residual(self, x, mu):
        return x - mu[self.key]

    def ref_D(self):
        """Discovery-fitted flow reference and residuals (cached)."""
        if "ref_D" not in self._cache:
            mu = self.seasonal_ref(self.flows, PERIODS["discovery"])
            self._cache["ref_D"] = (mu, self.flows - mu[self.key])
        return self._cache["ref_D"]

    def station_sample(self, n=240, seed=SEED):
        """Activity-stratified station sample (10 deciles, equal counts), fixed seed; indices into self.st."""
        if n >= self.N:
            return np.arange(self.N)
        rng = np.random.default_rng(seed)
        q = pd.qcut(self.activity, 10, labels=False, duplicates="drop")
        per = n // 10
        out = [rng.choice(np.where(q == d)[0], min(per, (q == d).sum()), replace=False) for d in np.unique(q)]
        return np.sort(np.concatenate(out))


# ---------------------------------------------------------------- masked FFT second moments
def _nfft(T, maxlag):
    return 1 << int(math.ceil(math.log2(T + maxlag + 1)))


def acov(z, m, maxlag, center=True, chunk=512, biased=False):
    """Masked autocovariance gamma[l, s] = mean over valid pairs of z[t] z[t-l] (series centred on valid mean if center).
    z, m: (T, S). Returns (gamma (maxlag+1, S), pair counts (maxlag+1, S)). biased=True divides by the lag-0 count
    (positive semi-definite Toeplitz; required for the linear-information engine)."""
    T = z.shape[0]
    n = _nfft(T, maxlag)
    G, C = [], []
    for s in range(0, z.shape[1], chunk):
        mm = m[:, s:s + chunk].float()
        zz = z[:, s:s + chunk].float()
        if center:
            zz = zz - (zz * mm).sum(0) / mm.sum(0).clamp(min=1)
        zz = zz * mm
        F = torch.fft.rfft(zz, n=n, dim=0)
        A = torch.fft.irfft(F.real ** 2 + F.imag ** 2, n=n, dim=0)[:maxlag + 1]
        Fm = torch.fft.rfft(mm, n=n, dim=0)
        Cn = torch.fft.irfft(Fm.real ** 2 + Fm.imag ** 2, n=n, dim=0)[:maxlag + 1].round()
        G.append(A / (Cn[:1] if biased else Cn).clamp(min=1)); C.append(Cn)
    return torch.cat(G, 1), torch.cat(C, 1)


def acf(z, m, maxlag, chunk=512):
    g, c = acov(z, m, maxlag, True, chunk)
    return g / g[:1].clamp(min=1e-12), c


def ccov(z1, z2, m1, m2, maxlag, center=True):
    """Masked cross-covariance c[l] = mean z1[t+l] z2[t], l = -maxlag..maxlag. Inputs (T, S). Returns (2*maxlag+1, S)."""
    T = z1.shape[0]
    n = _nfft(T, maxlag)
    m1f, m2f = m1.float(), m2.float()
    if center:
        z1 = z1 - (z1 * m1f).sum(0) / m1f.sum(0).clamp(min=1)
        z2 = z2 - (z2 * m2f).sum(0) / m2f.sum(0).clamp(min=1)
    F1, F2 = torch.fft.rfft(z1 * m1f, n=n, dim=0), torch.fft.rfft(z2 * m2f, n=n, dim=0)
    X = torch.fft.irfft(F1 * F2.conj(), n=n, dim=0)
    M = torch.fft.irfft(torch.fft.rfft(m1f, n=n, dim=0) * torch.fft.rfft(m2f, n=n, dim=0).conj(), n=n, dim=0).round()
    idx = torch.cat([torch.arange(n - maxlag, n), torch.arange(0, maxlag + 1)]).to(z1.device)
    return X[idx] / M[idx].clamp(min=1), M[idx]


# ---------------------------------------------------------------- linear information (closed form, no training)
def representation_bank(Lmax=672, horizons=HORIZONS):
    """Linear maps W (d x Lmax) of the residual history v = (z[t-1], ..., z[t-Lmax])."""
    I = np.eye(Lmax, dtype=np.float32)
    bank = {}
    for L in (1, 2, 4, 8, 16, 32, 64, 96, 192, 384, 672):
        bank[f"raw_{L}"] = I[:L]
    for p in (4, 16, 96):
        bank[f"patch_{p}"] = np.kron(np.eye(Lmax // p, dtype=np.float32), np.full((1, p), 1 / p, np.float32))
    rows = [I[j] for j in range(16)]
    rows += [I[16 + 4 * i:20 + 4 * i].mean(0) for i in range(20)]               # hourly means, lags 17..96
    rows += [I[96 + 96 * i:192 + 96 * i].mean(0) for i in range(6)]             # daily means, lags 97..672
    bank["multires_42"] = np.stack(rows)
    for W, ms in ((96, (4, 8, 16)), (672, (8, 29, 64))):
        j = np.arange(W)
        for m in ms:
            rows = [np.ones(W, np.float32) / W]
            for f in range(1, m):
                rows += [np.cos(2 * np.pi * f * j / W) / W, np.sin(2 * np.pi * f * j / W) / W]
            M = np.zeros((len(rows), Lmax), np.float32); M[:, :W] = np.stack(rows)
            bank[f"fourier{W}_{m}"] = M
    seas = {}
    for h in horizons:
        js = [96 * k - h + 1 for k in range(1, 8)]                              # same local slot as the target, 1..7 days back
        S7 = I[[j - 1 for j in js]]
        seas[h] = {"seasonal_7": S7, "raw4+seasonal_7": np.vstack([I[:4], S7]), "raw16+seasonal_7": np.vstack([I[:16], S7])}
    return bank, seas


def lin_info_multi(g_fit, g_eval, reps, h, ridge=1e-4, chunk=None):
    """Optimal linear predictor of z[t+h-1] from W v for each W in `reps` (name -> (d, Lmax)), fitted from autocovariances
    g_fit (S, >= h+Lmax) and evaluated with g_eval (S, ...). Returns {name: (in-sample R2, out-of-sample skill)}; the skill is
    1 - MSE / E[z^2], i.e. the fraction of the zero-residual (seasonal-reference) squared error removed."""
    S = g_fit.shape[0]
    Lmax = next(iter(reps.values())).shape[1]
    dev = g_fit.device
    chunk = chunk or (48 if dev.type == "cuda" else 4)
    ii = torch.arange(Lmax, device=dev)
    T_idx = (ii[:, None] - ii[None, :]).abs()
    Ws = {k: torch.as_tensor(W, device=dev, dtype=torch.float64) for k, W in reps.items()}
    out = {k: ([], []) for k in reps}
    for s in range(0, S, chunk):
        gf, ge = g_fit[s:s + chunk].double(), g_eval[s:s + chunk].double()
        Gf, Ge = gf[:, T_idx], ge[:, T_idx]                                       # (s, Lmax, Lmax) Toeplitz
        cf, ce = gf[:, h:h + Lmax], ge[:, h:h + Lmax]                             # lag h-1+j for j = 1..Lmax
        for k, W in Ws.items():
            A = W @ Gf @ W.T
            A = A + ridge * gf[:, :1, None] * torch.eye(W.shape[0], device=dev, dtype=torch.float64)
            b = cf @ W.T
            a = torch.cholesky_solve(b.unsqueeze(-1), torch.linalg.cholesky(A)).squeeze(-1)   # SPD (PSD Toeplitz + ridge)
            out[k][0].append((a * b).sum(-1) / gf[:, 0])
            be = ce @ W.T
            mse = ge[:, 0] - 2 * (a * be).sum(-1) + torch.einsum("si,sij,sj->s", a, W @ Ge @ W.T, a)
            out[k][1].append(1 - mse / ge[:, 0])
    return {k: (torch.cat(v[0]).float().cpu().numpy(), torch.cat(v[1]).float().cpu().numpy()) for k, v in out.items()}


def lin_info(g_fit, g_eval, W, h, ridge=1e-4):
    return lin_info_multi(g_fit, g_eval, {"w": W}, h, ridge)["w"]


# ---------------------------------------------------------------- statistics helpers
def bh(p, q=0.05):
    p = np.asarray(p, float)
    n = len(p)
    if n == 0:
        return np.zeros(0, bool)
    o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, n + 1) / n
    rej = np.zeros(n, bool)
    if ok.any():
        rej[o[:np.nonzero(ok)[0].max() + 1]] = True
    return rej


def cluster_boot(sums, counts, B=1000, seed=SEED, device="cpu"):
    """Ratio-of-sums estimate with cluster bootstrap. sums, counts: (K, ...) per-cluster totals.
    Returns (estimate, lo, hi) arrays (95% percentile interval)."""
    s = torch.as_tensor(np.asarray(sums, np.float64), device=device).reshape(len(sums), -1)
    c = torch.as_tensor(np.asarray(counts, np.float64), device=device).reshape(len(counts), -1)
    K = s.shape[0]
    est = (s.sum(0) / c.sum(0).clamp(min=1e-12)).cpu().numpy()
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, K, (B, K), generator=g).to(device)
    Wt = torch.zeros(B, K, dtype=torch.float64, device=device).scatter_add_(1, idx, torch.ones(B, K, dtype=torch.float64, device=device))
    bs = (Wt @ s) / (Wt @ c).clamp(min=1e-12)
    lo, hi = torch.quantile(bs, 0.025, 0), torch.quantile(bs, 0.975, 0)
    shp = np.asarray(sums).shape[1:]
    return est.reshape(shp), lo.cpu().numpy().reshape(shp), hi.cpu().numpy().reshape(shp)


def cluster_boot_samples(sums, counts, B=1000, seed=SEED):
    """Ratio-of-sums estimate and its B cluster-bootstrap replicates (same clusters across columns, so differences
    between columns get a joint interval). sums, counts: (K, M). Returns (est (M,), reps (B, M))."""
    s = np.asarray(sums, np.float64).reshape(len(sums), -1)
    c = np.asarray(counts, np.float64).reshape(len(counts), -1)
    K = s.shape[0]
    rng = np.random.default_rng(seed)
    Wt = np.stack([np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(B)]).astype(np.float64)
    return s.sum(0) / np.maximum(c.sum(0), 1e-12), (Wt @ s) / np.maximum(Wt @ c, 1e-12)


def ci_of(reps):
    return [float(np.nanpercentile(reps, 2.5)), float(np.nanpercentile(reps, 97.5))]


def median_ci(x, B=1000, seed=SEED):
    """Median across units with unit-bootstrap 95% CI."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(seed)
    bs = np.median(x[rng.integers(0, len(x), (B, len(x)))], 1)
    return [float(np.median(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5:
        return float("nan"), float("nan")
    r, p = spearmanr(a[ok], b[ok])
    return float(r), float(p)


def kmeans_select(X, ks=(2, 3, 4, 5, 6), seed=SEED):
    """Standardised k-means with k chosen by silhouette; returns (model, scaler, k, silhouettes)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)
    sil, models = {}, {}
    for k in ks:
        if k >= len(Z):
            continue
        km = KMeans(k, n_init=10, random_state=seed).fit(Z)
        sil[k] = float(silhouette_score(Z, km.labels_, sample_size=min(2000, len(Z)), random_state=seed))
        models[k] = km
    kbest = max(sil, key=sil.get)
    return models[kbest], sc, kbest, sil


def to_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


# ---------------------------------------------------------------- results, figures, registry
class Ctx:
    def __init__(self, data, out, device, gpu_name, log=print):
        self.d, self.out, self.device, self.gpu_name, self.log = data, Path(out), device, gpu_name, log
        self.figdir = self.out / "figures"
        self.figdir.mkdir(parents=True, exist_ok=True)

    def expdir(self, exp):
        p = self.out / exp
        p.mkdir(parents=True, exist_ok=True)
        return p


def jdump(obj, path):
    Path(path).write_text(json.dumps(_clean(obj), indent=1, default=str), encoding="utf-8")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def finding(fid, title, evidence, magnitude, uncertainty, stability, status, confounding="", redundancy="",
            inference="available at origin", interpretation="", intervention="", smallest_test="", priority="medium",
            cost="", hypothesis=""):
    """One discovery-register row. `status` in {candidate, inconclusive, rejected} must follow the pre-registered rule."""
    return {k: v for k, v in locals().items()}


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return round(time.time() - self.t0, 1)


def cond_ce(key_fit, y_fit, key_eval, y_eval, n_keys, n_cls=3, alpha=0.5, station_eval=None, n_st=None):
    """Plug-in conditional distribution P(y | key) from counts on the fit set (add-alpha smoothing), scored by
    cross-entropy (bits) on the eval set. Returns (mean CE, per-station CE sums, per-station counts) when station_eval given."""
    cnt = torch.bincount(key_fit * n_cls + y_fit, minlength=n_keys * n_cls).reshape(n_keys, n_cls).double() + alpha
    logp = torch.log2(cnt / cnt.sum(1, keepdim=True))
    ce = -logp[key_eval, y_eval]
    if station_eval is None:
        return float(ce.mean())
    s = torch.zeros(n_st, dtype=torch.float64, device=ce.device).index_add_(0, station_eval, ce)
    c = torch.zeros(n_st, dtype=torch.float64, device=ce.device).index_add_(0, station_eval, torch.ones_like(ce))
    return float(ce.mean()), to_np(s), to_np(c)


def status_pairs(d, h, period, extra=None, operational=True):
    """Origin/target status pairs (t, t+h) with both inside `period`, origin class known (>=0, operational) and target
    labelled (cls_valid, class >= 0). Returns flat (t, n) indices and classes."""
    a, b = period
    t0, t1 = a, b - h
    c0 = d.cls[t0:t1].long(); c1 = d.cls[t0 + h:t1 + h].long()
    ok = (c0 >= 0) & (c1 >= 0) & d.cv[t0 + h:t1 + h]
    if operational:
        ok &= d.op_mask()[t0:t1]
    if extra is not None:
        ok &= extra[t0:t1]
    tt, nn = torch.nonzero(ok, as_tuple=True)
    return tt + t0, nn, c0[tt, nn], c1[tt, nn]
