"""UM-C2-D: paired model comparison with temporal-block, event-cluster and spatial-cluster bootstraps.

Sufficient statistics per resampling unit u (a day, an event, a station community):
  regression : (n, sum|e|, sum e^2, sum y, sum poisson_deviance)   -> MAE, RMSE, WAPE, deviance
  status     : confusion matrix 3x3, sum log loss, sum Brier, n     -> macro-F1, log loss, Brier
Both models are resampled with the SAME unit indices (paired). Block bootstrap: units (days) grouped into consecutive
non-overlapping blocks of L days; blocks drawn with replacement (moving-block variant optional).

Decision rule (pre-registered; C0 minimum practical difference preserved):
  A better than B on a metric (lower-is-better) iff 95% CI of (A - B) < 0 AND (B - A)/B >= 1%.
  Flows: A better only if BOTH MAE and RMSE say so (co-primary agreement); disagreement = 'mixed', no claim.
  Macro-F1 (higher is better): A better iff CI of (A - B) > 0 AND (A - B)/B >= 1%.
  Reference metric 0 (or no units): relative rule undefined -> 'not evaluable'; absolute difference reported.
  A CI including 0 is 'inconclusive' and is NOT evidence of equivalence.
"""

import numpy as np

B_DEFAULT, SEED, MIN_REL = 1000, 0, 0.01


# ---------------- sufficient statistics ----------------
def reg_stats(y, p, m, unit, n_units):
    """y, p, m: arrays with the same shape; unit: int array broadcastable to them (resampling unit id per cell)."""
    m = np.asarray(m, bool)
    if not np.all(np.isfinite(np.asarray(p)[m])):
        raise ValueError("non-finite predictions inside the evaluation mask")
    u = np.broadcast_to(unit, m.shape)[m]
    e = (np.asarray(p, np.float64) - y)[m]; yy = np.asarray(y, np.float64)[m]
    mu = np.maximum(np.asarray(p, np.float64)[m], 1e-6)
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = 2 * (np.where(yy > 0, yy * np.log(yy / mu), 0.0) - (yy - mu))
    out = np.zeros((n_units, 5))
    for j, v in enumerate((np.ones_like(e), np.abs(e), e ** 2, np.abs(yy), dev)):
        out[:, j] = np.bincount(u, v, n_units)
    return out


def cls_stats(y, prob, m, unit, n_units, k=3):
    """y int (-1 invalid), prob (..., k), m bool. Returns (n_units, k*k + 3): confusion (true x pred), sum logloss, sum brier, n."""
    m = np.asarray(m, bool) & (np.asarray(y) >= 0)
    pr = np.asarray(prob, np.float64)[m]
    if not np.all(np.isfinite(pr)):
        raise ValueError("non-finite probabilities inside the evaluation mask")
    u = np.broadcast_to(unit, m.shape)[m]
    yy = np.asarray(y)[m].astype(np.int64)
    pred = pr.argmax(-1)
    out = np.zeros((n_units, k * k + 3))
    np.add.at(out, (u, yy * k + pred), 1)
    out[:, k * k] = np.bincount(u, -np.log(np.clip(pr[np.arange(len(yy)), yy], 1e-7, 1)), n_units)
    out[:, k * k + 1] = np.bincount(u, ((pr - np.eye(k)[yy]) ** 2).sum(1), n_units)
    out[:, k * k + 2] = np.bincount(u, None, n_units)
    return out


# ---------------- metrics from summed statistics ----------------
def reg_metrics(s):
    n = s[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(mae=s[..., 1] / n, rmse=np.sqrt(s[..., 2] / n), wape=np.where(s[..., 3] > 0, s[..., 1] / s[..., 3], np.nan),
                    poisson_deviance=s[..., 4] / n)


def macro_f1_from_cm(cm):
    """cm (..., k, k) true x pred; mean F1 over classes with true support (F1 = 0 when TP = 0)."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    sup = cm.sum(-1); prd = cm.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(sup > 0, 2 * tp / np.maximum(sup + prd, 1e-12), np.nan)
    return np.nanmean(f1, -1)


def cls_metrics(s, k=3):
    cm = s[..., :k * k].reshape(s.shape[:-1] + (k, k))
    n = s[..., k * k + 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(macro_f1=macro_f1_from_cm(cm), log_loss=s[..., k * k] / n, brier=s[..., k * k + 1] / n)


# ---------------- resampling ----------------
def block_indices(n_units, L, B=B_DEFAULT, seed=SEED, moving=False):
    """(B, n_units') unit indices: consecutive blocks of L units resampled with replacement."""
    rng = np.random.default_rng(seed)
    if moving:
        starts = rng.integers(0, max(n_units - L + 1, 1), (B, int(np.ceil(n_units / L))))
        idx = (starts[..., None] + np.arange(L)).reshape(B, -1)[:, :n_units]
        return np.minimum(idx, n_units - 1)
    nb = int(np.ceil(n_units / L))
    blocks = [np.arange(b * L, min((b + 1) * L, n_units)) for b in range(nb)]
    pick = rng.integers(0, nb, (B, nb))
    return [np.concatenate([blocks[j] for j in row]) for row in pick]


def _resampled_sums(s, idx):
    return np.stack([s[i].sum(0) for i in idx]) if isinstance(idx, list) else s[idx].sum(1)


def paired(sa, sb, kind, L=1, B=B_DEFAULT, seed=SEED, moving=False):
    """sa, sb: (n_units, stats) for models A and B on identical cells. kind: 'reg' or 'cls'. Returns per-metric dicts."""
    if sa.shape != sb.shape:
        raise ValueError("models must be evaluated on identical units")
    if kind == "reg" and not np.array_equal(sa[:, 0], sb[:, 0]):
        raise ValueError("models have different target coverage (counts per unit differ)")
    if kind == "cls" and not np.array_equal(sa[:, -1], sb[:, -1]):
        raise ValueError("models have different target coverage (counts per unit differ)")
    f = reg_metrics if kind == "reg" else cls_metrics
    idx = block_indices(len(sa), L, B, seed, moving)
    A, Bm = f(sa.sum(0)), f(sb.sum(0))
    ra, rb = f(_resampled_sums(sa, idx)), f(_resampled_sums(sb, idx))
    out = {}
    for k in A:
        d = ra[k] - rb[k]
        lo, hi = np.nanpercentile(d, [2.5, 97.5]) if np.isfinite(d).any() else (np.nan, np.nan)
        higher_better = k == "macro_f1"
        ref = float(Bm[k])
        diff = float(A[k] - Bm[k])
        if not np.isfinite(ref) or ref == 0:
            verdict, rel = "not evaluable", np.nan
        else:
            rel = (diff if higher_better else -diff) / abs(ref)               # > 0 means A improves on B
            if (lo > 0 if higher_better else hi < 0) and rel >= MIN_REL:
                verdict = "A better"
            elif (hi < 0 if higher_better else lo > 0) and -rel >= MIN_REL:
                verdict = "B better"
            else:
                verdict = "inconclusive"
        out[k] = dict(A=float(A[k]), B=ref, diff=diff, ci=[float(lo), float(hi)], rel_improvement=float(rel), verdict=verdict,
                      ci_width=float(hi - lo), units=int(len(sa)), block_len=L)
    if kind == "reg":
        v = (out["mae"]["verdict"], out["rmse"]["verdict"])
        out["flow_decision"] = v[0] if v[0] == v[1] else ("mixed (MAE and RMSE disagree): no claim" if "better" in v[0] + v[1] else "inconclusive")
    return out


def units_from_origins(origins, unit="day"):
    """Resampling-unit id per origin: 'day' (UTC day of origin)."""
    d = np.asarray(origins) // 96
    _, inv = np.unique(d, return_inverse=True)
    return inv, int(inv.max()) + 1


def effective_sample_size(x, max_lag=14):
    """ESS of a daily series under positive autocorrelation (Bartlett-truncated sum of ACF; initial positive sequence)."""
    x = np.asarray(x, np.float64); x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return float(n), []
    x = x - x.mean(); v = (x ** 2).mean()
    acf = [float((x[l:] * x[:n - l]).mean() / v) if v > 0 else 0.0 for l in range(1, min(max_lag, n - 2) + 1)]
    s = 0.0
    for r in acf:
        if r <= 0:
            break
        s += r
    return float(n / (1 + 2 * s)), acf
