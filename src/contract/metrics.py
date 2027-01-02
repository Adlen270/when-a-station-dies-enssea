"""Pre-registered metrics (UM-C0-003). Pure functions on masked arrays plus streaming sufficient statistics.

Regression (departures, arrivals; trips per station per target):
  MAE (primary) = sum|e| / n ; RMSE = sqrt(sum e^2 / n) ; WAPE = sum|e| / sum y (NaN when sum y == 0);
  station-macro nMAE = mean_i ( MAE_i / train_mean_i ) over stations with n_i > 0 and train_mean_i >= eps (count reported);
  mean Poisson deviance (predictions clipped to >= 1e-6) as a count-aware secondary.
Classification (empty/normal/full):
  macro F1 (primary) = mean over classes with true support > 0 of 2TP/(2TP+FP+FN) (F1 = 0 when TP = 0); classes with no
  true support are excluded whatever the predictions, so every model is averaged over the same class set; the count is reported; per-class precision/recall (NaN on zero denominator);
  balanced accuracy = mean recall over classes with support > 0; multiclass log loss (p clipped to [1e-7, 1]);
  multiclass Brier = mean sum_c (p_c - 1[y=c])^2; one-vs-rest ECE (10 equal-width bins); PR-AUC (average precision) for empty and full; streaming AP uses 200-bin score histograms (approximate; exact AP at C3).
Missing labels: every metric uses only cells where the population mask is True; n == 0 gives NaN.
"""

import numpy as np

EPS_P = 1e-7
N_CAL_BINS = 10
N_PR_BINS = 200


# ---------------- regression ----------------
def mae(y, p, m):
    m = m.astype(bool); n = m.sum()
    return float(np.abs(p - y)[m].sum() / n) if n else np.nan


def rmse(y, p, m):
    m = m.astype(bool); n = m.sum()
    return float(np.sqrt(((p - y) ** 2)[m].sum() / n)) if n else np.nan


def wape(y, p, m):
    m = m.astype(bool); den = np.abs(y)[m].sum()
    return float(np.abs(p - y)[m].sum() / den) if den > 0 else np.nan


def poisson_deviance(y, p, m):
    m = m.astype(bool); n = m.sum()
    if not n:
        return np.nan
    mu = np.maximum(p[m], 1e-6); yy = y[m]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(yy > 0, yy * np.log(yy / mu), 0.0)
    return float((2 * (t - (yy - mu))).mean())


def station_macro_nmae(y, p, m, train_mean, eps=0.01, station_axis=-1):
    """y, p, m shaped (..., N). Returns (value, n_stations_used)."""
    y = np.moveaxis(y, station_axis, -1); p = np.moveaxis(p, station_axis, -1); m = np.moveaxis(m, station_axis, -1).astype(bool)
    N = y.shape[-1]
    ae = (np.abs(p - y) * m).reshape(-1, N).sum(0); n = m.reshape(-1, N).sum(0)
    ok = (n > 0) & (np.asarray(train_mean) >= eps)
    if not ok.any():
        return np.nan, 0
    return float(np.mean(ae[ok] / n[ok] / np.asarray(train_mean)[ok])), int(ok.sum())


# ---------------- classification ----------------
def confusion(y, pred, m, k=3):
    m = m.astype(bool) & (y >= 0)
    return np.bincount((y[m].astype(np.int64) * k + pred[m]), minlength=k * k).reshape(k, k)


def per_class(cm):
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        rec = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        den = 2 * tp + fp + fn
        f1 = np.where(den > 0, 2 * tp / den, np.nan)
    return prec, rec, f1, cm.sum(1)


def macro_f1(cm):
    _, _, f1, sup = per_class(cm)
    ok = sup > 0
    return (float(f1[ok].mean()) if ok.any() else np.nan), int(ok.sum())


def balanced_accuracy(cm):
    _, rec, _, sup = per_class(cm)
    ok = sup > 0
    return float(np.nanmean(rec[ok])) if ok.any() else np.nan


def log_loss(y, prob, m):
    m = m.astype(bool) & (y >= 0); n = m.sum()
    if not n:
        return np.nan
    py = np.take_along_axis(prob[m], y[m].astype(np.int64)[:, None], 1)[:, 0]
    return float(-np.log(np.clip(py, EPS_P, 1)).mean())


def brier(y, prob, m, k=3):
    m = m.astype(bool) & (y >= 0); n = m.sum()
    if not n:
        return np.nan
    oh = np.eye(k)[y[m].astype(np.int64)]
    return float(((prob[m] - oh) ** 2).sum(1).mean())


def ece_ovr(y, prob, m, cls, bins=N_CAL_BINS):
    m = m.astype(bool) & (y >= 0)
    pc = prob[m][:, cls]; yc = (y[m] == cls).astype(np.float64)
    if not len(pc):
        return np.nan
    b = np.minimum((pc * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins); sp = np.bincount(b, pc, bins); sy = np.bincount(b, yc, bins)
    ok = n > 0
    return float((np.abs(sp[ok] - sy[ok])).sum() / n.sum())


def average_precision_from_hist(pos, neg):
    """AP from score histograms (bins ascending); thresholds swept from the top bin down (step-wise PR curve)."""
    pos = np.asarray(pos, np.float64)[::-1]; neg = np.asarray(neg, np.float64)[::-1]
    tp = np.cumsum(pos); fp = np.cumsum(neg); P = pos.sum()
    if P == 0:
        return np.nan
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 1.0)
    rec = tp / P
    drec = np.diff(np.concatenate([[0.0], rec]))
    return float((prec * drec).sum())


def average_precision(y_bin, score):
    """Exact AP (step-wise, ties grouped) for tests and small samples."""
    y_bin = np.asarray(y_bin).astype(bool); s = np.asarray(score, np.float64)
    if y_bin.sum() == 0:
        return np.nan
    us = np.unique(s)[::-1]
    tp = np.array([(y_bin & (s >= u)).sum() for u in us], np.float64)
    fp = np.array([(~y_bin & (s >= u)).sum() for u in us], np.float64)
    prec = tp / (tp + fp); rec = tp / y_bin.sum()
    return float((prec * np.diff(np.concatenate([[0.0], rec]))).sum())


# ---------------- streaming accumulators ----------------
class RegressionAccumulator:
    """Sufficient statistics per group id (int array same shape as y)."""

    def __init__(self, n_groups):
        self.G = n_groups
        self.n = np.zeros(n_groups); self.sae = np.zeros(n_groups); self.sse = np.zeros(n_groups)
        self.sy = np.zeros(n_groups); self.sdev = np.zeros(n_groups)

    def add(self, y, p, m, g):
        m = m.astype(bool)
        y, p, g = y[m].astype(np.float64), p[m].astype(np.float64), g[m]
        e = p - y
        mu = np.maximum(p, 1e-6)
        with np.errstate(divide="ignore", invalid="ignore"):
            dev = 2 * (np.where(y > 0, y * np.log(y / mu), 0.0) - (y - mu))
        for arr, w in ((self.n, None), (self.sae, np.abs(e)), (self.sse, e * e), (self.sy, np.abs(y)), (self.sdev, dev)):
            arr += np.bincount(g, w, self.G)

    def result(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            return dict(n=self.n, mae=self.sae / self.n, rmse=np.sqrt(self.sse / self.n),
                        wape=np.where(self.sy > 0, self.sae / self.sy, np.nan), poisson_deviance=self.sdev / self.n)


class ClassificationAccumulator:
    def __init__(self, n_groups, k=3, light=False):
        self.G, self.k, self.light = n_groups, k, light
        self.cm = np.zeros((n_groups, k, k)); self.sll = np.zeros(n_groups); self.sbr = np.zeros(n_groups)
        self.cal = np.zeros((n_groups, k, N_CAL_BINS, 3))        # count, sum p, sum y
        self.pr = np.zeros((n_groups, k, 2, N_PR_BINS))           # positives / negatives histogram of p_c

    def add(self, y, prob, m, g):
        m = m.astype(bool) & (y >= 0)
        y, prob, g = y[m].astype(np.int64), prob[m].astype(np.float64), g[m]
        k, G = self.k, self.G
        pred = prob.argmax(1)
        self.cm += np.bincount(g * k * k + y * k + pred, minlength=G * k * k).reshape(G, k, k)
        py = np.clip(prob[np.arange(len(y)), y], EPS_P, 1)
        self.sll += np.bincount(g, -np.log(py), G)
        oh = np.eye(k)[y]
        self.sbr += np.bincount(g, ((prob - oh) ** 2).sum(1), G)
        if self.light:
            return
        for c in range(k):
            b = np.minimum((prob[:, c] * N_CAL_BINS).astype(int), N_CAL_BINS - 1)
            gi = g * N_CAL_BINS + b
            self.cal[:, c, :, 0] += np.bincount(gi, None, G * N_CAL_BINS).reshape(G, -1)
            self.cal[:, c, :, 1] += np.bincount(gi, prob[:, c], G * N_CAL_BINS).reshape(G, -1)
            self.cal[:, c, :, 2] += np.bincount(gi, oh[:, c], G * N_CAL_BINS).reshape(G, -1)
            pb = np.minimum((prob[:, c] * N_PR_BINS).astype(int), N_PR_BINS - 1)
            pos = oh[:, c] > 0
            self.pr[:, c, 0] += np.bincount(g[pos] * N_PR_BINS + pb[pos], None, G * N_PR_BINS).reshape(G, -1)
            self.pr[:, c, 1] += np.bincount(g[~pos] * N_PR_BINS + pb[~pos], None, G * N_PR_BINS).reshape(G, -1)

    def result(self):
        out = []
        for gi in range(self.G):
            cm = self.cm[gi]; n = cm.sum()
            prec, rec, f1, sup = per_class(cm)
            mf, ncls = macro_f1(cm)
            cal = self.cal[gi]
            ece = [float(np.abs(cal[c, :, 1] - cal[c, :, 2]).sum() / n) if n else np.nan for c in range(self.k)]
            ap = [average_precision_from_hist(self.pr[gi, c, 0], self.pr[gi, c, 1]) for c in range(self.k)]
            out.append(dict(n=int(n), macro_f1=mf, n_classes_in_macro=ncls, balanced_accuracy=balanced_accuracy(cm),
                            precision=prec.tolist(), recall=rec.tolist(), f1=f1.tolist(), support=sup.tolist(),
                            log_loss=self.sll[gi] / n if n else np.nan, brier=self.sbr[gi] / n if n else np.nan,
                            ece_ovr=ece, average_precision=ap, confusion=cm.astype(int).tolist()))
        return out
