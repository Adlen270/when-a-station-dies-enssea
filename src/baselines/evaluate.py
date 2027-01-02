"""C3 evaluation on the outer fold month: registered metrics per task / horizon / population, diagnostic strata, per-station
errors, calibration / PR / confusion summaries and per-day sufficient statistics for paired block bootstraps.

Uses the C0 metric definitions (src/contract/metrics.py) and the UM-C2 sufficient statistics (src/validation/compare.py).
AP for empty/full on the main populations is EXACT (step-wise, ties grouped); strata AP is not reported.
Coverage gate: the target mask produced by the training/prediction path must equal the C0 'full' population mask.
"""

import numpy as np

from ..contract import metrics as M
from ..contract import spec
from ..contract.populations import POPULATIONS
from ..validation import compare as CP
from ..validation import strata as ST
from . import config as C

BOOT_POPS = ("full", "operational", "dis_reported_affected", "dis_reported_neighbor")
AP_POPS = ("full", "operational", "dis_reported_affected", "dis_reported_neighbor")
STRATA = ("activity_quintile", "difficulty", "hour_block", "day_type", "freshness", "condition", "closure_phase", "distance_ring")


def ap_exact(yb, s):
    yb = np.asarray(yb, bool).ravel(); s = np.asarray(s, np.float64).ravel()
    P = int(yb.sum())
    if P == 0:
        return np.nan
    o = np.argsort(-s, kind="stable")
    s, yb = s[o], yb[o]
    tp = np.cumsum(yb); fp = np.cumsum(~yb)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp, fp = tp[last].astype(np.float64), fp[last].astype(np.float64)
    prec = tp / (tp + fp); rec = tp / P
    return float((prec * np.diff(np.r_[0.0, rec])).sum())


class EvalContext:
    """Per (fold, task): origins, C0 population masks, strata codes and resampling units for the outer month."""

    def __init__(self, cd_dev, pops, fold, period, task, fold_state, geo_comm, dist_km, run_len=None):
        a, b = period
        self.fold, self.task, self.period = fold, task, period
        self.origins = np.arange(a, b)
        self.masks = pops.masks("validation", task, origins=self.origins, splits={"train": (0, a), "validation": period})
        lv = ST.origin_level(cd_dev, self.origins, dist_km)
        grp = ST.station_groups(fold_state)
        n, N = len(self.origins), cd_dev.N
        self.strata = {k: np.asarray(lv[k]) for k in ("hour_block", "day_type", "freshness", "condition", "closure_phase", "distance_ring")}
        self.strata["activity_quintile"] = np.broadcast_to(grp["activity_quintile"][None], (n, N))
        self.strata["difficulty"] = np.broadcast_to(grp["difficulty"][None], (n, N))
        self.geo_comm = geo_comm
        self.unit = (self.origins - a) // 96
        self.n_units = int(self.unit.max()) + 1
        self.train_mean = None if task == "status" else np.asarray(fold_state["flow_mean"])[:, spec.FLOW_CHANNELS.index(task)]
        self.transition = ST.transitions(cd_dev, self.origins) if task == "status" else None


def check_coverage(ctx, m, n_origins):
    full = ctx.masks["full"]
    if m.shape != full.shape or n_origins != len(ctx.origins):
        raise ValueError(f"coverage mismatch: prediction mask {m.shape} vs population {full.shape}")
    if not np.array_equal(m, full):
        raise ValueError(f"coverage mismatch: {int((m != full).sum())} target cells differ from the C0 'full' population")


def evaluate(ctx, pred, y, m, meta):
    """Returns (rows, extras). rows: long-format metric records. extras: arrays for storage (boot, station, calibration)."""
    check_coverage(ctx, m, len(pred))
    status = ctx.task == "status"
    if not np.all(np.isfinite(pred[m])):
        raise ValueError("non-finite predictions inside the evaluation population")
    rows, extras = [], {}
    base = dict(meta)
    unit = np.broadcast_to(ctx.unit[:, None, None], m.shape)
    for hi, h in enumerate(C.H):
        yh, ph = y[:, hi], pred[:, hi]
        for pop in POPULATIONS:
            mk = ctx.masks[pop][:, hi]
            r = dict(base, horizon=h, population=pop)
            if status:
                rows += _status_rows(r, yh, ph, mk, exact_ap=pop in AP_POPS)
            else:
                rows += _flow_rows(r, yh, ph, mk, ctx.train_mean)
            if pop in BOOT_POPS:
                u = unit[:, hi]
                extras[f"boot_{pop}_h{h}"] = (CP.cls_stats(yh, ph, mk, u, ctx.n_units) if status else CP.reg_stats(yh, ph, mk, u, ctx.n_units))
        if status:
            tr = ctx.transition[:, hi] & ctx.masks["full"][:, hi]
            rows += _status_rows(dict(base, horizon=h, population="transition"), yh, ph, tr, exact_ap=True)
            rows += _status_rows(dict(base, horizon=h, population="no_transition"), yh, ph, ctx.masks["full"][:, hi] & ~ctx.transition[:, hi], exact_ap=False)
        # strata (full population)
        mk = ctx.masks["full"][:, hi]
        for fam in STRATA:
            g = np.asarray(ctx.strata[fam]).astype(np.int64)
            G = int(g.max()) + 1
            if status:
                acc = M.ClassificationAccumulator(G, light=True); acc.add(yh, ph, mk, g)
                for gi, res in enumerate(acc.result()):
                    if res["n"]:
                        rows += [dict(base, horizon=h, population=f"stratum:{fam}={gi}", metric=k, value=res[k]) for k in ("n", "macro_f1", "balanced_accuracy", "log_loss", "brier")]
            else:
                acc = M.RegressionAccumulator(G); acc.add(yh, ph, mk, g)
                res = acc.result()
                for gi in range(G):
                    if res["n"][gi]:
                        rows += [dict(base, horizon=h, population=f"stratum:{fam}={gi}", metric=k, value=float(res[k][gi])) for k in ("n", "mae", "rmse", "wape", "poisson_deviance")]
        # per-station and community summaries
        st_n = mk.sum(0)
        if status:
            pred_c = ph.argmax(-1)
            hit = ((pred_c == yh) & mk).sum(0)
            ll = np.where(mk, -np.log(np.clip(np.take_along_axis(ph, np.clip(yh, 0, 2)[..., None].astype(np.int64), -1)[..., 0], M.EPS_P, 1)), 0).sum(0)
            extras[f"station_h{h}"] = np.stack([st_n, hit, ll]).astype(np.float64)       # n, correct, sum log loss
            acc = M.ClassificationAccumulator(1); acc.add(yh, ph, mk, np.zeros(yh.shape, np.int64))
            extras[f"calib_h{h}"] = acc.cal[0]; extras[f"prhist_h{h}"] = acc.pr[0]; extras[f"confusion_h{h}"] = acc.cm[0]
        else:
            ae = (np.abs(ph - yh) * mk).sum(0); se = (((ph - yh) ** 2) * mk).sum(0); sy = (yh * mk).sum(0)
            extras[f"station_h{h}"] = np.stack([st_n, ae, se, sy]).astype(np.float64)        # n, sum|e|, sum e^2, sum y
        gc_ = np.broadcast_to(ctx.geo_comm[None], mk.shape).astype(np.int64)
        K = int(ctx.geo_comm.max()) + 1
        extras[f"comm_h{h}"] = (CP.cls_stats(yh, ph, mk, gc_, K) if status else CP.reg_stats(yh, ph, mk, gc_, K))
    return rows, extras


def _flow_rows(r, y, p, m, train_mean):
    n = int(m.sum())
    out = [dict(r, metric="n", value=n)]
    if not n:
        return out
    nm, ns = M.station_macro_nmae(y, p, m, train_mean)
    for k, v in (("mae", M.mae(y, p, m)), ("rmse", M.rmse(y, p, m)), ("wape", M.wape(y, p, m)), ("station_macro_nmae", nm),
                 ("nmae_stations", ns), ("poisson_deviance", M.poisson_deviance(y, p, m)), ("mean_pred", float(p[m].mean())),
                 ("mean_true", float(y[m].mean()))):
        out.append(dict(r, metric=k, value=v))
    return out


def _status_rows(r, y, p, m, exact_ap=True):
    mm = m & (y >= 0)
    n = int(mm.sum())
    out = [dict(r, metric="n", value=n)]
    if not n:
        return out
    pred = p.argmax(-1)
    cm = M.confusion(y, pred, mm)
    prec, rec, f1, sup = M.per_class(cm)
    mf, ncls = M.macro_f1(cm)
    vals = [("macro_f1", mf), ("n_classes_in_macro", ncls), ("balanced_accuracy", M.balanced_accuracy(cm)),
            ("log_loss", M.log_loss(y, p, mm)), ("brier", M.brier(y, p, mm))]
    for c, nm in enumerate(spec.STATUS_CLASSES):
        vals += [(f"precision_{nm}", prec[c]), (f"recall_{nm}", rec[c]), (f"f1_{nm}", f1[c]), (f"support_{nm}", sup[c]),
                 (f"ece_{nm}", M.ece_ovr(y, p, mm, c))]
    if exact_ap:
        yy, pp = y[mm], p[mm]
        vals += [("ap_empty", ap_exact(yy == 0, pp[:, 0])), ("ap_full", ap_exact(yy == 2, pp[:, 2]))]
    return out + [dict(r, metric=k, value=float(v)) for k, v in vals]
