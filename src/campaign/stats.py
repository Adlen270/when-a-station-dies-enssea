"""Evaluation statistics for campaign units and the G5 / C2 decision rules.

Unit evaluation (GPU, exact C2 sufficient statistics): per horizon and per subgroup, per-calendar-day statistics
(flows: n, sum|e|, sum e^2, sum|y|, Poisson deviance; status: confusion, log loss, Brier, n) and per-geographic-community
statistics. Identical cells for every model of a (fold, task) because masks come from the frozen C0 populations.

Decision (pre-registered, tasks/UM-FINAL.md):
  pooled over the four development folds with the fold-stratified calendar day-block bootstrap (L = 7 flows / 3 status,
  B = 1000; conditional.stats.paired), relative difference d = (B - A)/B for MAE/RMSE, (A - B)/B for macro-F1 (> 0 = A better).
  Within a family of m comparisons (Bonferroni): superiority CI level 1 - alpha/m, equivalence CI level 1 - 2 alpha/m.
    meaningfully_beneficial : d >= 1%, superiority CI > 0, >= 3/4 folds favourable
    meaningfully_harmful    : d <= -1%, superiority CI < 0, >= 3/4 folds unfavourable
    practically_equivalent  : equivalence CI inside (-1%, +1%)
    inconclusive            : otherwise (including < 5 informative blocks). Not rejecting superiority is never equivalence.
  Flows overall: both MAE and RMSE beneficial -> beneficial; both equivalent -> equivalent; a harmful metric with no beneficial
  metric -> harmful; otherwise inconclusive (mixed). Status: macro-F1 class; 'beneficial' is downgraded to inconclusive if log
  loss or Brier is meaningfully harmful.
Community-cluster and disruption-population intervals are reported as sensitivity analyses (no decision).
"""

import numpy as np
import torch

from ..conditional import stats as CS
from ..validation import compare as CP
from ..validation import strata as ST
from . import config as C


# ------------------------------------------------------------------ subgroups (device masks, cached per fold/task)
def subgroups(runner, fold, task, period=None, ectx=None):
    """dict name -> (n, H, N) bool tensor (each intersected with the full population), day (n,), n_days, comm (N,), K."""
    dev = runner.dd.device
    ectx = ectx or runner.eval_ctx(fold, task)
    o = np.asarray(ectx.origins)
    full = np.asarray(ectx.masks["full"], bool)
    n, Hn, N = full.shape
    sg = {}
    for p in ("full", "operational", "dis_reported_affected", "dis_reported_neighbor"):
        if p in ectx.masks:
            sg[p] = np.asarray(ectx.masks[p], bool)
    hb = np.asarray(ectx.strata["hour_block"])[:, None, :]
    sg["rush"] = full & np.isin(hb, (1, 3))
    sg["offpeak"] = full & ~np.isin(hb, (1, 3))
    aq = np.asarray(ectx.strata["activity_quintile"])[:, None, :]
    sg["activity_low"] = full & (aq == 0)
    sg["activity_high"] = full & (aq == aq.max())
    ftv = np.asarray(runner.cd.flow_time_valid)
    miss = np.array([not ftv[max(0, t - 16):t].all() for t in o])[:, None, None]
    sg["local_history_missing"] = full & miss
    cls0 = np.asarray(runner.cd.status_class[o])[:, None, :]
    sg["origin_empty_or_full"] = full & np.isin(cls0, (0, 2))
    sg["target_transition"] = full & np.asarray(ST.transitions(runner.cd, o), bool)
    out = {k: torch.as_tensor(np.ascontiguousarray(v), device=dev) for k, v in sg.items()}
    day = torch.as_tensor((o - o[0]) // 96, device=dev)
    return dict(masks=out, day=day, n_days=int((o[-1] - o[0]) // 96) + 1, comm=torch.as_tensor(runner.geo_comm, device=dev),
                K=int(runner.geo_comm.max()) + 1)


def unit_stats(pred, y, m, sg, task):
    """-> dict 'ds/<subgroup>/h<h>' -> (n_days, S) and 'comm/full/h<h>' -> (K, S) numpy float64. Fails closed on any
    non-finite prediction inside the evaluated cells, and on a mask different from the frozen full population."""
    if not torch.equal(m.bool(), sg["masks"]["full"]):
        raise ValueError("unit target mask differs from the frozen C0 full population")
    out = {}
    for hi, h in enumerate(C.H):
        if task == "status":
            for name, mk in sg["masks"].items():
                out[f"ds/{name}/h{h}"] = CS.cls_stats_t(y[:, hi], pred[:, hi], mk[:, hi], sg["day"], sg["n_days"])
            out[f"comm/full/h{h}"] = CS.cls_stats_t(y[:, hi].T, pred[:, hi].transpose(0, 1), sg["masks"]["full"][:, hi].T, sg["comm"], sg["K"])
        else:
            r = CS.reg_stats_multi(y[:, hi], pred[:, hi], {k: v[:, hi] for k, v in sg["masks"].items()}, sg["day"], sg["n_days"])
            out.update({f"ds/{k}/h{h}": v for k, v in r.items()})
            out[f"comm/full/h{h}"] = CS.reg_stats_t(y[:, hi].T, pred[:, hi].T, sg["masks"]["full"][:, hi].T, sg["comm"], sg["K"])
    return out


def pooled_h(stats, sub, horizons=None):
    """Sum of per-horizon day statistics (all-horizon pooled cells)."""
    hs = horizons or C.H
    return sum(np.asarray(stats[f"ds/{sub}/h{h}"]) for h in hs)


def metrics_of(s, task):
    f = CP.cls_metrics if task == "status" else CP.reg_metrics
    return {k: float(v) for k, v in f(np.asarray(s).sum(0)).items()}


# ------------------------------------------------------------------ comparisons
def _rel(ra, rb, name):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (ra - rb) / np.abs(rb) if name == "macro_f1" else (rb - ra) / np.abs(rb)


def _ci(x, level):
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    q = (1 - level) / 2
    lo, hi = np.quantile(x, [q, 1 - q])
    return float(lo), float(hi)


def classify(d, sup, eq, folds_pos, folds_neg, nib, min_folds=C.MIN_FOLDS_POS):
    if nib < C.MIN_INFORMATIVE_BLOCKS or not np.isfinite(d):
        return "inconclusive"
    if d >= C.MIN_REL and sup[0] > 0 and folds_pos >= min_folds:
        return "meaningfully_beneficial"
    if d <= -C.MIN_REL and sup[1] < 0 and folds_neg >= min_folds:
        return "meaningfully_harmful"
    if eq[0] > -C.EQUIV_MARGIN and eq[1] < C.EQUIV_MARGIN:
        return "practically_equivalent"
    return "inconclusive"


def overall(classes, task):
    if task == "status":
        c = classes["macro_f1"]
        if c == "meaningfully_beneficial" and any(classes.get(k) == "meaningfully_harmful" for k in ("log_loss", "brier")):
            return "inconclusive"
        return c
    a, b = classes["mae"], classes["rmse"]
    if a == b:
        return a
    if "meaningfully_harmful" in (a, b) and "meaningfully_beneficial" not in (a, b):
        return "meaningfully_harmful"
    return "inconclusive"


def compare(sa, sb, task, m_family=1, B=None, seed=None, comm_a=None, comm_b=None, event_a=None, event_b=None):
    """sa / sb: {fold: (n_days, S)} for identical cells. Returns a flat dict (per-fold and pooled point estimates, Bonferroni-level
    superiority and equivalence CIs, classes, sensitivity CIs)."""
    B = B or C.N_BOOT
    seed = C.BOOT_SEED if seed is None else seed
    kind = "cls" if task == "status" else "reg"
    folds = [f for f in sa if f in sb]
    fa = [np.asarray(sa[f], np.float64) for f in folds]; fb = [np.asarray(sb[f], np.float64) for f in folds]
    col = 0 if kind == "reg" else -1
    for x, y in zip(fa, fb):
        if x.shape != y.shape or not np.array_equal(x[:, col], y[:, col]):
            raise ValueError("comparison on different evaluation cells")
    L = C.BLOCK_LEN[task]
    nib = CS.informative_blocks(fa, L, col)
    _, ra, rb = CS.paired(fa, fb, kind, L, B, seed)
    f = CP.cls_metrics if kind == "cls" else CP.reg_metrics
    A, Bm = f(sum(x.sum(0) for x in fa)), f(sum(x.sum(0) for x in fb))
    names = ("macro_f1", "log_loss", "brier") if kind == "cls" else ("mae", "rmse", "wape", "poisson_deviance")
    a_sup, a_eq = 1 - C.ALPHA / m_family, 1 - 2 * C.ALPHA / m_family
    out = dict(folds=",".join(folds), n_folds=len(folds), informative_blocks=nib, m_family=m_family, block_len=L,
               min_folds_favourable=C.MIN_FOLDS_POS if len(folds) >= 4 else len(folds))
    classes = {}
    for nm in names:
        d = float(_rel(np.asarray(A[nm]), np.asarray(Bm[nm]), nm)) if nm != "macro_f1" else float(_rel(A[nm], Bm[nm], nm))
        if nm in ("log_loss", "brier"):
            d = float((Bm[nm] - A[nm]) / abs(Bm[nm])) if Bm[nm] else np.nan
            rs = (rb[nm] - ra[nm]) / np.abs(rb[nm])
        else:
            rs = _rel(ra[nm], rb[nm], nm)
        per = []
        for x, y, fo in zip(fa, fb, folds):
            ma, mb = f(x.sum(0)), f(y.sum(0))
            pf = (ma[nm] - mb[nm]) / abs(mb[nm]) if nm == "macro_f1" else (mb[nm] - ma[nm]) / abs(mb[nm])
            per.append(float(pf)); out[f"{nm}_rel_{fo}"] = float(pf)
        sup, eq, ci95 = _ci(rs, a_sup), _ci(rs, a_eq), _ci(rs, 0.95)
        fp, fn = sum(p > 0 for p in per), sum(p < 0 for p in per)
        cl = classify(d, sup, eq, fp, fn, nib, C.MIN_FOLDS_POS if len(folds) >= 4 else len(folds))
        classes[nm] = cl
        out.update({f"{nm}_A": float(A[nm]), f"{nm}_B": float(Bm[nm]), f"{nm}_rel": d, f"{nm}_ci95_lo": ci95[0], f"{nm}_ci95_hi": ci95[1],
                    f"{nm}_sup_lo": sup[0], f"{nm}_sup_hi": sup[1], f"{nm}_eq_lo": eq[0], f"{nm}_eq_hi": eq[1],
                    f"{nm}_folds_pos": fp, f"{nm}_folds_neg": fn, f"{nm}_class": cl})
    out["class"] = overall(classes, task)
    prim = ("macro_f1",) if kind == "cls" else ("mae", "rmse")
    if comm_a is not None and comm_b is not None:                         # community-cluster bootstrap (sensitivity)
        ca, cb = sum(np.asarray(comm_a[x]) for x in folds), sum(np.asarray(comm_b[x]) for x in folds)
        g = np.random.default_rng(seed)
        pick = g.integers(0, len(ca), (B, len(ca)))
        rca, rcb = f(ca[pick].sum(1)), f(cb[pick].sum(1))
        for nm in prim:
            lo, hi = _ci(_rel(rca[nm], rcb[nm], nm), 0.95)
            out[f"{nm}_comm_ci95_lo"], out[f"{nm}_comm_ci95_hi"] = lo, hi
    if event_a is not None and event_b is not None:                       # reported-disruption population (sensitivity)
        ea = [np.asarray(event_a[x]) for x in folds]; eb = [np.asarray(event_b[x]) for x in folds]
        if sum(x[:, col].sum() for x in ea) > 0:
            _, rea, reb = CS.paired(ea, eb, kind, L, B, seed)
            for nm in prim:
                lo, hi = _ci(_rel(rea[nm], reb[nm], nm), 0.95)
                out[f"{nm}_event_ci95_lo"], out[f"{nm}_event_ci95_hi"] = lo, hi
    return out


def registered_pass(r, task):
    """C2 registered superiority (used for C6 acceptance and C7 confirmation): beneficial with the family-corrected CI."""
    return r.get("class") == "meaningfully_beneficial"
