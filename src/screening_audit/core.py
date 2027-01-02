"""Pooled effects over fold sets, registered C2 comparisons (C3 day statistics), screening rules and evaluation outcomes."""

import math

import numpy as np
import pandas as pd

from ..architecture_discovery import common as AC
from ..conditional import stats as ST
from ..validation import compare as CP
from . import config as C
from .inventory import LOWER


def rel_gain(cand, ctrl, metric):
    """> 0 = candidate better. Undefined (NaN) for a zero / non-finite control; the absolute effect is kept separately."""
    if not (np.isfinite(cand) and np.isfinite(ctrl)) or abs(ctrl) < 1e-12:
        return np.nan
    return (ctrl - cand) / abs(ctrl) if LOWER[metric] else (cand - ctrl) / abs(ctrl)


def abs_gain(cand, ctrl, metric):
    if not (np.isfinite(cand) and np.isfinite(ctrl)):
        return np.nan
    return ctrl - cand if LOWER[metric] else cand - ctrl


class Engine:
    def __init__(s, ev, S):
        s.ev, s.S = ev, S
        sc = ev.scores
        s.val = {(r.family, r.task, r.horizon, r.population, r.candidate, r.fold, r.metric): (r.value, r.n) for r in sc.itertuples()}
        s._reg = {}

    # ------------------------------------------------------------------ pooled scores
    def score(s, u, cand, folds, metric):
        """Pooled score of `cand` in unit u over `folds` (exact from day statistics when available; else n-weighted, flagged)."""
        st = [s.ev.stats.get((u.task, u.horizon, cand, f)) for f in folds] if u.family == "C3_baselines" else [None]
        if all(x is not None for x in st):
            tot = sum(np.asarray(x).sum(0) for x in st)
            m = (CP.cls_metrics(tot) if u.task == "status" else CP.reg_metrics(tot)).get(metric)
            if m is not None:
                return float(m), "exact"
        vals = [s.val.get((u.family, u.task, u.horizon, u.population, cand, f, metric)) for f in folds]
        if any(v is None or not np.isfinite(v[0]) for v in vals):
            return np.nan, "missing"
        w = np.array([v[1] if np.isfinite(v[1]) else 1.0 for v in vals]); x = np.array([v[0] for v in vals])
        flag = "n-weighted" if all(np.isfinite(v[1]) for v in vals) else "equal-weighted"
        if len(folds) == 1:
            return float(x[0]), "fold"
        if metric == "rmse":
            return float(np.sqrt((w * x ** 2).sum() / w.sum())), flag
        return float((w * x).sum() / w.sum()), flag + ("(approx)" if metric == "macro_f1" else "")

    def effect(s, u, folds):
        """{metric: (rel gain, abs gain, cand, ctrl, method)} for primary metrics and safeguards."""
        out = {}
        for m in [x for x in (u.primary + "," + u.safeguards).split(",") if x]:
            a, how = s.score(u, u.candidate, folds, m); b, _ = s.score(u, u.control, folds, m)
            out[m] = (rel_gain(a, b, m), abs_gain(a, b, m), a, b, how)
        return out

    def fold_ok(s, u, folds):
        return all(f in u.folds.split(",") for f in folds)

    # ------------------------------------------------------------------ registered C2 (C3 day statistics)
    def registered(s, units, folds):
        """Registered rows for a family x task x horizon group of C3 units over `folds` (Holm within the group)."""
        key = (tuple(sorted(x.unit for x in units)), tuple(folds))
        if key in s._reg:
            return s._reg[key]
        rows = []
        for u in units:
            sa = {f: s.ev.stats.get((u.task, u.horizon, u.candidate, f)) for f in folds}
            sb = {f: s.ev.stats.get((u.task, u.horizon, u.control, f)) for f in folds}
            if any(v is None for v in list(sa.values()) + list(sb.values())):
                rows.append(dict(unit=u.unit, task=u.task, verdict="not evaluable", p_boot=np.nan)); continue
            try:
                r = ST.registered(sa, sb, "cls" if u.task == "status" else "reg", u.task, B=s.S["boot"], seed=s.S["seed"])
            except ValueError as e:                                            # different coverage: incompatible keys
                rows.append(dict(unit=u.unit, task=u.task, verdict="incompatible", p_boot=np.nan, error=str(e)[:120])); continue
            rows.append(dict(unit=u.unit, task=u.task, **r))
        need = math.ceil(len(folds) / 2) if len(folds) > 2 else len(folds)
        out = {r["unit"]: r for r in ST.decide(rows, need)}
        s._reg[key] = out
        return out

    def reg_row(s, u, folds):
        if u.family != "C3_baselines":
            return None
        grp = [x for x in s.ev.units.itertuples() if x.family == u.family and x.task == u.task and x.horizon == u.horizon
               and s.fold_ok(x, folds)]
        return s.registered(grp, folds).get(u.unit)

    # ------------------------------------------------------------------ screening rule and evaluation outcome
    def promote(s, u, folds, rule):
        """True / False, or None if the rule is unavailable for this unit (no uncertainty) or the folds are missing."""
        if not s.fold_ok(u, folds):
            return None
        E = s.effect(u, folds)
        prim = [m for m in u.primary.split(",") if m]
        g = [E[m][0] for m in prim]
        if any(not np.isfinite(x) for x in g):
            return None
        safe = all((not np.isfinite(E[m][0])) or E[m][0] >= 0 for m in u.safeguards.split(",") if m)
        if rule == "registered":
            r = s.reg_row(u, folds)
            if r is not None:
                rr = dict(r); rr["task"] = u.task
                return bool(AC.passes(rr, len(folds) if len(folds) <= 2 else math.ceil(len(folds) / 2), C.MIN_REL)) if \
                    rr.get("verdict") not in ("not evaluable", "incompatible") else None
            cis = [s.ev.fold_ci.get((u.family, u.task, u.horizon, u.candidate, f)) for f in folds]
            if u.control != C.FAMILIES[u.family]["control"] or any(c is None for c in cis):
                return None
            per = [s.effect(u, [f]) for f in folds]
            return bool(all(p[prim[0]][0] >= C.MIN_REL for p in per) and all(c[0] > 0 for c in cis) and safe)
        tau = float(rule)
        return bool(all((x > 0) if tau == 0 else (x >= tau) for x in g) and safe)

    def outcome(s, u, folds):
        """favourable / unfavourable / inconclusive (+ reason) on the evaluation folds (registered criterion, C.PREREG)."""
        if not s.fold_ok(u, folds):
            return "not evaluable", "folds missing"
        E = s.effect(u, folds)
        prim = [m for m in u.primary.split(",") if m]
        g = [E[m][0] for m in prim]
        if any(not np.isfinite(x) for x in g):
            return "not evaluable", "undefined effect"
        per = [s.effect(u, [f]) for f in folds]
        pos = sum(all(np.isfinite(p[m][0]) and p[m][0] > 0 for m in prim) for p in per)
        need = math.ceil(len(folds) / 2) if len(folds) > 2 else len(folds)
        safe = all((not np.isfinite(E[m][0])) or E[m][0] >= 0 for m in u.safeguards.split(",") if m)
        r = s.reg_row(u, folds)
        if r is not None and r.get("verdict") not in ("not evaluable", "incompatible"):
            if r.get("verdict") == "B better" or any(x <= 0 for x in g):
                return "unfavourable", "registered B better or pooled gain <= 0"
            rr = dict(r); rr["task"] = u.task
            if AC.passes(rr, need, C.MIN_REL) and safe:
                return "favourable", "registered C2 pass"
            return "inconclusive", f"registered: {r.get('verdict')}"
        if any(x <= 0 for x in g):
            return "unfavourable", "pooled gain <= 0"
        if all(x >= C.MIN_REL for x in g) and pos >= need and safe:
            return "favourable", "point criterion (no pooled uncertainty)"
        return "inconclusive", "gain < 1%, too few folds positive or safeguard"


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - hw), min(1.0, c + hw))


def cluster_boot(df, stat, cluster="cluster", B=2000, seed=0):
    """Percentile CI of stat(df) resampling whole clusters (dependence among comparisons sharing family x task)."""
    cl = df[cluster].unique()
    if len(cl) < 2:
        return (np.nan, np.nan), len(cl)
    rng = np.random.default_rng(seed)
    groups = {c: df[df[cluster] == c] for c in cl}
    vals = []
    for _ in range(B):
        pick = rng.choice(cl, len(cl), replace=True)
        v = stat(pd.concat([groups[c] for c in pick]))
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return (np.nan, np.nan), len(cl)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return (float(lo), float(hi)), len(cl)


def cluster_ratio(clusters, num, den, B=2000, seed=0):
    """Vectorised cluster bootstrap of sum(num) / sum(den): whole clusters (family x task) are resampled with replacement.
    Equivalent to cluster_boot for proportions, O(B x clusters). Returns ((lo, hi), n_clusters)."""
    clusters = np.asarray(clusters)
    cl, inv = np.unique(clusters, return_inverse=True)
    if len(cl) < 2:
        return (np.nan, np.nan), len(cl)
    k = np.bincount(inv, np.asarray(num, float), len(cl)); n = np.bincount(inv, np.asarray(den, float), len(cl))
    draws = np.random.default_rng(seed).integers(0, len(cl), (B, len(cl)))
    K, N = k[draws].sum(1), n[draws].sum(1)
    r = K[N > 0] / N[N > 0]
    if not len(r):
        return (np.nan, np.nan), len(cl)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return (float(lo), float(hi)), len(cl)
