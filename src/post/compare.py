"""UM-POST comparisons on stored per-day sufficient statistics (eval_extras.npz 'boot_full_h<h>'), with the frozen campaign rule
(src/campaign/stats.compare: fold-stratified calendar day-block bootstrap, L = 7, B = 1000; Bonferroni within a family; classes
meaningfully_beneficial / harmful / practically_equivalent / inconclusive). Cells must be identical (checked by compare()).

Relative differences are reported as (B - A) / B for MAE / RMSE / deviance: > 0 means A is better. Pooled-horizon rows use
m = 1 within the experiment's primary family; per-horizon rows use m = 4. A comparison on fewer than four folds is labelled
'descriptive (k/4 folds; not four-fold confirmation)' whatever its class."""

from pathlib import Path

import numpy as np

from ..architectures import config as AC
from ..campaign import stats as SS
from . import config as C

H = AC.H
KEEP = ("folds", "n_folds", "informative_blocks", "m_family", "block_len", "min_folds_favourable", "class")
METRICS = ("mae", "rmse", "poisson_deviance", "wape")


def load_days(path):
    """eval_extras.npz -> {h: (n_days, S)} for the full population."""
    z = np.load(path)
    return {h: np.asarray(z[f"boot_full_h{h}"], np.float64) for h in H}


def confirmation(n_folds):
    return "four-fold" if n_folds >= 4 else f"descriptive ({n_folds}/4 folds; not four-fold confirmation)"


def compare(exp, label, a_name, b_name, sa, sb, task="departures", m_pooled=1, m_h=4, horizons=("pooled",) + tuple(H), note=""):
    """sa / sb: {fold: {h: (n_days, S)}}. Uses the folds present on both sides. Returns a list of flat rows."""
    folds = [f for f in sa if f in sb]
    rows = []
    for hz in horizons:
        base = dict(label=C.LABEL, experiment=exp, comparison=label, A=a_name, B=b_name, task=task, horizon=hz,
                    confirmation=confirmation(len(folds)), protocol_note=note)
        if not folds:
            rows.append(dict(base, **{"class": "not_evaluated (no common folds)"})); continue
        pick = (lambda d: sum(d[h] for h in H)) if hz == "pooled" else (lambda d, hz=hz: d[hz])
        try:
            r = SS.compare({f: pick(sa[f]) for f in folds}, {f: pick(sb[f]) for f in folds}, task,
                           m_family=m_pooled if hz == "pooled" else m_h)
        except ValueError as e:
            rows.append(dict(base, **{"class": f"not_evaluated ({e})"})); continue
        out = {k: r[k] for k in KEEP if k in r}
        for m in METRICS:
            for suf in ("A", "B", "rel", "ci95_lo", "ci95_hi", "sup_lo", "sup_hi", "eq_lo", "eq_hi", "folds_pos", "folds_neg", "class"):
                if f"{m}_{suf}" in r:
                    out[f"{m}_{suf}"] = r[f"{m}_{suf}"]
            for f in C.FOLDS4:
                if f"{m}_rel_{f}" in r:
                    out[f"{m}_rel_{f}"] = r[f"{m}_rel_{f}"]
        rows.append(dict(base, **out))
    return rows


def job_days(job_dir):
    p = Path(job_dir) / "eval_extras.npz"
    return load_days(p) if p.exists() else None


def by_fold(fn, folds):
    out = {}
    for f in folds:
        d = fn(f)
        if d is not None:
            out[f] = d
    return out
