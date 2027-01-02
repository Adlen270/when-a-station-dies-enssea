"""Pre-registered uncertainty and paired-comparison rules (UM-C0-003).

- Resampling unit: UTC day of the origin (96 consecutive origins = one block); 1,000 resamples; seed 0; percentile 95% CI.
  Disruption populations: additionally report the number of distinct events and an event-level bootstrap at C1/C2.
- Paired rule (model A vs B, same population, task, horizon): diff = metric_A - metric_B on the same resampled days.
  A is better when the 95% CI of diff excludes 0 AND the relative improvement is >= 1% of B's metric (minimum
  practically meaningful difference). Otherwise: no difference claimed (inconclusive, reported as such).
- Inputs come from Evaluator.save(): origin_metrics.npz -> reg_<task> [n_origins, H, P, (n, sae, sse)],
  cm_status [n_origins, H, P, 3, 3].
"""

import numpy as np

from . import metrics as M

B_DEFAULT, SEED, MIN_REL_DIFF = 1000, 0, 0.01


def _day_index(origins):
    d = np.asarray(origins) // 96
    _, inv = np.unique(d, return_inverse=True)
    return inv


def _resample(stat_by_day, B, seed):
    rng = np.random.default_rng(seed)
    nd = stat_by_day.shape[0]
    idx = rng.integers(0, nd, (B, nd))
    return stat_by_day[idx].sum(1)                                     # (B, ...) summed sufficient statistics


def day_sums(origins, arr):
    inv = _day_index(origins)
    out = np.zeros((inv.max() + 1,) + arr.shape[1:])
    np.add.at(out, inv, arr)
    return out


def bootstrap_mae(origins, reg, B=B_DEFAULT, seed=SEED):
    """reg: [n_origins, 3] (n, sae, sse) for one population/horizon. Returns (mae, lo, hi, rmse, lo, hi)."""
    s = day_sums(origins, reg); r = _resample(s, B, seed)
    tot = s.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mae_b, rmse_b = r[:, 1] / r[:, 0], np.sqrt(r[:, 2] / r[:, 0])
    q = lambda x: np.nanpercentile(x, [2.5, 97.5])
    return dict(mae=tot[1] / tot[0], mae_ci=q(mae_b).tolist(), rmse=np.sqrt(tot[2] / tot[0]), rmse_ci=q(rmse_b).tolist(),
                n=int(tot[0]), days=int(s.shape[0]))


def paired_mae(origins, reg_a, reg_b, B=B_DEFAULT, seed=SEED):
    sa, sb = day_sums(origins, reg_a), day_sums(origins, reg_b)
    ra, rb = _resample(sa, B, seed), _resample(sb, B, seed)               # same seed -> same days for both models
    ma, mb = ra[:, 1] / ra[:, 0], rb[:, 1] / rb[:, 0]
    diff = ma - mb
    A, Bm = sa.sum(0)[1] / sa.sum(0)[0], sb.sum(0)[1] / sb.sum(0)[0]
    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
    better = (hi < 0) and ((Bm - A) / Bm >= MIN_REL_DIFF)
    worse = (lo > 0) and ((A - Bm) / Bm >= MIN_REL_DIFF)
    return dict(diff=A - Bm, ci=[lo, hi], verdict="A better" if better else "B better" if worse else "inconclusive")


def bootstrap_macro_f1(origins, cm, B=B_DEFAULT, seed=SEED):
    """cm: [n_origins, 3, 3] for one population/horizon."""
    s = day_sums(origins, cm); r = _resample(s, B, seed)
    vals = np.array([M.macro_f1(c)[0] for c in r])
    return dict(macro_f1=M.macro_f1(s.sum(0))[0], ci=np.nanpercentile(vals, [2.5, 97.5]).tolist())
