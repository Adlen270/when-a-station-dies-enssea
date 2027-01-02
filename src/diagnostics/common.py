"""Shared C4 utilities: paired day-block bootstrap, keyed error helpers, findings, figure/table I/O."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def day_units(origins, a):
    return (np.asarray(origins) - a) // 96


def eligible_target_indices(origins, horizons, task, full_mask, end, start=0):
    """Check target indices on CPU before any GPU gather; masked cells may cross a boundary.

    Returns original indices and a safe indexing array. Only wholly ineligible
    origin/horizon rows receive a placeholder. Any eligible out-of-range target
    is a critical contract violation, never clipped or silently removed.
    """
    from .artifacts import Critical
    o = np.asarray(origins)
    h = np.asarray(horizons)
    m = np.asarray(full_mask, dtype=bool)
    if o.ndim != 1 or h.ndim != 1 or m.ndim != 3 or m.shape[:2] != (len(o), len(h)):
        raise Critical("STOP: incompatible origin, horizon and target-mask shapes")
    if not np.issubdtype(o.dtype, np.integer) or not np.issubdtype(h.dtype, np.integer):
        raise Critical("STOP: origin and horizon indices must be integers")
    if not (0 <= start < end) or ((o < start) | (o >= end)).any():
        raise Critical(f"STOP: origin outside [{start}, {end})")
    idx = o.astype(np.int64)[:, None] + h.astype(np.int64)[None, :] - (0 if task == "status" else 1)
    valid = m.any(-1)
    if (valid & ((idx < start) | (idx >= end))).any():
        raise Critical(f"STOP: eligible {task} target outside [{start}, {end})")
    return idx, np.where(valid, idx, start)


def day_sums(err, mask, unit, n_units):
    """err, mask (n, N) or (n,) -> per-day (sum, count)."""
    e = np.where(mask, err, 0.0)
    e = e.reshape(len(unit), -1).sum(1) if e.ndim > 1 else e
    c = mask.reshape(len(unit), -1).sum(1) if mask.ndim > 1 else mask.astype(float)
    S = np.bincount(unit, e, n_units); Cn = np.bincount(unit, c, n_units)
    return S, Cn


def paired_rel_gain(sa, ca, sb, cb, B=500, seed=0):
    """Relative MAE gain of A over B: 1 - MAE_A / MAE_B, with a paired day-block bootstrap 95% CI (same resampled days)."""
    est = 1 - (sa.sum() / max(ca.sum(), 1)) / (sb.sum() / max(cb.sum(), 1))
    rng = np.random.default_rng(seed)
    k = len(sa)
    idx = rng.integers(0, k, (B, k))
    A = sa[idx].sum(1) / np.maximum(ca[idx].sum(1), 1); Bm = sb[idx].sum(1) / np.maximum(cb[idx].sum(1), 1)
    reps = 1 - A / np.where(Bm > 0, Bm, np.nan)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def finding(fid, inv, mechanism, evidence, effect, support, uncertainty, replication, confounders, module, control, cost, decision, status):
    assert status in ("supported_candidate", "rejected", "inconclusive", "requires_C5_confirmation", "descriptive")
    ec = C.evidence_class(fid)
    capped = C.cap_status(fid, status)
    if ec == "retrospective_exploratory":
        decision = f"retrospective exploratory only (alternating-week cross-fit / gating); chronological C5 test required. {decision}"
    has_ci = "bootstrap" in str(uncertainty)
    return dict(finding_id=fid, investigation=inv, mechanism=mechanism, evidence=evidence, effect_size=effect, support=support,
                uncertainty=uncertainty, replication=replication, confounders=confounders, candidate_module=module, control=control,
                compute_cost=cost, decision=decision, status=capped, status_before_cap=status, evidence_class=ec,
                uncertainty_protocol=C.UNCERTAINTY_EXPLORATORY if has_ci else "none (descriptive / deterministic)",
                confirmatory=False)


class IO:
    def __init__(s, out, inv):
        s.d = Path(out) / "investigations" / inv
        (s.d / "figures").mkdir(parents=True, exist_ok=True)
        s.inv = inv

    def table(s, name, df):
        df = pd.DataFrame(df)
        df.to_csv(s.d / f"{name}.csv", index=False)
        return df

    def json(s, name, obj):
        (s.d / f"{name}.json").write_text(json.dumps(obj, indent=1, default=_np), encoding="utf-8")

    def fig(s, fig, name, note):
        from ..viz import style
        fig.text(0.0, -0.02, note, fontsize=6.5, color=style.INK2, ha="left", va="top", wrap=True)
        style.save(fig, s.d / "figures" / name)
        return f"{s.inv}/figures/{name}"


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as p
    from ..viz import style
    style.apply()
    return p


MODEL_COLORS = {"B01": "#bdbdbd", "B02": "#8c8c8c", "B03": "#c9a227", "B04": "#a0742a", "B05": "#191919", "B06": "#7b4fd3",
                "B09": "#257de0", "B09NR": "#9dc8f7", "B13": "#00b894", "B14": "#f47230", "B15": "#d6336c"}


def hours_of(origins, slot_of):
    return slot_of[np.asarray(origins)] // 4


def flow_err(k, mid):
    """(n, H, N) signed residual prediction - truth for flows (float32)."""
    return k["preds"][mid] - k["y"].astype(np.float32)


def guard_figs(fn):
    """Figure failures never discard computed tables/findings: the error is logged and recorded in ctx.keep['figure_failures']."""
    import functools
    import traceback

    @functools.wraps(fn)
    def w(ctx, *a, **k):
        try:
            return fn(ctx, *a, **k)
        except Exception as e:                                         # noqa: BLE001
            ctx.keep.setdefault("figure_failures", []).append(dict(function=f"{fn.__module__}.{fn.__name__}", error=repr(e)[:300],
                                                                    traceback=traceback.format_exc()[-1500:]))
            ctx.log(f"    figure generation failed in {fn.__module__}.{fn.__name__}: {e!r} (tables kept)")
            return []
    return w
