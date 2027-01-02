"""Float16 storage audit (UM-C3 review item 5). Predictions are stored in compressed float32 by default; this module measures what
float16 storage would change before it can be accepted:
  per job  : MAE, RMSE, Poisson deviance / macro-F1, log loss, Brier, argmax changes, max abs / rel value error per horizon;
  across models : residual correlations, paired block-bootstrap comparisons (point, CI, p, decision) and model rankings;
  storage  : compressed float32 vs compressed float16 bytes on the actual arrays.
Status probabilities are evaluated exactly as a float16 consumer would read them (cast back, clipped to [EPS_P, 1], renormalised).
"""

import io
import itertools

import numpy as np

from ..contract import metrics as M
from ..validation import compare as CP
from . import config as C


def roundtrip(p, task, dtype="float16"):
    q = np.asarray(p, np.float32).astype(dtype).astype(np.float32)
    if task == "status":
        q = np.clip(q, C.EPS_P, 1.0)
        q /= q.sum(-1, keepdims=True)
    return q


def metrics(y, p, m, task):
    """Primary/secondary metrics on one horizon slice (full population mask)."""
    if task == "status":
        mm = m & (y >= 0)
        cm = M.confusion(y, p.argmax(-1), mm)
        return dict(macro_f1=M.macro_f1(cm)[0], log_loss=M.log_loss(y, p, mm), brier=M.brier(y, p, mm))
    return dict(mae=M.mae(y, p, m), rmse=M.rmse(y, p, m), poisson_deviance=M.poisson_deviance(y, p, m), wape=M.wape(y, p, m))


def job_audit(pred, y, m, task, dtype="float16"):
    """Per-horizon metric deltas (float16 - float32) for one job; returns (rows, summary)."""
    rows = []
    for hi, h in enumerate(C.H):
        p32 = np.asarray(pred[:, hi], np.float32)
        p16 = roundtrip(p32, task, dtype)
        mk = np.asarray(m[:, hi], bool)
        yh = y[:, hi]
        a, b = metrics(yh, p32, mk, task), metrics(yh, p16, mk, task)
        r = dict(horizon=h)
        for k in a:
            r[f"{k}_f32"], r[f"{k}_f16"] = a[k], b[k]
            r[f"{k}_absdiff"] = abs(b[k] - a[k])
            r[f"{k}_reldiff"] = abs(b[k] - a[k]) / abs(a[k]) if a[k] else 0.0
        sel = mk if task != "status" else (mk & (yh >= 0))
        if task == "status":
            r["argmax_changed"] = int((p32.argmax(-1) != p16.argmax(-1))[sel].sum())
            r["argmax_changed_share"] = r["argmax_changed"] / max(int(sel.sum()), 1)
            d = np.abs(p16 - p32)[sel]
            r["max_abs_prob_err"] = float(d.max()) if d.size else 0.0
        else:
            d = np.abs(p16 - p32)[sel]
            rel = d / np.maximum(p32[sel], 1e-12)
            r["max_abs_rate_err"] = float(d.max()) if d.size else 0.0
            r["max_rel_rate_err"] = float(rel.max()) if rel.size else 0.0
        rows.append(r)
    keys = [k for k in rows[0] if k.endswith("_reldiff")]
    summary = dict(dtype=dtype, max_metric_reldiff=max(max(r[k] for k in keys) for r in rows),
                   worst_metric=max(((r[k], k, r["horizon"]) for r in rows for k in keys))[1:],
                   argmax_changed=sum(r.get("argmax_changed", 0) for r in rows))
    return rows, summary


def storage_bytes(pred, dtype):
    buf = io.BytesIO()
    np.savez_compressed(buf, values=np.asarray(pred, np.float32).astype(dtype))
    return buf.tell()


def _resid(y, p, task):
    if task == "status":
        return 1.0 - np.take_along_axis(p, np.clip(y, 0, 2)[..., None].astype(np.int64), -1)[..., 0]
    return y - p


def _boot(sa, sb, kind, L):
    from .report import boot_compare
    return boot_compare(sa, sb, kind, L)


def cross_audit(preds, y, m, unit, n_units, task, pairs=None, dtype="float16"):
    """preds: {model: float32 (n,H,N[,3])} on identical coverage. Returns rows for rankings, residual correlations and paired
    comparisons under float32 vs float16 storage."""
    kind = "cls" if task == "status" else "reg"
    L = C.STATUS_BLOCK_DAYS if task == "status" else C.FLOW_BLOCK_DAYS
    prim = ("macro_f1",) if task == "status" else ("mae", "rmse")
    models = list(preds)
    pairs = pairs or list(itertools.combinations(models, 2))
    rank_rows, corr_rows, cmp_rows = [], [], []
    for hi, h in enumerate(C.H):
        mk = np.asarray(m[:, hi], bool)
        if task == "status":
            mk = mk & (y[:, hi] >= 0)
        u = np.broadcast_to(unit[:, None], mk.shape)
        stats, met, res = {}, {}, {}
        for md in models:
            for dt in ("float32", dtype):
                p = np.asarray(preds[md][:, hi], np.float32) if dt == "float32" else roundtrip(preds[md][:, hi], task, dtype)
                met[(md, dt)] = metrics(y[:, hi], p, mk, task)
                stats[(md, dt)] = CP.cls_stats(y[:, hi], p, mk, u, n_units) if kind == "cls" else CP.reg_stats(y[:, hi], p, mk, u, n_units)
                res[(md, dt)] = _resid(y[:, hi], p, task)[mk].astype(np.float64)
        for k in prim:
            hb = k == "macro_f1"
            order = {dt: sorted(models, key=lambda md: -met[(md, dt)][k] if hb else met[(md, dt)][k]) for dt in ("float32", dtype)}
            rank_rows.append(dict(task=task, horizon=h, metric=k, ranking_f32=" > ".join(order["float32"]),
                                  ranking_f16=" > ".join(order[dtype]), identical=order["float32"] == order[dtype]))
        for a, b in pairs:
            c32 = float(np.corrcoef(res[(a, "float32")], res[(b, "float32")])[0, 1])
            c16 = float(np.corrcoef(res[(a, dtype)], res[(b, dtype)])[0, 1])
            corr_rows.append(dict(task=task, horizon=h, A=a, B=b, resid_corr_f32=c32, resid_corr_f16=c16, absdiff=abs(c16 - c32)))
            r32 = _boot(stats[(a, "float32")], stats[(b, "float32")], kind, L)
            r16 = _boot(stats[(a, dtype)], stats[(b, dtype)], kind, L)
            for k in prim:
                d32, lo32, hi32, p32 = r32[k][:4]
                d16, lo16, hi16, p16 = r16[k][:4]
                dec = lambda d, lo, hi: "A" if (lo > 0 or hi < 0) and ((d > 0) == (k == "macro_f1")) else ("B" if (lo > 0 or hi < 0) else "none")
                cmp_rows.append(dict(task=task, horizon=h, A=a, B=b, metric=k, diff_f32=d32, diff_f16=d16, ci_f32=f"[{lo32:.6g}, {hi32:.6g}]",
                                     ci_f16=f"[{lo16:.6g}, {hi16:.6g}]", p_f32=p32, p_f16=p16, max_ci_shift=max(abs(lo16 - lo32), abs(hi16 - hi32)),
                                     decision_f32=dec(d32, lo32, hi32), decision_f16=dec(d16, lo16, hi16),
                                     same_decision=dec(d32, lo32, hi32) == dec(d16, lo16, hi16)))
    return rank_rows, corr_rows, cmp_rows
