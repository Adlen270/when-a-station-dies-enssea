"""Registered C2 comparisons for C4.5, with Holm and fold-consistency.

Per-day sufficient statistics are computed on the GPU (identical definitions to validation.compare.reg_stats / cls_stats; tested),
pooled over the available folds' outer-month days and passed to validation.compare.paired (block bootstrap, L = UM-C2-D block
length, B = 1000, 1% minimum, MAE and RMSE agreement for flows, macro-F1 for status). Bootstrap p-values (same block indices)
feed Holm's step-down correction within each pre-declared family. Fold consistency: sign of the point estimate in each fold.
"""

import numpy as np
import torch

from ..validation import compare as CP
from . import config as C


# ------------------------------------------------------------------ sufficient statistics (GPU)
def _t(x, dev):
    return x if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), device=dev)


def reg_stats_t(y, p, m, day, n_days):
    """y, p, m: (n, N) tensors or arrays; day: (n,) unit id per origin. -> (n_days, 5) float64 numpy: n, sum|e|, sum e^2, sum|y|, dev."""
    dev = p.device if torch.is_tensor(p) else ("cuda" if torch.cuda.is_available() else "cpu")
    p = _t(p, dev).double(); y = _t(y, dev).double(); m = _t(m, dev).bool(); day = _t(day, dev).long()
    if not bool(torch.isfinite(p[m]).all()):
        raise ValueError("non-finite predictions inside the evaluation mask")
    mf = m.double()
    z = torch.zeros((), dtype=torch.float64, device=dev)
    p = torch.where(m, p, z); y = torch.where(m, y, z)                   # masked-out NaN / Inf never reach the sums (0 * NaN = NaN)
    e = p - y
    mu = p.clamp(min=1e-6)
    dv = 2 * (torch.where(y > 0, y * torch.log(y.clamp(min=1e-12) / mu), torch.zeros_like(y)) - (y - mu))
    cols = [mf, torch.where(m, e.abs(), z), torch.where(m, e * e, z), torch.where(m, y.abs(), z), torch.where(m, dv, z)]
    out = torch.zeros(n_days, 5, dtype=torch.float64, device=dev)
    for j, c in enumerate(cols):
        out[:, j].index_add_(0, day, c.reshape(len(day), -1).sum(1))
    return out.cpu().numpy()


def reg_stats_multi(y, p, masks, day, n_days):
    """reg_stats_t for several subgroup masks from one error computation. masks: dict name -> (n, N) bool tensor."""
    p = p.double(); y = y.double(); day = day.long()
    fin = torch.isfinite(p) & torch.isfinite(y)
    z = torch.zeros((), dtype=torch.float64, device=p.device)
    p0 = torch.where(fin, p, z); y0 = torch.where(fin, y, z)            # non-finite cells are zeroed BEFORE any product
    e = p0 - y0
    mu = p0.clamp(min=1e-6)
    dv = 2 * (torch.where(y0 > 0, y0 * torch.log(y0.clamp(min=1e-12) / mu), torch.zeros_like(y0)) - (y0 - mu))
    cols = torch.stack([torch.ones_like(e), e.abs(), e * e, y0.abs(), dv], 0)               # (5, n, N), finite everywhere
    out = {}
    for k_, m in masks.items():
        mf = m.double()
        if not bool(fin[m].all()):
            raise ValueError("non-finite predictions or targets inside the evaluation mask")
        sums = (cols * mf[None]).sum(-1)                                                    # (5, n)
        o = torch.zeros(n_days, 5, dtype=torch.float64, device=p.device)
        o.index_add_(0, day, sums.T)
        out[k_] = o.cpu().numpy()
    return out


def cls_stats_t(y, prob, m, day, n_days, k=3):
    """y (n, N) int (-1 invalid), prob (n, N, k), m (n, N) -> (n_days, k*k + 3): confusion, sum logloss, sum brier, n."""
    dev = prob.device if torch.is_tensor(prob) else ("cuda" if torch.cuda.is_available() else "cpu")
    prob = _t(prob, dev).double(); y = _t(y, dev).long(); m = _t(m, dev).bool() & (y >= 0); day = _t(day, dev).long()
    if not bool(torch.isfinite(prob[m]).all()):
        raise ValueError("non-finite probabilities inside the evaluation mask")
    n, N = y.shape                                                     # only masked cells are gathered: no 0 * NaN products
    dd = day[:, None].expand(n, N)[m]
    yy = y[m]; pr = prob[m]
    pred = pr.argmax(-1)
    out = torch.zeros(n_days, k * k + 3, dtype=torch.float64, device=dev)
    out.index_put_((dd, yy * k + pred), torch.ones_like(dd, dtype=torch.float64), accumulate=True)
    out[:, k * k].index_add_(0, dd, -torch.log(pr.gather(1, yy[:, None])[:, 0].clamp(1e-7, 1)))
    out[:, k * k + 1].index_add_(0, dd, ((pr - torch.nn.functional.one_hot(yy, k).double()) ** 2).sum(1))
    out[:, k * k + 2].index_add_(0, dd, torch.ones_like(dd, dtype=torch.float64))
    return out.cpu().numpy()


# ------------------------------------------------------------------ comparisons
def holm(p, alpha=C.ALPHA):
    """Holm step-down: adjusted p-values (monotone) and pass flags."""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    adj = np.full_like(p, np.nan)
    idx = np.flatnonzero(ok)
    if len(idx):
        order = idx[np.argsort(p[idx])]
        m = len(order)
        run = 0.0
        for r, i in enumerate(order):
            run = max(run, min(1.0, (m - r) * p[i]))
            adj[i] = run
    return adj, np.where(ok, adj < alpha, False)


def _main_metrics(kind):
    return ("mae", "rmse") if kind == "reg" else ("macro_f1",)


def _rel(metrics_a, metrics_b, name):
    a, b = metrics_a[name], metrics_b[name]
    if not np.isfinite(b) or b == 0:
        return np.nan
    return (a - b) / abs(b) if name == "macro_f1" else (b - a) / abs(b)


def block_resample(s, L, B, seed, rng=None):
    """Exact fast equivalent of compare._resampled_sums(s, compare.block_indices(len(s), L, B, seed)) (non-moving blocks): the
    same generator draws the same block picks; a resample's sum is the sum of the picked blocks' totals. -> (B, stats)."""
    n = len(s)
    nb = int(np.ceil(n / L))
    pick = (rng or np.random.default_rng(seed)).integers(0, nb, (B, nb))
    bs = np.add.reduceat(s, np.arange(0, n, L), axis=0)
    return bs[pick].sum(1)


def _as_folds(s):
    return [np.asarray(x, np.float64) for x in s] if isinstance(s, (list, tuple)) else [np.asarray(s, np.float64)]


def resample_folds(folds, L, B, seed):
    """Fold-stratified non-moving block bootstrap on CALENDAR days: each fold's array keeps every calendar day of its outer month
    (zero-support days included, so blocks span real time), blocks never cross a fold boundary, and the folds are resampled
    independently from one generator in fold order. For a single fold this is exactly the C2 compare.paired resampling."""
    rng = np.random.default_rng(seed)
    return sum(block_resample(f, L, B, seed, rng) for f in folds)


def informative_blocks(folds, L, col):
    """Number of calendar blocks (per fold) that contain at least one evaluated cell."""
    return int(sum((np.add.reduceat(f[:, col], np.arange(0, len(f), L)) > 0).sum() for f in folds))


def paired(sa, sb, kind, L, B, seed):
    """compare.paired (C2 rule, non-moving day blocks) with the fold-stratified calendar resampling above. sa / sb: one
    (days, stats) array or a list of per-fold arrays (identical shapes for A and B). Equal to compare.paired for one array
    (tested). Also returns the resampled metric arrays for the bootstrap p-value."""
    fa, fb = _as_folds(sa), _as_folds(sb)
    col = 0 if kind == "reg" else -1
    for x, y in zip(fa, fb):
        if x.shape != y.shape:
            raise ValueError("models must be evaluated on identical units")
        if not np.array_equal(x[:, col], y[:, col]):
            raise ValueError("models have different target coverage (counts per unit differ)")
    f = CP.reg_metrics if kind == "reg" else CP.cls_metrics
    A, Bm = f(sum(x.sum(0) for x in fa)), f(sum(x.sum(0) for x in fb))
    ra, rb = f(resample_folds(fa, L, B, seed)), f(resample_folds(fb, L, B, seed))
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
            rel = (diff if higher_better else -diff) / abs(ref)
            if (lo > 0 if higher_better else hi < 0) and rel >= CP.MIN_REL:
                verdict = "A better"
            elif (hi < 0 if higher_better else lo > 0) and -rel >= CP.MIN_REL:
                verdict = "B better"
            else:
                verdict = "inconclusive"
        out[k] = dict(A=float(A[k]), B=ref, diff=diff, ci=[float(lo), float(hi)], rel_improvement=float(rel), verdict=verdict,
                      ci_width=float(hi - lo), units=int(sum(len(x) for x in fa)), block_len=L)
    if kind == "reg":
        v = (out["mae"]["verdict"], out["rmse"]["verdict"])
        out["flow_decision"] = v[0] if v[0] == v[1] else ("mixed (MAE and RMSE disagree): no claim" if "better" in v[0] + v[1] else "inconclusive")
    return out, ra, rb


def registered(sa_by_fold, sb_by_fold, kind, task, B=None, seed=0):
    """A vs B on identical cells. sa/sb: {fold: (n_calendar_days, stats)} covering every calendar day of the fold's outer month.
    Returns a flat dict (point estimates, CI, verdicts, bootstrap p-value of the primary metric(s), favourable folds,
    informative blocks). Fewer than MIN_INFORMATIVE_BLOCKS informative blocks -> 'inconclusive (insufficient support)'."""
    B = B or C.SETTINGS["boot"]
    col = 0 if kind == "reg" else -1
    folds = [f for f in sa_by_fold if f in sb_by_fold and np.asarray(sa_by_fold[f])[:, col].sum() > 0]
    if not folds:
        return dict(n_folds=0, verdict="not evaluable", informative_blocks=0, p_boot=np.nan)
    fa = [np.asarray(sa_by_fold[f], np.float64) for f in folds]; fb = [np.asarray(sb_by_fold[f], np.float64) for f in folds]
    L = C.BLOCK_LEN[task]
    nib = informative_blocks(fa, L, col)
    out = dict(n_folds=len(folds), folds=",".join(folds), units=int(sum(len(x) for x in fa)),
               informative_days=int(sum((x[:, col] > 0).sum() for x in fa)), informative_blocks=nib)
    r, ra, rb = paired(fa, fb, kind, L, B, seed)
    f = CP.reg_metrics if kind == "reg" else CP.cls_metrics
    ps = []
    for name in _main_metrics(kind):
        d = ra[name] - rb[name]
        ok_ = np.isfinite(d)
        good = (d[ok_] > 0) if name == "macro_f1" else (d[ok_] < 0)
        frac_bad = 1 - good.mean() if ok_.any() else np.nan
        ps.append(min(1.0, 2 * min(frac_bad, 1 - frac_bad) + 1.0 / B) if ok_.any() else np.nan)
        out[f"{name}_A"], out[f"{name}_B"] = r[name]["A"], r[name]["B"]
        out[f"{name}_rel"] = r[name]["rel_improvement"]
        out[f"{name}_diff_ci_lo"], out[f"{name}_diff_ci_hi"] = r[name]["ci"]                # CI of the raw difference A - B
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = (ra[name] - rb[name]) / np.abs(rb[name]) if name == "macro_f1" else (rb[name] - ra[name]) / np.abs(rb[name])
        lo_, hi_ = np.nanpercentile(rel, [2.5, 97.5]) if np.isfinite(rel).any() else (np.nan, np.nan)
        out[f"{name}_rel_ci_lo"], out[f"{name}_rel_ci_hi"] = float(lo_), float(hi_)          # CI of the relative gain (> 0 = A better)
        out[f"{name}_verdict"] = r[name]["verdict"]
        out[f"{name}_folds_pos"] = int(sum(_rel(f(np.asarray(sa_by_fold[x]).sum(0)), f(np.asarray(sb_by_fold[x]).sum(0)), name) > 0
                                           for x in folds))
    if kind == "reg":
        out["verdict"] = r["flow_decision"]
        out["folds_pos"] = min(out["mae_folds_pos"], out["rmse_folds_pos"])
        for name in ("wape", "poisson_deviance"):
            out[f"{name}_rel"] = r[name]["rel_improvement"]
    else:
        out["verdict"] = r["macro_f1"]["verdict"]
        out["folds_pos"] = out["macro_f1_folds_pos"]
        for name in ("brier", "log_loss"):
            out[f"{name}_rel"] = r[name]["rel_improvement"]
    out["p_boot"] = max(ps) if all(np.isfinite(ps)) else np.nan       # flows: both metrics must hold -> the larger p-value
    if nib < C.MIN_INFORMATIVE_BLOCKS:
        out["verdict"] = "inconclusive (insufficient support)"; out["p_boot"] = np.nan
    return out


def decide(rows, min_folds, family_key="family"):
    """Adds Holm-adjusted p within each family and the registered pass flag to a list of comparison dicts (in place)."""
    fams = {}
    for i, r in enumerate(rows):
        fams.setdefault(r.get(family_key, "all"), []).append(i)
    for idx in fams.values():
        adj, ok = holm([rows[i].get("p_boot", np.nan) for i in idx])
        for j, i in enumerate(idx):
            r = rows[i]
            r["p_holm"] = float(adj[j]) if np.isfinite(adj[j]) else np.nan
            r["holm_pass"] = bool(ok[j])
            r["registered_pass"] = bool(r.get("verdict") == "A better" and ok[j] and r.get("folds_pos", 0) >= min_folds)
            r["registered_worse"] = bool(r.get("verdict") == "B better")
    return rows


def day_index(origins, a):
    return (np.asarray(origins) - a) // 96


# ------------------------------------------------------------------ register entries
def finding(fid, exp, mechanism, evidence, effect, support, protocol, replication, confounders, module, control, cost, decision,
            status, evidence_class):
    assert status in C.STATUSES and evidence_class in C.EVIDENCE
    if evidence_class != "chronological_probe" and status == "supported_candidate":
        status = "requires_C5_confirmation"                        # fewer than four chronological folds or pilot/descriptive evidence
    return dict(finding_id=fid, experiment=exp, mechanism=mechanism, evidence=evidence, effect_size=effect, support=support,
                uncertainty_protocol=protocol, replication=replication, confounders=confounders, candidate_module=module,
                control=control, compute_cost=cost, decision=decision, status=status, evidence_class=evidence_class,
                confirmatory=False, note="development evidence; requires C5/C6 confirmation")


PROTO_C2 = "C2 registered: paired day-block bootstrap (L=7 flows / 3 status, B=1000), 1% minimum, MAE+RMSE agreement, Holm in family"
PROTO_EXPL = "exploratory: no registered inference"


def guard_figs(fn):
    """Figure failures never discard computed tables or findings: the traceback is written next to the figures and [] returned."""
    import functools
    import json
    import traceback

    @functools.wraps(fn)
    def w(io, *a, **k):
        try:
            return fn(io, *a, **k)
        except Exception as e:                                         # noqa: BLE001
            p = io.d / "figures" / "figure_failures.json"
            old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
            old.append(dict(function=f"{fn.__module__}.{fn.__name__}", error=repr(e)[:300], traceback=traceback.format_exc()[-2000:]))
            p.write_text(json.dumps(old, indent=1), encoding="utf-8")
            print(f"    figure generation failed in {fn.__name__}: {e!r} (tables kept)")
            return []
    return w


def mz(x, m):
    """x where m else 0 (never x * m: a masked-out NaN / Inf would turn the product into NaN)."""
    return torch.where(m.bool(), x, torch.zeros((), dtype=x.dtype, device=x.device))


def mark_partial(ctx, inv, where, err):
    """Budget stop inside an investigation: keep everything completed so far, record where it stopped (the runner labels the
    investigation partial_budget_stop and every finding PARTIAL)."""
    msg = f"budget stop at {where}: {err}"
    ctx.keep.setdefault("partial", {})[inv] = msg
    ctx.log(f"    {inv}: {msg}; completed parts kept")
