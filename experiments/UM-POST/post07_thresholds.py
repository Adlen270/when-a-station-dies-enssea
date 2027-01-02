"""POST-07 (CPU, post-test supplementary analysis) — empty/full decision thresholds for A3 and B09 status. PREPARED, NOT RUN.

Phase 1 `tune` (official VALIDATION probabilities only; rows < 35040 are the only target rows read):
    python experiments/UM-POST/post07_thresholds.py tune --c7 <UM-FINAL/c7 dir> --cache <cache> --out <new dir>
  For each model (A3, B09) and horizon (15, 30, 60, 180 min), thresholds (tau_empty, tau_full) on the grid 0.05..0.95 (step
  0.01) maximise validation macro-F1 of the predeclared rule
      empty  if p_empty >= tau_empty and (p_full < tau_full or p_empty - tau_empty >= p_full - tau_full)
      full   if p_full  >= tau_full and not empty
      normal otherwise
  (ties: higher macro-F1, then larger tau_empty, then larger tau_full). The grid search uses a 0.01-resolution histogram of
  (p_empty, p_full); the margin comparison is resolved at bin centres during the search, and the frozen rule is then evaluated
  exactly cell by cell. Output: frozen_rule.json + frozen_rule.sha256 (never overwritten) and validation metrics.

Phase 2 `apply` (separate, explicitly approved, ONCE): official TEST probabilities, frozen rule unchanged.
    UM_POST_APPROVED_TEST=1 python experiments/UM-POST/post07_thresholds.py apply --c7 <dir> --cache <cache> \
        --rule <out>/frozen_rule.json --approve <frozen_rule sha256> --out <another new dir>
  Refuses without the environment flag, with a different rule hash, or if the output directory exists. The original C7
  metrics are only read (the argmax macro-F1 recomputed here is compared with them); nothing in UM-FINAL is modified.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.validation.compare import macro_f1_from_cm  # noqa: E402

LABEL = "post-test supplementary analysis"
H = (1, 2, 4, 12)
MODELS = ("A3", "B09")
PERIODS = {"validation": (29184, 35040), "test": (35040, 40896)}
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
NB = 100                         # histogram resolution 0.01
BLOCK_L, N_BOOT, SEED = 3, 1000, 20261224


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def status_targets(cache, period):
    """Frozen status targets (src/baselines/data.targets, task 'status') in numpy: y[o, h, n] = status_class[o + h] where
    cls_valid and o + h < period end and class >= 0; -1 elsewhere. Only rows < period end are read."""
    a, b = period
    sc = np.load(Path(cache) / "inputs/status_class.npy", mmap_mode="r")
    cv = np.load(Path(cache) / "labels/cls_valid.npy", mmap_mode="r")
    o = np.arange(a, b)
    y = np.full((len(o), len(H), sc.shape[1]), -1, np.int64)
    for hi, h in enumerate(H):
        idx = o + h
        ok = idx < b
        cls = np.asarray(sc[idx[ok]]).astype(np.int64)
        val = np.asarray(cv[idx[ok]]).astype(bool) & (cls >= 0)
        y[ok, hi] = np.where(val, cls, -1)
    return y


def decide(p, te, tf):
    """p (..., 3) probabilities (empty, normal, full) -> class codes 0/1/2 under the predeclared rule."""
    pe, pf = p[..., 0], p[..., 2]
    emp = (pe >= te) & ((pf < tf) | (pe - te >= pf - tf))
    ful = (pf >= tf) & ~emp
    return np.where(emp, 0, np.where(ful, 2, 1))


def confusion(y, c):
    m = y >= 0
    return np.bincount(3 * y[m] + c[m], minlength=9).reshape(3, 3).astype(np.float64)


def tune_one(p, y):
    """Grid search on the (p_empty, p_full) histogram per true class. Returns (tau_e, tau_f, approx_f1)."""
    m = y >= 0
    be = np.minimum((p[..., 0][m] * NB).astype(np.int64), NB - 1)
    bf = np.minimum((p[..., 2][m] * NB).astype(np.int64), NB - 1)
    hist = np.zeros((3, NB, NB))
    np.add.at(hist, (y[m], be, bf), 1)
    ce = (np.arange(NB) + 0.5) / NB
    best = (-1.0, 0.0, 0.0)
    for te in GRID:
        ke = int(round(te * NB))
        E = (np.arange(NB) >= ke)[:, None]
        for tf in GRID:
            kf = int(round(tf * NB))
            Fm = (np.arange(NB) >= kf)[None, :]
            emp = E & (~Fm | ((ce[:, None] - te) >= (ce[None, :] - tf)))
            ful = Fm & ~emp
            pred = np.where(emp, 0, np.where(ful, 2, 1))
            cm = np.stack([np.bincount(pred.ravel(), weights=hist[t].ravel(), minlength=3) for t in range(3)])
            f1 = float(macro_f1_from_cm(cm))
            if (f1, te, tf) > best:
                best = (f1, float(te), float(tf))
    return best[1], best[2], best[0]


def day_confusions(y, c, n_days):
    out = np.zeros((n_days, 3, 3))
    for d in range(n_days):
        out[d] = confusion(y[d * 96:(d + 1) * 96], c[d * 96:(d + 1) * 96])
    return out


def paired_ci(ca, cb, seed=SEED):
    """Calendar day-block bootstrap (L = 3) of the relative macro-F1 difference (A - B) / B."""
    g = np.random.default_rng(seed)
    nd = len(ca)
    nb = int(np.ceil(nd / BLOCK_L))
    blocks = [np.arange(i * BLOCK_L, min((i + 1) * BLOCK_L, nd)) for i in range(nb)]
    rel = []
    for _ in range(N_BOOT):
        idx = np.concatenate([blocks[j] for j in g.integers(0, nb, nb)])
        fa, fb = macro_f1_from_cm(ca[idx].sum(0)), macro_f1_from_cm(cb[idx].sum(0))
        rel.append((fa - fb) / abs(fb))
    lo, hi = np.quantile(rel, [0.025, 0.975])
    return float(lo), float(hi)


def load_probs(c7, phase, model):
    sub = f"validation/{model}/status" if phase == "validation" else f"test/primary/{model}/status"
    p = Path(c7) / sub / "pred.npz"
    return np.load(p)["values"].astype(np.float32), p


def evaluate(p, y, te, tf):
    a, b = decide_argmax(p), decide(p, te, tf)
    nd = len(y) // 96
    ca, cb = day_confusions(y, b, nd), day_confusions(y, a, nd)
    fa, fb = float(macro_f1_from_cm(ca.sum(0))), float(macro_f1_from_cm(cb.sum(0)))
    lo, hi = paired_ci(ca, cb)
    return dict(macro_f1_tuned=fa, macro_f1_argmax=fb, rel_tuned_vs_argmax=(fa - fb) / abs(fb), ci95=[lo, hi],
                confusion_tuned=ca.sum(0).tolist(), confusion_argmax=cb.sum(0).tolist(), days=nd)


def decide_argmax(p):
    return np.argmax(p, -1)


def tune(args):
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"STOP: {out} exists; the frozen rule is never overwritten")
    y = status_targets(args.cache, PERIODS["validation"])
    rule = dict(label=LABEL, experiment="POST-07", created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), grid=[0.05, 0.95, 0.01],
                rule="empty if p_e>=t_e and (p_f<t_f or p_e-t_e>=p_f-t_f); full if p_f>=t_f and not empty; else normal",
                period="validation [29184, 35040)", models={}, sources={})
    res = {}
    for mid in MODELS:
        p, src = load_probs(args.c7, "validation", mid)
        if p.shape[:3] != y.shape:
            raise SystemExit(f"STOP: {src} shape {p.shape} does not match validation targets {y.shape}")
        rule["sources"][mid] = dict(path=str(src), sha256=sha256(src))
        rule["models"][mid] = {}
        for hi, h in enumerate(H):
            te, tf, f1a = tune_one(p[:, hi], y[:, hi])
            ev = evaluate(p[:, hi], y[:, hi], te, tf)
            rule["models"][mid][str(h)] = dict(tau_empty=te, tau_full=tf)
            res[f"{mid}/h{h}"] = dict(ev, tau_empty=te, tau_full=tf, grid_search_f1=f1a)
    out.mkdir(parents=True)
    (out / "frozen_rule.json").write_text(json.dumps(rule, indent=1), encoding="utf-8")
    sh = sha256(out / "frozen_rule.json")
    (out / "frozen_rule.sha256").write_text(sh + "\n", encoding="utf-8")
    (out / "validation_results.json").write_text(json.dumps(dict(label=LABEL, rule_sha256=sh, results=res), indent=1), encoding="utf-8")
    print(f"frozen rule {out / 'frozen_rule.json'} sha256 {sh}")
    return sh


def apply(args):
    if os.environ.get("UM_POST_APPROVED_TEST") != "1":
        raise SystemExit("STOP: test application needs explicit approval (UM_POST_APPROVED_TEST=1 and --approve <rule sha256>)")
    rp = Path(args.rule)
    sh = sha256(rp)
    if args.approve != sh or (rp.parent / "frozen_rule.sha256").read_text().strip() != sh:
        raise SystemExit("STOP: --approve does not equal the frozen rule SHA-256")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"STOP: {out} exists; the test application is performed once")
    rule = json.loads(rp.read_text(encoding="utf-8"))
    y = status_targets(args.cache, PERIODS["test"])
    res = {}
    for mid in MODELS:
        p, src = load_probs(args.c7, "test", mid)
        if p.shape[:3] != y.shape:
            raise SystemExit(f"STOP: {src} shape {p.shape} does not match test targets {y.shape}")
        for hi, h in enumerate(H):
            r = rule["models"][mid][str(h)]
            res[f"{mid}/h{h}"] = dict(evaluate(p[:, hi], y[:, hi], r["tau_empty"], r["tau_full"]), source_sha256=sha256(src), **r)
    out.mkdir(parents=True)
    (out / "test_results.json").write_text(json.dumps(dict(label=LABEL, rule_sha256=sh, applied_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                           note="original C7 metrics unchanged; argmax recomputed for reference", results=res),
                                                      indent=1), encoding="utf-8")
    print(f"test application written to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("tune", "apply"))
    ap.add_argument("--c7", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rule")
    ap.add_argument("--approve")
    a = ap.parse_args(argv)
    return tune(a) if a.phase == "tune" else apply(a)


if __name__ == "__main__":
    main()
