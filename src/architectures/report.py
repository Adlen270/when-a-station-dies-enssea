"""UM-C5 report: rebuilt from saved jobs only (no training). Registered paired comparisons (C2: day-block bootstrap, 7-day flow /
3-day status blocks, B = 1000, Holm across the four horizons within each candidate x comparator x task family, >= 3/4 folds,
>= 1% on MAE AND RMSE or macro-F1 with no log-loss / Brier deterioration, >= 5 informative blocks) on identical evaluation keys
(per-day counts must match; otherwise 'incompatible'). Incomplete models (fewer than 4 folds) are never compared."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..architecture_discovery.common import passes
from ..conditional import stats as ST
from ..diagnostics.report import md_table
from . import config as C

BASE_DIR_MODELS = ("B02", "B05", "B06", "B09")
PAIRS_C5 = (("A2", "A1"), ("A3", "A1"), ("A3", "A2"))


def _job_dirs(out, c3):
    for mid in list(C.PRINCIPAL) + list(C.A3_VARIANTS) + ["BLEND"]:
        for task in C.TASKS:
            for f in C.FOLDS:
                yield mid, task, f, out / "jobs" / mid / task / f"{f}_s0"
    if c3 is not None:
        for mid in BASE_DIR_MODELS:
            for task in C.TASKS:
                for f in C.FOLDS:
                    yield mid, task, f, c3 / "jobs" / mid / task / f"{f}_s0"


def collect(out, c3):
    status, metrics, stats, curves, verified = [], [], {}, [], {}
    for mid, task, f, d in _job_dirs(out, c3):
        done = d / "done.json"
        if not d.exists():
            continue
        j = json.loads(done.read_text(encoding="utf-8")) if done.exists() else None
        if mid in C.PRINCIPAL or mid in C.A3_VARIANTS:
            st = "done" if j else ("failed" if (d / "failed.json").exists() else "stopped" if (d / "stopped.json").exists() else "pending")
            status.append(dict(model=mid, task=task, fold=f, status=st, **({k: j.get(k) for k in ("seconds", "train_seconds", "eval_seconds",
                          "n_params", "best_epoch", "epochs_inner", "epochs_refit", "stop_reason", "micro_batch", "peak_reserved_gb",
                          "optimizer_updates", "amp_skipped_steps", "capacity", "epoch_cap", "patience", "cap_reached_still_improving",
                          "best_holdout_loss", "inner_seconds", "refit_seconds", "predict_seconds", "perf_hash")} if j else {}),
                          key_identity=bool((j or {}).get("key_identity", {}).get("verified", False))))
            if (d / "curves.csv").exists():
                curves.append(pd.read_csv(d / "curves.csv").assign(model=mid, task=task, fold=f))
        if j is None or not (d / "metrics.csv").exists():
            continue
        verified[(mid, task, f)] = True if mid in BASE_DIR_MODELS else bool(j.get("key_identity", {}).get("verified", False))
        metrics.append(pd.read_csv(d / "metrics.csv").assign(model=mid))
        if (d / "eval_extras.npz").exists():
            z = np.load(d / "eval_extras.npz")
            for h in C.H:
                if f"boot_full_h{h}" in z.files:
                    stats[(mid, task, f, h)] = np.asarray(z[f"boot_full_h{h}"], np.float64)
    M = pd.concat(metrics, ignore_index=True) if metrics else pd.DataFrame()
    return pd.DataFrame(status), M, stats, (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()), verified


def complete(stats, mid, task):
    return all((mid, task, f, h) in stats for f in C.FOLDS for h in C.H)


SENS_L = {"flows": (3, 14), "status": (1, 7)}                           # block-length sensitivity around the registered 7 / 3 days
PRIMARY = {"reg": ("mae", "rmse"), "cls": ("macro_f1",)}


def _rel_ci(ra, rb, name):
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = (ra[name] - rb[name]) / np.abs(rb[name]) if name == "macro_f1" else (rb[name] - ra[name]) / np.abs(rb[name])
    return tuple(float(x) for x in np.nanpercentile(rel, [2.5, 97.5])) if np.isfinite(rel).any() else (np.nan, np.nan)


def uncertainty_rows(sa, sb, kind, task, a, b, h, B, seed=0):
    """Per-fold paired bootstrap (each fold alone, registered block length) and pooled block-length sensitivity; relative gain
    (> 0 = candidate better) with 95% percentile intervals. Descriptive: the registered decision is the pooled C2 rule."""
    out = []
    Lr = ST.C.BLOCK_LEN[task]
    fam = "status" if task == "status" else "flows"
    runs = [(f"fold {f}", [sa[f]], [sb[f]], Lr) for f in C.FOLDS] + [(f"pooled L={L}", [sa[f] for f in C.FOLDS], [sb[f] for f in C.FOLDS], L)
                                                                    for L in (Lr,) + SENS_L[fam]]
    for label, fa, fb, L in runs:
        try:
            r, ra, rb = ST.paired(fa, fb, kind, L, B, seed)
        except ValueError as e:
            out.append(dict(candidate=a, comparator=b, task=task, horizon=h, scope=label, block_len=L, error=str(e)[:120])); continue
        for name in PRIMARY[kind]:
            lo, hi = _rel_ci(ra, rb, name)
            out.append(dict(candidate=a, comparator=b, task=task, horizon=h, scope=label, block_len=L, metric=name,
                            rel_gain=r[name]["rel_improvement"], rel_ci_lo=lo, rel_ci_hi=hi, verdict=r[name]["verdict"]))
    return out


def comparisons(stats, B=1000, verified=None, uncertainty=None):
    """Registered C2 comparisons. A pair is compared only if both models have all four folds and, for every fold, verified
    key identity with the C3 targets (C3 baselines are the reference); otherwise 'incomplete' / 'keys not verified'."""
    verified = verified if verified is not None else {}
    rows = []
    for task in C.TASKS:
        comps = BC_FOR(task)
        pairs = [(a, b) for a in C.PRINCIPAL for b in comps] + list(PAIRS_C5)
        for a, b in pairs:
            fam = f"{a}|{b}|{task}"
            if not (complete(stats, a, task) and complete(stats, b, task)):
                for h in C.H:
                    rows.append(dict(candidate=a, comparator=b, task=task, horizon=h, family=fam, verdict="incomplete (fewer than 4 folds)"))
                continue
            if not all(verified.get((m, task, f), False) for m in (a, b) for f in C.FOLDS):
                for h in C.H:
                    rows.append(dict(candidate=a, comparator=b, task=task, horizon=h, family=fam,
                                     verdict="keys not verified (no claim)"))
                continue
            kind = "cls" if task == "status" else "reg"
            for h in C.H:
                sa = {f: stats[(a, task, f, h)] for f in C.FOLDS}; sb = {f: stats[(b, task, f, h)] for f in C.FOLDS}
                try:
                    r = ST.registered(sa, sb, kind, task, B=B, seed=0)
                except ValueError as e:
                    r = dict(verdict="incompatible", error=str(e)[:160])
                rows.append(dict(candidate=a, comparator=b, task=task, horizon=h, family=fam, **r))
                if uncertainty is not None and r.get("verdict") != "incompatible":
                    uncertainty += uncertainty_rows(sa, sb, kind, task, a, b, h, B)
    skip = ("incompatible", "keys not verified (no claim)")
    ok = [r for r in rows if r.get("verdict") not in skip and not str(r.get("verdict", "")).startswith("incomplete")]
    ST.decide(ok, 3)
    ids = {id(r) for r in ok}
    for r in rows:
        r["accepted"] = bool(passes(dict(r), 3, 0.01)) if id(r) in ids else False                 # C2: >= 1%, >= 3/4 folds
    return pd.DataFrame(rows)


def BC_FOR(task):
    return C.BASELINES["status" if task == "status" else "flows"]


def per_fold_gain(stats, a, b, task, metric):
    """Relative gain of a over b per fold and horizon from the exact day statistics (positive = a better)."""
    from ..validation import compare as CP
    out = np.full((len(C.FOLDS), len(C.H)), np.nan)
    for i, f in enumerate(C.FOLDS):
        for k, h in enumerate(C.H):
            if (a, task, f, h) in stats and (b, task, f, h) in stats:
                col = -1 if task == "status" else 0                         # identical evaluation cells per day, else not comparable
                if not np.array_equal(stats[(a, task, f, h)][:, col], stats[(b, task, f, h)][:, col]):
                    continue
                fn = CP.cls_metrics if task == "status" else CP.reg_metrics
                ma, mb = float(fn(stats[(a, task, f, h)].sum(0))[metric]), float(fn(stats[(b, task, f, h)].sum(0))[metric])
                out[i, k] = (ma - mb) / abs(mb) if metric == "macro_f1" else (mb - ma) / abs(mb)
    return out


def figures(out, stats, J, CU):
    from ..diagnostics import common as DU
    from ..viz import style
    plt = DU.plt()
    made, fails = [], []
    fd = out / "report" / "figures"; fd.mkdir(parents=True, exist_ok=True)

    def save(fig, name, note):
        fig.text(0.0, -0.02, note, fontsize=6.5, color=style.INK2, ha="left", va="top", wrap=True)
        style.save(fig, fd / name); made.append(name)
    try:
        if len(CU) and "holdout_loss" in CU:
            fig, axs = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
            for ax, task in zip(axs, C.TASKS):
                for i, mid in enumerate(C.PRINCIPAL):
                    g = CU[(CU.model == mid) & (CU.task == task) & (CU.phase == "inner")]
                    for k, (f, gg) in enumerate(g.groupby("fold")):
                        ax.plot(gg.epoch, gg.holdout_loss, color=DU.MODEL_COLORS.get(mid, f"C{i}"), alpha=0.8, lw=1,
                                label=mid if k == 0 else None)
                ax.set_title(task, fontsize=9); ax.set_xlabel("epoch"); ax.set_ylabel("inner-holdout loss")
            axs[0].legend(fontsize=7, frameon=False)
            save(fig, "learning_curves", "Inner 14-day purged holdout loss by epoch (one line per fold); the refit uses the selected epoch count.")
        for task in C.TASKS:
            metric = "macro_f1" if task == "status" else "mae"
            ref = "B09"
            mats = {mid: per_fold_gain(stats, mid, ref, task, metric) for mid in C.PRINCIPAL}
            if all(np.isnan(m).all() for m in mats.values()):
                continue
            fig, axs = plt.subplots(1, 3, figsize=(10, 2.8), layout="constrained")
            for ax, (mid, M_) in zip(axs, mats.items()):
                im = ax.imshow(100 * M_, cmap="RdBu", vmin=-10, vmax=10, aspect="auto"); ax.grid(False)
                for (i, k), v in np.ndenumerate(100 * M_):
                    if np.isfinite(v):
                        ax.text(k, i, f"{v:+.1f}", ha="center", va="center", fontsize=7)
                ax.set_xticks(range(len(C.H))); ax.set_xticklabels([f"{15 * h} min" for h in C.H], fontsize=7)
                ax.set_yticks(range(len(C.FOLDS))); ax.set_yticklabels(C.FOLDS); ax.set_title(f"{mid} vs {ref}", fontsize=9)
            fig.colorbar(im, ax=list(axs), shrink=0.8, label=f"relative {metric} gain (%)")
            save(fig, f"gain_heatmap_{task}", f"{task}: per-fold, per-horizon relative {metric} gain over B09 (positive = better), full "
                 "eligible population, exact day statistics; colour scale fixed at +/-10%.")
        if len(J) and "seconds" in J:
            d = J[J.status == "done"].groupby(["model", "task"]).agg(gpu_s=("seconds", "sum"), params=("n_params", "first")).reset_index()
            rows = []
            for r in d.itertuples():
                g = per_fold_gain(stats, r.model, "B09", r.task, "macro_f1" if r.task == "status" else "mae")
                if np.isfinite(g).any():
                    rows.append(dict(model=r.model, task=r.task, hours=r.gpu_s / 3600, gain=100 * np.nanmean(g), params=r.params))
            P = pd.DataFrame(rows)
            if len(P):
                fig, ax = plt.subplots(figsize=(5.2, 3.6), layout="constrained")
                for task, mk in zip(C.TASKS, ("o", "s", "^")):
                    g = P[P.task == task]
                    ax.scatter(g.hours, g.gain, marker=mk, s=40, c=[DU.MODEL_COLORS.get(m, "#2a6fbb") for m in g.model], label=task)
                    for r in g.itertuples():
                        ax.annotate(r.model, (r.hours, r.gain), fontsize=7, xytext=(3, 3), textcoords="offset points")
                ax.axhline(0, color="0.5", lw=0.6); ax.set_xlabel("measured GPU hours (4 folds, inner + refit + evaluation)")
                ax.set_ylabel("mean relative gain over B09 (%)"); ax.legend(fontsize=7, frameon=False)
                save(fig, "accuracy_compute_tradeoff", "Mean over folds and horizons of the relative primary-metric gain over B09 (MAE for flows, "
                     "macro-F1 for status) against measured L4 time; point estimates only, see comparisons.csv for uncertainty.")
    except Exception as e:                                                  # noqa: BLE001  figures never discard tables
        fails.append(repr(e)[:300])
    return made, fails


def build(out, c3=None, log=print):
    out = Path(out)
    rep = out / "report"; rep.mkdir(parents=True, exist_ok=True)
    J, M_, stats, CU, verified = collect(out, c3)
    if len(J):
        J.to_csv(rep / "job_status.csv", index=False)
    if len(CU):
        CU.to_csv(rep / "learning_curves.csv", index=False)
    head = pd.DataFrame()
    if len(M_):
        full = M_[M_.population == "full"]
        head = full.groupby(["model", "task", "horizon", "metric"]).agg(value=("value", "mean"), folds=("fold", "nunique")).reset_index()
        head.to_csv(rep / "headline_full_mean_over_folds.csv", index=False)
        M_[M_.population.str.startswith("dis_")].to_csv(rep / "disruption_subgroups.csv", index=False)
        M_[(M_.task == "status") & (M_.population == "full")].to_csv(rep / "status_secondary.csv", index=False)
    rob = [pd.read_csv(p) for p in (out / "jobs").glob("*/*/*/robust_*_metrics.csv")]
    if rob:
        pd.concat(rob, ignore_index=True).to_csv(rep / "corruption_metrics.csv", index=False)
    UNC = []
    CMP = comparisons(stats, verified=verified, uncertainty=UNC) if stats else pd.DataFrame()
    if len(CMP):
        CMP.to_csv(rep / "comparisons.csv", index=False)
    UN = pd.DataFrame(UNC)
    if len(UN):
        UN.to_csv(rep / "uncertainty.csv", index=False)
    CONV = convergence(J)
    if len(CONV):
        CONV.to_csv(rep / "convergence.csv", index=False)
    figs, fails = figures(out, stats, J, CU) if stats else ([], [])
    prof = (out / "profile" / "PROFILE_REPORT.md").read_text(encoding="utf-8") if (out / "profile" / "PROFILE_REPORT.md").exists() else ""
    done = int((J.status == "done").sum()) if len(J) else 0
    keep = ["candidate", "comparator", "task", "horizon", "verdict", "mae_rel", "rmse_rel", "macro_f1_rel", "folds_pos", "p_holm", "accepted"]
    txt = ["# UM-C5 report (development folds F1-F4 only; official validation and test untouched)\n",
           f"Principal jobs completed: {done}/36. Comparisons use exact day statistics on identical evaluation keys; models with fewer "
           "than four completed folds are not compared. Single seed (0): no seed-robustness claim.\n",
           "\n## Job status\n", md_table(J) if len(J) else "_no C5 jobs yet_\n",
           "\n## Registered comparisons\n", md_table(CMP[[c for c in keep if c in CMP]]) if len(CMP) else "_none (jobs incomplete)_\n",
           "\nAcceptance: Holm across horizons within candidate x comparator x task; >= 3/4 folds favourable; flows MAE AND RMSE >= 1% "
           "with CI above 0; status macro-F1 >= 1% with no log-loss / Brier deterioration. Negative and inconclusive results are kept.\n",
           "\n## Convergence and the 4-epoch cap\n", md_table(CONV) if len(CONV) else "_no completed C5 jobs_\n",
           "\nstop_reason = epoch_cap_still_improving: the best inner-holdout epoch was the last allowed epoch (training truncated by the "
           "approved cap; the model may be under-trained and its result is a lower bound for that architecture at this budget). "
           "Learning curves: report/learning_curves.csv and figures/learning_curves. No epoch extension or selection on outer outcomes.\n",
           "\n## Paired uncertainty\n", "Registered decision: pooled C2 rule above. report/uncertainty.csv adds per-fold paired "
           "intervals (each fold alone) and pooled block-length sensitivity (flows 3/7/14 days, status 1/3/7 days) of the relative "
           "primary-metric gain (95% percentile, B = 1000); descriptive only.\n",
           sensitivity_summary(UN),
           "\n## Limitations (stated before results)\n", LIMITATIONS,
           "\n## Figures\n" + "\n".join(f"- report/figures/{f}" for f in figs) + ("\n\nFigure failures: " + "; ".join(fails) if fails else "") + "\n",
           "\n## Profiling\n", prof]
    (rep / "UM-C5_REPORT.md").write_text("\n".join(txt), encoding="utf-8")
    z = out / "UM-C5_review.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            rel = p.relative_to(out).as_posix()
            if p.is_dir() or p == z or rel.startswith(("predictions/", "targets/", "code/")) or p.suffix in (".pt", ".npy", ".zip") \
                    or p.stat().st_size > 20e6:
                continue
            zf.write(p, rel)
    log(f"report: {done}/36 principal jobs; {len(CMP)} comparison rows; {len(figs)} figures; archive {z}")
    return dict(jobs_done=done, comparisons=len(CMP), figures=figs, figure_failures=fails, review_zip=str(z))


LIMITATIONS = """- Single seed (0): no seed-variance estimate; between-architecture differences smaller than seed variation cannot be excluded.
- Reduced capacity (A1 36k, A2 36k, A3 34k parameters) and a 4-epoch cap chosen for budget, not accuracy; capacities match
  within C5 but differ from B09 in capacity and inputs. Results concern these configurations, not the architecture families.
- Development folds only (F1-F4 outer months); no official validation/test; C5 is exploratory, C6 confirms.
- Block bootstrap over days within fold months; folds are four consecutive months, so cross-season generalisation is limited.
- Community-, event- and station-level heterogeneity diagnostics of C2 are not part of this report (C3 day statistics only for the
  full population; disruption subgroups are reported as point metrics without paired intervals).
- Corruption robustness was not run (off); the implemented scenario covers only network-wide flow gaps of 1 h / 3 h before the
  origin, not all C2 scenarios, and daily anchors that fall inside the 96-bin window are not masked by it.
- The fixed B05/B09 blend and C3 baselines were not retrained; comparisons require verified identical keys, targets and masks.
"""


def convergence(J):
    if not len(J) or "status" not in J:
        return pd.DataFrame()
    d = J[J.status == "done"].copy()
    if not len(d):
        return pd.DataFrame()
    cols = [c for c in ("model", "task", "fold", "best_epoch", "epochs_inner", "epochs_refit", "epoch_cap", "stop_reason",
                        "cap_reached_still_improving", "best_holdout_loss", "seconds", "key_identity") if c in d]
    return d[cols].sort_values(["model", "task", "fold"]).reset_index(drop=True)


def sensitivity_summary(UN):
    if not len(UN) or "rel_ci_lo" not in UN:
        return "_no uncertainty rows (comparisons incomplete)_\n"
    g = UN.dropna(subset=["rel_ci_lo"])
    pooled = g[g.scope.str.startswith("pooled")]
    agree = pooled.groupby(["candidate", "comparator", "task", "horizon", "metric"]).apply(
        lambda x: (x.rel_ci_lo > 0).all() or (x.rel_ci_hi < 0).all() or ((x.rel_ci_lo <= 0) & (x.rel_ci_hi >= 0)).all(),
        include_groups=False)
    folds = g[g.scope.str.startswith("fold")]
    pos = folds.groupby(["candidate", "comparator", "task", "horizon", "metric"]).apply(lambda x: int((x.rel_ci_lo > 0).sum()),
                                                                                         include_groups=False)
    return (f"Block-length sensitivity: {int(agree.sum())}/{len(agree)} candidate x comparator x task x horizon x metric cells keep the "
            f"same interval sign across block lengths. Per-fold: median {float(pos.median()) if len(pos) else float('nan'):.1f} of 4 "
            "folds with a 95% interval above zero.\n")
