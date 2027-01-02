"""UM-C3 report: consolidated tables, predeclared paired comparisons (block bootstrap, Holm, fold consistency), coverage
reconciliation, costs, failures, figures, dashboard, ChatGPT handoff and the compact UM-C3_review.zip.

Decision rule (UM-C2, frozen): A better than comparator B on a task/horizon iff, for every primary metric (flows: MAE and RMSE;
status: macro-F1), the paired 7-day (flows) / 3-day (status) block-bootstrap 95% CI of A-B excludes 0 in A's favour, the
relative gain is >= 1%, the Holm-adjusted p (4 horizons within comparison/task/metric) is < 0.05, and A beats B in >= 3/4 folds.
"""

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..validation import compare as CP
from . import config as C

PRIMARY = {"departures": ("mae", "rmse"), "arrivals": ("mae", "rmse"), "status": ("macro_f1",)}
SECONDARY = {"departures": ("wape", "poisson_deviance"), "arrivals": ("wape", "poisson_deviance"), "status": ("log_loss", "brier")}
SUBSET8 = ("B02", "B05", "B06", "B07", "B09", "B10", "B11", "B12")      # predeclared subset for 8-colour figures
NOTE = "UM-C3 · measured on F1-F4 outer months (May-Aug 2025), 1,200 stations, seed 0; official validation/test locked."


def _jobs(out):
    done, bad = [], []
    for p in sorted((Path(out) / "jobs").glob("*/*/*")):
        for nm, lst in (("done.json", done), ("failed.json", bad), ("stopped.json", bad)):
            q = p / nm
            if q.exists():
                lst.append(json.loads(q.read_text(encoding="utf-8")) | dict(_dir=str(p)))
    return done, bad


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def boot_compare(sa, sb, kind, L, B=C.N_BOOT, seed=C.BOOT_SEED):
    """Paired block bootstrap of A-B for every metric; returns dict metric -> (point diff, lo, hi, p_two_sided, A, B)."""
    if sa.shape != sb.shape or not np.array_equal(sa[:, -1 if kind == "cls" else 0], sb[:, -1 if kind == "cls" else 0]):
        raise ValueError("comparison on non-identical coverage")
    f = CP.reg_metrics if kind == "reg" else CP.cls_metrics
    idx = CP.block_indices(len(sa), L, B, seed)
    A, Bm = f(sa.sum(0)), f(sb.sum(0))
    ra, rb = f(CP._resampled_sums(sa, idx)), f(CP._resampled_sums(sb, idx))
    out = {}
    for k in A:
        d = ra[k] - rb[k]
        d = d[np.isfinite(d)]
        if not len(d):
            out[k] = (np.nan,) * 6; continue
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2 * min((1 + (d >= 0).sum()) / (1 + len(d)), (1 + (d <= 0).sum()) / (1 + len(d))))
        out[k] = (float(A[k] - Bm[k]), float(lo), float(hi), float(p), float(A[k]), float(Bm[k]))
    return out


def comparisons(out, done, folds):
    jobs = {(j["model"], j["task"], j["fold"]): j for j in done if j["seed"] == 0}
    rows = []
    for a, b in C.COMPARISONS:
        for task in C.TASKS:
            if not all((m, task, f) in jobs for m in (a, b) for f in folds):
                rows.append(dict(A=a, B=b, task=task, status="incomplete")); continue
            kind = "cls" if task == "status" else "reg"
            L = C.STATUS_BLOCK_DAYS if task == "status" else C.FLOW_BLOCK_DAYS
            ex = {m: [np.load(Path(jobs[(m, task, f)]["_dir"]) / "eval_extras.npz") for f in folds] for m in (a, b)}
            for h in C.H:
                key = f"boot_full_h{h}"
                sa = np.concatenate([e[key] for e in ex[a]]); sb = np.concatenate([e[key] for e in ex[b]])
                res = boot_compare(sa, sb, kind, L)
                f = CP.reg_metrics if kind == "reg" else CP.cls_metrics
                per_fold = {m: [f(e[key].sum(0)) for e in ex[m]] for m in (a, b)}
                for met in PRIMARY[task] + SECONDARY[task]:
                    d, lo, hi, p, va, vb = res[met]
                    hb = met == "macro_f1"
                    rel = ((d if hb else -d) / abs(vb)) if vb else np.nan
                    fd = [float(pa[met] - pb[met]) for pa, pb in zip(per_fold[a], per_fold[b])]
                    wins = sum((x > 0) if hb else (x < 0) for x in fd); losses = sum((x < 0) if hb else (x > 0) for x in fd)
                    rows.append(dict(A=a, B=b, task=task, horizon=h, metric=met, primary=met in PRIMARY[task], A_value=va, B_value=vb,
                                     diff=d, ci_lo=lo, ci_hi=hi, rel_improvement=rel, p=p, folds_A_better=wins, folds_B_better=losses,
                                     n_folds=len(folds), fold_diffs=json.dumps([round(x, 6) for x in fd]), block_days=L, units=len(sa), status="ok"))
    df = pd.DataFrame(rows)
    if not len(df) or "metric" not in df:
        return df
    ok = df.status == "ok"
    df.loc[ok, "p_holm"] = df[ok].groupby(["A", "B", "task", "metric"])["p"].transform(lambda s: pd.Series(holm(s.values), index=s.index))
    need = math.ceil(0.75 * len(folds))

    def verdict(r):
        if r.status != "ok":
            return r.status
        hb = r.metric == "macro_f1"
        fav = (r.ci_lo > 0) if hb else (r.ci_hi < 0)
        unf = (r.ci_hi < 0) if hb else (r.ci_lo > 0)
        if fav and r.rel_improvement >= C.MIN_REL and r.p_holm < C.ALPHA_FWER and r.folds_A_better >= need:
            return "A better"
        if unf and -r.rel_improvement >= C.MIN_REL and r.p_holm < C.ALPHA_FWER and r.folds_B_better >= need:
            return "B better"
        return "inconclusive"
    df.loc[ok, "metric_verdict"] = df[ok].apply(verdict, axis=1)
    dec = []
    for (a, b, task, h), g in df[ok & df.primary.astype(bool)].groupby(["A", "B", "task", "horizon"]):
        v = set(g.metric_verdict)
        d = v.pop() if len(v) == 1 else ("mixed (primary metrics disagree): no claim" if any("better" in x for x in g.metric_verdict) else "inconclusive")
        dec.append(dict(A=a, B=b, task=task, horizon=h, decision=d))
    dec = pd.DataFrame(dec)
    return df.merge(dec, on=["A", "B", "task", "horizon"], how="left")


def tables(out, folds):
    out = Path(out)
    done, bad = _jobs(out)
    T = out / "tables"; T.mkdir(exist_ok=True)
    met = pd.concat([pd.read_csv(Path(j["_dir"]) / "metrics.csv") for j in done], ignore_index=True) if done else pd.DataFrame()
    if len(met):
        met.to_csv(T / "metrics_long.csv.gz", index=False, compression="gzip")
        core = met[met.population.isin(["full", "operational", "dis_reported_affected", "dis_reported_neighbor", "transition"])]
        piv = core.pivot_table(index=["task", "population", "metric", "horizon", "model"], columns="fold", values="value", aggfunc="first")
        piv["mean_over_folds"] = piv.mean(1); piv["min_fold"] = piv[[c for c in piv.columns if str(c).startswith("F")]].min(1)
        piv["max_fold"] = piv[[c for c in piv.columns if str(c).startswith("F")]].max(1)
        piv.reset_index().to_csv(T / "summary_by_fold.csv", index=False)
        full = core[core.population == "full"]
        keep = full.metric.isin(["mae", "rmse", "wape", "station_macro_nmae", "poisson_deviance", "macro_f1", "balanced_accuracy",
                                 "ap_empty", "ap_full", "log_loss", "brier", "recall_empty", "recall_full", "precision_empty", "precision_full"])
        wide = full[keep].groupby(["task", "metric", "model", "horizon"]).value.mean().unstack("horizon")
        wide.columns = [f"h{c}" for c in wide.columns]
        wide.reset_index().to_csv(T / "headline_full_mean_over_folds.csv", index=False)
    cost = pd.DataFrame([{k: j.get(k) for k in ("model", "family", "task", "fold", "seed", "seconds", "train_seconds", "eval_seconds",
                                                  "peak_alloc_gb", "peak_reserved_gb", "n_params", "best_epoch", "epochs_inner", "epochs_refit",
                                                  "micro_batch", "effective_batch", "optimizer_updates", "origin_exposure", "fallback_share",
                                                  "n_eval_cells", "device", "utc")} | dict(rounds=json.dumps(j.get("rounds"))) for j in done])
    cost.to_csv(T / "costs_by_job.csv", index=False)
    pd.DataFrame([{k: j.get(k) for k in ("job", "state", "error", "seconds", "utc")} for j in bad]).to_csv(T / "failed_or_stopped.csv", index=False)
    cov = []
    if len(cost):
        for (f, t), g in cost.groupby(["fold", "task"]):
            cov.append(dict(fold=f, task=t, models=len(g), n_eval_cells=int(g.n_eval_cells.iloc[0]), identical=bool(g.n_eval_cells.nunique() == 1)))
    pd.DataFrame(cov).to_csv(T / "coverage_reconciliation.csv", index=False)
    cmp = comparisons(out, done, folds)
    cmp.to_csv(T / "comparisons.csv", index=False)
    return met, cost, cmp, done, bad, pd.DataFrame(cov)


# ---------------------------------------------------------------------------------------------------------------- figures
def figures(out, met, cost, done, folds):
    import matplotlib.pyplot as plt
    from ..research import figs as G
    G.setup()
    fd = Path(out) / "figures"
    made = []
    if not len(met):
        return made
    full = met[met.population == "full"]
    models = [m for m in C.ORDER if m in set(full.model)]
    hcol = G.HCOL
    # 1 headline dot plot by task/horizon (fold range as whiskers)
    panels = [("departures", "mae", "Departures MAE (trips)"), ("departures", "rmse", "Departures RMSE (trips)"),
              ("arrivals", "mae", "Arrivals MAE (trips)"), ("arrivals", "rmse", "Arrivals RMSE (trips)"),
              ("status", "macro_f1", "Status macro-F1"), ("status", "log_loss", "Status log loss")]
    fig, axs = plt.subplots(1, 6, figsize=(15, 0.32 * len(models) + 1.6), sharey=True)
    for ax, (task, mt, lab) in zip(axs, panels):
        d = full[(full.task == task) & (full.metric == mt)]
        for k, h in enumerate(C.H):
            g = d[d.horizon == h].groupby("model").value
            mu, lo, hi = g.mean(), g.min(), g.max()
            ys = [models.index(m) + (k - 1.5) * 0.16 for m in mu.index]
            ax.errorbar(mu.values, ys, xerr=[mu.values - lo.values, hi.values - mu.values], fmt="o", ms=3.5, color=hcol[h], lw=0.8,
                        label=G.HLAB[h] if ax is axs[0] else None)
        ax.set_title(lab, fontsize=8.5); ax.grid(axis="y", visible=False)
        if mt == "log_loss":
            ax.set_xscale("log")
    axs[0].set_yticks(range(len(models))); axs[0].set_yticklabels([f"{m} {C.MODELS[m]['name'][:44]}" for m in models], fontsize=6.5)
    axs[0].invert_yaxis()
    fig.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), title="Horizon (dot = mean over folds, bar = fold range)", fontsize=7)
    made.append(G.save(fig, fd, "c3_01_baselines_by_task_horizon", NOTE)); plt.close(fig)
    # 2 learning curves (neural)
    nets_ = [m for m in models if C.MODELS[m]["family"] == "neural"]
    if nets_:
        fig, axs = plt.subplots(len(C.TASKS), len(nets_), figsize=(2.3 * len(nets_), 6.2), squeeze=False)
        fc = dict(zip(("F1", "F2", "F3", "F4"), G.CAT[:4]))
        for j in done:
            if j["model"] in nets_ and (Path(j["_dir"]) / "curves.csv").exists():
                c = pd.read_csv(Path(j["_dir"]) / "curves.csv")
                ax = axs[C.TASKS.index(j["task"]), nets_.index(j["model"])]
                ci = c[c.phase == "inner"]
                ax.plot(ci.epoch, ci.holdout_loss, color=fc.get(j["fold"], "k"), marker="o", ms=2.5, label=j["fold"])
                ax.plot(ci.epoch, ci.train_loss, color=fc.get(j["fold"], "k"), ls=":", lw=1)
                ax.axvline(j.get("best_epoch", 0), color=fc.get(j["fold"], "k"), lw=0.5, alpha=0.5)
        for i, t in enumerate(C.TASKS):
            for k, m in enumerate(nets_):
                ax = axs[i, k]; ax.tick_params(labelsize=6)
                if i == 0:
                    ax.set_title(m, fontsize=8)
                if k == 0:
                    ax.set_ylabel(f"{t}\nmasked loss", fontsize=7)
                if i == len(C.TASKS) - 1:
                    ax.set_xlabel("epoch (inner phase)", fontsize=7)
        axs[0, 0].legend(fontsize=6)
        made.append(G.save(fig, fd, "c3_02_learning_curves", NOTE + " Solid: 14-day inner holdout loss; dotted: training loss; vertical: selected epoch.")); plt.close(fig)
    # 3 fold stability: relative difference to B05 per fold
    if "B05" in models:
        fig, axs = plt.subplots(3, 4, figsize=(14, 7.5), sharex=True)
        for i, (task, mt) in enumerate((("departures", "mae"), ("arrivals", "mae"), ("status", "macro_f1"))):
            d = full[(full.task == task) & (full.metric == mt)].pivot_table(index=["horizon", "fold"], columns="model", values="value")
            for k, h in enumerate(C.H):
                ax = axs[i, k]
                if h not in d.index.get_level_values(0):
                    continue
                dh = d.loc[h]
                for fi, f in enumerate(dh.index):
                    ref = dh.loc[f, "B05"]
                    rel = (dh.loc[f] - ref) / ref * (100 if mt == "macro_f1" else -100)
                    ax.scatter([models.index(m) for m in rel.index if m in models], [rel[m] for m in rel.index if m in models], s=10,
                               color=G.CAT[fi % 8], label=f if (i == 0 and k == 0) else None)
                ax.axhline(0, color="#7f7f7f", lw=0.8); ax.axhline(1, color="#7f7f7f", lw=0.5, ls="--")
                ax.set_title(f"{task} {mt}, {G.HLAB[h]}", fontsize=8)
                if k == 0:
                    ax.set_ylabel("improvement over B05 (%)", fontsize=7)
        for ax in axs[-1]:
            ax.set_xticks(range(len(models))); ax.set_xticklabels(models, rotation=90, fontsize=6)
        axs[0, 0].legend(fontsize=6)
        made.append(G.save(fig, fd, "c3_03_fold_stability_vs_B05", NOTE + " Dashed: +1% minimum meaningful improvement.")); plt.close(fig)
    # 4 station error distributions (h = 60 min)
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, task in zip(axs, C.TASKS):
        data, labs = [], []
        for m in models:
            vals = []
            for j in done:
                if j["model"] == m and j["task"] == task:
                    e = np.load(Path(j["_dir"]) / "eval_extras.npz")["station_h4"]
                    vals.append(e)
            if not vals:
                continue
            S_ = np.sum(vals, 0)
            v = (S_[1] / np.maximum(S_[0], 1)) if task == "status" else (S_[1] / np.maximum(S_[0], 1))
            data.append(v[S_[0] > 0]); labs.append(m)
        if data:
            import matplotlib
            kw = "tick_labels" if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 9) else "labels"
            ax.boxplot(data, showfliers=False, widths=0.6, **{kw: labs})
        ax.set_title(f"{task}: per-station {'accuracy' if task == 'status' else 'MAE (trips)'}, 60 min", fontsize=8.5)
        ax.tick_params(axis="x", rotation=90, labelsize=6.5)
    made.append(G.save(fig, fd, "c3_04_station_error_distribution", NOTE + " Pooled over folds; box = IQR, whiskers 1.5 IQR.")); plt.close(fig)
    # 5 confusion matrices (h = 60 min, row-normalised)
    sm = [m for m in models if m != "B01"]
    if any(j["task"] == "status" for j in done):
        nc = 4; nr = int(np.ceil(len(sm) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.5 * nr), squeeze=False)
        for k, m in enumerate(sm):
            ax = axs[k // nc, k % nc]
            cms = [np.load(Path(j["_dir"]) / "eval_extras.npz")["confusion_h4"] for j in done if j["model"] == m and j["task"] == "status"]
            if not cms:
                ax.axis("off"); continue
            cm = np.sum(cms, 0); rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(rn, cmap=G.SEQ, vmin=0, vmax=1)
            for a in range(3):
                for b in range(3):
                    ax.text(b, a, f"{rn[a, b]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if rn[a, b] > 0.6 else "#191919")
            ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(["E", "N", "F"], fontsize=6); ax.set_yticklabels(["E", "N", "F"], fontsize=6)
            ax.set_title(m, fontsize=8); ax.grid(False)
        for k in range(len(sm), nr * nc):
            axs[k // nc, k % nc].axis("off")
        made.append(G.save(fig, fd, "c3_05_status_confusion_60min", NOTE + " Rows: true class (empty/normal/full), row-normalised; argmax predictions.")); plt.close(fig)
        # 6 calibration + PR for empty / full (predeclared 8-model subset)
        fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
        for ci, cls in ((0, "empty"), (2, "full")):
            axc, axp = axs[0 if ci == 0 else 1], axs[2 if ci == 0 else 3]
            for k, m in enumerate([x for x in SUBSET8 if x in models]):
                cal = [np.load(Path(j["_dir"]) / "eval_extras.npz")["calib_h4"] for j in done if j["model"] == m and j["task"] == "status"]
                pr = [np.load(Path(j["_dir"]) / "eval_extras.npz")["prhist_h4"] for j in done if j["model"] == m and j["task"] == "status"]
                if not cal:
                    continue
                c = np.sum(cal, 0)[ci]; ok = c[:, 0] > 0
                axc.plot(c[ok, 1] / c[ok, 0], c[ok, 2] / c[ok, 0], marker="o", ms=2.5, color=G.CAT[k], label=m)
                p = np.sum(pr, 0)[ci]; pos, neg = p[0][::-1], p[1][::-1]
                tp, fp = np.cumsum(pos), np.cumsum(neg)
                if tp[-1] > 0:
                    axp.plot(tp / tp[-1], tp / np.maximum(tp + fp, 1), color=G.CAT[k], lw=1.2, label=m)
            axc.plot([0, 1], [0, 1], color="#7f7f7f", lw=0.8, ls="--")
            axc.set_title(f"Reliability: {cls}, 60 min", fontsize=8.5); axc.set_xlabel("mean predicted probability"); axc.set_ylabel("observed frequency")
            axp.set_title(f"Precision-recall: {cls}, 60 min (200-bin)", fontsize=8.5); axp.set_xlabel("recall"); axp.set_ylabel("precision")
        axs[0].legend(fontsize=6)
        made.append(G.save(fig, fd, "c3_06_status_calibration_pr", NOTE + " Pooled over folds; exact AP values are in the tables.")); plt.close(fig)
        # 9 transitions
        d = met[(met.task == "status") & (met.metric == "macro_f1") & met.population.isin(["transition", "no_transition"])]
        if len(d):
            fig, axs = plt.subplots(1, 2, figsize=(11, 0.3 * len(models) + 1.5), sharey=True)
            for ax, pop in zip(axs, ("transition", "no_transition")):
                for k, h in enumerate(C.H):
                    g = d[(d.population == pop) & (d.horizon == h)].groupby("model").value.mean()
                    ax.scatter(g.values, [models.index(m) + (k - 1.5) * 0.16 for m in g.index], s=12, color=hcol[h], label=G.HLAB[h] if pop == "transition" else None)
                ax.set_title(f"Status macro-F1, targets with {'a' if pop == 'transition' else 'no'} class change since t", fontsize=8.5)
            axs[0].set_yticks(range(len(models))); axs[0].set_yticklabels(models, fontsize=7); axs[0].invert_yaxis(); axs[0].legend(fontsize=6)
            made.append(G.save(fig, fd, "c3_09_status_transitions", NOTE + " Transition = class at t+h differs from class at t (retrospective slice).")); plt.close(fig)
    # 7 disruption and activity subgroups (h = 60 min, departures and status, 8-model subset)
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.5))
    fams = (("population", ("full", "operational", "dis_reported_affected", "dis_reported_neighbor")), ("activity_quintile", range(5)),
            ("closure_phase", range(3)), ("distance_ring", range(6)))
    for i, (task, mt) in enumerate((("departures", "mae"), ("status", "macro_f1"))):
        for k, (fam, vals) in enumerate(fams):
            ax = axs[i, k]
            for c, m in enumerate([x for x in SUBSET8 if x in models]):
                dm = met[(met.model == m) & (met.task == task) & (met.metric == mt) & (met.horizon == 4)]
                labs = [v for v in vals] if fam == "population" else [f"stratum:{fam}={v}" for v in vals]
                ys = [dm[dm.population == lb].value.mean() for lb in labs]
                ax.plot(range(len(labs)), ys, marker="o", ms=3, color=G.CAT[c], label=m, lw=1)
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([str(v).replace("dis_reported_", "rep. ") for v in vals], fontsize=6, rotation=30)
            ax.set_title(f"{task} {mt} by {fam}, 60 min", fontsize=8)
    axs[0, 0].legend(fontsize=6)
    fig.subplots_adjust(hspace=0.6)
    made.append(G.save(fig, fd, "c3_07_disruption_activity_subgroups", NOTE + " closure_phase 0 open / 1 onset / 2 ongoing; distance_ring 0 itself ... 5 >2 km or none.")); plt.close(fig)
    # 8 accuracy-cost
    if len(cost):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4))
        for ax, (task, mt) in zip(axs, (("departures", "mae"), ("status", "macro_f1"))):
            gsec = cost[cost.task == task].groupby("model").seconds.sum()
            val = full[(full.task == task) & (full.metric == mt) & (full.horizon == 4)].groupby("model").value.mean()
            for m in val.index:
                if m in gsec.index:
                    ax.scatter(gsec[m] / 3600, val[m], color="#257de0", s=18)
                    ax.annotate(m, (gsec[m] / 3600, val[m]), fontsize=6.5, xytext=(3, 2), textcoords="offset points")
            ax.set_xscale("log"); ax.set_xlabel("measured GPU-hours (all folds, seed 0, incl. evaluation)")
            ax.set_ylabel(f"{mt} (60 min, mean over folds)"); ax.set_title(f"{task}: accuracy vs measured cost", fontsize=8.5)
        made.append(G.save(fig, fd, "c3_08_accuracy_cost", NOTE)); plt.close(fig)
    return made


# ---------------------------------------------------------------------------------------------------------------- report
def dashboard(out, met, cost, cmp, done, bad, cov, figs, settings, spent):
    from .runner import jload
    L = [f"# UM-C3 baseline portfolio — dashboard ({pd.Timestamp.utcnow():%Y-%m-%d %H:%M} UTC)", "",
         f"Jobs done: {len(done)}; failed/stopped: {len(bad)}; measured GPU-hours (ledger): {spent:.2f}; settings: "
         f"max_epochs={settings.get('max_epochs')}, patience={settings.get('patience')}, seeds={settings.get('seeds')}, cap={settings.get('budget_gpu_hours')} h.", ""]
    cc = jload(Path(out) / "preflight" / "contract_checks.json")
    if cc:
        L += [f"Contract checks on the real training path: {sum(r['passed'] for r in cc['checks'])}/{len(cc['checks'])} passed.", ""]
    if len(cov):
        L += [f"Coverage: {int(cov.identical.sum())}/{len(cov)} fold-task groups have identical evaluated cells across models.", ""]
    if len(met):
        hd = pd.read_csv(Path(out) / "tables" / "headline_full_mean_over_folds.csv")
        for task, mt in (("departures", "mae"), ("departures", "rmse"), ("arrivals", "mae"), ("arrivals", "rmse"), ("status", "macro_f1"),
                         ("status", "log_loss")):
            d = hd[(hd.task == task) & (hd.metric == mt)].drop(columns=["task", "metric"]).set_index("model")
            d = d.reindex([m for m in C.ORDER if m in d.index]).round(4)
            L += [f"## {task} — {mt} (full population, mean over completed folds)", "", "| model | " + " | ".join(d.columns) + " |",
                  "|---|" + "---|" * len(d.columns)] + [f"| {m} | " + " | ".join(str(x) for x in r) + " |" for m, r in d.iterrows()] + [""]
    if len(cmp) and "decision" in cmp:
        dd = cmp[cmp.primary == True].drop_duplicates(["A", "B", "task", "horizon"])[["A", "B", "task", "horizon", "decision"]]
        piv = dd.pivot_table(index=["A", "B", "task"], columns="horizon", values="decision", aggfunc="first")
        L += ["## Predeclared paired comparisons (decision per horizon; UM-C2 rule incl. Holm and >= 3/4 folds)", "",
              "| A | B | task | " + " | ".join(f"h{c}" for c in piv.columns) + " |", "|---|---|---|" + "---|" * len(piv.columns)]
        L += [f"| {a} | {b} | {t} | " + " | ".join(str(x) for x in r) + " |" for (a, b, t), r in piv.iterrows()] + [""]
    if bad:
        L += ["## Failed / stopped jobs (preserved)", ""] + [f"- {j['job']}: {j.get('state')} — {str(j.get('error'))[:160]}" for j in bad] + [""]
    L += ["## Figures", ""] + [f"- figures/{f}.png" for f in figs]
    (Path(out) / "dashboard.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def archive(out, extra_files=()):
    out = Path(out)
    z = out / "UM-C3_review.zip"
    skip_ext = (".pt", ".ubj", ".tmp")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if not p.is_file() or p == z or p.suffix in skip_ext or p.name.startswith("UM-C3_review"):
                continue
            rel = p.relative_to(out)
            if rel.parts[0] in ("predictions", "targets") and p.suffix == ".npz":
                continue                                               # large OOF archive stays on Drive (MANIFEST.csv has SHA-256)
            if "ckpt" in rel.parts or "boosters" in rel.parts and p.suffix != ".json":
                continue
            zf.write(p, ("UM-C3/" + rel.as_posix()))
        for f in extra_files:
            zf.write(f, "UM-C3/" + Path(f).name)
    return z


def run(out, settings, spent, folds):
    met, cost, cmp, done, bad, cov = tables(out, folds)
    diagnostics(out, done, folds)
    try:
        q = quant_full_audit(out, done, folds, settings.get("quant_audit_dtype", "float16"))
        (Path(out) / "tables" / "quant_full_summary.json").write_text(json.dumps(q, indent=1), encoding="utf-8")
    except Exception as e:                                             # audit failure is reported, never blocks the archive
        (Path(out) / "logs" / "quant_audit_error.txt").write_text(repr(e), encoding="utf-8")
    try:
        figs = figures(out, met, cost, done, folds)
        cf = convergence_figure(out, done)
        figs += [cf] if cf else []
    except Exception as e:                                             # figures never block the archive
        figs = []
        (Path(out) / "logs" / "figure_error.txt").write_text(repr(e), encoding="utf-8")
    dashboard(out, met, cost, cmp, done, bad, cov, figs, settings, spent)
    return dict(done=len(done), bad=len(bad), figures=figs)


def handoff(out, settings, spent):
    """Auto-generated scientific handoff for independent review (numbers copied from the saved tables only)."""
    from .runner import jload
    out = Path(out); T = out / "tables"
    done, bad = _jobs(out)
    rd = lambda n: pd.read_csv(T / n) if (T / n).exists() and (T / n).stat().st_size > 2 else pd.DataFrame()
    cost, cmp, cov = rd("costs_by_job.csv"), rd("comparisons.csv"), rd("coverage_reconciliation.csv")
    cc = jload(out / "preflight" / "contract_checks.json", {})
    pil = jload(out / "pilot" / "pilot.json", {})
    sessions = sorted((out / "config").glob("session_*.json"))
    last = json.loads(sessions[-1].read_text(encoding="utf-8")) if sessions else {}
    n_sel = len([1 for m in (C.ORDER if settings.get("models") == "all" else settings.get("models")) for _ in settings.get("tasks", C.TASKS)
                 for _ in settings.get("folds", ()) for _ in settings.get("seeds", (0,))])
    L = ["# UM-C3 baseline portfolio — handoff for independent review", "",
         f"Generated {pd.Timestamp.utcnow():%Y-%m-%d %H:%M} UTC from the saved tables in MyDrive/UM-C3 (no hand-entered numbers).", "",
         "## Scope and status",
         f"- Selected jobs: {n_sel}; completed: {len(done)}; failed/stopped (preserved): {len(bad)}. Measured GPU-hours in ledger: {spent:.2f}.",
         f"- Settings: {json.dumps({k: settings.get(k) for k in ('models', 'tasks', 'folds', 'seeds', 'max_epochs', 'patience', 'budget_gpu_hours', 'gate', 'oof_dtype')})}.",
         "- Folds UM-C2 F1-F4 (outer months May-Aug 2025); official validation (Sep-Oct) and test (Nov-Dec) rows never loaded (device data stops at step 29184).",
         "- One seed (0) screening only; nothing is promoted or selected here. Promotion (3 seeds) requires review and Amine's approval.", "",
         "## Provenance",
         f"- code hash {last.get('code_hash')}, data hash {last.get('data_hash')}, split manifest {last.get('split_hash')}, package SHA-256 {last.get('package_sha256')}.",
         f"- GPU {last.get('gpu')}; cache verification: {json.dumps(last.get('cache_verification', {}).get('manifest_mismatches'))} manifest mismatches.", "",
         "## Contract checks on the actual training path (fail closed)"]
    L += [f"- [{'ok' if r['passed'] else 'FAIL'}] {r['check']}" for r in cc.get("checks", [])] + [""]
    if len(cov):
        L += ["## Coverage reconciliation", f"- {int(cov.identical.sum())}/{len(cov)} fold-task groups: every model evaluated on identical cells (each job also asserts its mask equals the C0 'full' population).", ""]
    if pil:
        L += ["## Pilot (real loss, F4, 1,200 stations)", f"- Full epoch B09/departures: {json.dumps(pil.get('epoch', {}))[:600]}",
              f"- XGBoost: {json.dumps(pil.get('xgb', {}))[:600]}", f"- GLM: {json.dumps(pil.get('glm', {}))[:400]}", ""]
    if len(cost):
        g = cost.groupby("model").agg(jobs=("seconds", "size"), gpu_hours=("seconds", lambda x: x.sum() / 3600), peak_reserved_gb=("peak_reserved_gb", "max"),
                                      params=("n_params", "max"), median_best_epoch=("best_epoch", "median"))
        L += ["## Measured cost per model (seed 0)", "", "| model | jobs | GPU-h | peak reserved GB | params | median selected epoch |", "|---|---|---|---|---|---|"]
        L += [f"| {m} | {int(r.jobs)} | {r.gpu_hours:.3f} | {r.peak_reserved_gb if pd.notna(r.peak_reserved_gb) else ''} | {'' if pd.isna(r.params) else int(r.params)} | {'' if pd.isna(r.median_best_epoch) else r.median_best_epoch} |"
              for m, r in g.reindex([m for m in C.ORDER if m in g.index]).iterrows()] + [""]
    hd = rd("headline_full_mean_over_folds.csv")
    if len(hd):
        for task, mt in (("departures", "mae"), ("departures", "rmse"), ("arrivals", "mae"), ("arrivals", "rmse"), ("status", "macro_f1"),
                         ("status", "ap_empty"), ("status", "ap_full"), ("status", "log_loss")):
            d = hd[(hd.task == task) & (hd.metric == mt)].set_index("model").drop(columns=["task", "metric"])
            d = d.reindex([m for m in C.ORDER if m in d.index]).round(4)
            if len(d):
                L += [f"### {task} {mt} (full population, mean over completed folds)", "", "| model | " + " | ".join(d.columns) + " |", "|---|" + "---|" * len(d.columns)]
                L += [f"| {m} | " + " | ".join(str(x) for x in r) + " |" for m, r in d.iterrows()] + [""]
    if len(cmp) and "decision" in cmp:
        dd = cmp[(cmp.status == "ok") & (cmp.primary == True)].drop_duplicates(["A", "B", "task", "horizon"])
        cnt = dd.decision.value_counts().to_dict()
        L += ["## Predeclared comparisons (UM-C2 rule)", f"- Decisions over (comparison, task, horizon): {json.dumps(cnt)}. Full detail: tables/comparisons.csv.",
              "- 'inconclusive' is not evidence of equivalence; 'mixed' means MAE and RMSE disagree (no claim).", ""]
        win = dd[dd.decision == "A better"]
        if len(win):
            L += ["| A | B | task | horizon | primary metrics: rel. improvement |", "|---|---|---|---|---|"]
            for _, r in win.iterrows():
                sub = cmp[(cmp.A == r.A) & (cmp.B == r.B) & (cmp.task == r.task) & (cmp.horizon == r.horizon) & (cmp.primary == True)]
                L.append(f"| {r.A} | {r.B} | {r.task} | {int(r.horizon)} | " + ", ".join(f"{q.metric} {100 * q.rel_improvement:.2f}%" for _, q in sub.iterrows()) + " |")
            L.append("")
    conv, samp, bb = rd("convergence.csv"), rd("effective_samples.csv"), rd("bootstrap_blocks.csv")
    if len(conv):
        L += ["## Convergence (screening budget: max_epochs / patience; no automatic extension)",
              f"- Stop reasons: {json.dumps(conv.groupby(['family', 'stop_reason']).size().rename('n').reset_index().to_dict('records'))}.",
              f"- Jobs/horizons that reached the cap while still improving: {int(conv.cap_reached_still_improving.fillna(False).astype(bool).sum())} "
              "(listed in tables/convergence.csv; figure c3_10). These are budget-limited, not converged.", ""]
    if len(samp):
        mm = samp[samp.rows_match_cells == False] if "rows_match_cells" in samp else samp.iloc[:0]
        L += ["## Effective sample counts", f"- {len(samp)} (model, task, fold, horizon) rows in tables/effective_samples.csv; evaluation cells identical across models: "
              f"{bool(samp.eval_identical_across_models.all())}; tabular row counts matching target-cell counts: {len(samp) - len(mm)} rows checked, {len(mm)} mismatches.", ""]
    qs = jload(T / "quant_full_summary.json", {})
    nw = rd("numerical_warnings.csv")
    L += ["## Numerics and storage", f"- Numerical warnings: {len(nw)} (tables/numerical_warnings.csv). NaN/Inf/invalid predictions inside the evaluation population fail the job.",
          f"- Float16 audit on completed jobs (predictions stored in compressed float32): {json.dumps(qs)}; per job: tables/quant_audit_jobs.csv.", ""]
    if len(bb):
        L += ["## Bootstrap blocks (limitation)", _md(bb), "",
              "- Pooled CIs rest on ~18 seven-day flow blocks and ~41 three-day status blocks; single-fold CIs (4-5 flow blocks) are not interpretable and are not used. "
              "Non-overlapping blocks ignore dependence across block borders and across stations is handled only by resampling whole days. "
              "The synthetic i.i.d. rehearsal showed no false positives in one realisation; it is not evidence of error-rate control.", ""]
    L += ["## Failed, stopped and negative results (preserved)"] + ([f"- {j['job']}: {j.get('state')} — {str(j.get('error'))[:200]}" for j in bad] or ["- none"]) + [
        "- Negative/inconclusive comparisons are listed in tables/comparisons.csv alongside positive ones.", "",
        "## Known limitations (declared before results)",
        "- Development folds share the station universe selected on Nov-Aug data and were explored in C1; not independent confirmation.",
        "- Neural epochs are capped (max_epochs) with patience-2 early stopping on a 14-day holdout; hyperparameters fixed a priori, no tuning.",
        "- B06/B07 use causal seasonal anchors (1 day, 1-4 weeks) rather than fitted target encodings; B11's native one-week window differs from the 24 h window of B08-B10/B12 (documented representation difference).",
        "- Strata AP is not reported (only exact AP on main populations). Retrospective confirmed-outage strata are sensitivity only.",
        "- OOF predictions are stored in compressed float32; float16 storage is only audited (not adopted).",
        "- B11's seven-day window confounds window length with patching (approved as a competitive baseline; factorial test reserved for C5).", "",
        "## Files",
        "- Compact archive: MyDrive/UM-C3/UM-C3_review.zip (code, configs, tables, figures, logs, job metadata, manifests).",
        "- Full OOF predictions: MyDrive/UM-C3/predictions/<model>/<fold>_<task>_s<seed>.npz + targets/<fold>_<task>.npz; SHA-256 in predictions/MANIFEST.csv; loader src/baselines/store.py:load_oof.",
        "- Checkpoints: MyDrive/UM-C3/jobs/<model>/<task>/<fold>_s<seed>/ (final_model.pt, ckpt/, boosters/, glm_model.pt).", "",
        "## Questions for the reviewer",
        "- Do the coverage reconciliation and contract checks support accepting the completed IDs as valid references?",
        "- Which comparator(s) should C4 residual analysis treat as the strongest reference per task/horizon, given the decision table?",
        "- Any configuration that failed or hit the budget cap: rerun, revise or record as infeasible?"]
    (out / "C3_HANDOFF.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------------------------- review diagnostics
def bootstrap_blocks(folds_def, folds):
    """Effective number of temporal blocks in the paired bootstrap (non-overlapping day blocks resampled with replacement)."""
    rows = []
    days = {f: int(math.ceil((folds_def[f]["validation"][1] - folds_def[f]["validation"][0]) / 96)) for f in folds}
    for task in C.TASKS:
        L = C.STATUS_BLOCK_DAYS if task == "status" else C.FLOW_BLOCK_DAYS
        for scope, n in [(f, days[f]) for f in folds] + [("pooled " + "+".join(folds), sum(days.values()))]:
            nb = int(math.ceil(n / L))
            rows.append(dict(task=task, scope=scope, days=n, block_days=L, n_blocks=nb, last_block_days=n - (nb - 1) * L,
                             distinct_resamples_bound=f"{nb}^{nb}", note="CIs pooled over folds; per-fold estimates only for the >=3/4 rule"
                             if scope.startswith("pooled") else ""))
    return pd.DataFrame(rows)


def diagnostics(out, done, folds):
    from ..validation import folds as FF
    out = Path(out); T = out / "tables"
    conv, samp, numw, qj, prm = [], [], [], [], []
    for j in done:
        base = dict(model=j["model"], family=j.get("family"), task=j["task"], fold=j["fold"], seed=j["seed"])
        if j.get("family") == "neural":
            conv.append(dict(base, best_epoch=j.get("best_epoch"), epochs_inner=j.get("epochs_inner"), epochs_refit=j.get("epochs_refit"),
                             epoch_cap=j.get("epoch_cap"), patience=j.get("patience"), stop_reason=j.get("stop_reason"),
                             cap_reached_still_improving=j.get("cap_reached_still_improving"), best_holdout_loss=j.get("best_holdout_loss"),
                             last_epoch_rel_holdout_gain=j.get("last_epoch_rel_holdout_gain"), amp_skipped_steps=j.get("amp_skipped_steps"),
                             clipped_steps=j.get("clipped_steps"), optimizer_updates=j.get("optimizer_updates")))
            prm.append(dict(model=j["model"], task=j["task"], trainable_params=j.get("n_params")))
        elif j.get("family") == "xgb":
            for h, r in (j.get("rounds") or {}).items():
                conv.append(dict(base, horizon=int(h), best_rounds=r, max_rounds=j.get("max_rounds"),
                                 stop_reason="rounds_cap_still_improving" if (j.get("rounds_cap_reached") or {}).get(h) else "early_stop_25_rounds",
                                 cap_reached_still_improving=(j.get("rounds_cap_reached") or {}).get(h)))
        elif j.get("family") == "glm":
            for r in j.get("glm", []):
                conv.append(dict(base, horizon=r["h"], iterations=r["iterations"], max_iter=r.get("max_iter"),
                                 stop_reason="converged" if r.get("converged") else "iteration_cap", cap_reached_still_improving=not r.get("converged", True)))
        sm = j.get("samples") or {}
        for hi, h in enumerate(C.H):
            r = dict(base, horizon=h, **{f"{w}_cells": (sm.get(w) or {}).get(f"h{h}") for w in ("inner", "holdout", "refit", "eval")})
            if j.get("family") == "glm":
                g = [x for x in j.get("glm", []) if x["h"] == h]
                r["model_rows"] = g[0]["n_train_rows"] if g else None
                r["rows_match_cells"] = (r["model_rows"] == r["refit_cells"]) if g else None
            if j.get("family") == "xgb":
                x = (j.get("xgb_rows") or {}).get(str(h), {})
                r["model_rows"] = json.dumps(x)
                r["rows_match_cells"] = (x.get("inner") == r["inner_cells"] and x.get("holdout") == r["holdout_cells"] and x.get("refit") == r["refit_cells"]) if x else None
            samp.append(r)
        for w in j.get("numerical_warnings") or []:
            numw.append(dict(base, warning=w))
        q = j.get("quant_audit") or {}
        qj.append(dict(base, max_metric_reldiff=q.get("max_metric_reldiff"), worst_metric=json.dumps(q.get("worst_metric")),
                       argmax_changed=q.get("argmax_changed"), invalid_outside_mask=(j.get("numerics") or {}).get("invalid_outside_mask")))
    conv, samp = pd.DataFrame(conv), pd.DataFrame(samp)
    conv.to_csv(T / "convergence.csv", index=False)
    if len(samp):
        samp["eval_identical_across_models"] = samp.groupby(["task", "fold", "horizon"]).eval_cells.transform("nunique") == 1
    samp.to_csv(T / "effective_samples.csv", index=False)
    pd.DataFrame(numw).to_csv(T / "numerical_warnings.csv", index=False)
    pd.DataFrame(qj).to_csv(T / "quant_audit_jobs.csv", index=False)
    prm = pd.DataFrame(prm).drop_duplicates() if prm else pd.DataFrame()
    prm.to_csv(T / "trainable_params.csv", index=False)
    bb = bootstrap_blocks(FF.FOLDS if all(f in FF.FOLDS for f in folds) else {}, folds) if all(f in FF.FOLDS for f in folds) else pd.DataFrame()
    bb.to_csv(T / "bootstrap_blocks.csv", index=False)
    return conv, samp


def quant_full_audit(out, done, folds, dtype="float16"):
    """Cross-model float16 audit on all completed jobs for the predeclared comparison pairs (rankings, residual correlations, paired
    comparisons). Uses the stored float32 OOF predictions; writes tables/quant_*_full.csv."""
    from . import quant, store
    from ..validation import folds as FF
    out = Path(out)
    have = {(j["model"], j["task"], j["fold"]) for j in done if j["seed"] == 0}
    R1, R2, R3 = [], [], []
    for task in C.TASKS:
        for f in folds:
            pairs = [(a, b) for a, b in C.COMPARISONS if (a, task, f) in have and (b, task, f) in have]
            mods = sorted({m for p in pairs for m in p}, key=C.ORDER.index)
            if not pairs:
                continue
            preds, y, m = {}, None, None
            for md in mods:
                o = store.load_oof(out, md, f, task, 0)
                if o["meta"].get("dtype") != "float32":
                    continue
                preds[md] = o["values"]; y = o["y"].astype(np.int64 if task == "status" else np.float32); m = o["masks"]["full"]
            pairs = [p for p in pairs if p[0] in preds and p[1] in preds]
            if not pairs:
                continue
            a = FF.FOLDS[f]["validation"][0] if f in FF.FOLDS else 0
            unit = (o["origins"] - o["origins"][0]) // 96
            r1, r2, r3 = quant.cross_audit(preds, y, m, unit, int(unit.max()) + 1, task, pairs=pairs, dtype=dtype)
            for r in r1 + r2 + r3:
                r["fold"] = f
            R1 += r1; R2 += r2; R3 += r3
            del preds
    T = out / "tables"
    pd.DataFrame(R1).to_csv(T / "quant_rankings_full.csv", index=False)
    pd.DataFrame(R2).to_csv(T / "quant_residual_corr_full.csv", index=False)
    pd.DataFrame(R3).to_csv(T / "quant_comparisons_full.csv", index=False)
    return dict(rankings_identical=bool(all(r["identical"] for r in R1)) if R1 else None,
                decisions_identical=bool(all(r["same_decision"] for r in R3)) if R3 else None,
                max_ci_shift=float(max(r["max_ci_shift"] for r in R3)) if R3 else None,
                max_resid_corr_absdiff=float(max(r["absdiff"] for r in R2)) if R2 else None)


def convergence_figure(out, done):
    import matplotlib.pyplot as plt
    from ..research import figs as G
    rows = []
    for j in done:
        if j.get("family") == "neural" and (Path(j["_dir"]) / "curves.csv").exists():
            c = pd.read_csv(Path(j["_dir"]) / "curves.csv")
            c = c[c.phase == "inner"]
            rows += [dict(model=j["model"], task=j["task"], fold=j["fold"], epoch=r.epoch, holdout=r.holdout_loss, best=j.get("best_epoch"))
                     for r in c.itertuples()]
    if not rows:
        return None
    d = pd.DataFrame(rows)
    models = [m for m in C.ORDER if m in set(d.model)]
    fig, axs = plt.subplots(len(C.TASKS), len(models), figsize=(2.3 * len(models), 6.2), squeeze=False, sharex=True)
    for i, task in enumerate(C.TASKS):
        for k, md in enumerate(models):
            ax = axs[i, k]
            for f, g in d[(d.task == task) & (d.model == md)].groupby("fold"):
                ax.plot(g.epoch, g.holdout, lw=1.2, marker="o", ms=3, label=f)
                b = g[g.epoch == g.best.iloc[0]]
                ax.plot(b.epoch, b.holdout, marker="*", ms=9, color="k", ls="none")
            ax.set_title(f"{md} · {task}", fontsize=8)
            if k == 0:
                ax.set_ylabel("inner-holdout loss")
            if i == len(C.TASKS) - 1:
                ax.set_xlabel("epoch")
    from matplotlib.ticker import MaxNLocator
    for ax in axs.flat:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[0, 0].legend(fontsize=6, title="fold", title_fontsize=6)
    fig.suptitle("Convergence on the purged 14-day inner holdout (star = selected epoch; cap = max_epochs)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    name = G.save(fig, Path(out) / "figures", "c3_10_convergence", NOTE + " Loss: masked Poisson NLL (flows) / cross-entropy (status).")
    plt.close(fig)
    return name


def _md(df):
    """Markdown table without optional dependencies."""
    if df is None or not len(df):
        return "(none)"
    f = lambda x: f"{x:.4g}" if isinstance(x, (float, np.floating)) else str(x)
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(f(v).replace("|", "/") for v in r) + " |" for r in df.itertuples(index=False)])


def pilot_report(out):
    """pilot/PILOT_REPORT.md: everything the reviewer asked the pilot to report, generated from the saved pilot files."""
    from .runner import jload
    out = Path(out); P = out / "pilot"
    pil = jload(P / "pilot.json", {})
    pre = sorted((out / "preflight").glob("preflight_*.json"))
    pf = json.loads(pre[-1].read_text(encoding="utf-8")) if pre else {}
    cc = jload(out / "preflight" / "contract_checks.json", {})
    rd = lambda n: pd.read_csv(P / n) if (P / n).exists() and (P / n).stat().st_size > 2 else pd.DataFrame()
    md = _md
    L = ["# UM-C3 L4 pilot report", "", f"Generated {pd.Timestamp.utcnow():%Y-%m-%d %H:%M} UTC from MyDrive/UM-C3/pilot (no hand-entered numbers). "
         "No baseline is trained to completion or selected in the pilot.", "",
         "## Hardware and provenance",
         f"- GPU: **{pf.get('gpu')}**, VRAM {pf.get('vram_gb', float('nan')):.1f} GB; torch {pf.get('torch')}, CUDA {pf.get('cuda')}, xgboost {pf.get('xgboost')}, cupy {pf.get('cupy')}.",
         f"- Code hash {pf.get('code_hash')}, data hash {pf.get('data_hash')}, split {pf.get('split_hash')}, package SHA-256 {pf.get('package_sha256')}.",
         f"- Session peaks: {json.dumps(pil.get('session_peaks'))} (host RSS = this Python process; device used = whole GPU incl. XGBoost/cupy).", "",
         "## Checks (fail closed)"]
    fails = [r for r in cc.get("checks", []) if not r["passed"]]
    L += [f"- [{'ok' if r['passed'] else 'FAIL'}] {r['check']}" for r in cc.get("checks", [])]
    acc = rd("accumulation_check.csv")
    L += ["", "### Micro-batch accumulation (effective batch 16 origins, real F4 data)", md(acc)]
    fails += [dict(check=f"accumulation {r.model}/{r.task}") for r in acc.itertuples() if not r.passed] if len(acc) else []
    xg = pil.get("xgb", {})
    L += ["", "### XGBoost CUDA execution and full-scale memory (F4 inner matrix, h=1)", md(pd.DataFrame([dict(task=k, **v) for k, v in xg.items() if isinstance(v, dict)]))]
    L += ["", f"**Failed checks: {len(fails)}**" + ("" if not fails else ": " + "; ".join(r["check"] for r in fails)), ""]
    nt = rd("neural_timing.csv")
    if len(nt):
        nt["train_origins_per_s"] = 1 / nt.train_s_per_origin
        nt["infer_origins_per_s"] = 1 / nt.infer_s_per_origin
    L += ["## Throughput and memory per model (real loss, 1,200 stations)", md(nt), ""]
    if len(nt):
        b12 = nt[nt.model.isin(["B12", "B12N"])][["model", "task", "params"]]
        L += ["### Trainable parameters B12 vs B12N", md(b12),
              f"- Identical per task: {bool(b12.groupby('task').params.nunique().eq(1).all()) if len(b12) else None}", ""]
    L += ["## Full-origin epoch (B09 departures, F4 inner, with holdout and checkpoint I/O)", f"```\n{json.dumps(pil.get('epoch', {}), indent=1)}\n```",
          f"- GLM timing: `{json.dumps(pil.get('glm', {}))}`", ""]
    L += ["## Estimated runtime", "### All 156 screening jobs (done = measured, pending = estimate; GPU-hours)", md(rd("cost_all_screening_jobs.csv")),
          "", "### Additional cost of 3-seed confirmation (seeds 1-2) per learned baseline, if promoted", md(rd("cost_confirmation_3_seeds.csv")),
          "", "- `upper` = every neural job runs max_epochs in both phases, XGBoost max_rounds, GLM max_iter; `typical` = 5 inner + 3 refit epochs, "
          "300 rounds, 10 Newton passes (labelled assumptions). Evaluation time per job from the measured naive F4 jobs.", ""]
    st = jload(P / "storage_summary.json", {})
    L += ["## Storage requirements (Drive)", f"```\n{json.dumps(st, indent=1)}\n```", "", "## Float16 storage audit (F4; naive jobs + B09 after 40 updates, diagnostic only)",
          f"- Summary: `{json.dumps(pil.get('quant', {}))}`",
          "- Details: quant_audit_per_job.csv, quant_rankings.csv, quant_residual_corr.csv, quant_comparisons.csv, quant_storage.csv. "
          "Predictions are stored in compressed float32 regardless; float16 is not adopted without review.", ""]
    nw = (out / "logs" / "numerical_warnings.csv")
    L += ["## Numerical warnings", (nw.read_text(encoding="utf-8") if nw.exists() else "none recorded"), "",
          "## Not covered by the pilot", "- Convergence behaviour of full trainings (recorded per job in full mode: tables/convergence.csv, figure c3_10).",
          "- No result in this report is evidence about model performance."]
    (P / "PILOT_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return P / "PILOT_REPORT.md"
