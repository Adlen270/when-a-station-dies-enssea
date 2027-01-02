"""UM-C3B report: tables, provisional screening flags against the matched no-refit control, residual complementarity, figures,
generated handoff and a light review archive (no predictions, checkpoints or adjacency arrays). Uses only completed jobs."""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..baselines import config as BC
from ..baselines import store
from ..baselines.runner import jload, utc
from . import config as C

ARCH = ("B13", "B14", "B15")
CTRL = "B09NR"
FLOW_METRICS = ("mae", "rmse", "wape", "station_macro_nmae", "poisson_deviance", "n")


def md_table(d, fmt="{:.4g}"):
    """Markdown table without optional dependencies."""
    if d is None or not len(d):
        return "(none)"
    c = lambda v: fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join(c(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def _done(out):
    rows = []
    for p in sorted(Path(out).glob("jobs/*/*/*_s*/done.json")):
        rows.append(json.loads(p.read_text(encoding="utf-8")) | dict(_dir=str(p.parent)))
    return rows


def _cat(paths):
    fs = [pd.read_csv(p) for p in paths if Path(p).exists()]
    return pd.concat(fs, ignore_index=True) if fs else pd.DataFrame()


def tables(x, done):
    T = x.out / "tables"
    met = _cat([Path(d["_dir"]) / "metrics.csv" for d in done])
    res = dict(jobs=len(done))
    if not len(met):
        return res, met
    met.to_csv(T / "metrics_long.csv.gz", index=False)
    full = met[(met.population == "full") & met.metric.isin(FLOW_METRICS)]
    head = full.pivot_table(index=["model", "task", "fold", "horizon"], columns="metric", values="value").reset_index()
    head.to_csv(T / "headline_full.csv", index=False)
    # comparisons with the matched control on identical populations (all non-strata populations)
    pops = met[~met.population.str.startswith("stratum:") & met.metric.isin(("mae", "rmse", "n"))]
    pv = pops.pivot_table(index=["task", "fold", "horizon", "population"], columns=["model", "metric"], values="value")
    comp = []
    if CTRL in pv.columns.get_level_values(0):
        for mid in [m for m in ARCH if m in pv.columns.get_level_values(0)]:
            for idx, r in pv.iterrows():
                if not np.isfinite(r.get((mid, "mae"), np.nan)) or not np.isfinite(r.get((CTRL, "mae"), np.nan)):
                    continue
                same = r[(mid, "n")] == r[(CTRL, "n")]
                comp.append(dict(zip(("task", "fold", "horizon", "population"), idx), model=mid, comparator=CTRL, n=r[(mid, "n")],
                                 same_population=bool(same), mae=r[(mid, "mae")], mae_ctrl=r[(CTRL, "mae")],
                                 rel_mae=r[(mid, "mae")] / r[(CTRL, "mae")] - 1, rmse=r[(mid, "rmse")], rmse_ctrl=r[(CTRL, "rmse")],
                                 rel_rmse=r[(mid, "rmse")] / r[(CTRL, "rmse")] - 1))
    comp = pd.DataFrame(comp)
    comp.to_csv(T / "comparison_vs_control.csv", index=False)
    if len(comp):
        if not comp.same_population.all():
            raise ValueError("population mismatch between a C3B model and the control")
        f = comp[comp.population == "full"].groupby(["model", "task", "fold"])[["rel_mae", "rel_rmse"]].mean().reset_index()
        flags = []
        for (mid, task), g in f.groupby(["model", "task"]):
            both = set(g.fold) >= set(x.S["folds"])
            flags.append(dict(model=mid, task=task, folds=",".join(sorted(g.fold)), rel_mae_by_fold=json.dumps(dict(zip(g.fold, g.rel_mae.round(5)))),
                              rel_rmse_by_fold=json.dumps(dict(zip(g.fold, g.rel_rmse.round(5)))),
                              aggregate_criterion=bool(both and (g.rel_mae <= -0.01).all() and (g.rel_rmse <= 0.01).all()),
                              note="provisional screening flag: >=1% MAE gain (mean over horizons) on every screening fold and RMSE not "
                                   "worse by more than 1%; not a significance claim (two folds); Amine decides"))
        pd.DataFrame(flags).to_csv(T / "screening_flags.csv", index=False)
        res["flags"] = flags
    # training, graph, representation, subgroup tables
    keep = ("model", "task", "fold", "seconds", "train_seconds", "best_epoch", "epochs_inner", "stop_reason", "best_holdout_loss", "micro_batch",
            "n_params", "optimizer_updates", "amp_skipped_steps", "nonfinite_grad_steps", "clipped_steps", "peak_alloc_gb", "peak_reserved_gb",
            "host_rss_peak_gb", "selected_epoch", "selection_matches_c3b_cap")
    pd.DataFrame([{k: d.get(k) for k in keep} for d in done]).to_csv(T / "training_summary.csv", index=False)
    gs = []
    for d in done:
        g = jload(Path(d["_dir"]) / "graph_stats.json")
        if g:
            for when in ("best", "last"):
                gs.append(dict(model=d["model"], task=d["task"], fold=d["fold"], checkpoint=when, epoch=g[f"{when}_epoch"], **g[when]["graph"]))
    pd.DataFrame(gs).to_csv(T / "learned_graph_stats.csv", index=False)
    _cat([Path(d["_dir"]) / "representation_metrics.csv" for d in done]).to_csv(T / "representation_metrics.csv", index=False)
    _cat([Path(d["_dir"]) / "subgroups.csv" for d in done]).to_csv(T / "subgroups.csv", index=False)
    return res, met


def residual_correlation(x, done):
    rows = []
    have = {(d["model"], d["task"], d["fold"]) for d in done}
    for task in x.S["tasks"]:
        for fold in x.S["folds"]:
            ms = [m for m in (CTRL,) + ARCH if (m, task, fold) in have]
            if len(ms) < 2:
                continue
            R = {}
            for m in ms:
                z = store.load_oof(x.out, m, fold, task)
                R[m] = (z["values"] - z["y"].astype(np.float32), z["masks"]["full"])
            for i, a in enumerate(ms):
                for b in ms[i + 1:]:
                    for hi, h in enumerate(BC.H):
                        mk = R[a][1][:, hi]
                        ea, eb = R[a][0][:, hi][mk], R[b][0][:, hi][mk]
                        rows.append(dict(task=task, fold=fold, horizon=h, model_a=a, model_b=b, n=int(mk.sum()),
                                         residual_corr=float(np.corrcoef(ea, eb)[0, 1]),
                                         abs_error_corr=float(np.corrcoef(np.abs(ea), np.abs(eb))[0, 1]),
                                         a_better_share=float((np.abs(ea) < np.abs(eb)).mean())))
    pd.DataFrame(rows).to_csv(x.out / "tables" / "residual_correlation.csv", index=False)
    return rows


def figures(x, met, done):
    from ..viz import style
    import matplotlib.pyplot as plt
    style.apply()
    F = x.out / "figures"
    made = []
    cols = {CTRL: style.GRAY, "B13": style.BLUE, "B14": style.ORANGE, "B15": style.AQUA}
    if len(met):
        full = met[(met.population == "full") & (met.metric == "mae")]
        combos = [(t, f) for t in x.S["tasks"] for f in x.S["folds"] if len(full[(full.task == t) & (full.fold == f)])]
        if combos:
            fig, axs = plt.subplots(1, len(combos), figsize=(3.2 * len(combos), 2.8), squeeze=False)
            for ax, (t, f) in zip(axs[0], combos):
                d = full[(full.task == t) & (full.fold == f)]
                c = d[d.model == CTRL].set_index("horizon").value
                rel = len(c) > 0                                     # relative to the control only where it exists
                for m in [m for m in (CTRL,) + ARCH if m in set(d.model)]:
                    sv = d[d.model == m].set_index("horizon").value
                    yv = (sv / c.reindex(sv.index) - 1) * 100 if rel else sv
                    ax.plot([h * 15 for h in sv.index], yv, marker="o", ms=4, color=cols[m], label=m)
                if rel:
                    ax.axhline(0, color=style.INK2, lw=0.8)
                ax.set_title(f"{t}, {f}"); ax.set_xlabel("horizon (min)"); ax.set_xscale("log", base=2)
                ax.set_xticks([15, 30, 60, 180]); ax.set_xticklabels(["15", "30", "60", "180"])
                ax.set_ylabel("MAE change vs B09 no-refit (%)" if rel else "MAE (trips per 15 min; no control)")
                ax.legend(loc="best")
            fig.tight_layout()
            style.save(fig, F / "c3b_01_mae_vs_control", "Full eligible outer-month population, all 1,200 stations; seed 0; "
                       "screening folds only, no uncertainty interval (two folds). UM-C3B.")
            made.append("c3b_01_mae_vs_control")
    curves = [(d, pd.read_csv(Path(d["_dir"]) / "curves.csv")) for d in done if (Path(d["_dir"]) / "curves.csv").exists()]
    if curves:
        fig, ax = plt.subplots(figsize=(5.2, 3))
        for d, c in curves:
            ax.plot(c.epoch, c.holdout_loss, marker="o", ms=3, color=cols.get(d["model"], style.INK2), alpha=0.8,
                    ls="-" if d["task"] == "arrivals" else "--")
        for m in [m for m in ARCH if any(d["model"] == m for d, _ in curves)]:
            ax.plot([], [], color=cols[m], label=m)
        ax.plot([], [], color=style.INK2, ls="-", label="arrivals"); ax.plot([], [], color=style.INK2, ls="--", label="departures")
        ax.set_xlabel("inner epoch"); ax.set_ylabel("inner-holdout Poisson NLL"); ax.legend(ncol=2)
        style.save(fig, F / "c3b_02_holdout_curves", "Purged 14-day inner holdout; checkpoint selected at the minimum. UM-C3B.")
        made.append("c3b_02_holdout_curves")
    prof = []
    from . import graph as G
    for d in done:
        p = Path(d["_dir"]) / "graph_learned.npz"
        if p.exists():
            z = np.load(p)
            prof += [dict(model=d["model"], task=d["task"], fold=d["fold"], **r) for r in G.distance_profile(z["best_A"].astype(np.float32), x.R.dist)]
    if prof:
        P = pd.DataFrame(prof)
        fx = pd.DataFrame(G.distance_profile(x.adj, x.R.dist))
        P.to_csv(x.out / "tables" / "learned_graph_distance_profile.csv", index=False)
        fig, ax = plt.subplots(figsize=(5.6, 3))
        bands = fx.band_km.tolist()
        xs = np.arange(len(bands))
        ax.plot(xs, fx.mass_share, marker="s", color=style.INK, label="fixed geographic graph")
        ax.plot(xs, fx.pair_share, ls=":", color=style.GRAY, label="share of station pairs")
        for m in [m for m in ARCH if m in set(P.model)]:
            g = P[P.model == m].groupby("band_km", sort=False).mass_share.mean().reindex(bands)
            ax.plot(xs, g.values, marker="o", ms=4, color=cols[m], label=f"{m} adaptive (mean over jobs)")
        ax.set_xticks(xs); ax.set_xticklabels(bands, rotation=30, fontsize=7); ax.set_xlabel("distance band (km)")
        ax.set_ylabel("share of row-normalised edge mass"); ax.legend(fontsize=7)
        fig.text(0.0, -0.16, "Selected-checkpoint adaptive adjacency vs geographic distance (row-normalised, self excluded). UM-C3B.",
                 fontsize=6.5, color=style.INK2, ha="left", va="top", transform=ax.transAxes)
        style.save(fig, F / "c3b_03_adaptive_graph_distance")
        made.append("c3b_03_adaptive_graph_distance")
    rep = _cat([Path(d["_dir"]) / "representation_metrics.csv" for d in done])
    if len(rep):
        g = rep.groupby(["model", "layer"], sort=False).mean_pairwise_cosine.mean().reset_index()
        fig, ax = plt.subplots(figsize=(5.2, 3))
        for i, m in enumerate([m for m in ARCH if m in set(g.model)]):
            q = g[g.model == m]
            ax.plot(np.arange(len(q)), q.mean_pairwise_cosine, marker="o", color=cols[m], label=m)
            for j, l in enumerate(q.layer):
                ax.annotate(l, (j, q.mean_pairwise_cosine.iloc[j]), fontsize=6, color=style.INK2, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("layer (input -> output)"); ax.set_ylabel("mean pairwise cosine across stations"); ax.legend()
        style.save(fig, F / "c3b_04_oversmoothing", f"Documented sample of {x.S['diag_origins']} outer-month origins x 1,200 stations; "
                   "higher = more similar station representations. UM-C3B.")
        made.append("c3b_04_oversmoothing")
    return made


def handoff(x, res, done, figs):
    T = x.out / "tables"
    rd = lambda n: pd.read_csv(T / n) if (T / n).exists() and (T / n).stat().st_size > 2 else pd.DataFrame()
    f = lambda d: md_table(d) if len(d) else "(none yet)"
    prof = (x.out / "profile" / "PROFILING_REPORT.md")
    st = jload(x.out / "status.json", {})
    head = rd("headline_full.csv")
    L = ["# UM-C3B handoff (generated)", "", f"Generated {utc()}. C3B code {x.code}; C3 code {x.R.code}; data {x.R.data}; split {x.R.split}.",
         f"Completed job folders: {len(done)} (incl. {CTRL} controls). Status: {json.dumps(st, default=str)[:600]}", "",
         "Screening only: seed 0, folds F1 and F3, no refit, <= 5 inner epochs. No significance claim; mechanisms are not confirmed "
         "by architecture-level comparisons. Official validation and test rows are never loaded.", "",
         "## Provisional screening flags", f(rd("screening_flags.csv")), "",
         "## Full-population metrics", f(head[[c for c in ("model", "task", "fold", "horizon", "mae", "rmse", "wape", "station_macro_nmae",
                                                              "poisson_deviance", "n") if c in head]] if len(head) else head), "",
         "## Training", f(rd("training_summary.csv")), "",
         "## Learned graphs", f(rd("learned_graph_stats.csv")), "",
         "## Residual complementarity", f(rd("residual_correlation.csv")), "",
         "## Figures", *[f"- figures/{m}.png" for m in figs], "",
         "## Profiling", "See profile/PROFILING_REPORT.md." if prof.exists() else "Profiling not run yet.", "",
         "## References and deviations", *[f"- {k}: {v['paper']} | {v['code']}" for k, v in C.REFERENCES.items()],
         *[f"- {k}: {d}" for k, ds in C.DEVIATIONS.items() for d in ds]]
    (x.out / "UM-C3B_HANDOFF.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def archive(out):
    out = Path(out)
    z = out / "UM-C3B_review.zip"
    skip = ("predictions/", "/ckpt/", "code/", "targets/")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            rel = p.relative_to(out).as_posix()
            if p.is_dir() or p == z or any(s in f"/{rel}" for s in skip) or p.suffix in (".pt", ".tmp"):
                continue
            if p.suffix == ".npz" and p.stat().st_size > 2 ** 20 and not rel.startswith("graph/"):
                continue
            zf.write(p, rel)
    return z


def run(x):
    done = _done(x.out)
    res, met = tables(x, done)
    try:
        res["residual_pairs"] = len(residual_correlation(x, done))
    except Exception as e:                                               # report must never lose completed work
        res["residual_error"] = repr(e)[:300]
    figs = figures(x, met, done)
    handoff(x, res, done, figs)
    z = archive(x.out)
    x.lg(f"report: {len(done)} job folders, {len(figs)} figures; archive {z} ({z.stat().st_size / 2 ** 20:.1f} MB)")
    return z
