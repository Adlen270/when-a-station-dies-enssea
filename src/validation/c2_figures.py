"""UM-C2 figures (PNG + PDF). Data figures read the CSV outputs of src/validation/c2.py; diagrams (8-10) are
schematic PROPOSED configurations, not validated architectures."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..contract import spec
from . import folds as F

NOTE = "UM-C2 · grid = 15-min UTC steps from 2024-11-01; internal folds inside the original training period; official test locked."
DIAG = "PROPOSED configuration for C5 (not validated). Encoder/heads matched across configurations; parameter budgets matched."


def _d(k):
    return np.datetime64("2024-11-01T00:00") + np.timedelta64(15 * int(k), "m")


def timeline(figdir):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from ..research import figs as G
    G.setup()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_axisbelow(True)
    rows = []
    rows.append(("Outer splits", [(spec.SPLITS["train"], "train (Nov-Aug)", G.CAT[0]), (spec.SPLITS["validation"], "official validation", G.CAT[1]),
                                  (spec.SPLITS["test"], "official test (locked)", "#7f7f7f")]))
    rows.append(("C1 discovery / confirmation", [((0, 19488), "C1 discovery", "#9dc8f7"), ((19488, 29184), "C1 confirmation", "#519ced")]))
    for f, sp in F.FOLDS.items():
        rows.append((f"{f} (development)", [(sp["train"], "fold train", G.CAT[0]), (sp["validation"], "val " + {"05": "May", "06": "Jun", "07": "Jul", "08": "Aug"}[F.FOLD_MONTH[f][-2:]], G.CAT[2])]))
    rows.append(("Confirmation protocol", [(spec.SPLITS["train"], "train", G.CAT[0]), (spec.SPLITS["validation"], "confirm contenders", G.CAT[3])]))
    rows.append(("Final test", [(spec.SPLITS["train"][0:1] + (spec.SPLITS["validation"][1],), "frozen training (train+val, if approved)", "#c7c7c7"),
                                (spec.SPLITS["test"], "test once", "#4d4d4d")]))
    for y, (lab, segs) in enumerate(rows[::-1]):
        for (a, b), txt, col in segs:
            x0 = mdates.date2num(_d(a).astype("datetime64[ms]").astype(object)); x1 = mdates.date2num(_d(b).astype("datetime64[ms]").astype(object))
            ax.barh(y, x1 - x0, left=x0, height=0.62, color=col, edgecolor="white", lw=1)
            if x1 - x0 > 25:
                ax.text((x0 + x1) / 2, y, txt, ha="center", va="center", fontsize=6.8, color="white" if col not in ("#9dc8f7", "#c7c7c7") else "#191919")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=7.5)
    ax.xaxis_date(); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y")); ax.grid(axis="y", visible=False)
    ax.set_title("UM-C2 chronological validation design")
    return G.save(fig, figdir, "c2_01_validation_timeline", NOTE + " Final-test training window subject to Amine's approval.")


def boundary_masks(figdir):
    import matplotlib.pyplot as plt
    from ..research import figs as G
    G.setup()
    E = F.FOLD_TRAIN_ENDS[0]
    xs = np.arange(E - 16, E + 4)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    labels = []
    y = 0
    for task in ("flow", "status"):
        for h in spec.HORIZONS:
            lo, hi = F.purged_origin_range(F.FOLDS["F1"]["train"], h, task)
            for x in xs:
                if x < E:
                    col = G.CAT[0] if x < hi else "#c7c7c7"
                else:
                    col = G.CAT[2]
                ax.add_patch(plt.Rectangle((x - E - 0.45, y - 0.38), 0.9, 0.76, color=col, lw=0))
            labels.append(f"{task} h={G.HLAB[h]}"); y += 1
    ax.axvline(-0.5, color="#191919", lw=1.2)
    ax.text(-0.6, y - 0.3, "F1 train end (2025-05-01 00:00Z)", ha="right", fontsize=7)
    ax.set_xlim(-16.6, 3.6); ax.set_ylim(-0.6, y - 0.4)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7); ax.grid(False)
    ax.set_xlabel("Forecast origin relative to the fold boundary (15-min steps)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=G.CAT[0], label="training target inside fold"), Patch(color="#c7c7c7", label="purged (target crosses boundary)"),
                       Patch(color=G.CAT[2], label="validation origin (uses earlier history)")], fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=3, frameon=False)
    ax.set_title("Horizon-dependent purging at a fold boundary", pad=22)
    return G.save(fig, figdir, "c2_02_boundary_purging", NOTE + " Flow target = bin t+h-1, status = instant t+h; identical rule at every fold and outer boundary.")


def _arch(ax, boxes, arrows, title):
    import matplotlib.patches as mp
    for (x, y, w, h, txt, col) in boxes:
        ax.add_patch(mp.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", fc=col, ec="#4d4d4d", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.2)
    for (x0, y0, x1, y1) in arrows:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="#4d4d4d"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.set_title(title, fontsize=8)


def mtl_diagram(figdir):
    import matplotlib.pyplot as plt
    from ..research import figs as G
    G.setup()
    IN, ENC, SH, HD = "#e3e3e3", "#9dc8f7", "#f9c49a", "#b5e6d6"
    fig, axs = plt.subplots(1, 5, figsize=(13, 3.2))
    x = (0.05, 0.36, 0.67)
    hd = lambda: [(x[k], 0.08, 0.28, 0.14, ["departures", "arrivals", "status"][k], HD) for k in range(3)]
    _arch(axs[0], [(0.3, 0.82, 0.4, 0.12, "inputs", IN)] + [(x[k], 0.45, 0.28, 0.2, "encoder", ENC) for k in range(3)] + hd(),
          [(0.5, 0.82, x[k] + 0.14, 0.65) for k in range(3)] + [(x[k] + 0.14, 0.45, x[k] + 0.14, 0.22) for k in range(3)], "M0 independent")
    _arch(axs[1], [(0.3, 0.82, 0.4, 0.12, "inputs", IN), (0.05, 0.45, 0.59, 0.2, "shared flow encoder", SH), (0.67, 0.45, 0.28, 0.2, "status\nencoder", ENC)] + hd(),
          [(0.5, 0.82, 0.35, 0.65), (0.5, 0.82, 0.81, 0.65), (0.19, 0.45, 0.19, 0.22), (0.5, 0.45, 0.5, 0.22), (0.81, 0.45, 0.81, 0.22)], "M1 shared dep/arr")
    _arch(axs[2], [(0.3, 0.82, 0.4, 0.12, "inputs", IN), (0.05, 0.45, 0.9, 0.2, "fully shared encoder", SH)] + hd(),
          [(0.5, 0.82, 0.5, 0.65)] + [(x[k] + 0.14, 0.45, x[k] + 0.14, 0.22) for k in range(3)], "M2 fully shared")
    _arch(axs[3], [(0.3, 0.86, 0.4, 0.1, "inputs", IN), (0.05, 0.6, 0.9, 0.15, "shared lower layers", SH)] +
          [(x[k], 0.36, 0.28, 0.15, "task layers", ENC) for k in range(3)] + hd(),
          [(0.5, 0.86, 0.5, 0.75)] + [(0.5, 0.6, x[k] + 0.14, 0.51) for k in range(3)] + [(x[k] + 0.14, 0.36, x[k] + 0.14, 0.22) for k in range(3)], "M3 partial sharing")
    _arch(axs[4], [(0.3, 0.86, 0.4, 0.1, "inputs", IN), (0.05, 0.6, 0.42, 0.15, "shared", SH), (0.53, 0.6, 0.42, 0.15, "task-specific", ENC),
                   (0.2, 0.36, 0.6, 0.13, "per-task gates", "#d4c9f5")] + hd(),
          [(0.5, 0.86, 0.26, 0.75), (0.5, 0.86, 0.74, 0.75), (0.26, 0.6, 0.4, 0.49), (0.74, 0.6, 0.6, 0.49)] + [(0.5, 0.36, x[k] + 0.14, 0.22) for k in range(3)],
          "M4 selective / gated (conditional)")
    fig.suptitle("UM-MTL proposed parameter-sharing configurations", fontsize=9, y=1.02)
    return G.save(fig, figdir, "c2_08_mtl_configurations", DIAG)


def graph_diagram(figdir):
    import matplotlib.pyplot as plt
    from ..research import figs as G
    G.setup()
    T_, GR, H = "#9dc8f7", "#f9c49a", "#b5e6d6"
    fig, axs = plt.subplots(1, 6, figsize=(14, 3.0))
    specs = [("G0 temporal only", []), ("G1 geographic", ["geo kNN"]), ("G2 directed OD", ["OD (fold-local)"]),
             ("G3 deseasonalised\nbehavioural", ["residual-corr\n(fold-local)"]), ("G4 geo + OD", ["geo kNN", "OD (fold-local)"]),
             ("G5 best combo +\nreliability weights", ["best graphs", "reliability\nedge weights"])]
    for ax, (t, gs) in zip(axs, specs):
        boxes = [(0.2, 0.8, 0.6, 0.13, "temporal encoder (fixed)", T_)]
        arrows = []
        if gs:
            w = 0.9 / len(gs)
            for k, g in enumerate(gs):
                boxes.append((0.05 + k * w, 0.45, w - 0.04, 0.2, g, GR)); arrows += [(0.5, 0.8, 0.05 + k * w + (w - 0.04) / 2, 0.65), (0.05 + k * w + (w - 0.04) / 2, 0.45, 0.5, 0.25)]
        else:
            arrows.append((0.5, 0.8, 0.5, 0.25))
            boxes.append((0.2, 0.45, 0.6, 0.2, "matched-capacity\nMLP (control)", "#e3e3e3"))
        boxes.append((0.2, 0.1, 0.6, 0.15, "heads (fixed)", H))
        _arch(ax, boxes, arrows, t)
    fig.suptitle("UM-GRAPH proposed controlled graph comparisons (+ degree/distance-matched random-graph controls)", fontsize=9, y=1.03)
    return G.save(fig, figdir, "c2_09_graph_configurations", DIAG + " Internal folds use fold-local OD/behavioural graphs only.")


def regime_diagram(figdir):
    import matplotlib.pyplot as plt
    from ..research import figs as G
    G.setup()
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.0))
    E, C, Gt = "#9dc8f7", "#f9c49a", "#d4c9f5"
    _arch(axs[0], [(0.2, 0.7, 0.6, 0.15, "encoder", E), (0.2, 0.2, 0.6, 0.15, "heads", "#b5e6d6")], [(0.5, 0.7, 0.5, 0.35)], "R0 static")
    _arch(axs[1], [(0.05, 0.72, 0.4, 0.15, "calendar\n(hour, day type)", C), (0.55, 0.72, 0.4, 0.15, "encoder", E), (0.2, 0.2, 0.6, 0.15, "heads", "#b5e6d6")],
          [(0.25, 0.72, 0.45, 0.35), (0.75, 0.72, 0.55, 0.35)], "R1 calendar-conditioned")
    _arch(axs[2], [(0.05, 0.72, 0.4, 0.15, "causal state\n(activity, reliability)", C), (0.55, 0.72, 0.4, 0.15, "encoder", E),
                   (0.2, 0.2, 0.6, 0.15, "heads", "#b5e6d6")], [(0.25, 0.72, 0.45, 0.35), (0.75, 0.72, 0.55, 0.35)], "R2 causal dynamic state (conditional)")
    _arch(axs[3], [(0.05, 0.75, 0.4, 0.13, "causal state", C), (0.55, 0.75, 0.4, 0.13, "encoder", E), (0.2, 0.47, 0.6, 0.14, "regime gate (fit in fold)", Gt),
                   (0.2, 0.15, 0.6, 0.14, "heads", "#b5e6d6")], [(0.25, 0.75, 0.4, 0.61), (0.75, 0.75, 0.6, 0.61), (0.5, 0.47, 0.5, 0.29)],
          "R3 learned gating (only if R2 positive)")
    fig.suptitle("UM-REGIME proposed mechanisms (C1 regime findings were negative: lowest priority)", fontsize=9, y=1.03)
    return G.save(fig, figdir, "c2_10_regime_configurations", DIAG + " Regimes inferred only from information available at the origin.")


def data_figures(out, figdir):
    import matplotlib.pyplot as plt
    from ..research import figs as G
    G.setup()
    out = Path(out); figdir = Path(figdir); made = []
    A = out / "UM-C2-A"
    if (A / "coverage.csv").exists():
        cov = pd.read_csv(A / "coverage.csv")
        cov = cov[~cov.period.str.endswith("train") | (cov.period == "official_train")]
        pops = ["full", "operational", "dis_reported_affected", "dis_reported_neighbor", "dis_confirmed_affected", "dis_any_affected"]
        fig, axs = plt.subplots(2, 2, figsize=(13, 8))
        fig.subplots_adjust(hspace=0.55, wspace=0.45)
        short = lambda c: c.replace("_validation", " val").replace("official_train", "official train").replace("official val", "official val")
        for r, task in enumerate(("departures", "status")):
            for c, h in enumerate((1, 12)):
                sub = cov[(cov.task == task) & (cov.horizon == h)].pivot(index="population", columns="period", values="cells").reindex(pops)
                ax = axs[r, c]
                v = np.log10(sub.values.astype(float) + 1)
                im = ax.imshow(v, cmap=G.SEQ, aspect="auto")
                for i in range(v.shape[0]):
                    for j in range(v.shape[1]):
                        ax.text(j, i, f"{sub.values[i, j]:.2g}", ha="center", va="center", fontsize=5.6, color="white" if v[i, j] > v.max() * 0.7 else "#191919")
                ax.set_xticks(range(sub.shape[1])); ax.set_xticklabels([short(c) for c in sub.columns], rotation=30, ha="right", fontsize=6.5)
                ax.set_yticks(range(len(pops))); ax.set_yticklabels(pops, fontsize=6); ax.grid(False)
                ax.set_title(f"{task}, h = {G.HLAB[h]}: station-target cells", fontsize=8)
                fig.colorbar(im, ax=ax, shrink=0.8).set_label("log10(cells + 1)", fontsize=7)
        made.append(G.save(fig, figdir, "c2_03_population_coverage", NOTE + " Arrivals share the departures mask (per-time flow validity)."))

        st = pd.read_csv(A / "period_stats.csv")
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
        x = np.arange(len(st)); bot = np.zeros(len(st))
        for k, (col, nm) in enumerate((("empty_share", "empty"), ("normal_share", "normal"), ("full_share", "full"))):
            axs[0].bar(x, st[col], bottom=bot, color=[G.CAT[1], "#c7c7c7", G.CAT[2]][k], label=nm, edgecolor="white", lw=0.8); bot += st[col]
        axs[0].set_xticks(x); axs[0].set_xticklabels(st.period, rotation=35, ha="right", fontsize=6); axs[0].set_ylabel("Share of valid status labels")
        axs[0].legend(fontsize=7, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False); axs[0].set_title("Class balance", pad=18)
        axs[1].bar(x, st.trips_per_station_day, color=G.CAT[0])
        axs[1].set_xticks(x); axs[1].set_xticklabels(st.period, rotation=35, ha="right", fontsize=6); axs[1].set_ylabel("Trips per station-day (dep + arr)")
        axs[1].set_title("Activity")
        made.append(G.save(fig, figdir, "c2_05_class_balance_activity", NOTE))

        sh = pd.read_csv(A / "shift.csv")
        pr = np.load(A / "profiles.npz")
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
        for k, nm in enumerate(pr.files):
            axs[0].plot(range(24), pr[nm], color=(G.CAT + ["#191919"])[k], lw=1.6, label=nm.replace("_validation", " val").replace("_train", " train"))
        axs[0].set_xlabel("Local hour (workdays)"); axs[0].set_ylabel("Network trips per hour"); axs[0].legend(fontsize=6.5); axs[0].set_title("Workday profile by period")
        piv = sh.pivot(index="feature", columns="fold", values="smd")
        xx = np.arange(len(piv)); w = 0.2
        for k, f in enumerate(piv.columns):
            axs[1].bar(xx + (k - 1.5) * w, piv[f], w * 0.9, color=G.CAT[k], label=f)
        axs[1].axhline(0, color="#4d4d4d", lw=0.8)
        axs[1].set_xticks(xx); axs[1].set_xticklabels(piv.index, fontsize=7); axs[1].set_ylabel("Standardised mean difference (val - train)")
        axs[1].legend(fontsize=7); axs[1].set_title("Station-level shift, fold validation vs fold training")
        made.append(G.save(fig, figdir, "c2_04_distribution_shift", NOTE + " SMD across 1,200 station means; features: mean departures/arrivals per bin, empty/full/stale shares."))

        dc = pd.read_csv(A / "disruption_coverage.csv")
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
        x = np.arange(len(dc))
        for k, (col, nm) in enumerate((("reported_episodes", "all"), ("reported_episodes_ge_1h", ">= 1 h"), ("reported_episodes_ge_24h", ">= 24 h"))):
            axs[0].bar(x + (k - 1) * 0.27, dc[col], 0.25, color=G.CAT[k], label=nm)
        axs[0].set_xticks(x); axs[0].set_xticklabels(dc.period, rotation=35, ha="right", fontsize=6); axs[0].set_ylabel("Reported-closure episodes starting in period")
        axs[0].legend(fontsize=7, title="duration"); axs[0].set_title("Input-visible disruption events")
        bot = np.zeros(len(dc))
        for k, t in enumerate(("confirmed", "contradicted", "unverifiable", "candidate_only")):
            v = dc[f"validated_intervals_{t}"].values
            axs[1].bar(x, v, bottom=bot, color=[G.CAT[2], G.CAT[7], "#c7c7c7", G.CAT[3]][k], label=t, edgecolor="white", lw=0.8); bot += v
        axs[1].set_xticks(x); axs[1].set_xticklabels(dc.period, rotation=35, ha="right", fontsize=6); axs[1].set_ylabel("Retrospective outage intervals")
        axs[1].legend(fontsize=7); axs[1].set_title("Validated outage tiers (evaluation only)")
        made.append(G.save(fig, figdir, "c2_06_disruption_coverage", NOTE + " Train periods overlap (expanding windows)."))

        fp = pd.read_csv(A / "fold_preprocessing.csv"); od = pd.read_csv(A / "od_folds.csv")
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
        axs[0].bar(fp.fold, fp.flow_mean_median_rel_diff_vs_full, color=G.CAT[0])
        axs[0].set_ylabel("Median relative difference"); axs[0].set_title("Fold-local vs full-training flow means")
        axs[1].bar(od.fold, od.top10_jaccard_vs_full, color=G.CAT[1])
        axs[1].set_ylim(0, 1); axs[1].set_ylabel("Top-10 OD neighbour Jaccard"); axs[1].set_title("Fold-local OD vs full-training OD")
        made.append(G.save(fig, figdir, "c2_11_fold_local_preprocessing", NOTE + " Differences quantify what reusing full-training statistics would leak."))
    D = out / "UM-C2-D"
    if (D / "bootstrap_sensitivity.csv").exists():
        bs = pd.read_csv(D / "bootstrap_sensitivity.csv")
        ac = pd.read_csv(D / "daily_difference_acf.csv")
        fig, axs = plt.subplots(1, 3, figsize=(14.5, 3.8))
        fig.subplots_adjust(wspace=0.35)
        for ax, (task, met) in zip(axs[:2], (("departures", "mae"), ("status", "macro_f1"))):
            sub = bs[(bs.task == task) & (bs.metric == met) & (bs.fold == "pooled") & (bs.unit == "day") & (bs.population == "full") & (~bs.moving)]
            for h in spec.HORIZONS:
                s = sub[sub.horizon == h].sort_values("block_len")
                ax.plot(s.block_len, s.ci_width, marker="o", color=G.HCOL[h], label=G.HLAB[h])
            other = bs[(bs.task == task) & (bs.metric == met) & (bs.fold == "pooled") & (bs.population == "full") & (bs.unit == "community")]
            for h in spec.HORIZONS:
                v = other[other.horizon == h].ci_width
                if len(v):
                    ax.scatter([9], v, marker="s", color=G.HCOL[h], s=18)
            ax.set_xticks([1, 3, 7, 9]); ax.set_xticklabels(["1 d", "3 d", "7 d", "station\ncommunity"])
            ax.set_ylabel(f"95% CI width, paired {met} diff."); ax.set_title(f"{task} {met}: CI width by resampling unit", fontsize=8.5)
            ax.legend(fontsize=7, title="Horizon")
        for _, r in ac.iterrows():
            a = [r.get(f"acf{l}") for l in range(1, 15) if f"acf{l}" in r and pd.notna(r.get(f"acf{l}"))]
            axs[2].plot(range(1, len(a) + 1), a, color=G.HCOL[int(r.horizon)], ls="-" if r.task == "departures" else ("--" if r.task == "arrivals" else ":"), lw=1.2)
        n = ac.n_days.max() if len(ac) else 123
        axs[2].axhspan(-2 / np.sqrt(n), 2 / np.sqrt(n), color="#e3e3e3", zorder=0)
        axs[2].set_xlabel("Lag (days)"); axs[2].set_ylabel("ACF of daily paired difference"); axs[2].set_title("ACF of daily paired differences", fontsize=8.5)
        axs[2].text(0.98, 0.95, "solid dep · dashed arr · dotted status\ngrey band ±2/sqrt(n)", transform=axs[2].transAxes, ha="right", va="top", fontsize=6.5)
        made.append(G.save(fig, figdir, "c2_07_block_bootstrap_sensitivity", NOTE + " Trivial reference predictors only (seasonal vs persistence; persistence vs climatology); not baselines."))
    return made


def make_all(out, figdir):
    figdir = Path(figdir); figdir.mkdir(parents=True, exist_ok=True)
    made = [timeline(figdir), boundary_masks(figdir), mtl_diagram(figdir), graph_diagram(figdir), regime_diagram(figdir)]
    return made + data_figures(out, figdir)
