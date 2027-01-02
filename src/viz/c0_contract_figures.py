"""UM-C0-003 contract figures (fig12-fig16). Reuses fig07/fig08 for freshness and label coverage.

    python -m src.viz.c0_contract_figures --evidence evidence/UM-C0-003 --cache work/UM-C0-003/cache --out report/figures/c0
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from src.contract import spec
from src.viz import style as S

SRC = "Source: Citi Bike trips + CityBikes status archive, package v1.0; UM-C0-003 contract."
SPLIT_COL = {"train": S.BLUE, "validation": S.AQUA, "test": S.GRAY}


def fig_alignment(out):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.2, 5.6), gridspec_kw=dict(height_ratios=[0.8, 2.2], hspace=0.55))
    days = lambda k: k / 96
    for s, (a, b) in spec.SPLITS.items():
        a1.add_patch(Rectangle((days(a), 0), days(b - a), 1, color=SPLIT_COL[s], alpha=0.85, lw=0))
        a1.text(days((a + b) / 2), 0.5, f"{s}\n{(b - a) // 96} d", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    for k, lab in ((2 * 96 + 20, "DST fall-back\n(8 bins masked)"), (366 * 96 + 20, "DST fall-back"), (40800, "2025-12-31 UTC\n(96 bins masked)")):
        a1.annotate(lab, (days(k), 1.0), (days(k), 1.55), ha="center", fontsize=7, color=S.INK2,
                    arrowprops=dict(arrowstyle="-", color=S.INK2, lw=0.7))
    a1.set_xlim(0, spec.T_STEPS / 96); a1.set_ylim(0, 1.9); a1.set_yticks([]); a1.grid(False)
    ticks = [0, 61, 120, 181, 242, 304, 365, 426]
    a1.set_xticks(ticks); a1.set_xticklabels(["2024-11-01", "2025-01-01", "2025-03-01", "2025-05-01", "2025-07-01", "2025-09-01", "2025-11-01", "2026-01-01"], fontsize=7)
    a1.set_title("Chronological split: train [0, 29,184) · validation [29,184, 35,040) · test [35,040, 40,896)", loc="left")
    a1.spines["left"].set_visible(False)

    t = 29184; L = 8
    yrow = {"history": 5.0, "h=1 (15 min)": 4.0, "h=2 (30 min)": 3.2, "h=4 (60 min)": 2.4, "h=12 (180 min)": 1.6}
    for r in range(t - L, t):
        a2.add_patch(Rectangle((r - t, yrow["history"] - 0.3), 0.92, 0.6, color=S.BLUE, alpha=0.75, lw=0))
        a2.plot(r + 1 - t, yrow["history"] + 0.45, "v", color=S.INK, ms=4)
    a2.text(-L - 0.3, yrow["history"], "history rows r = t−L … t−1:\nflow bin [r, r+1) + status as-of r+1 (▼)", ha="right", va="center", fontsize=7.5)
    for (lab, y), h in zip(list(yrow.items())[1:], spec.HORIZONS):
        a2.add_patch(Rectangle((0, y - 0.22), h, 0.44, color=S.ORANGE, alpha=0.18, lw=0))
        a2.add_patch(Rectangle((h - 1, y - 0.22), 0.92, 0.44, color=S.ORANGE, lw=0))
        a2.plot(h, y + 0.36, "D", color=S.AQUA, ms=5, mec="white")
        a2.text(-0.3, y, f"{lab}: bin {t + h - 1:,}", ha="right", va="center", fontsize=7.5)
    a2.axvline(0, color=S.INK, lw=1.2)
    a2.text(0.05, 5.75, "origin t = 29,184 (2025-09-01 00:00 UTC), first validation origin", fontsize=7.5, va="bottom")
    a2.axvspan(-L - 0.5, 0, color=S.SPLIT_SHADE["train"], zorder=0); a2.axvspan(0, 13, color=S.SPLIT_SHADE["validation"], zorder=0)
    a2.text(-L + 0.1, 0.7, "train (genuine past, allowed as history)", fontsize=7, color=S.INK2)
    a2.text(0.2, 0.7, "validation targets", fontsize=7, color=S.INK2)
    a2.set_xlim(-L - 9, 13); a2.set_ylim(0.4, 6.2); a2.set_yticks([])
    xt = np.arange(-L, 13, 2); a2.set_xticks(xt); a2.set_xticklabels([f"{x:+d}" if x else "t" for x in xt])
    a2.set_xlabel("Steps relative to origin t (15 min)"); a2.grid(axis="y", visible=False)
    a2.set_title("Input/target alignment at the train→validation boundary", loc="left")
    hs = [Rectangle((0, 0), 1, 1, color=S.BLUE, alpha=0.75), Rectangle((0, 0), 1, 1, color=S.ORANGE),
          Rectangle((0, 0), 1, 1, color=S.ORANGE, alpha=0.18),
          plt.Line2D([], [], marker="D", ls="", color=S.AQUA, mec="white"), plt.Line2D([], [], marker="v", ls="", color=S.INK)]
    a2.legend(hs, ["input flow bin", "future-bin target (primary)", "cumulative-target span (secondary)", "status target instant t+h",
                   "status input instant"], loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3, fontsize=7.5)
    S.save(fig, out / "fig12_forecast_alignment", SRC + " Schematic uses the real grid indices.")


def fig_targets(ev, out):
    st = json.loads((ev / "target_stats.json").read_text(encoding="utf-8"))
    edges = np.array(st["train"]["hist_edges"])
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.4), gridspec_kw=dict(wspace=0.38))
    lab = [f"{a}" if b - a == 1 else f"{a}–{b - 1}" for a, b in zip(edges[:-1], edges[1:])]; lab[-1] = f"≥{edges[-2]}"
    x = np.arange(len(lab))
    ax = axs[0]
    hb = np.array(st["train"]["flows"]["1"]["bin"][0], float)
    ax.bar(x - 0.3, hb / hb.sum(), 0.2, color=S.GRAY, label="future bin (any h)")
    for j, (h, c) in enumerate(zip(("2", "4", "12"), (S.SEQ_BLUES[2], S.SEQ_BLUES[4], S.SEQ_BLUES[6]))):
        hc = np.array(st["train"]["flows"][h]["cum"][0], float)
        ax.bar(x - 0.1 + 0.2 * j, hc / hc.sum(), 0.2, color=c, label=f"cumulative, {int(h) * 15} min")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(lab, rotation=60, fontsize=6.5)
    ax.set_xlabel("Departures per station"); ax.set_ylabel("Share of station-origin targets")
    ax.set_title("Target distribution (train)", loc="left")
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=2)
    for ax, key, ttl in ((axs[1], "zero", "Share of zero targets"), (axs[2], "mean", "Mean target (trips/station)")):
        for split, ls in (("train", "-"), ("validation", "--")):
            H = [1, 2, 4, 12]
            for kind, col in (("bin", S.GRAY), ("cum", S.BLUE)):
                v = [np.mean(st[split]["flows"][str(h)][f"{kind}_{key}"]) for h in H]
                ax.plot([h * 15 for h in H], v, ls, marker="o", ms=4, color=col,
                        label=f"{'future bin' if kind == 'bin' else 'cumulative'} · {split}")
        ax.set_xscale("log"); ax.set_xticks([15, 30, 60, 180]); ax.set_xticklabels(["15", "30", "60", "180"])
        ax.minorticks_off(); ax.set_xlabel("Horizon (min)"); ax.set_title(ttl, loc="left")
    axs[1].legend(fontsize=6.5, loc="lower left")
    fig.text(0.0, -0.32, SRC + " Mean over departures and arrivals; 1,500 sampled origins per split; valid targets only; test not read.", fontsize=6.5, color=S.INK2, ha="left", va="top")
    S.save(fig, out / "fig13_target_distributions")


def fig_status(ev, out):
    st = json.loads((ev / "target_stats.json").read_text(encoding="utf-8"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw=dict(width_ratios=[1, 1.5], wspace=0.3))
    cls = spec.STATUS_CLASSES
    for j, split in enumerate(("train", "validation")):
        c = np.array(st[split]["class_counts"], float); sh = c / c.sum()
        left = 0
        for k, name in enumerate(cls):
            a1.barh(j, sh[k], left=left, color=S.CLASS_COLORS[name], height=0.55, edgecolor="white", lw=1.5,
                    label=name if j == 0 else None)
            if name != "normal":
                a1.text(left + sh[k] / 2, j + 0.31, f"{100 * sh[k]:.1f}%", ha="center", fontsize=7)
            left += sh[k]
        a1.text(1.01, j, f"n={int(c.sum()) / 1e6:.1f} M", va="center", fontsize=7)
    a1.set_yticks([0, 1]); a1.set_yticklabels(["train", "validation"]); a1.set_xlim(0, 1.18); a1.set_xlabel("Share of valid status labels")
    a1.set_ylim(-0.45, 2.0)
    a1.set_title("Class imbalance", loc="left"); a1.legend(loc="upper left", ncol=3, fontsize=7); a1.grid(False)
    H = np.array(spec.HORIZONS) * 15
    for split, ls in (("train", "-"), ("validation", "--")):
        p = st[split]["persistence"]
        for k, name in enumerate(cls):
            a2.plot(H, [p[str(h)]["by_class"][k] for h in spec.HORIZONS], ls, marker="o", ms=4, color=S.CLASS_COLORS[name],
                    label=f"{name} · {split}")
    a2.set_xscale("log"); a2.set_xticks(list(H)); a2.set_xticklabels([str(h) for h in H]); a2.minorticks_off()
    a2.set_xlabel("Horizon (min)"); a2.set_ylabel("P(class at t+h = class at t)")
    a2.set_title("Persistence: rare states decay quickly with horizon", loc="left"); a2.legend(fontsize=6.5, ncol=2)
    S.save(fig, out / "fig14_status_imbalance_persistence", SRC + " Valid labels (24 h freshness, operational); pairs with both labels valid; test not read.")


def fig_populations(ev, out):
    p = pd.read_csv(ev / "population_sizes.csv")
    p = p[(p.flow_target != "cumulative")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.7), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.35]))
    H = np.array(spec.HORIZONS)
    for split in ("train", "validation", "test"):
        for task, ls in (("flows", "-"), ("status", "--")):
            q = p[(p.split == split) & (p.task == task)].sort_values("horizon_steps")
            for pop, mk in (("full", "o"), ("operational", "s")):
                if task == "status" and pop == "operational":
                    continue
                a1.plot(q.horizon_min, 100 * q[pop] / q.potential, ls, marker=mk, ms=4, color=SPLIT_COL[split],
                        label=f"{split} · {task} · {pop}" + (" (= full)" if task == "status" else ""))
    a1.set_xscale("log"); a1.set_xticks(H * 15); a1.set_xticklabels([str(h) for h in H * 15]); a1.minorticks_off()
    a1.set_xlabel("Horizon (min)"); a1.set_ylabel("Valid targets (% of station-origins)")
    a1.set_title("Target coverage by split and horizon", loc="left")
    a1.legend(fontsize=6.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    q = p[p.horizon_steps == 1]
    pops = ["dis_reported_affected", "dis_reported_neighbor", "dis_confirmed_affected", "dis_confirmed_neighbor", "dis_any_affected", "dis_any_neighbor"]
    labs = ["reported at t\naffected", "reported at t\nneighbour", "confirmed*\naffected", "confirmed*\nneighbour", "any tier*\naffected", "any tier*\nneighbour"]
    x = np.arange(len(pops)); w = 0.13
    for j, split in enumerate(("train", "validation", "test")):
        for k, (task, alpha) in enumerate((("flows", 1.0), ("status", 0.45))):
            r = q[(q.split == split) & (q.task == task)].iloc[0]
            v = [r[c] if r[c] > 0 else np.nan for c in pops]
            a2.bar(x + (j * 2 + k - 2.5) * w, v, w, color=SPLIT_COL[split], alpha=alpha, label=f"{split} · {task}")
    a2.set_yscale("log"); a2.set_ylim(top=a2.get_ylim()[1] * 6); a2.set_xticks(x); a2.set_xticklabels(labs, fontsize=6.8); a2.set_ylabel("Targets at h = 15 min (log)")
    a2.set_title("Disruption populations (evaluation only)", loc="left"); a2.legend(fontsize=6, ncol=3, loc="upper left")
    fig.text(0.0, -0.36, SRC + " Test shows mask/population counts only (no outcomes used for selection).\nAffected-station status labels are undefined during closures (no bar = 0 targets).\n*Outcome-conditioned validation tiers (sensitivity); 'reported at t' = input-visible closure flag at the origin (primary).",
             fontsize=6.5, color=S.INK2, ha="left", va="top")
    S.save(fig, out / "fig15_evaluation_populations")


def fig_service(ev, cache, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.3))
    norm = json.loads((cache / "static/norm_stats.json").read_text(encoding="utf-8"))
    act = np.load(cache / "static/static_features.npy")[:, norm["static_names"].index("log_train_activity")]
    i = norm["static_names"].index("log_train_activity")
    act = np.expm1(act * norm["static_raw_std"][i] + norm["static_raw_mean"][i])
    for split, col in (("train", S.BLUE), ("validation", S.AQUA)):
        f = np.load(ev / f"station_full_vs_operational_{split}.npy")[:, 0]          # h=1 (2, N)
        lost = 100 * (f[0] - f[1]) / f[0]
        z = lost > 0
        a1.scatter(act[z], lost[z], s=9, color=col, alpha=0.75, lw=0, label=f"{split}: {z.sum()} stations affected")
        srt = np.sort(lost)[::-1]
        a2.plot(np.arange(1, len(srt) + 1), srt, color=col, label=split)
    a1.set_xscale("log"); a1.set_yscale("log"); a1.set_xlabel("Training activity (trips, Nov 2024–Aug 2025)")
    a1.set_ylabel("Flow targets removed by service mask (%)"); a1.set_title("Station-level service-mask impact", loc="left"); a1.legend(fontsize=7)
    a2.set_xscale("log"); a2.set_xlabel("Station rank"); a2.set_ylabel("Targets removed (%)"); a2.set_title("Concentration", loc="left"); a2.legend(fontsize=7)
    S.save(fig, out / "fig16_service_mask_impact", SRC + " P1 rule (zero trips and no operational fresh status in the UTC day); h = 15 min; test not shown.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", default="evidence/UM-C0-003")
    ap.add_argument("--cache", default="work/UM-C0-003/cache")
    ap.add_argument("--out", default="report/figures/c0")
    a = ap.parse_args()
    S.apply()
    ev, out, cache = Path(a.evidence), Path(a.out), Path(a.cache)
    for name, f in (("alignment", lambda: fig_alignment(out)), ("targets", lambda: fig_targets(ev, out)), ("status", lambda: fig_status(ev, out)),
                    ("populations", lambda: fig_populations(ev, out)), ("service", lambda: fig_service(ev, cache, out))):
        f(); print("ok", name)


if __name__ == "__main__":
    main()
