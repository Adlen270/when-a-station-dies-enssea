"""UM-C0-002 data-audit figures for the report (C0). Real data only; development outcomes = train/validation.

Test-period information is limited to coverage/mask counts and is labelled as such.

    python -m src.viz.c0_figures --evidence evidence/UM-C0-002 --out report/figures/c0
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.patches import Patch

from src.viz import style as S

N, T, TRAIN, VAL = 1200, 40896, 29184, 35040
BOUNDS = {"train": (0, TRAIN), "validation": (TRAIN, VAL), "test": (VAL, T)}
START = pd.Timestamp("2024-11-01T00:00:00Z")
KM_LAT, KM_LON = 111.195, 111.195 * np.cos(np.radians(40.73))
SRC = "Source: Citi Bike trip archives + CityBikes status archive, processed package v1.0; UM-C0-002."


def ts_of(step):
    return START + pd.to_timedelta(np.asarray(step) * 15, unit="min")


def load_flows(root, upto=VAL):
    months = sorted(p.stem.split("_")[1] for p in (root / "processed_flows").glob("flows_*.npy"))
    parts, n = [], 0
    for m in months:
        a = np.load(root / f"processed_flows/flows_{m}.npy", mmap_mode="r")
        take = min(len(a), upto - n)
        if take <= 0:
            break
        parts.append(np.asarray(a[:take]))
        n += take
    return np.concatenate(parts, axis=0)


def geo_axes(ax):
    ax.set_aspect(KM_LAT / KM_LON)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.grid(False)


def scalebar(ax, lon0, lat0, km=2):
    ax.plot([lon0, lon0 + km / KM_LON], [lat0, lat0], color=S.INK, lw=2)
    ax.text(lon0 + km / KM_LON / 2, lat0 + 0.002, f"{km} km", ha="center", fontsize=7)


def fig_station_map(root, ev, out):
    sel = pd.read_csv(root / "selected_stations_1200.csv")
    pool = pd.read_csv(root / "eligible_station_pool.csv")
    inv = pd.read_csv(root / "station_training_inventory.csv")
    hm = pd.read_csv(root / "historical_station_mapping.csv", dtype=str)
    rule = json.loads((ev / "selection_check.json").read_text(encoding="utf-8"))["inferred_rule"]
    nj = inv[(inv.months_present == 10) & inv.id.isin(hm.id) & ~inv.id.isin(pool.id)]
    other = inv[~inv.id.isin(pool.id) & ~inv.id.isin(nj.id)]
    rest = pool[~pool.id.isin(sel.id)]
    fig, ax = plt.subplots(figsize=(7.2, 7.4))
    ax.scatter(other.longitude, other.latitude, s=4, c=S.LIGHT, marker=".", label=f"Not eligible: <10 training months or unmapped (n={len(other)})", zorder=1)
    ax.scatter(nj.longitude, nj.latitude, s=9, c=S.GRAY, marker="x", lw=0.6, label=f"Eligible-pool exclusion, NJ codes JC/HB (n={len(nj)})", zorder=2)
    ax.scatter(rest.longitude, rest.latitude, s=7, facecolor="none", edgecolor=S.GRAY, lw=0.5, label=f"Eligible pool, not selected (n={len(rest)})", zorder=2)
    sc = ax.scatter(sel.longitude, sel.latitude, s=8, c=sel.total_activity / 304, cmap=ListedColormap(S.SEQ_BLUES[1:]),
                    norm=LogNorm(vmin=8, vmax=900), lw=0, zorder=3, label=f"Selected (n={len(sel)})")
    th = np.linspace(0, 2 * np.pi, 361)
    ax.plot(rule["anchor_lon"] + rule["radius_km"] / KM_LON * np.cos(th), rule["anchor_lat"] + rule["radius_km"] / KM_LAT * np.sin(th),
            color=S.ORANGE, lw=1, ls="--", zorder=4, label=f"Inferred rule: {rule['radius_km']:.2f} km radius, activity ≥ 2,400 trips")
    ax.scatter([rule["anchor_lon"]], [rule["anchor_lat"]], marker="*", s=120, c=S.ORANGE, edgecolor="white", lw=0.8, zorder=5,
               label=f"Anchor (inferred): {rule['anchor_name']}")
    cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.02)
    cb.set_label("Mean daily trips (dep+arr), training Nov 2024–Aug 2025")
    geo_axes(ax)
    ax.set_xlim(-74.10, -73.83); ax.set_ylim(40.62, 40.90)
    scalebar(ax, -73.875, 40.63)
    ax.set_title("Station population and the 1,200-station study network")
    ax.legend(loc="upper left", fontsize=6.8, markerscale=1.5, frameon=True, facecolor="white", edgecolor=S.LIGHT, framealpha=0.95)
    S.save(fig, out / "fig01_station_selection_map", SRC + " Selection rule reverse-engineered (exact reproduction), not documented upstream.")


def fig_od_graph(root, out):
    sel = pd.read_csv(root / "selected_stations_1200.csv").sort_values("node_index")
    od = np.load(root / "processed_flows/OD_training_counts.npy").astype(np.int64)
    self_share = np.trace(od) / od.sum()
    sym = od + od.T
    iu = np.triu_indices(N, 1)
    w = sym[iu]
    k = 2500
    top = np.argsort(w)[-k:]
    i, j, ww = iu[0][top], iu[1][top], w[top]
    xy = sel[["longitude", "latitude"]].to_numpy()
    segs = np.stack([xy[i], xy[j]], axis=1)
    fig, axs = plt.subplots(1, 2, figsize=(11, 6.2), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    lw = 0.2 + 2.2 * (ww - ww.min()) / (ww.max() - ww.min())
    order = np.argsort(ww)
    ax.add_collection(LineCollection(segs[order], linewidths=lw[order], colors=S.BLUE, alpha=0.35))
    strength = sym.sum(1) - np.diag(sym)
    ax.scatter(xy[:, 0], xy[:, 1], s=2 + 30 * strength / strength.max(), c=S.INK2, lw=0, zorder=3)
    geo_axes(ax); ax.set_xlim(xy[:, 0].min() - 0.005, xy[:, 0].max() + 0.005); ax.set_ylim(xy[:, 1].min() - 0.005, xy[:, 1].max() + 0.005)
    scalebar(ax, xy[:, 0].min() + 0.003, xy[:, 1].min() + 0.003)
    ax.set_title(f"Training OD graph: strongest {k:,} undirected station pairs")
    ax2 = axs[1]
    d = np.hypot((xy[:, None, 1] - xy[None, :, 1]) * KM_LAT, (xy[:, None, 0] - xy[None, :, 0]) * KM_LON)
    bins = np.arange(0, 15.5, 0.5)
    off = ~np.eye(N, dtype=bool)
    h_trips, _ = np.histogram(d[off], bins=bins, weights=od[off])
    h_pairs, _ = np.histogram(d[off], bins=bins)
    ax2.bar(bins[:-1], h_trips / od[off].sum() * 100, width=0.46, align="edge", color=S.BLUE, label="Share of inter-station trips")
    ax2.plot(bins[:-1] + 0.25, h_pairs / off.sum() * 100, color=S.ORANGE, marker="o", ms=3, label="Share of station pairs")
    ax2.set_xlabel("Distance between stations (km, equirectangular approximation)"); ax2.set_ylabel("Percent")
    ax2.set_title("Trips are short-range relative to the network extent")
    ax2.legend(loc="upper right")
    nz = np.count_nonzero(od)
    ax2.text(0.98, 0.70, f"OD trips (both ends in train): {od.sum():,}\nnonzero directed pairs: {nz:,} ({nz / N**2:.1%})\n"
             f"same-station round trips: {self_share:.1%}", transform=ax2.transAxes, ha="right", fontsize=7.5, color=S.INK)
    S.save(fig, out / "fig02_training_od_graph", SRC + " OD counts use trips whose start and end bins are both in the training split.")


def fig_coverage(ev, out):
    ts = pd.read_csv(ev / "status_timeseries.csv.gz", usecols=["step", "known", "class_valid", "new_obs", "flow_valid"])
    st = json.loads((ev / "status_audit.json").read_text(encoding="utf-8"))
    day = ts.step // 96
    g = ts.groupby(day).agg(class_valid=("class_valid", "mean"), new_obs=("new_obs", "mean"), flow_valid=("flow_valid", "mean"))
    x = ts_of(g.index.to_numpy() * 96)
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
    for ax in axs:
        S.shade_splits(ax, ts_of, BOUNDS, labels=(ax is axs[0]))
    axs[0].plot(x, g.class_valid / N * 100, color=S.BLUE, label="Status label valid (classification mask, ≤24 h)")
    axs[0].plot(x, g.flow_valid * 100, color=S.AQUA, lw=1.2, label="Flow time bin valid")
    axs[0].set_ylabel("Daily mean coverage (%)"); axs[0].set_ylim(80, 101)
    axs[0].legend(loc="lower left")
    axs[0].set_title("Coverage of the 1,200-station grid (masks only; no outcomes)")
    axs[1].plot(x, g.new_obs, color=S.INK2, lw=1)
    for gp in st["network_scraper_gaps"]["gaps"]:
        a, b = pd.Timestamp(gp["start_utc"]), pd.Timestamp(gp["end_utc"])
        axs[1].axvspan(a, b + pd.Timedelta(hours=6), color=S.ORANGE, alpha=0.6, lw=0)
    axs[1].plot([], [], color=S.ORANGE, lw=6, alpha=0.6, label="Network-wide status-feed gap (≥1 h with <1% stations updating)")
    axs[1].set_ylabel("Stations with a new\nobservation per 15 min")
    axs[1].legend(loc="lower left")
    axs[1].set_xlabel("UTC date")
    S.save(fig, out / "fig03_coverage_timeline", SRC + " Gap bands widened by 6 h for visibility; exact intervals in status_audit.json. Test shown as coverage only.")


def fig_presence_heatmap(ev, out):
    sm = pd.read_csv(ev / "station_month_presence_activity.csv", dtype={"month": str})
    rid = pd.read_csv(ev / "reidentification_candidates.csv", dtype={"month": str}).fillna("")
    hit = rid[rid.status_same_nuid_other_id != ""]
    re_id = set(zip(hit.node_index, hit.month))
    flagged = sorted(set(sm[(sm.status_absent | sm.zero_trips)].node_index))
    months = sorted(sm.month.unique())
    idx = sm.set_index(["node_index", "month"])
    code = np.zeros((len(flagged), len(months)), int)
    for r, i in enumerate(flagged):
        for c, m in enumerate(months):
            x = idx.loc[(i, m)]
            if (i, m) in re_id:
                code[r, c] = 3
            elif x.status_absent and x.zero_trips:
                code[r, c] = 1
            elif x.status_absent or x.zero_trips:
                code[r, c] = 2
    fig, ax = plt.subplots(figsize=(7.6, 8.4))
    ax.imshow(code, cmap=ListedColormap(["#f5f5f5", S.ORANGE, S.AQUA, S.BLUE]), norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4),
              aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(months)), [f"{m[:4]}-{m[4:]}" for m in months], rotation=60, fontsize=7)
    ax.set_yticks(range(len(flagged)), flagged, fontsize=5.5)
    ax.set_ylabel("Node index (stations with ≥1 flagged month)")
    ax.grid(False)
    for xb in (9.5, 11.5):
        ax.axvline(xb, color=S.INK, lw=1)
    for xc, lab in ((4.5, "train"), (10.5, "validation"), (12.5, "test")):
        ax.text(xc, -1.2, lab, ha="center", fontsize=8)
    ax.legend(handles=[Patch(color=S.ORANGE, label="No status observations and zero trips\n(station out of service or replaced)"),
                       Patch(color=S.AQUA, label="Only one source absent\n(status present & zero trips, or reverse)"),
                       Patch(color=S.BLUE, label="Status re-identified: new CityBikes id,\nsame native id, trips continue"),
                       Patch(facecolor="#f5f5f5", edgecolor=S.LIGHT, label="Present in both sources")],
              loc="center", bbox_to_anchor=(0.36, 0.40), fontsize=7, frameon=True, facecolor="white", edgecolor=S.LIGHT)
    ax.set_title("Station-month presence anomalies (status archive vs raw trips)", pad=16)
    S.save(fig, out / "fig04_station_month_presence", SRC + " Integrity view; no outcome magnitudes shown.")


def fig_temporal_patterns(root, out):
    f = load_flows(root, VAL)
    valid = np.load(root / "processed_flows/flow_time_valid.npy")[:VAL]
    dep = f[:, :, 0].sum(1).astype(float); arr = f[:, :, 1].sum(1).astype(float)
    dep[~valid] = np.nan; arr[~valid] = np.nan
    loc = ts_of(np.arange(VAL)).tz_convert("America/New_York")
    df = pd.DataFrame(dict(dep=dep, arr=arr, how=loc.dayofweek * 24 + loc.hour + loc.minute / 60,
                           date=loc.date, split=np.where(np.arange(VAL) < TRAIN, "train", "validation")))
    tr = df[df.split == "train"]
    fig, axs = plt.subplots(2, 1, figsize=(10, 7.0), gridspec_kw=dict(hspace=0.45))
    prof = tr.groupby("how")[["dep", "arr"]].mean() * 4
    axs[0].plot(prof.index, prof.dep, color=S.BLUE, label="Departures")
    axs[0].plot(prof.index, prof.arr, color=S.ORANGE, lw=1.1, ls="--", label="Arrivals")
    axs[0].set_xticks(np.arange(0, 169, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", ""], ha="left")
    axs[0].set_xlim(0, 168); axs[0].set_ylabel("Network trips per hour\n(mean, 1,200 stations)")
    axs[0].set_xlabel("Local time (America/New_York), hour of week")
    axs[0].set_title("Weekly demand profile: commuter peaks on weekdays, midday peak at weekends (training split)")
    axs[0].legend(loc="upper right")
    daily = df.groupby(["date", "split"]).agg(dep=("dep", "sum"), n=("dep", "size")).reset_index()
    daily = daily[daily.n >= 92]  # drop partial local days at grid edges and at the split boundary
    for s, c in (("train", S.BLUE), ("validation", S.AQUA)):
        m = daily[daily.split == s]
        axs[1].plot(pd.to_datetime(m.date), m.dep / 1000, color=c, lw=1.0, label=s)
    axs[1].set_ylabel("Daily departures (thousands)"); axs[1].set_xlabel("Local date")
    axs[1].set_title("Daily departures: strong seasonality across the chronological split")
    axs[1].legend(loc="upper left")
    S.save(fig, out / "fig05_temporal_patterns", SRC + " Invalid (DST-ambiguous) bins excluded; partial local days dropped. Test outcomes withheld.")


def fig_status_patterns(root, out):
    cl = np.load(root / "processed_status/status_class.npy", mmap_mode="r")
    cv = np.load(root / "processed_quality/classification_valid_24h.npy", mmap_mode="r")
    sel = pd.read_csv(root / "selected_stations_1200.csv").sort_values("node_index")
    hour = ts_of(np.arange(TRAIN)).tz_convert("America/New_York").hour.to_numpy()
    cnt = np.zeros((24, 3)); empty_rate = np.zeros(N); full_rate = np.zeros(N)
    for i in range(N):
        c = np.asarray(cl[i, :TRAIN]); v = np.asarray(cv[i, :TRAIN])
        for k in range(3):
            np.add.at(cnt[:, k], hour[v & (c == k)], 1)
        n = max(v.sum(), 1); empty_rate[i] = (v & (c == 0)).sum() / n; full_rate[i] = (v & (c == 2)).sum() / n
    share = cnt / cnt.sum(1, keepdims=True) * 100
    fig = plt.figure(figsize=(11.5, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.3)
    ax = fig.add_subplot(gs[0])
    ax.plot(range(24), share[:, 0], color=S.ORANGE, marker="o", ms=3, label="Empty")
    ax.plot(range(24), share[:, 2], color=S.AQUA, marker="s", ms=3, label="Full")
    ax.set_xlabel("Local hour"); ax.set_ylabel("Share of valid station-time labels (%)"); ax.set_xticks(range(0, 24, 3))
    ax.set_title("Rare classes by hour (train)")
    ax.legend(loc="center right")
    ax.text(0.98, 0.97, f"Normal: {share[:, 1].min():.0f}–{share[:, 1].max():.0f}% by hour", transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
    xy = sel[["longitude", "latitude"]].to_numpy()
    for k, (rate, name) in enumerate(((empty_rate, "empty"), (full_rate, "full"))):
        a = fig.add_subplot(gs[k + 1])
        sc = a.scatter(xy[:, 0], xy[:, 1], c=rate * 100, s=5, cmap=ListedColormap(S.SEQ_BLUES), vmin=0, vmax=np.percentile(rate * 100, 98), lw=0)
        geo_axes(a); a.set_title(f"Station {name} rate (train)")
        a.set_xticks([-74.0, -73.95, -73.9]); a.tick_params(labelsize=7)
        if k:
            a.set_ylabel("")
        cb = fig.colorbar(sc, ax=a, shrink=0.7, orientation="horizontal", pad=0.12)
        cb.set_label(f"% of valid labels {name}\n(colour capped at P98)", fontsize=7.5)
    S.save(fig, out / "fig06_status_class_patterns", SRC + " Labels: empty = 0 bikes & docks>0, full = bikes>0 & 0 docks, operational & ≤24 h old.")


def fig_unknown_reasons(ev, out):
    r = json.loads((ev / "status_audit.json").read_text(encoding="utf-8"))["unknown_reasons_by_split"]
    keys = [("never_observed_yet", "Before first observation", S.LIGHT), ("stale_over_24h", "Observation > 24 h old", S.ORANGE),
            ("closed_or_not_renting_returning", "Not renting and/or not returning", S.BLUE), ("zero_bikes_zero_docks", "0 bikes and 0 docks", S.AQUA)]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    for y, s in enumerate(["train", "validation", "test"]):
        left = 0
        for k, lab, col in keys:
            v = r[s][k] / r[s]["potential"] * 100
            ax.barh(y, v, left=left, color=col, edgecolor="white", lw=1, label=lab if y == 0 else None, height=0.6)
            left += v
        ax.text(left + 0.05, y, f"{left:.2f}% of {r[s]['potential'] / 1e6:.1f} M cells", va="center", fontsize=7.5)
    ax.set_yticks(range(3), ["train", "validation", "test (mask only)"]); ax.invert_yaxis()
    ax.set_xlabel("Share of potential station-time status labels excluded (%)"); ax.set_xlim(0, 5.5)
    ax.set_title("Why status labels are unavailable (classification mask)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.28), fontsize=7)
    ax.grid(axis="y", visible=False)
    S.save(fig, out / "fig07_label_exclusion_reasons", SRC)


def fig_freshness(ev, out):
    st = json.loads((ev / "status_audit.json").read_text(encoding="utf-8"))
    fu = json.loads((ev / "status_followup.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.7))
    labels = ["<15m", "15–60m", "1–3h", "3–6h", "6–12h", "12–24h", "1–2d", "2–7d", ">7d"]
    for s, c, off in (("train", S.BLUE, -0.2), ("validation", S.AQUA, 0.2)):
        h = np.array(st["observation_age_hist_minutes"][s]); axs[0].bar(np.arange(len(h)) + off, h / h.sum() * 100, width=0.4, color=c, label=s)
    axs[0].set_xticks(range(len(labels)), labels, rotation=45, fontsize=7); axs[0].set_yscale("log")
    axs[0].set_ylabel("% of known station-time cells (log)"); axs[0].set_title("Time since last status change")
    axs[0].legend()
    th = sorted(int(k) for k in fu["freshness_sensitivity_dev"]["train"])
    for s, c in (("train", S.BLUE), ("validation", S.AQUA)):
        d = fu["freshness_sensitivity_dev"][s]; base = d[str(168)]["labels"]
        axs[1].plot(th, [d[str(h)]["labels"] / base * 100 for h in th], color=c, marker="o", ms=3, label=s)
        axs[2].plot(th, [d[str(h)]["empty"] / d[str(h)]["labels"] * 100 for h in th], color=c, marker="o", ms=3, label=f"empty, {s}")
        axs[2].plot(th, [d[str(h)]["full"] / d[str(h)]["labels"] * 100 for h in th], color=c, marker="s", ms=3, ls="--", label=f"full, {s}")
    for a in axs[1:]:
        a.set_xscale("log"); a.set_xticks(th, [f"{h}h" for h in th]); a.axvline(24, color=S.ORANGE, lw=1, ls=":")
        a.set_xlabel("Freshness threshold (max observation age)")
    axs[1].set_ylabel("Labels retained (% of ≤7 d)"); axs[1].set_title("Label retention vs freshness threshold"); axs[1].legend()
    axs[2].set_ylabel("Class share among retained (%)"); axs[2].set_title("Rare-class share vs threshold"); axs[2].legend(fontsize=6.5, ncol=2)
    S.save(fig, out / "fig08_freshness_sensitivity", SRC + " Archive is change-only: age = time since last change, not sensor latency. Dotted line: provisional 24 h threshold.")


def fig_alignment(ev, out):
    a = json.loads((ev / "status_audit.json").read_text(encoding="utf-8"))["alignment"]
    raw = np.loadtxt(ev / "alignment_station_corr.csv.gz", delimiter=",", skiprows=1)
    lags = np.array(a["lags"])
    q1, q3 = np.percentile(raw, [25, 75], axis=0)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.fill_between(lags * 15, q1, q3, color=S.BLUE, alpha=0.2, lw=0, label="Interquartile range over 1,200 stations")
    ax.plot(lags * 15, a["mean_corr"], color=S.BLUE, marker="o", ms=2.5, label="Mean per-station correlation")
    ax.axvline(0, color=S.INK2, lw=0.8, ls=":")
    ax.set_xlabel("Lag of trip bin relative to status change (minutes)"); ax.set_ylabel("Pearson correlation")
    ax.set_title("Status changes align with trips in the same 15-min bin (train only)")
    k = int(np.argmax(a["mean_corr"]))
    ax.annotate(f"peak at lag {lags[k] * 15} min, r = {a['mean_corr'][k]:.2f}", (lags[k] * 15, a["mean_corr"][k]), xytext=(40, a["mean_corr"][k] - 0.1),
                fontsize=7.5, arrowprops=dict(arrowstyle="-", color=S.INK2, lw=0.6))
    ax.legend(loc="upper left")
    S.save(fig, out / "fig09_status_trip_alignment", SRC + " Δbikes over [t,t+15) vs arrivals−departures; all states and bins inside the training split; descriptive timing check only.")


def fig_outage(root, out):
    vo = pd.read_csv(root / "validated_outages.csv", parse_dates=["start", "reopening", "previous_open"])
    sel = pd.read_csv(root / "selected_stations_1200.csv")
    id2node = dict(zip(sel["id"], sel.node_index)); id2name = dict(zip(sel["id"], sel["name"]))
    c = vo[(vo.validation_result == "strongly_supported") & vo.station_id.isin(id2node) & (vo.duration_min.between(600, 2000))
           & (vo.reopening < "2025-08-25")].copy()
    c["act"] = c.departures_before + c.arrivals_before + c.departures_after + c.arrivals_after
    r = c.sort_values("act", ascending=False).iloc[0]
    i = id2node[r.station_id]
    a = int((pd.Timestamp(r.start, tz="UTC") - START) / pd.Timedelta(minutes=15)) - 96
    b = int((pd.Timestamp(r.reopening, tz="UTC") - START) / pd.Timedelta(minutes=15)) + 96
    st = np.asarray(np.load(root / "processed_status/station_states.npy", mmap_mode="r")[i, a:b]).astype(float)
    f = load_flows(root, b)[a:b, i]
    x = ts_of(np.arange(a, b)).tz_convert("America/New_York").tz_localize(None)
    fig, axs = plt.subplots(3, 1, figsize=(9, 6.0), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1, 0.45]))
    s0 = pd.Timestamp(r.start, tz="UTC").tz_convert("America/New_York").tz_localize(None)
    s1 = pd.Timestamp(r.reopening, tz="UTC").tz_convert("America/New_York").tz_localize(None)
    for ax in axs:
        ax.axvspan(s0, s1, color=S.ORANGE, alpha=0.15, lw=0)
    st[st < 0] = np.nan
    axs[0].step(x, st[:, 0], where="post", color=S.BLUE, label="Bikes available")
    axs[0].step(x, st[:, 1], where="post", color=S.AQUA, label="Free docks")
    axs[0].set_ylabel("Count (as-of state)"); axs[0].set_ylim(-1, np.nanmax(st[:, :2]) * 1.35); axs[0].legend(loc="upper center", ncol=2)
    axs[0].set_title(f"Validated outage (training period): {id2name[r.station_id]}, {r.duration_min / 60:.1f} h")
    axs[1].bar(x, f[:, 0], width=0.009, color=S.BLUE, align="edge", label="Departures")
    axs[1].bar(x, -f[:, 1], width=0.009, color=S.ORANGE, align="edge", label="Arrivals (negative)")
    axs[1].set_ylabel("Trips per 15 min"); axs[1].set_ylim(-f[:, 1].max() * 1.1, f[:, 0].max() * 1.7); axs[1].legend(loc="upper center", ncol=2)
    axs[2].step(x, st[:, 4], where="post", color=S.INK, label="renting flag")
    axs[2].step(x, st[:, 5] * 0.9, where="post", color=S.GRAY, ls="--", label="returning flag (×0.9)")
    axs[2].set_yticks([0, 1]); axs[2].set_ylabel("Flag"); axs[2].legend(loc="center left", ncol=2, fontsize=7)
    axs[2].set_xlabel("Local time (America/New_York)")
    S.save(fig, out / "fig10_outage_example", SRC + " Shaded: retrospectively validated closure interval (evaluation-only record; never a model input).")


def fig_stale_closures(ev, out):
    fu = json.loads((ev / "status_followup.json").read_text(encoding="utf-8"))
    cats = ["open", "closed_fresh", "closed_stale"]
    labels = ["Open", "Closed flags,\nobs ≤24 h", "Closed flags,\nobs >24 h (stale)"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for k, (s, c) in enumerate((("train", S.BLUE), ("validation", S.AQUA))):
        v = np.array([fu["dev_share_cells_with_trip_in_bin_ending_at_t"][s][x] or 0 for x in cats]) * 100
        n = [fu["dev_flow_valid_cells"][s][x] for x in cats]
        xs = np.arange(3) + (k - 0.5) * 0.38
        axs[0].bar(xs, v, width=0.38, color=c, label=s)
        for x0, v0, n0 in zip(xs, v, n):
            txt = f"{v0:.1f}%\nn={n0 / 1e6:.1f}M" if n0 >= 1e6 else f"{v0:.2f}%\nn={n0 / 1e3:,.0f}k"
            axs[0].text(x0, v0 + 1, txt, ha="center", fontsize=6.5)
    axs[0].set_xticks(range(3), labels, fontsize=7.5); axs[0].set_ylabel("% of cells with ≥1 trip in the bin ending at t")
    axs[0].set_ylim(0, 70)
    axs[0].set_title("Closure flags agree with trips: stale-closed ≈ no trips")
    axs[0].legend(loc="upper right")
    lab = ["<15m", "15–60m", "1–3h", "3–6h", "6–24h"]
    for k, (s, c) in enumerate((("train", S.BLUE), ("validation", S.AQUA))):
        m = np.array(fu["feed_consistency_by_age_dev"][s])[:5]
        axs[1].plot(range(5), m[:, 1] / np.maximum(m[:, 0], 1) * 100, color=c, marker="o", ms=3, label=s)
    axs[1].set_xticks(range(5), lab)
    axs[1].set_xlabel("Time since last status change (valid labels, ≤24 h)"); axs[1].set_ylabel("% labels with ≥3 trips since last change")
    axs[1].set_title("Feed-consistency probe (input-safe at t)"); axs[1].legend(loc="upper left")
    S.save(fig, out / "fig11_stale_closure_and_feed_consistency",
           SRC + " Closure flags = renting=0 & returning=0 in the as-of state (3 partial-flag cells omitted). Train/validation only.")


FIGS = dict(map=fig_station_map, od=fig_od_graph, coverage=fig_coverage, presence=fig_presence_heatmap, temporal=fig_temporal_patterns,
            status=fig_status_patterns, unknown=fig_unknown_reasons, freshness=fig_freshness, alignment=fig_alignment,
            outage=fig_outage, stale=fig_stale_closures)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("URBAN_MOBILITY_DATA_ROOT"))
    ap.add_argument("--evidence", default="evidence/UM-C0-002")
    ap.add_argument("--out", default="report/figures/c0")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    root, ev, out = Path(args.root), Path(args.evidence), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    S.apply()
    kw = dict(root=root, ev=ev, out=out)
    for name, fn in FIGS.items():
        if args.only and name not in args.only:
            continue
        fn(*[kw[a] for a in fn.__code__.co_varnames[:fn.__code__.co_argcount]])
        print("ok", name, flush=True)


if __name__ == "__main__":
    main()
