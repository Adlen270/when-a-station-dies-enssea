"""C1 figure helpers (dataviz reference palette via src.viz.style; PNG + PDF; data-derived only)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm

from src.viz import style as S

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]   # fixed slot order
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd"] + S.SEQ_BLUES)
DIV = LinearSegmentedColormap.from_list("div_blue_red", ["#0e3d7e", "#338ced", "#efefef", "#f0817f", "#b3202a"])
HCOL = dict(zip((1, 2, 4, 12), ["#9dc8f7", "#519ced", "#1b64be", "#0e3d7e"]))           # ordinal horizon ramp
HLAB = {1: "15 min", 2: "30 min", 4: "60 min", 12: "180 min"}
KM_LAT, KM_LON = 111.195, 111.195 * np.cos(np.radians(40.73))
NOTE = "UM-C1 · training period only (2024-11-01 to 2025-08-31 UTC); discovery = first 203 days, confirmation = last 101 days."


def setup():
    S.apply()


def save(fig, figdir, name, note=NOTE):
    """PNG + PDF; the source note is placed below the lowest drawn artist (never over tick labels)."""
    if note:
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        y0 = bb.y0 / fig.bbox_inches.height
        fig.text(0.0, y0 - 0.02, note, fontsize=6.5, color=S.INK2, ha="left", va="top", wrap=False)
    S.save(fig, str(figdir / name), None)
    return name


def geo(ax, lat, lon, c="#d9d9d9", s=3, **kw):
    ax.scatter(lon, lat, s=s, c=c, lw=0, **kw)
    ax.set_aspect(KM_LAT / KM_LON)
    ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)


def lag_axis(ax, unit="hours"):
    ax.set_xscale("log")
    ticks = [0.25, 1, 3, 6, 12, 24, 48, 168]
    ax.set_xticks(ticks); ax.set_xticklabels(["15m", "1h", "3h", "6h", "12h", "1d", "2d", "7d"])
    ax.set_xlabel("Lag")


def band(ax, x, med, q, color, label, ls="-"):
    ax.plot(x, med, color=color, label=label, ls=ls)
    if q is not None:
        ax.fill_between(x, q[0], q[1], color=color, alpha=0.15, lw=0)


def small_multiple_map(fig, axes, lat, lon, labels, title_fmt="group {g} (n={n})"):
    for g, ax in enumerate(axes):
        geo(ax, lat, lon, c="#e3e3e3", s=2)
        m = labels == g
        ax.scatter(lon[m], lat[m], s=4, c=CAT[g % len(CAT)], lw=0)
        ax.set_title(title_fmt.format(g=g, n=int(m.sum())), fontsize=8)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
