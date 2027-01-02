"""Shared figure style for the report (validated categorical slots 1-3 of the dataviz reference palette)."""

import matplotlib as mpl
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, LIGHT, INK, INK2 = "#8c8c8c", "#d9d9d9", "#191919", "#666666"
SEQ_BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SPLIT_SHADE = {"train": "#ffffff", "validation": "#eef4fb", "test": "#f3f3f3"}
CLASS_COLORS = {"empty": ORANGE, "normal": BLUE, "full": AQUA}


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6, "font.family": "DejaVu Sans"})


def save(fig, path_stem, source_note=None):
    if source_note:
        fig.text(0.0, -0.06, source_note, fontsize=6.5, color=INK2, ha="left", va="top")
    fig.savefig(f"{path_stem}.png")
    fig.savefig(f"{path_stem}.pdf")
    plt.close(fig)


def shade_splits(ax, x_of, bounds, labels=True, y=0.98):
    """bounds: dict split -> (start, end) in data coordinates; x_of maps step index to x."""
    for s, (a, b) in bounds.items():
        ax.axvspan(x_of(a), x_of(b), color=SPLIT_SHADE[s], zorder=0, lw=0)
        if labels:
            ax.text(x_of(a), y, f" {s}", transform=ax.get_xaxis_transform(), fontsize=7, color=INK2, va="top")
