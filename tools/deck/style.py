"""Shared chart style for the status deck (same look as charts_v3.py)."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(os.path.expanduser("~/Documents/research/deck_assets")); OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, NAVY, GRAY = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#104281", "#a8a7a2")
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False})


def bars(ax, groups, series, colors, labels, refs=None, ymax=100):
    n = len(series); w = 0.8 / n; x = np.arange(len(groups))
    for i, (vals, col, lab) in enumerate(zip(series, colors, labels)):
        xs = x - 0.4 + w * (i + 0.5)
        ax.bar(xs, [np.nan if v is None else v for v in vals], w - 0.03, color=col, label=lab, zorder=3)
        for xi, v in zip(xs, vals):
            if v is not None:
                ax.text(xi, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=9.5, color=INK)
    for lab, (vals, col) in (refs or {}).items():
        for xi, v in zip(x, vals):
            ax.hlines(v, xi - 0.42, xi + 0.42, colors=col, linestyles="--", lw=1.6, zorder=4)
        ax.plot([], [], "--", color=col, label=lab)
    ax.set_xticks(x, groups); ax.set_ylim(0, ymax * 1.08)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0); ax.tick_params(length=0)
