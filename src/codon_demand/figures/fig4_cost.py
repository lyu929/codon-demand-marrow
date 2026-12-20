"""Figure 4: is the cost difference a property of the cell type or of a few genes?

Three bars per cell type -- all genes, and with the most abundant 50 and 100
removed -- next to each other rather than in three panels. The control and the
main result have to be read together: a type whose bar collapses when its top
genes go was never a statement about the cell type.

Heights are percentages against the average type, because the absolute dwell
time scale is arbitrary. Error bars are bootstrap intervals over cells, so they
show sampling noise within a type and not mouse-to-mouse variation.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from ..config import Config
from .style import colour_tick_labels, pretty, save

__all__ = ["draw"]

BAR_WIDTH = 0.27
BAR_COLORS = ["#1B2A49", "#5B8DB8", "#BFD7EA"]


def _bar_label(n_removed: int) -> str:
    return "all genes" if n_removed == 0 else f"top {n_removed} genes removed"


def draw(config: Config, results: dict[str, Any]) -> str:
    cells, cost_out = results["cells"], results["cost"]
    types = cells["cell_types"]
    cost = cost_out["cost"]
    intervals = cost_out["intervals"]
    removed = config.statistics.genes_removed
    group_colors = config.cell_types.group_colors

    # Fastest to slowest with all genes, so the eye can follow one ordering.
    sorted_names = list(cost[0].sort_values().index)
    sorted_rows = [types.names.index(name) for name in sorted_names]
    x = np.arange(len(sorted_names))
    offsets = np.linspace(-1, 1, len(removed)) * BAR_WIDTH if len(removed) > 1 else [0]

    fig, ax = plt.subplots(figsize=(6.5, 2.2))
    for k, n_removed in enumerate(removed):
        average = cost[n_removed].mean()
        height = (cost[n_removed].values[sorted_rows] / average - 1) * 100
        limits = (intervals[n_removed][:, sorted_rows] / average - 1) * 100
        ax.bar(
            x + offsets[k],
            height,
            BAR_WIDTH,
            color=BAR_COLORS[k % len(BAR_COLORS)],
            edgecolor="#1B2A49",
            lw=0.3,
            yerr=np.abs(limits - height),
            error_kw=dict(lw=0.6, ecolor="#666666"),
            label=_bar_label(n_removed),
        )

    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(
        x,
        [pretty(name) for name in sorted_names],
        rotation=40,
        ha="right",
        rotation_mode="anchor",
    )
    colour_tick_labels(ax.get_xticklabels(), sorted_names, types.group_of, group_colors)
    ax.set_ylabel("cost vs average (%)\nfaster $\\leftarrow$  $\\rightarrow$ slower")
    ax.margins(x=0.01)
    ax.legend(loc="upper left", ncol=1)

    # Key for the tick-label colours, in place of a second legend.
    key_style = dict(transform=ax.transAxes, ha="right", fontsize=7)
    ax.text(0.985, 0.305, "label colour:", color="black", **key_style)
    for i, (group, colour) in enumerate(group_colors.items()):
        ax.text(0.985, 0.220 - i * 0.085, group, color=colour, **key_style)

    fig.tight_layout()
    return save(fig, config.paths.figures / "fig4_cost.png")
