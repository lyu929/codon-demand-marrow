"""Figure 2: are these groups the cell types they claim to be?

A dot plot of known lineage markers. Dot size is the share of cells with any
read of the gene, colour is the mean scaled across cell types -- both are
needed, because Smart-seq2 dropout means a gene can be strongly expressed in
the cells that have it and still be detected in only half of them.

Scaling per gene rather than globally is what makes the plot readable: marker
genes span orders of magnitude in absolute expression, and the question here is
which type expresses each marker most, not how abundant the marker is.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from ..config import Config
from ..pipeline import expression_matrix
from .style import colour_tick_labels, pretty, save

__all__ = ["draw"]

DOT_SCALE = 42


def draw(config: Config, results: dict[str, Any]) -> str:
    cells = results["cells"]
    types = cells["cell_types"]
    markers = config.cell_types.marker_genes
    row_order = config.cell_types.figure_row_order or types.ordered_names

    expression = expression_matrix(cells)
    short_label = types.short_labels(cells["label"])

    missing = [gene for gene in markers if gene not in expression.columns]
    if missing:
        raise ValueError(f"marker genes not in the expression matrix: {missing}")

    mean_expr = np.zeros((len(row_order), len(markers)))
    fraction = np.zeros((len(row_order), len(markers)))
    for row, name in enumerate(row_order):
        in_type = short_label == name
        for col, gene in enumerate(markers):
            values = expression[gene].values[in_type]
            mean_expr[row, col] = values.mean()
            fraction[row, col] = (values > 0).mean()

    lowest = mean_expr.min(axis=0)
    highest = mean_expr.max(axis=0)
    span = np.where(highest > lowest, highest - lowest, 1.0)
    scaled = (mean_expr - lowest) / span

    fig, ax = plt.subplots(figsize=(6.5, 2.45))
    col_grid, row_grid = np.meshgrid(range(len(markers)), range(len(row_order)))
    dots = ax.scatter(
        col_grid,
        row_grid,
        s=fraction * DOT_SCALE,
        c=scaled,
        cmap="Blues",
        edgecolor="#555555",
        lw=0.3,
        vmin=0,
        vmax=1,
    )

    ax.set_xticks(
        range(len(markers)),
        markers,
        rotation=60,
        ha="right",
        rotation_mode="anchor",
        style="italic",
    )
    ax.set_yticks(range(len(row_order)), [pretty(name) for name in row_order])
    ax.invert_yaxis()
    ax.margins(0.03, 0.05)
    colour_tick_labels(
        ax.get_yticklabels(), row_order, types.group_of, config.cell_types.group_colors
    )

    colorbar = fig.colorbar(
        dots, ax=ax, fraction=0.025, pad=0.02, shrink=0.5, anchor=(0, 0)
    )
    colorbar.set_label("scaled mean", fontsize=7)

    # Empty dots carrying only the size legend.
    for share in (0.1, 0.5, 1):
        ax.scatter([], [], s=share * DOT_SCALE, c="#888888", label=f"{share:.0%}")
    ax.legend(
        title="% cells",
        loc="upper left",
        bbox_to_anchor=(1.0, 1.03),
        title_fontsize=7,
        handletextpad=0.3,
    )

    fig.tight_layout()
    return save(fig, config.paths.figures / "fig2_markers.png")
