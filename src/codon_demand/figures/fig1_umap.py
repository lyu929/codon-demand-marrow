"""Figure 1: does the pipeline recover the known cell types?

The same UMAP twice, coloured by the published labels and by this project's
clusters. One embedding, two colourings -- so any difference the reader sees is
a difference in labelling, not in layout.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patheffects import withStroke

from ..cells.types import OTHER
from ..config import Config
from .style import OTHER_COLOR, pretty, save

__all__ = ["draw"]


def draw(config: Config, results: dict[str, Any]) -> str:
    cells = results["cells"]
    types = cells["cell_types"]
    embedding = cells["embedding"]
    colors = config.cell_types.colors

    umap_xy = embedding.umap
    short_label = types.short_labels(cells["label"])
    ordered = types.ordered_names

    fig, (ax_label, ax_cluster) = plt.subplots(1, 2, figsize=(6.5, 2.6))
    dot_style = dict(s=3, lw=0, rasterized=True)

    # Left: published labels, with the small types underneath in grey.
    is_other = short_label == OTHER
    ax_label.scatter(*umap_xy[is_other].T, c=OTHER_COLOR, **dot_style)
    for name in ordered:
        in_type = short_label == name
        ax_label.scatter(*umap_xy[in_type].T, color=colors[name], **dot_style)
    ax_label.set_title("a  Published labels")

    # Right: this project's clusters, numbered at their median position.
    cluster_colors = plt.get_cmap("tab20")
    outline = [withStroke(linewidth=1.2, foreground="w")]
    for k in range(embedding.n_clusters):
        in_cluster = embedding.cluster == k
        ax_cluster.scatter(
            *umap_xy[in_cluster].T, color=cluster_colors(k % 20), **dot_style
        )
        x, y = np.median(umap_xy[in_cluster], axis=0)
        ax_cluster.text(
            x, y, str(k), ha="center", va="center", fontsize=7, path_effects=outline
        )
    ax_cluster.set_title(f"b  My clusters (PhenoGraph, {embedding.n_clusters})")

    for ax in (ax_label, ax_cluster):
        ax.set(xticks=[], yticks=[], xlabel="UMAP 1", ylabel="UMAP 2")

    handles = [
        plt.Line2D(
            [], [], marker="o", ls="", ms=4, color=colors[name], label=pretty(name)
        )
        for name in ordered
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            marker="o",
            ls="",
            ms=4,
            color=OTHER_COLOR,
            label=f"other (< {config.statistics.min_cells_per_type} cells)",
        )
    )

    fig.tight_layout(w_pad=1, rect=(0, 0.175, 1, 1))
    fig.legend(
        handles=handles,
        ncol=6,
        loc="lower center",
        fontsize=7,
        handletextpad=0.1,
        columnspacing=1,
    )
    return save(fig, config.paths.figures / "fig1_umap.png")
