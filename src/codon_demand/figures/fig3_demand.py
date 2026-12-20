"""Figure 3: are the differences in codon demand larger than chance?

Three panels: the demand itself, then each of the two permutation nulls with
the observed value marked. Putting both nulls in one figure is the point --
either on its own invites the question the other answers.

Panel (a) orders codons by amino acid rather than alphabetically, with the
blocks ruled off. Synonymous codons then sit side by side, so a block that is
red at one end and blue at the other is a change in codon choice while a block
that moves together is a change in amino-acid demand -- the same split the
text quantifies.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from ..config import Config
from ..reference.genetic_code import CODON_AA, SENSE_CODONS
from .style import OBSERVED_RED, colour_tick_labels, pretty, save

__all__ = ["draw"]

COLOR_LIMIT = 0.25


def draw(config: Config, results: dict[str, Any]) -> str:
    cells, demand_out = results["cells"], results["demand"]
    types = cells["cell_types"]
    ordered = types.ordered_names
    group_colors = config.cell_types.group_colors

    fig = plt.figure(figsize=(6.5, 3.05))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[2.9, 1],
        hspace=0.6,
        wspace=0.3,
        left=0.155,
        right=0.9,
        top=0.905,
        bottom=0.125,
    )

    # Panel a: demand relative to the average cell type.
    ax = fig.add_subplot(grid[0, :])
    row_order = [types.names.index(name) for name in ordered]
    codon_order = sorted(
        range(len(SENSE_CODONS)), key=lambda i: (CODON_AA[i], SENSE_CODONS[i])
    )
    heatmap = demand_out["deviation"][row_order][:, codon_order]

    image = ax.imshow(
        heatmap,
        aspect="auto",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(0, -COLOR_LIMIT, COLOR_LIMIT),
        interpolation="nearest",
    )
    ax.set_yticks(range(len(ordered)), [pretty(name) for name in ordered])
    ax.set_xticks(
        range(len(SENSE_CODONS)),
        [SENSE_CODONS[i] for i in codon_order],
        rotation=90,
        fontsize=5.2,
        family="DejaVu Sans Mono",
    )
    ax.tick_params(length=0, pad=2)
    colour_tick_labels(ax.get_yticklabels(), ordered, types.group_of, group_colors)
    ax.set_title("a  Codon demand relative to the average cell type", pad=13)

    # Amino acid letter over each block of synonymous codons.
    ordered_aa = CODON_AA[codon_order]
    block_start = [0] + [
        j for j in range(1, len(SENSE_CODONS)) if ordered_aa[j] != ordered_aa[j - 1]
    ]
    block_end = block_start[1:] + [len(SENSE_CODONS)]
    for start, end in zip(block_start, block_end):
        ax.text(
            (start + end - 1) / 2,
            -0.75,
            ordered_aa[start],
            ha="center",
            va="bottom",
            fontsize=7,
        )
        if start > 0:
            ax.axvline(start - 0.5, color="w", lw=1)

    # Rules between the developmental groups, in the row order used above.
    boundary = 0
    for members in list(types.groups.values())[:-1]:
        boundary += len(members)
        ax.axhline(boundary - 0.5, color="k", lw=0.6)

    colorbar_ax = fig.add_axes([0.915, 0.57, 0.012, 0.25])
    fig.colorbar(
        image, cax=colorbar_ax, ticks=[-COLOR_LIMIT, 0, COLOR_LIMIT], extend="both"
    )
    colorbar_ax.tick_params(labelsize=6.5, pad=1)
    colorbar_ax.set_title("CLR\ndiff.", fontsize=7, loc="center")

    # Panel b: labels shuffled over cells. Log x, because the null sits orders
    # of magnitude below the observed value and a linear axis would show an
    # empty plot with one line at the far right.
    cell_test = demand_out["cell_test"]
    ax = fig.add_subplot(grid[1, 0])
    ax.hist(cell_test.null, bins=np.logspace(-3.3, -2, 40), color="#AAAAAA")
    ax.axvline(cell_test.observed, color=OBSERVED_RED, lw=1.5)
    ax.set_xscale("log")
    ax.set_xlim(4e-4, 0.6)
    ax.set_xlabel("variance between types (log scale)")
    ax.set_ylabel("shuffles")
    ax.set_title("b  Labels shuffled over cells")
    ax.text(
        cell_test.observed * 0.85,
        ax.get_ylim()[1] * 0.85,
        "observed",
        color=OBSERVED_RED,
        ha="right",
        fontsize=7,
    )

    # Panel c: labels shuffled within each mouse.
    mouse_test = demand_out["mouse_test"]
    ax = fig.add_subplot(grid[1, 1])
    ax.hist(mouse_test.null * 100, bins=25, color="#AAAAAA")
    ax.axvline(mouse_test.observed * 100, color=OBSERVED_RED, lw=1.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("variance explained by cell type (%)")
    ax.set_title("c  Labels shuffled within each mouse")
    ax.text(
        mouse_test.observed * 100 - 2,
        ax.get_ylim()[1] * 0.85,
        "observed",
        color=OBSERVED_RED,
        ha="right",
        fontsize=7,
    )

    return save(fig, config.paths.figures / "fig3_codon_demand.png", tight=False)
