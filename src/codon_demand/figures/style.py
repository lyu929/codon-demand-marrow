"""One look for every figure.

Sizes are set for a two-to-three page report: 6.5 inches wide is a US-letter
text column with one-inch margins, so figures land at their drawn size and
nothing is scaled down -- which is what otherwise makes axis labels unreadable
in a PDF.

Colours come from config rather than from here. Which cell type is which colour
is a statement about the data, and figures 1, 2, 3 and 4 must agree on it.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt

__all__ = [
    "RC_PARAMS",
    "apply_style",
    "pretty",
    "colour_tick_labels",
    "OTHER_COLOR",
    "OBSERVED_RED",
]

#: Grey for cell types below the size cut-off.
OTHER_COLOR = "#C8C8C8"
#: The observed value against a permutation null.
OBSERVED_RED = "#B2182B"

RC_PARAMS: dict[str, object] = {
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "legend.frameon": False,
    "savefig.dpi": 300,
    "figure.dpi": 110,
}


def apply_style() -> None:
    """Apply the project's matplotlib settings."""
    mpl.rcParams.update(RC_PARAMS)


def pretty(name: str) -> str:
    """Write Slamf1+ and Slamf1- with a superscript sign."""
    return name.replace("Slamf1+", "Slamf1$^+$").replace("Slamf1-", "Slamf1$^-$")


def colour_tick_labels(
    tick_labels: Sequence,
    names: Sequence[str],
    group_of: dict[str, str],
    group_colors: dict[str, str],
) -> None:
    """Colour each cell type name by its developmental group.

    Doing this on the tick labels rather than in a legend saves a legend in
    four figures, and puts the grouping where the reader is already looking.
    """
    for tick_label, name in zip(tick_labels, names):
        group = group_of.get(name)
        if group in group_colors:
            tick_label.set_color(group_colors[group])


def save(fig: plt.Figure, path, tight: bool = True) -> str:
    """Save a figure and return its path as a string, for logging."""
    if tight:
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    else:
        fig.savefig(path)
    plt.close(fig)
    return str(path)
