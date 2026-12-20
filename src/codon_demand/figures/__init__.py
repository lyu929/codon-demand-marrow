"""Report figures, one module each.

Each module exposes ``draw(config, results) -> path``. A figure reads only from
cached stage results, never from live analysis state, so redrawing one after a
styling change costs seconds rather than a pipeline run.
"""

from __future__ import annotations

import logging
from typing import Any

from ..config import Config
from . import fig1_umap, fig2_markers, fig3_demand, fig4_cost
from .style import apply_style

logger = logging.getLogger(__name__)

__all__ = ["draw_all", "FIGURES"]

FIGURES = {
    "fig1_umap": fig1_umap.draw,
    "fig2_markers": fig2_markers.draw,
    "fig3_demand": fig3_demand.draw,
    "fig4_cost": fig4_cost.draw,
}


def draw_all(
    config: Config, results: dict[str, Any], only: list[str] | None = None
) -> list[str]:
    """Draw every figure, or the named ones, and return the paths written."""
    apply_style()
    names = only or list(FIGURES)
    unknown = set(names) - set(FIGURES)
    if unknown:
        raise ValueError(
            f"unknown figure(s) {sorted(unknown)}; expected {sorted(FIGURES)}"
        )

    written = []
    for name in names:
        path = FIGURES[name](config, results)
        logger.info("wrote %s", path)
        written.append(path)
    return written
