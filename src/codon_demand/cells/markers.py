"""Marker genes, and the checks that a published label means what it says.

Three labels in this dataset do not survive their own markers, and finding that
out is part of the analysis rather than a side note: if a label is wrong, every
codon demand computed for it is a demand for something else.

The checks are deliberately simple -- what share of cells of a type carry any
read of a gene the type is defined by. Smart-seq2 dropout makes a low share
ambiguous rather than decisive, which is why a failed check downgrades a claim
(compare progenitors as a group) instead of discarding the cells.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["welch_t", "top_markers", "percent_expressing", "gate_composition"]


def welch_t(inside: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """Welch t statistic per gene, cells of one type against all others.

    Welch rather than Student because the two groups differ wildly in size and
    in variance; assuming equal variance would inflate the statistic for small
    types.
    """
    difference = inside.mean(axis=0) - outside.mean(axis=0)
    variance_inside = inside.var(axis=0, ddof=1) / len(inside)
    variance_outside = outside.var(axis=0, ddof=1) / len(outside)
    return difference / np.sqrt(variance_inside + variance_outside)


def top_markers(
    expression: pd.DataFrame,
    label: np.ndarray,
    types: Sequence[str],
    n_genes: int,
) -> dict[str, list[str]]:
    """The ``n_genes`` highest-scoring marker genes of each cell type."""
    values = expression.values
    markers: dict[str, list[str]] = {}
    for cell_type in types:
        in_type = label == cell_type
        statistic = pd.Series(
            welch_t(values[in_type], values[~in_type]), index=expression.columns
        )
        markers[cell_type] = (
            statistic.sort_values(ascending=False).index[:n_genes].tolist()
        )
    return markers


def percent_expressing(
    expression: pd.DataFrame,
    label: np.ndarray,
    genes: Sequence[str],
    types: Sequence[str],
    display_names: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Percent of cells of each type with at least one read of each gene."""
    missing = [gene for gene in genes if gene not in expression.columns]
    if missing:
        raise ValueError(f"genes not in the expression matrix: {missing}")

    index = [display_names.get(t, t) if display_names else t for t in types]
    table = pd.DataFrame(index=index)
    for gene in genes:
        detected = expression[gene].values > 0
        table[gene] = [detected[label == t].mean() * 100 for t in types]
    return table.round(0).astype(int)


def gate_composition(
    gate: np.ndarray, selected: np.ndarray, gate_name: str
) -> tuple[float, float]:
    """Share of selected and of remaining cells drawn from one sort gate.

    The batch-effect check behind the report's fourth limitation: if almost all
    progenitors come from a gate that supplied almost none of the other cells,
    sort gate and cell type are confounded and the comparison has to be repeated
    inside a single gate.
    """
    inside = float((gate[selected] == gate_name).mean())
    outside = float((gate[~selected] == gate_name).mean())
    logger.info(
        "sort gate %s: %.0f%% of the selected cells, %.0f%% of the rest",
        gate_name,
        inside * 100,
        outside * 100,
    )
    return inside, outside
