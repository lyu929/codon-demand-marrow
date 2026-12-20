"""Repeat the cost calculation under every choice that could have gone otherwise.

Four decisions sit between the raw counts and the headline number: which dwell
times, whether to correct reads for transcript length, how aggressively to
filter genes, and which cell filter. Each was argued for, and each could have
been argued the other way. This module runs the same calculation under all of
them and reports the result as one table.

That table is the real conclusion. "Progenitors are 0.5% slower" means one thing
if it holds across every variant and something much weaker if it depends on the
liver dwell times -- and in this dataset it holds for all eight measured tables
and reverses under tAI, which is a finding rather than a footnote.

Each variant is a :class:`Variant`: a name and the pieces needed to re-run the
calculation. Adding one is adding an entry to a list, so a reviewer asking "what
if you had used X" is answered by three lines rather than by editing the
analysis.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .cost import percent_gap, percent_spread, type_cost
from .demand import type_demand

logger = logging.getLogger(__name__)

__all__ = ["Variant", "run_variants", "sweep_genes_removed"]


@dataclass(frozen=True)
class Variant:
    """One alternative version of the cost calculation."""

    name: str
    #: Cell x 61 codon table under this variant.
    cell_codons: np.ndarray
    #: The same with the most abundant genes removed, for the robustness column.
    cell_codons_without_top: np.ndarray
    #: Relative dwell time per codon.
    dwell_time: np.ndarray
    #: Per-cell labels, in case the variant also changes which cells are used.
    cell_label: np.ndarray


def run_variants(
    variants: Sequence[Variant],
    reference_cost: pd.Series,
    types: Sequence[str],
    type_names: Sequence[str],
    slow: Sequence[str],
    fast: Sequence[str],
) -> pd.DataFrame:
    """Cost summary for each variant, next to the main analysis.

    Columns: rank correlation with the main result, the spread between the
    fastest and slowest type, and the slow-versus-fast group gap with all genes
    and with the top genes removed. The last two columns together are what
    distinguish a conclusion about cell types from one about a few genes.
    """
    rows = []
    for variant in variants:
        cost = type_cost(
            type_demand(variant.cell_codons, variant.cell_label, types),
            variant.dwell_time,
            type_names,
        )
        cost_without_top = type_cost(
            type_demand(variant.cell_codons_without_top, variant.cell_label, types),
            variant.dwell_time,
            type_names,
        )
        rows.append(
            {
                "variant": variant.name,
                "rank corr. with main": spearmanr(cost, reference_cost).statistic,
                "spread %": percent_spread(cost),
                "slow vs fast %": percent_gap(cost, slow, fast),
                "same, top genes removed %": percent_gap(cost_without_top, slow, fast),
            }
        )

    table = pd.DataFrame(rows)
    logger.info("ran %d sensitivity variants", len(table))
    return table


def sweep_genes_removed(
    counts_for: Callable[[int], np.ndarray],
    cell_label: np.ndarray,
    types: Sequence[str],
    type_names: Sequence[str],
    dwell_time: np.ndarray,
    reference_cost: pd.Series,
    gene_counts: Sequence[int],
    watch_types: Sequence[str],
    slow: Sequence[str],
    fast: Sequence[str],
) -> pd.DataFrame:
    """Vary how many abundant genes are removed, and watch what moves.

    ``counts_for(n)`` returns the cell x 61 table with the ``n`` most abundant
    genes removed. ``watch_types`` are the types whose rank is suspected of
    depending on a few genes -- their rank is reported at every cut-off, while
    the rank correlation column covers the remaining types, which should barely
    move if the result is about cell identity.

    A control at one cut-off can always be luck. Showing the same answer from 1
    gene to 500 is what makes it an argument.
    """
    others = [name for name in type_names if name not in watch_types]
    rows = []

    for n_removed in gene_counts:
        cost = type_cost(
            type_demand(counts_for(n_removed), cell_label, types),
            dwell_time,
            type_names,
        )
        speed_rank = cost.rank().astype(int)  # 1 = fastest
        row: dict[str, object] = {"genes removed": n_removed}
        for name in watch_types:
            row[f"rank of {name}"] = int(speed_rank[name])
        row["slow vs fast %"] = percent_gap(cost, slow, fast)
        row["rank corr. of other types"] = spearmanr(
            cost[others], reference_cost[others]
        ).statistic
        rows.append(row)

    return pd.DataFrame(rows)
