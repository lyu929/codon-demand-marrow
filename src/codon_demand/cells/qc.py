"""Cell and gene filtering.

**The analysis decision.** Homework 3 cut library size at the 20th and 90th
percentiles. A percentile cut-off removes a fixed *share* of cells whatever
their quality, and because cell types differ in RNA content it removes them
unevenly: in this dataset it would drop 46% of pre-B cells but only 13% of
Slamf1-negative progenitors. Since the whole analysis compares cell types, a
filter that depends on cell type is the wrong tool. Fixed cut-offs on genes
detected and reads per cell are used instead, and the percentile rule is kept
as a sensitivity variant rather than thrown away.

Three gene-level exclusions, each for its own reason: ERCC spike-ins are
synthetic controls rather than mouse genes; genes seen in very few cells carry
no usable information and add noise to the dispersion estimate; and *Rn45s* is
the ribosomal RNA precursor, not an mRNA, yet it is around a fifth of all reads
and would dominate codon demand.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

__all__ = ["CellFilter", "GeneFilter", "filter_cells", "filter_genes"]


@dataclass(frozen=True)
class CellFilter:
    """Which cells pass, under this project's rule and under the HW3 rule."""

    keep: np.ndarray
    keep_percentile: np.ndarray
    reads: pd.Series
    n_genes: pd.Series
    #: Share of each published cell type that the percentile rule would lose.
    percentile_loss_by_type: pd.Series


def filter_cells(
    counts: sp.csr_matrix,
    gene_names: pd.Index,
    cell_info: pd.DataFrame,
    min_genes: int,
    min_reads: int,
    spike_in_prefix: str,
    percentile_range: tuple[float, float],
) -> CellFilter:
    """Apply fixed quality cut-offs and measure what a percentile rule would do."""
    # Index.str.startswith returns an ndarray on pandas 3 and a Series on
    # pandas 2; np.asarray accepts either, so the mask works on both.
    is_mouse_gene = np.asarray(~gene_names.str.startswith(spike_in_prefix))
    mouse_counts = counts[:, is_mouse_gene]

    reads = pd.Series(
        np.asarray(mouse_counts.sum(axis=1)).ravel(), index=cell_info.index
    )
    n_genes = pd.Series(
        np.asarray((mouse_counts > 0).sum(axis=1)).ravel(), index=cell_info.index
    )

    keep = np.asarray((n_genes >= min_genes) & (reads >= min_reads))

    low, high = np.percentile(reads, list(percentile_range))
    keep_percentile = np.asarray((reads > low) & (reads < high))

    published = cell_info["cell_ontology_class"]
    loss = (
        1 - pd.Series(keep_percentile, index=cell_info.index).groupby(published).mean()
    )

    logger.info(
        "cells: %d total, %d pass the fixed cut-offs (>= %d genes, >= %d reads), "
        "%d would pass the %g-%gth percentile rule",
        len(cell_info),
        int(keep.sum()),
        min_genes,
        min_reads,
        int(keep_percentile.sum()),
        *percentile_range,
    )
    logger.info(
        "median genes per cell: %.0f kept, %.0f removed",
        n_genes[keep].median(),
        n_genes[~keep].median() if (~keep).any() else float("nan"),
    )
    logger.info(
        "the percentile rule would lose an uneven share per type, from %.0f%% to %.0f%%",
        loss.min() * 100,
        loss.max() * 100,
    )

    return CellFilter(
        keep=keep,
        keep_percentile=keep_percentile,
        reads=reads,
        n_genes=n_genes,
        percentile_loss_by_type=loss.sort_values(),
    )


@dataclass(frozen=True)
class GeneFilter:
    keep: np.ndarray
    #: Share of reads carried by the excluded rRNA precursor.
    rrna_read_share: float


def filter_genes(
    counts: sp.csr_matrix,
    gene_names: pd.Index,
    min_cells: int,
    spike_in_prefix: str,
    exclude_genes: list[str],
) -> GeneFilter:
    """Drop spike-ins, named non-mRNA genes, and genes seen in too few cells."""
    cells_per_gene = np.asarray((counts > 0).sum(axis=0)).ravel()
    is_mouse_gene = np.asarray(~gene_names.str.startswith(spike_in_prefix))
    is_excluded = np.asarray(gene_names.isin(exclude_genes))

    missing = set(exclude_genes) - set(gene_names)
    if missing:
        raise ValueError(
            f"config asks to exclude genes that are not in the matrix: {sorted(missing)}"
        )

    keep = is_mouse_gene & ~is_excluded & (cells_per_gene >= min_cells)

    total = counts[:, is_mouse_gene].sum()
    excluded_share = float(counts[:, is_excluded].sum() / total) if total else 0.0

    logger.info(
        "genes: %d kept of %d (excluded %s, carrying %.1f%% of reads; "
        "dropped genes seen in < %d cells)",
        int(keep.sum()),
        len(gene_names),
        ", ".join(exclude_genes) or "nothing",
        excluded_share * 100,
        min_cells,
    )
    return GeneFilter(keep=keep, rrna_read_share=excluded_share)
