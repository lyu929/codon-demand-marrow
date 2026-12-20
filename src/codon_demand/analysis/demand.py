"""Codon demand: how often each cell type's mRNA pool asks for each codon.

For cell type *t* and codon *c*:

    demand_t(c) = sum over genes g of  (mean abundance of g in t) x (copies of c in g)

scaled so the 61 shares sum to 1. The abundance units matter and are decided
upstream in :mod:`codon_demand.cells.abundance`: with full-length reads a long
transcript yields more reads per molecule, so multiplying reads by codon counts
would count gene length twice.

Genes are excluded by zeroing their rows in the codon-count matrix rather than
by slicing it. In a matrix product the two are identical, and zeroing keeps
every gene at a fixed row index, so a position computed once (say, "the 50 most
abundant genes") stays valid for every variant of the analysis.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp

from .composition import normalise_rows

__all__ = [
    "count_cell_codons",
    "type_demand",
    "type_mean_abundance",
    "rank_genes_by_abundance",
]


def count_cell_codons(
    abundance: sp.spmatrix | np.ndarray,
    codon_counts: np.ndarray,
    drop_genes: Sequence[int] = (),
) -> np.ndarray:
    """Codons carried by the mRNA of each cell, ``(n_cells, 61)``.

    ``abundance`` is ``(n_cells, n_genes)`` in whatever unit the caller chose;
    ``codon_counts`` is ``(n_genes, 61)``; ``drop_genes`` holds row positions to
    leave out.
    """
    if abundance.shape[1] != codon_counts.shape[0]:
        raise ValueError(
            f"abundance has {abundance.shape[1]} genes but the codon table has "
            f"{codon_counts.shape[0]}; they must share a gene axis in the same order"
        )
    used_counts = np.asarray(codon_counts, dtype=float)
    if len(drop_genes):
        used_counts = used_counts.copy()
        used_counts[list(drop_genes)] = 0.0
    return np.asarray(abundance @ used_counts)


def type_demand(
    cell_codons: np.ndarray,
    cell_label: np.ndarray,
    types: Sequence[str],
) -> np.ndarray:
    """Codon demand of each cell type, ``(n_types, 61)``, rows summing to 1.

    Cells whose label is not in ``types`` are ignored.
    """
    rows = []
    for cell_type in types:
        chosen = cell_label == cell_type
        if not chosen.any():
            raise ValueError(f"no cells carry the label {cell_type!r}")
        rows.append(cell_codons[chosen].mean(axis=0))
    return normalise_rows(np.stack(rows))


def type_mean_abundance(
    abundance: sp.spmatrix | np.ndarray,
    cell_label: np.ndarray,
    types: Sequence[str],
) -> np.ndarray:
    """Mean abundance of every gene in every cell type, ``(n_types, n_genes)``."""
    rows = []
    for cell_type in types:
        chosen = cell_label == cell_type
        rows.append(np.asarray(abundance[chosen].mean(axis=0)).ravel())
    return np.stack(rows)


def rank_genes_by_abundance(type_abundance: np.ndarray) -> np.ndarray:
    """Gene row positions from most to least abundant, averaged over types.

    Averaging over cell types rather than over cells gives every type equal
    weight, so the ranking is not dominated by whichever type was sequenced
    most. The same ranked genes are then removed from every type, which is what
    makes the "without the top N genes" controls comparable across types.
    """
    return np.argsort(-type_abundance.mean(axis=0))
