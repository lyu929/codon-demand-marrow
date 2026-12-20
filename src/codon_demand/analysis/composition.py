"""Compositional statistics for codon demand vectors.

A codon demand vector holds 61 shares that sum to 1, so one share can only rise
if others fall. Differences between such vectors cannot be taken by
subtraction: the result would depend on which codons happen to be abundant.
Everything here works on the centred log-ratio (CLR) scale, where the
constraint is removed and ordinary Euclidean distance becomes the Aitchison
distance between compositions.

All functions take shares as ``(..., 61)`` arrays with rows summing to 1 and
are shape-agnostic in the leading axes, so the same code serves one type, a
table of types, and a stack of permutation replicates.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "clr",
    "deviation_from_average",
    "distance_from_average",
    "variance_between_types",
    "split_amino_acid_and_synonymous",
    "normalise_rows",
]


def normalise_rows(table: np.ndarray) -> np.ndarray:
    """Scale each row to sum to 1."""
    table = np.asarray(table, dtype=float)
    return table / table.sum(axis=-1, keepdims=True)


def clr(shares: np.ndarray) -> np.ndarray:
    """Centred log-ratio transform of each row.

    Zero shares are not handled: a zero would give ``-inf``. Codon demand is a
    sum over thousands of genes, so a zero share means an upstream mistake
    (an empty cell type, or a codon axis that got mis-ordered) and should
    surface rather than be patched with a pseudo-count.
    """
    shares = np.asarray(shares, dtype=float)
    if np.any(shares <= 0):
        raise ValueError(
            "CLR needs strictly positive shares; got a zero or negative share. "
            "Check that the cell type is non-empty and the codon axis is intact."
        )
    log_shares = np.log(shares)
    return log_shares - log_shares.mean(axis=-1, keepdims=True)


def deviation_from_average(shares: np.ndarray) -> np.ndarray:
    """CLR value of each row minus the average row.

    The average is taken over the first axis, i.e. over cell types, so the
    result says how each type departs from the typical type.
    """
    transformed = clr(shares)
    return transformed - transformed.mean(axis=0)


def distance_from_average(shares: np.ndarray) -> np.ndarray:
    """Aitchison distance of each row from the average row."""
    deviation = deviation_from_average(shares)
    return np.sqrt((deviation**2).sum(axis=-1))


def variance_between_types(shares: np.ndarray) -> float:
    """Mean squared Aitchison distance of the rows from their average.

    This is the test statistic for the permutation tests: one number saying
    how far apart a set of compositions is, with no reference to any
    particular codon.
    """
    return float((distance_from_average(shares) ** 2).sum() / len(shares))


def split_amino_acid_and_synonymous(
    deviation: np.ndarray, codon_aa: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Split a CLR deviation into an amino-acid part and a synonymous part.

    Two different things can make one cell type's codon demand differ from
    another's: it may need different amino acids, or it may spell the same
    amino acids with different codons. The first moves all codons of an amino
    acid together, so it is the within-amino-acid mean; the second is what is
    left.

    Returns ``(amino_acid_part, synonymous_part)``, which sum to ``deviation``.
    """
    deviation = np.asarray(deviation, dtype=float)
    amino_acid_part = np.zeros_like(deviation)
    for amino_acid in np.unique(codon_aa):
        same_aa = codon_aa == amino_acid
        group_mean = deviation[:, same_aa].mean(axis=1, keepdims=True)
        amino_acid_part[:, same_aa] = group_mean
    return amino_acid_part, deviation - amino_acid_part
