"""Translation cost: codon demand weighted by measured ribosome dwell times.

    cost_t = sum over codons c of  demand_t(c) x dwell(c)

Dwell times are relative, centred so that a typical codon is 1, so the cost is
the mean relative time the ribosome spends per codon in that cell type. Two
types differing by 1% means an average codon takes 1% longer -- a statement
about the mRNA pool, not about any measured translation rate.

Reported as percentages because the absolute scale is arbitrary: only ratios
between cell types carry meaning.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = [
    "type_cost",
    "pooled_cost",
    "percent_spread",
    "percent_gap",
    "bootstrap_interval",
    "amino_acid_only_demand",
    "codon_contributions_to_gap",
]


def type_cost(
    shares: np.ndarray,
    dwell_time: np.ndarray,
    type_names: Sequence[str],
) -> pd.Series:
    """Mean relative dwell time per codon for each cell type."""
    return pd.Series(
        np.asarray(shares) @ np.asarray(dwell_time), index=list(type_names)
    )


def pooled_cost(codon_total: np.ndarray, dwell_time: np.ndarray) -> float:
    """Cost of a single pooled codon profile, normalising it on the way."""
    codon_total = np.asarray(codon_total, dtype=float)
    return float(codon_total @ dwell_time / codon_total.sum())


def percent_spread(cost_by_type: pd.Series) -> float:
    """Slowest type against the fastest, in percent."""
    return float((cost_by_type.max() / cost_by_type.min() - 1) * 100)


def percent_gap(
    cost_by_type: pd.Series,
    slow: Sequence[str],
    fast: Sequence[str],
) -> float:
    """Mean cost of one group of types against another, in percent.

    Unweighted means over the named types, so a type with many cells does not
    outweigh one with few: the comparison is between cell types, not cells.
    """
    return float(
        (cost_by_type[list(slow)].mean() / cost_by_type[list(fast)].mean() - 1) * 100
    )


def bootstrap_interval(
    cell_codons: np.ndarray,
    cell_label: np.ndarray,
    types: Sequence[str],
    dwell_time: np.ndarray,
    n_bootstrap: int,
    seed: int,
    percentiles: tuple[float, float] = (2.5, 97.5),
) -> np.ndarray:
    """Bootstrap interval for each type's cost, resampling cells within types.

    Returns ``(2, n_types)``: the lower and upper percentile per type.

    Resampling is within each cell type, so the interval answers "how much does
    this type's cost move if I had drawn other cells of the same type" -- the
    sampling noise of the cells. It says nothing about mouse-to-mouse variation,
    which is why the progenitor-versus-mature claim is also checked per mouse.
    """
    rng = np.random.default_rng(seed)
    resampled = np.zeros((n_bootstrap, len(types)))

    for k, cell_type in enumerate(types):
        type_codons = cell_codons[cell_label == cell_type]
        n_cells = len(type_codons)
        for b in range(n_bootstrap):
            picked = rng.integers(0, n_cells, n_cells)
            resampled[b, k] = pooled_cost(type_codons[picked].mean(axis=0), dwell_time)

    return np.percentile(resampled, list(percentiles), axis=0)


def amino_acid_only_demand(demand: np.ndarray, codon_aa: np.ndarray) -> np.ndarray:
    """Give every cell type the average synonymous codon choice.

    Each type keeps its own amino-acid composition but spells those amino acids
    with the codon proportions of the average type. Costing this isolates how
    much of a cost gap comes from needing different amino acids as opposed to
    choosing different synonymous codons.
    """
    demand = np.asarray(demand, dtype=float)
    average_demand = demand.mean(axis=0)
    same_choice = np.zeros_like(demand)
    for amino_acid in np.unique(codon_aa):
        same_aa = codon_aa == amino_acid
        average_choice = average_demand[same_aa] / average_demand[same_aa].sum()
        amino_acid_share = demand[:, same_aa].sum(axis=1, keepdims=True)
        same_choice[:, same_aa] = amino_acid_share * average_choice
    return same_choice


def codon_contributions_to_gap(
    demand: np.ndarray,
    dwell_time: np.ndarray,
    type_names: Sequence[str],
    sense_codons: Sequence[str],
    slow: Sequence[str],
    fast: Sequence[str],
) -> pd.Series:
    """How much each codon adds to the cost gap between two groups.

    A codon adds to the gap when it is slower than average *and* used more by
    the slow group. Dwell times are taken relative to the average type's cost,
    so the contributions sum to the gap itself rather than to an offset.
    """
    demand_table = pd.DataFrame(
        demand, index=list(type_names), columns=list(sense_codons)
    )
    slow_share = demand_table.loc[list(slow)].mean()
    fast_share = demand_table.loc[list(fast)].mean()
    average_demand = np.asarray(demand, dtype=float).mean(axis=0)
    relative_time = np.asarray(dwell_time) - average_demand @ np.asarray(dwell_time)
    return (slow_share - fast_share) * relative_time
