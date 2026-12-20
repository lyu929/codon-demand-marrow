"""Permutation tests for differences in codon demand between cell types.

Two nulls, because the obvious one is not quite right.

1. **Shuffle labels over cells.** The planned test. With thousands of cells it
   is very sensitive, but cells from one mouse are not independent, so a
   significant result could in principle reflect mouse-to-mouse variation that
   happens to line up with cell type.
2. **Shuffle labels within each mouse.** Cells are first pooled into one
   profile per cell type per mouse, so the mouse is the replicate. Shuffling
   type labels inside each mouse leaves any mouse effect in place and asks only
   whether cell type still explains variance.

Reporting both is the point: if they disagree, the first was measuring the
wrong thing.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from .composition import clr, distance_from_average, variance_between_types

logger = logging.getLogger(__name__)

__all__ = [
    "PermutationResult",
    "permutation_p",
    "shuffle_over_cells",
    "shuffle_within_mice",
    "variance_explained",
    "build_mouse_profiles",
    "MouseProfiles",
]


def permutation_p(null: np.ndarray, observed: float) -> float:
    """One-sided permutation p value.

    The observed value is counted as one of the draws (the ``1 +`` and
    ``+ 1``), so the smallest p value this can return is ``1 / (n + 1)`` and
    never 0: with 1,000 shuffles, p = 0.001 means "no shuffle reached the
    observed value", not "p is zero".
    """
    null = np.asarray(null)
    return float((1 + (null >= observed).sum()) / (len(null) + 1))


@dataclass(frozen=True)
class PermutationResult:
    """Outcome of one permutation test."""

    observed: float
    null: np.ndarray
    p_value: float
    n_shuffles: int
    #: Per-type null distances, ``(n_shuffles, n_types)``. Only the cell-level
    #: test fills this; it supports the per-type p values.
    null_per_type: np.ndarray | None = None

    @property
    def null_max(self) -> float:
        return float(self.null.max())

    @property
    def null_mean(self) -> float:
        return float(self.null.mean())

    def summary(self) -> str:
        return (
            f"observed {self.observed:.4f}, "
            f"shuffled mean {self.null_mean:.4f} max {self.null_max:.4f}, "
            f"p = {self.p_value:.3f} ({self.n_shuffles} shuffles)"
        )


def shuffle_over_cells(
    cell_codons: np.ndarray,
    type_code: np.ndarray,
    n_shuffles: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Shuffle cell labels and recompute the spread between types.

    ``cell_codons`` is ``(n_cells, 61)``, ``type_code`` is an integer code per
    cell in ``0 .. n_types-1``.

    The per-shuffle work is one sparse matrix product rather than a loop over
    types: a membership matrix sums the cells of every type at once. With
    1,000 shuffles over ~5,000 cells that is the difference between seconds
    and minutes, and it is also less error-prone than hand-written grouping.

    Returns ``(variances, distances)`` where ``variances`` is ``(n_shuffles,)``
    and ``distances`` is ``(n_shuffles, n_types)``.
    """
    cell_codons = np.asarray(cell_codons, dtype=float)
    type_code = np.asarray(type_code, dtype=int)
    if len(type_code) != len(cell_codons):
        raise ValueError(
            f"{len(cell_codons)} cells but {len(type_code)} labels; "
            "the codon table and the label vector must be aligned"
        )

    rng = np.random.default_rng(seed)
    n_cells = len(type_code)
    n_types = int(type_code.max()) + 1
    ones = np.ones(n_cells)
    cell_positions = np.arange(n_cells)

    variances = np.empty(n_shuffles)
    distances = np.empty((n_shuffles, n_types))

    for i in range(n_shuffles):
        shuffled = rng.permutation(type_code)
        membership = sp.csr_matrix(
            (ones, (shuffled, cell_positions)), shape=(n_types, n_cells)
        )
        totals = membership @ cell_codons
        shares = totals / totals.sum(axis=1, keepdims=True)
        variances[i] = variance_between_types(shares)
        distances[i] = distance_from_average(shares)

    return variances, distances


@dataclass(frozen=True)
class MouseProfiles:
    """Codon demand pooled to one profile per cell type per mouse."""

    #: CLR-transformed profiles, ``(n_profiles, 61)``.
    clr_values: np.ndarray
    #: Index into the cell-type list, ``(n_profiles,)``.
    type_code: np.ndarray
    #: Mouse identifier, ``(n_profiles,)``.
    mouse: np.ndarray

    def __len__(self) -> int:
        return len(self.type_code)


def build_mouse_profiles(
    cell_codons: np.ndarray,
    label: np.ndarray,
    mouse: np.ndarray,
    types: list[str],
    min_cells: int,
) -> MouseProfiles:
    """Pool cells into one codon profile per (cell type, mouse).

    Combinations with fewer than ``min_cells`` cells are dropped: a profile
    built from a handful of cells is mostly sampling noise and would widen the
    null rather than inform it.
    """
    type_codes: list[int] = []
    mice: list[object] = []
    profiles: list[np.ndarray] = []

    for i, cell_type in enumerate(types):
        for one_mouse in np.unique(mouse):
            chosen = (label == cell_type) & (mouse == one_mouse)
            if chosen.sum() < min_cells:
                continue
            mean_codons = cell_codons[chosen].mean(axis=0)
            type_codes.append(i)
            mice.append(one_mouse)
            profiles.append(mean_codons / mean_codons.sum())

    if not profiles:
        raise ValueError(
            f"no (cell type, mouse) combination reached {min_cells} cells; "
            "the mouse-level test cannot run"
        )

    return MouseProfiles(
        clr_values=clr(np.stack(profiles)),
        type_code=np.array(type_codes),
        mouse=np.array(mice),
    )


def variance_explained(clr_values: np.ndarray, type_of_profile: np.ndarray) -> float:
    """Share of the variance between profiles that cell type explains.

    A one-way between-group sum of squares over the CLR profiles, divided by
    the total. Used as the statistic for the within-mouse test.
    """
    overall_mean = clr_values.mean(axis=0)
    between = 0.0
    for group in np.unique(type_of_profile):
        members = clr_values[type_of_profile == group]
        offset = members.mean(axis=0) - overall_mean
        between += float((offset**2).sum()) * len(members)
    total = float(((clr_values - overall_mean) ** 2).sum())
    return between / total


def shuffle_within_mice(
    profiles: MouseProfiles,
    n_shuffles: int,
    seed: int,
) -> PermutationResult:
    """Shuffle type labels inside each mouse, keeping any mouse effect intact."""
    rng = np.random.default_rng(seed)
    null = np.empty(n_shuffles)
    unique_mice = np.unique(profiles.mouse)

    for i in range(n_shuffles):
        shuffled = profiles.type_code.copy()
        for one_mouse in unique_mice:
            same_mouse = np.where(profiles.mouse == one_mouse)[0]
            shuffled[same_mouse] = rng.permutation(profiles.type_code[same_mouse])
        null[i] = variance_explained(profiles.clr_values, shuffled)

    observed = variance_explained(profiles.clr_values, profiles.type_code)
    return PermutationResult(
        observed=observed,
        null=null,
        p_value=permutation_p(null, observed),
        n_shuffles=n_shuffles,
    )
