"""Cell type names and the developmental groups they fall into.

The names and groupings themselves live in config, not here: which labels count
as progenitors is a biological claim about this dataset, and it should be
editable and reviewable without touching code. This module validates that claim
against the data and gives the rest of the pipeline a single object to ask.

The validation matters more than it looks. The headline comparison is
progenitors against mature cells, so a typo in a group list would silently
change what is being compared and still produce a number.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["CellTypes", "build_cell_types"]

OTHER = "other"


@dataclass(frozen=True)
class CellTypes:
    """The cell types carried through the analysis, with their short names."""

    #: Published ontology labels, in config order.
    labels: list[str]
    #: Short display name of each, aligned to ``labels``.
    names: list[str]
    #: Short names by developmental group.
    groups: dict[str, list[str]]
    #: Short name -> group.
    group_of: dict[str, str]
    #: Number of cells carrying each label.
    sizes: pd.Series

    @property
    def short_of(self) -> dict[str, str]:
        return dict(zip(self.labels, self.names))

    @property
    def label_of(self) -> dict[str, str]:
        return dict(zip(self.names, self.labels))

    @property
    def ordered_names(self) -> list[str]:
        """Short names in group order: progenitor, then precursor, then mature."""
        ordered: list[str] = []
        for group in self.groups.values():
            ordered.extend(group)
        return ordered

    def __len__(self) -> int:
        return len(self.labels)

    def short_labels(self, label: np.ndarray) -> np.ndarray:
        """Per-cell short names, with small types collapsed to ``'other'``."""
        short = self.short_of
        return np.array([short.get(one, OTHER) for one in label])

    def group_members(self, group: str) -> list[str]:
        return self.groups[group]


def build_cell_types(
    label: np.ndarray,
    short_names: dict[str, str],
    groups: dict[str, Sequence[str]],
    min_cells: int,
) -> CellTypes:
    """Select the cell types with enough cells and check the group lists.

    ``short_names`` maps published label -> display name; ``groups`` maps group
    name -> display names. Types with fewer than ``min_cells`` cells are left
    out of the analysis but stay visible in figures as ``'other'``: too few
    cells make a codon demand vector that is mostly sampling noise.
    """
    sizes = pd.Series(label).value_counts()

    unknown = set(short_names) - set(sizes.index)
    if unknown:
        raise ValueError(
            f"config names cell types that are not in the data: {sorted(unknown)}. "
            "Check the annotation file and the tissue filter."
        )

    labels = [one for one in short_names if sizes.get(one, 0) >= min_cells]
    names = [short_names[one] for one in labels]

    big_enough = set(sizes.index[sizes >= min_cells])
    missed = big_enough - set(labels)
    if missed:
        raise ValueError(
            f"cell types with at least {min_cells} cells are missing from the config "
            f"name table: {sorted(missed)}. Every large type must be named or "
            "explicitly excluded, otherwise it silently vanishes from the analysis."
        )

    group_of: dict[str, str] = {}
    for group, members in groups.items():
        for member in members:
            if member in group_of:
                raise ValueError(
                    f"{member!r} appears in two groups: {group_of[member]!r} and {group!r}"
                )
            group_of[member] = group

    grouped = set(group_of)
    selected = set(names)
    if grouped != selected:
        raise ValueError(
            "group lists and selected cell types disagree. "
            f"grouped but not selected: {sorted(grouped - selected)}; "
            f"selected but ungrouped: {sorted(selected - grouped)}"
        )

    logger.info(
        "%d cell types carried forward (>= %d cells): %s",
        len(labels),
        min_cells,
        ", ".join(names),
    )
    dropped = sizes.index[sizes < min_cells]
    if len(dropped):
        logger.info(
            "%d labels below the cut-off become 'other': %s",
            len(dropped),
            ", ".join(map(str, dropped)),
        )

    return CellTypes(
        labels=labels,
        names=names,
        groups={group: list(members) for group, members in groups.items()},
        group_of=group_of,
        sizes=sizes,
    )
