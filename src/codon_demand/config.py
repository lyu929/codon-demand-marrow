"""Typed configuration, loaded from YAML.

Every number that could reasonably have been something else lives in the config
file: filter cut-offs, the number of shuffles, which dwell-time experiment is
the headline one, which labels count as progenitors. Nothing in the analysis
modules carries a default that the config does not set, so a run is fully
described by its config file plus the code version -- which is what makes a
reported number reproducible.

The checks in :meth:`Config.validate` are cheap and run before any data is
read, because an hour into a pipeline is a bad time to learn that
``n_shuffles`` was 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

__all__ = ["Config", "load_config"]


def _subset(cls: type, values: dict[str, Any]) -> dict[str, Any]:
    """Keep only the keys the dataclass declares, erroring on the rest."""
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(
            f"{cls.__name__} has no setting(s) {sorted(unknown)}. "
            "A misspelled key would otherwise be silently ignored."
        )
    return {k: v for k, v in values.items() if k in known}


@dataclass(frozen=True)
class Paths:
    data: Path = Path("data")
    artifacts: Path = Path("artifacts")
    figures: Path = Path("figures")
    tables: Path = Path("tables")

    def __post_init__(self) -> None:
        for f in fields(self):
            object.__setattr__(self, f.name, Path(getattr(self, f.name)))

    def all(self) -> list[Path]:
        return [getattr(self, f.name) for f in fields(self)]


@dataclass(frozen=True)
class CellQC:
    tissue: str = "Marrow"
    counts_member: str = "FACS/Marrow-counts.csv"
    min_genes_per_cell: int = 500
    min_reads_per_cell: int = 50_000
    min_cells_per_gene: int = 10
    spike_in_prefix: str = "ERCC-"
    exclude_genes: list[str] = field(default_factory=lambda: ["Rn45s"])
    percentile_range: tuple[float, float] = (20.0, 90.0)


@dataclass(frozen=True)
class Embedding:
    n_variable_genes: int = 2000
    n_mean_bins: int = 20
    n_components: int = 30
    umap_neighbors: int = 30
    umap_min_dist: float = 0.5
    cluster_k: int = 30


@dataclass(frozen=True)
class Reference:
    ensembl_release: int = 110
    #: Minimum share of expressed genes that must match Ensembl.
    min_match_rate: float = 0.85
    #: Hand-checked synonyms MGI does not list under the matrix spelling.
    extra_synonyms: dict[str, str] = field(default_factory=lambda: {"Beta-s": "Hbb-bs"})
    frame_check_gene: str = "Actb"
    frame_check_protein: str = "MDDDIAALVVDNGSGMCKAG"
    frame_check_codon: str = "GCC"
    max_inner_stop_fraction: float = 0.01
    trna_member: str = "mm39-tRNAs.fa"


@dataclass(frozen=True)
class Statistics:
    seed: int = 0
    n_shuffles: int = 1000
    n_bootstrap: int = 1000
    #: Cells needed before a (cell type, mouse) profile is used.
    min_cells_per_profile: int = 10
    #: Cells needed before a cell type enters the analysis at all.
    min_cells_per_type: int = 50
    #: Gene counts to remove in the abundant-gene controls.
    genes_removed: list[int] = field(default_factory=lambda: [0, 50, 100])
    #: Wider sweep, to show the controls are not tuned to one cut-off.
    genes_removed_sweep: list[int] = field(
        default_factory=lambda: [0, 1, 2, 5, 10, 20, 50, 100, 200, 500]
    )
    #: Stricter gene filters tried in the sensitivity analysis.
    min_cells_sweep: list[int] = field(default_factory=lambda: [50, 250, 1000])


@dataclass(frozen=True)
class DwellConfig:
    experiment: str = "Liver_Gobet_AL_NOCHX_DT"
    site: str = "A"


@dataclass(frozen=True)
class CellTypeConfig:
    short_names: dict[str, str] = field(default_factory=dict)
    groups: dict[str, list[str]] = field(default_factory=dict)
    #: Group whose cost is compared against ``fast_group``.
    slow_group: str = "progenitor"
    fast_group: str = "mature"
    marker_genes: list[str] = field(default_factory=list)
    proliferation_genes: list[str] = field(default_factory=list)
    figure_row_order: list[str] = field(default_factory=list)
    #: Types whose speed rank is suspected of resting on a few abundant genes;
    #: the gene-removal sweep reports their rank at every cut-off.
    watch_types: list[str] = field(default_factory=list)
    colors: dict[str, str] = field(default_factory=dict)
    group_colors: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    paths: Paths = field(default_factory=Paths)
    cell_qc: CellQC = field(default_factory=CellQC)
    embedding: Embedding = field(default_factory=Embedding)
    reference: Reference = field(default_factory=Reference)
    statistics: Statistics = field(default_factory=Statistics)
    dwell: DwellConfig = field(default_factory=DwellConfig)
    cell_types: CellTypeConfig = field(default_factory=CellTypeConfig)

    def validate(self) -> None:
        stats = self.statistics
        if stats.n_shuffles < 1:
            raise ValueError("statistics.n_shuffles must be at least 1")
        if stats.n_bootstrap < 1:
            raise ValueError("statistics.n_bootstrap must be at least 1")
        if 0 not in stats.genes_removed:
            raise ValueError(
                "statistics.genes_removed must include 0, the all-genes baseline "
                "every control is compared against"
            )
        if not 0 < self.reference.min_match_rate <= 1:
            raise ValueError("reference.min_match_rate must be in (0, 1]")
        if self.dwell.site not in ("E", "P", "A"):
            raise ValueError("dwell.site must be E, P or A")

        types = self.cell_types
        for group in (types.slow_group, types.fast_group):
            if group not in types.groups:
                raise ValueError(
                    f"cell_types.groups has no group {group!r}; "
                    f"known groups: {sorted(types.groups)}"
                )
        named = set(types.short_names.values())
        for group, members in types.groups.items():
            unknown = set(members) - named
            if unknown:
                raise ValueError(
                    f"group {group!r} lists display names that no label maps to: "
                    f"{sorted(unknown)}"
                )

    def ensure_directories(self) -> None:
        for path in self.paths.all():
            path.mkdir(parents=True, exist_ok=True)


_SECTIONS: dict[str, type] = {
    "paths": Paths,
    "cell_qc": CellQC,
    "embedding": Embedding,
    "reference": Reference,
    "statistics": Statistics,
    "dwell": DwellConfig,
    "cell_types": CellTypeConfig,
}


def load_config(path: Path | str) -> Config:
    """Read a YAML config file into a validated :class:`Config`."""
    raw = yaml.safe_load(Path(path).read_text()) or {}

    unknown = set(raw) - set(_SECTIONS)
    if unknown:
        raise ValueError(
            f"unknown config section(s) {sorted(unknown)}; "
            f"expected any of {sorted(_SECTIONS)}"
        )

    sections = {
        name: cls(**_subset(cls, raw.get(name, {}) or {}))
        for name, cls in _SECTIONS.items()
    }
    config = Config(**sections)
    config.validate()
    return config
