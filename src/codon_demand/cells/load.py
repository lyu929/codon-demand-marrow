"""Load the Tabula Muris FACS count matrix and attach per-cell information.

The counts arrive as a CSV inside a zip, genes down the rows and cells across
the columns -- the transpose of what everything downstream wants, and large
enough that reading it whole as a dense frame is wasteful. It is read in
chunks, kept sparse, stacked and transposed once.

Three files describe the cells and they are easy to confuse: the *annotation*
file carries the published cell type of each cell, the *metadata* file carries
the mouse and sort gate of each plate, and the cell name itself encodes the
plate. All three are needed, because the mouse identity is what makes the
within-mouse permutation test possible and the sort gate is what makes the
batch-effect caveat checkable.
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

__all__ = ["RawCounts", "load_counts", "load_cell_info"]


@dataclass
class RawCounts:
    """Sparse count matrix with its gene and cell names."""

    matrix: sp.csr_matrix
    gene_names: pd.Index
    cell_names: pd.Index

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape


def load_counts(
    counts_zip: Path | str,
    member: str,
    chunk_size: int = 2000,
) -> RawCounts:
    """Read the count CSV from inside a zip into a sparse cells x genes matrix."""
    gene_names: list[str] = []
    blocks: list[sp.csr_matrix] = []
    cell_names: pd.Index | None = None

    with zipfile.ZipFile(counts_zip) as archive, archive.open(member) as handle:
        for chunk in pd.read_csv(handle, index_col=0, chunksize=chunk_size):
            if cell_names is None:
                cell_names = chunk.columns
            gene_names.extend(chunk.index)
            blocks.append(sp.csr_matrix(chunk.values.astype(np.float32)))

    if cell_names is None:
        raise ValueError(f"{member} in {counts_zip} held no rows")

    matrix = sp.vstack(blocks).T.tocsr()
    logger.info("counts loaded: %d cells x %d genes", *matrix.shape)
    return RawCounts(
        matrix=matrix,
        gene_names=pd.Index(gene_names),
        cell_names=pd.Index(cell_names),
    )


def load_cell_info(
    annotation_path: Path | str,
    metadata_path: Path | str,
    cell_names: pd.Index,
    tissue: str,
) -> pd.DataFrame:
    """Per-cell table of plate, mouse, sort gate and published cell type.

    Cells without a published label are kept, with a missing cell type: they
    still belong in the clustering and in figure 1, and are only excluded once
    the analysis needs a label.
    """
    annotations = pd.read_csv(annotation_path, low_memory=False)
    annotations = annotations[annotations["tissue"] == tissue]
    annotations = annotations.set_index("cell")

    metadata = pd.read_csv(metadata_path, index_col=0)

    # Cell names look like well.PLATE.mouse...; the plate is the second field.
    plate = [name.split(".")[1] for name in cell_names]

    info = pd.DataFrame({"plate": plate}, index=cell_names)
    info = info.join(metadata, on="plate")
    info = info.join(annotations["cell_ontology_class"])

    missing_plate = info["mouse.id"].isna().sum()
    if missing_plate:
        raise ValueError(
            f"{missing_plate} cells have a plate that is not in the metadata file; "
            "the mouse of those cells is unknown and the within-mouse test would "
            "quietly drop them"
        )

    logger.info(
        "cell info: %d labelled of %d cells, %d label classes, %d mice, gates %s",
        int(info["cell_ontology_class"].notna().sum()),
        len(info),
        int(info["cell_ontology_class"].nunique()),
        int(info["mouse.id"].nunique()),
        sorted(info["subtissue"].dropna().unique()),
    )
    return info
