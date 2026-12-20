"""Map expression-matrix gene symbols onto Ensembl gene symbols.

Tabula Muris was annotated years before Ensembl 110, so a sizeable minority of
its symbols have since been renamed -- histones above all. **A failed match
raises nothing.** It silently drops the gene from the codon count, which biases
demand towards whichever genes happened to keep their names. The match rate is
therefore returned with the mapping and checked against a floor by the caller.

Matching is two-pass: exact symbols first, then MGI's synonym list for the
leftovers. The synonym pass is deliberately conservative, because a wrong match
is worse than a missing one:

* an old name that MGI lists for several genes is ambiguous and is dropped;
* an old name is not used if the matrix already has a column under the new
  name, since that column is the gene and this one is something else;
* two matrix genes are never allowed to land on the same Ensembl gene.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "GeneMapping",
    "load_mgi_synonyms",
    "build_gene_map",
    "check_match_rate",
    "map_positions",
]


@dataclass(frozen=True)
class GeneMapping:
    """Matrix symbol -> Ensembl symbol, with the diagnostics that justify it."""

    mapping: dict[str, str]
    direct: dict[str, str]
    via_synonym: dict[str, str]
    #: Share of expressed genes matched, exact pass only.
    direct_gene_rate: float
    #: Share of expressed genes matched after synonyms.
    final_gene_rate: float
    #: Share of reads carried by matched genes, after synonyms.
    final_read_rate: float
    unmatched_by_reads: pd.Series = field(repr=False, default_factory=pd.Series)

    def __len__(self) -> int:
        return len(self.mapping)

    def summary(self) -> str:
        return (
            f"{self.direct_gene_rate:.1%} of expressed genes match by symbol alone, "
            f"{self.final_gene_rate:.1%} after MGI synonyms "
            f"({self.final_read_rate:.1%} of reads); "
            f"{len(self.via_synonym)} genes recovered by synonym"
        )


def load_mgi_synonyms(
    synonym_path: Path | str,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build an old-name -> current-name table from the MGI marker list.

    ``extra`` adds hand-checked entries for names MGI does not list under the
    spelling the matrix uses. Each one is a claim about a specific gene, so
    they live in config rather than in this code.
    """
    mgi = pd.read_csv(synonym_path, sep="\t", dtype=str, quoting=3)
    # MGI column headers carry a parenthesised note; keep the name itself.
    mgi.columns = [column.split(" (")[0] for column in mgi.columns]
    mgi = mgi[mgi["Feature Type"] == "protein coding gene"]
    mgi = mgi[mgi["Marker Synonyms"].notna()]

    synonyms = mgi[["Marker Symbol", "Marker Synonyms"]].copy()
    synonyms["old_name"] = synonyms["Marker Synonyms"].str.split("|")
    synonyms = synonyms.explode("old_name")
    synonyms = synonyms[["old_name", "Marker Symbol"]].drop_duplicates()

    ambiguous = synonyms["old_name"].duplicated(keep=False)
    logger.info(
        "MGI synonyms: %d usable, %d dropped as ambiguous",
        int((~ambiguous).sum()),
        int(ambiguous.sum()),
    )
    synonyms = synonyms[~ambiguous]

    current_name = dict(zip(synonyms["old_name"], synonyms["Marker Symbol"]))
    if extra:
        current_name.update(extra)
        logger.info("added %d hand-checked synonyms from config", len(extra))
    return current_name


def build_gene_map(
    matrix_genes: pd.Index,
    ensembl_symbols: pd.Index,
    current_name: dict[str, str],
    all_matrix_symbols: set[str],
    reads_per_gene: pd.Series,
) -> GeneMapping:
    """Match expression-matrix symbols to Ensembl symbols.

    ``all_matrix_symbols`` is every symbol in the matrix *before* gene
    filtering. A synonym must not be used when the matrix already carries a
    column under the new name, even if that column was filtered out, because
    the two columns then measure different genes.
    """
    ensembl = set(ensembl_symbols)
    direct = {gene: gene for gene in matrix_genes if gene in ensembl}

    via_synonym: dict[str, str] = {}
    for gene in matrix_genes:
        if gene in direct or gene not in current_name:
            continue
        new_name = current_name[gene]
        if new_name in ensembl and new_name not in all_matrix_symbols:
            via_synonym[gene] = new_name

    collisions = Counter(via_synonym.values())
    dropped = {old for old, new in via_synonym.items() if collisions[new] > 1}
    if dropped:
        logger.info(
            "%d synonym matches dropped: two matrix genes, one Ensembl gene",
            len(dropped),
        )
    via_synonym = {old: new for old, new in via_synonym.items() if collisions[new] == 1}

    mapping = {**direct, **via_synonym}

    matched_direct = matrix_genes.isin(list(direct))
    matched_final = matrix_genes.isin(list(mapping))
    reads = reads_per_gene.reindex(matrix_genes)

    unmatched = reads[~matched_final].sort_values(ascending=False)

    result = GeneMapping(
        mapping=mapping,
        direct=direct,
        via_synonym=via_synonym,
        direct_gene_rate=float(matched_direct.mean()),
        final_gene_rate=float(matched_final.mean()),
        final_read_rate=float(reads[matched_final].sum() / reads.sum()),
        unmatched_by_reads=unmatched,
    )
    logger.info("%s", result.summary())
    if len(unmatched):
        logger.info(
            "largest unmatched genes by reads (expected: non-coding): %s",
            ", ".join(map(str, unmatched.index[:8])),
        )
    return result


def check_match_rate(mapping: GeneMapping, floor: float) -> None:
    """Fail loudly if too few genes matched.

    The whole point of a floor is that a bad annotation join produces plausible
    numbers rather than a crash. Without this the pipeline would happily report
    codon demand computed from two thirds of the transcriptome.
    """
    if mapping.final_gene_rate < floor:
        raise ValueError(
            f"only {mapping.final_gene_rate:.1%} of expressed genes matched Ensembl, "
            f"below the floor of {floor:.1%}. Check the Ensembl release and the MGI "
            "synonym file before trusting any codon demand computed from this."
        )


def map_positions(
    matrix_genes: pd.Index,
    mapping: dict[str, str],
    gene_names: pd.Index,
) -> tuple[list[str], np.ndarray]:
    """Genes that have a codon count, and their column positions in the matrix.

    Returned in ``matrix_genes`` order, which fixes the gene axis shared by the
    codon table and the abundance matrix for the rest of the pipeline.
    """
    kept = [gene for gene in matrix_genes if gene in mapping]
    positions = gene_names.get_indexer(kept)
    if (positions < 0).any():
        missing = [g for g, p in zip(kept, positions) if p < 0]
        raise ValueError(f"genes not found in the matrix columns: {missing[:5]}")
    return kept, positions
