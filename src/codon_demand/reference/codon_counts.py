"""Count codons per gene, and verify the reading frame.

The frame check is the reason this is its own module. Reading a coding sequence
one base out of frame raises no error and produces a full, plausible codon
table -- every number downstream would be wrong and nothing would say so. Three
independent checks run instead:

1. **Translate a known protein.** Beta-actin's N-terminus is textbook, so if
   the frame is right it must come out exactly.
2. **Recount one codon by hand.** Guards against a bug in the table assembly
   rather than in the frame.
3. **Count in-frame stop codons.** A frame shift scatters stops through most
   genes. A handful of genes legitimately read through a stop (selenoproteins,
   readthrough transcripts), so a small count is expected and a large one is
   not.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .genetic_code import (
    CODON_INDEX,
    N_SENSE_CODONS,
    STOP_CODONS,
    split_codons,
    translate,
)

logger = logging.getLogger(__name__)

__all__ = ["CodonTable", "build_codon_table", "check_reading_frame"]

#: First 20 residues of mouse beta-actin (UniProt P60710), used as the frame check.
ACTB_PROTEIN_START = "MDDDIAALVVDNGSGMCKAG"


@dataclass(frozen=True)
class CodonTable:
    """Codon counts per gene, ``(n_genes, 61)``, on the canonical codon axis."""

    counts: np.ndarray
    genes: list[str]
    #: Ensembl transcript chosen for each gene, aligned to ``genes``.
    transcript: list[str]
    #: Full transcript length (not CDS length) of that transcript, for TPM.
    transcript_length: np.ndarray
    #: Genes carrying a stop codon inside the frame.
    genes_with_inner_stop: list[str]

    def __len__(self) -> int:
        return len(self.genes)

    def position_of(self, gene: str) -> int:
        return self.genes.index(gene)

    def as_frame(self, sense_codons: Sequence[str]) -> pd.DataFrame:
        return pd.DataFrame(self.counts, index=self.genes, columns=list(sense_codons))


def build_codon_table(
    genes: Sequence[str],
    sequences: Sequence[str],
    transcripts: Sequence[str],
    transcript_length: np.ndarray,
) -> CodonTable:
    """Build the gene x 61 codon count table.

    ``genes`` are expression-matrix symbols; ``sequences`` the chosen coding
    sequence for each, in the same order.
    """
    genes = list(genes)
    counts = np.zeros((len(genes), N_SENSE_CODONS), dtype=np.int32)
    inner_stop = np.zeros(len(genes), dtype=bool)

    for row, sequence in enumerate(sequences):
        codons = split_codons(sequence)
        # The final codon is the stop codon and is expected; any earlier stop
        # is what check 3 counts.
        inner_stop[row] = any(codon in STOP_CODONS for codon in codons[:-1])
        for codon, n in Counter(codons).items():
            position = CODON_INDEX.get(codon)
            if position is not None:
                counts[row, position] = n

    table = CodonTable(
        counts=counts,
        genes=genes,
        transcript=list(transcripts),
        transcript_length=np.asarray(transcript_length, dtype=float),
        genes_with_inner_stop=[g for g, stop in zip(genes, inner_stop) if stop],
    )
    logger.info("codon table built: %d genes x %d codons", len(genes), N_SENSE_CODONS)
    return table


def check_reading_frame(
    table: CodonTable,
    best_cds: pd.DataFrame,
    gene_map: dict[str, str],
    check_gene: str = "Actb",
    expected_protein_start: str = ACTB_PROTEIN_START,
    check_codon: str = "GCC",
    max_inner_stop_fraction: float = 0.01,
) -> None:
    """Run the three frame checks, raising on any failure.

    ``max_inner_stop_fraction`` is the share of genes allowed to carry an
    in-frame stop before the frame is called into question. Selenoproteins and
    readthrough transcripts put the true value well under 1%; a frame shift
    would put it near 100%.
    """
    # Check 1: a known protein must translate exactly.
    ensembl_gene = gene_map.get(check_gene, check_gene)
    sequence = best_cds.loc[ensembl_gene, "sequence"]
    protein = translate(sequence)
    if not protein.startswith(expected_protein_start):
        raise ValueError(
            f"reading-frame check failed: {check_gene} translates to "
            f"{protein[: len(expected_protein_start)]!r}, expected "
            f"{expected_protein_start!r}. Every codon count downstream is suspect."
        )
    logger.info("frame check 1: %s translates to %s...", check_gene, protein[:20])

    # Check 2: the assembled table must agree with a direct count.
    row = table.position_of(check_gene)
    from_table = int(table.counts[row, CODON_INDEX[check_codon]])
    counted = split_codons(sequence).count(check_codon)
    if from_table != counted:
        raise ValueError(
            f"codon table check failed: {check_codon} in {check_gene} is "
            f"{from_table} in the table but {counted} counted directly"
        )
    logger.info(
        "frame check 2: %s codons in %s agree (%d)", check_codon, check_gene, counted
    )

    # Check 3: in-frame stops must stay rare.
    n_inner_stop = len(table.genes_with_inner_stop)
    fraction = n_inner_stop / len(table)
    if fraction > max_inner_stop_fraction:
        raise ValueError(
            f"reading-frame check failed: {n_inner_stop} of {len(table)} genes "
            f"({fraction:.1%}) carry a stop codon inside the frame, above the "
            f"{max_inner_stop_fraction:.1%} allowed. This is what an off-by-one "
            "frame looks like."
        )
    logger.info(
        "frame check 3: %d of %d genes have an in-frame stop (%.2f%%), e.g. %s",
        n_inner_stop,
        len(table),
        fraction * 100,
        ", ".join(table.genes_with_inner_stop[:6]),
    )


def codon_cost_per_gene(
    table: CodonTable, dwell_time: np.ndarray, genes: Sequence[str] | None = None
) -> pd.Series:
    """Mean relative dwell time per codon of each gene on its own.

    Gives the scale against which a ~1% difference between cell types should be
    read: single genes span tens of percent, so a 1% spread over whole mRNA
    pools is small by comparison.
    """
    counts = table.counts.astype(float)
    cost = counts @ np.asarray(dwell_time) / counts.sum(axis=1)
    series = pd.Series(cost, index=table.genes)
    return series if genes is None else series[list(genes)]
