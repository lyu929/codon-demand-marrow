"""Choose one coding sequence per gene from the Ensembl CDS FASTA.

A gene has many annotated transcripts and this analysis needs exactly one
codon count per gene, so a rule is required. The rule here is: among the
transcripts with a complete reading frame, take the longest one that starts
with ATG.

Two filters are not cosmetic. Transcripts whose length is not a multiple of
three, or that do not end in a stop codon, are annotation fragments; counting
codons in them would count them out of frame. Mitochondrial genes use a
different genetic code, so the standard table would mistranslate them -- they
are dropped rather than special-cased, since they are 13 genes whose mRNA is
not made by cytoplasmic ribosomes anyway.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import pandas as pd

from ..io.fasta import read_fasta
from .genetic_code import STOP_CODONS

logger = logging.getLogger(__name__)

__all__ = ["load_coding_sequences", "choose_one_transcript_per_gene"]

_SYMBOL = re.compile(r"gene_symbol:(\S+)")
_BIOTYPE = re.compile(r"transcript_biotype:(\S+)")


def load_coding_sequences(cds_path: Path | str) -> pd.DataFrame:
    """Read protein-coding transcripts into a frame of transcript/symbol/sequence.

    Records without a gene symbol are skipped: they cannot be matched to the
    expression matrix, which is keyed by symbol.
    """
    records: list[tuple[str, str, str]] = []
    for header, sequence in read_fasta(cds_path):
        symbol = _SYMBOL.search(header)
        biotype = _BIOTYPE.search(header)
        if symbol is None or biotype is None:
            continue
        if biotype.group(1) != "protein_coding":
            continue
        records.append((header.split()[0], symbol.group(1), sequence))

    cds = pd.DataFrame(records, columns=["transcript", "symbol", "sequence"])
    logger.info("read %d protein-coding transcripts from %s", len(cds), cds_path)
    return cds


def choose_one_transcript_per_gene(cds: pd.DataFrame) -> pd.DataFrame:
    """Keep one complete, nuclear coding sequence per gene symbol.

    Returned frame is indexed by gene symbol with columns ``transcript``,
    ``sequence``, ``length`` and ``starts_atg``.
    """
    cds = cds.copy()
    cds["length"] = cds["sequence"].str.len()
    cds["starts_atg"] = cds["sequence"].str.startswith("ATG")

    whole_codons = cds["length"] % 3 == 0
    ends_with_stop = cds["sequence"].str[-3:].isin(STOP_CODONS)
    is_nuclear = ~cds["symbol"].str.startswith("mt-")
    usable = cds[whole_codons & ends_with_stop & is_nuclear]

    logger.info(
        "usable transcripts: %d of %d (dropped %d out of frame, %d without a stop, "
        "%d mitochondrial)",
        len(usable),
        len(cds),
        int((~whole_codons).sum()),
        int((~ends_with_stop).sum()),
        int((~is_nuclear).sum()),
    )

    # Longest ATG-starting transcript wins. The transcript id breaks ties so
    # that the choice does not depend on FASTA record order.
    usable = usable.sort_values(
        ["starts_atg", "length", "transcript"],
        ascending=[False, False, True],
    )
    best = usable.drop_duplicates("symbol").set_index("symbol")

    without_atg = int((~best["starts_atg"]).sum())
    if without_atg:
        logger.info(
            "%d genes have no ATG-starting transcript and keep their longest one",
            without_atg,
        )
    logger.info("one transcript chosen for each of %d genes", len(best))
    return best
