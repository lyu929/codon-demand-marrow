"""Turn read counts into mRNA abundance.

**The analysis decision.** These are full-length Smart-seq2 reads, not UMIs, so
a long transcript yields more reads per molecule than a short one. Codon demand
multiplies abundance by codon count, and codon count is itself proportional to
length -- so feeding it raw reads counts gene length twice and tilts demand
towards whatever codons long genes happen to prefer.

Dividing reads by transcript length first (TPM) removes that. Full transcript
length is the right divisor rather than CDS length, because reads come from the
untranslated regions too.

Both units are built here. CPM, the uncorrected version, is kept so the
sensitivity analysis can show how much the correction changed -- a decision
that changes nothing is worth knowing about too.
"""

from __future__ import annotations

import logging

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)

__all__ = ["scale_rows_to_million", "abundance_tpm", "abundance_cpm"]


def scale_rows_to_million(matrix: sp.spmatrix) -> sp.csr_matrix:
    """Scale every cell so that its values sum to one million."""
    row_sum = np.asarray(matrix.sum(axis=1)).ravel()
    if (row_sum == 0).any():
        raise ValueError(
            f"{int((row_sum == 0).sum())} cells have no reads in the mapped genes "
            "and cannot be scaled; they should have been removed by QC"
        )
    return (sp.diags(1e6 / row_sum) @ matrix).tocsr()


def abundance_cpm(gene_reads: sp.spmatrix) -> sp.csr_matrix:
    """Counts per million: no length correction."""
    return scale_rows_to_million(gene_reads.astype(float))


def abundance_tpm(
    gene_reads: sp.spmatrix, transcript_length: np.ndarray
) -> sp.csr_matrix:
    """Transcripts per million: divide by transcript length, then rescale."""
    transcript_length = np.asarray(transcript_length, dtype=float)
    if gene_reads.shape[1] != len(transcript_length):
        raise ValueError(
            f"{gene_reads.shape[1]} genes but {len(transcript_length)} lengths"
        )
    if not np.all(transcript_length > 0):
        raise ValueError("every transcript length must be positive")
    per_length = gene_reads.astype(float) @ sp.diags(1.0 / transcript_length)
    logger.info("abundance converted to TPM over %d genes", gene_reads.shape[1])
    return scale_rows_to_million(per_length)
