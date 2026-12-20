"""tRNA adaptation index (tAI), the alternative to measured dwell times.

tAI estimates how well each codon is served by the tRNA pool from tRNA *gene
copy numbers* -- a proxy, not a measurement, but one tied to no particular
tissue. Measured dwell times are the opposite trade: a real measurement, from
the wrong tissue. Computing both is what lets the report say which of its
conclusions depend on that choice.

Wobble pairing is where the arithmetic lives. A tRNA can read codons its
anticodon does not match exactly, less efficiently; the penalties are the
values fitted by dos Reis et al. 2004.
"""

from __future__ import annotations

import logging
import re
import tarfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["count_trna_genes", "tai_weights", "tai_waiting_time"]

COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}

#: Codon third base -> (matching anticodon first base, wobble base, wobble penalty).
PAIRING: dict[str, tuple[str, str, float]] = {
    "T": ("A", "G", 0.41),
    "C": ("G", "A", 0.28),
    "A": ("T", "A", 0.9999),
    "G": ("C", "T", 0.68),
}

#: Codons whose amino acid has a single codon-anticodon pair, so no wobble.
NO_WOBBLE_CODONS = frozenset({"ATG", "TGG"})

#: tRNAs excluded: initiator Met starts translation rather than elongating,
#: and selenocysteine and suppressor tRNAs read stop codons.
EXCLUDED_TRNA = frozenset({"iMet", "SeC", "Sup"})

_TRNA_HEADER = re.compile(r"tRNA-(\w+)-([ACGT]{3})-\d+-\d+ ")


def count_trna_genes(trna_archive: Path | str, member: str) -> Counter[str]:
    """Count tRNA genes per anticodon from a GtRNAdb FASTA inside a tar archive."""
    with tarfile.open(trna_archive) as archive:
        handle = archive.extractfile(member)
        if handle is None:
            raise FileNotFoundError(f"{member} not found inside {trna_archive}")
        fasta = handle.read().decode()

    genes: Counter[str] = Counter()
    for amino_acid, anticodon in _TRNA_HEADER.findall(fasta):
        if amino_acid not in EXCLUDED_TRNA:
            genes[anticodon] += 1

    logger.info(
        "tRNA genes: %d elongator genes over %d anticodons",
        sum(genes.values()),
        len(genes),
    )
    return genes


def _geometric_mean(values: np.ndarray) -> float:
    return float(np.exp(np.log(values).mean()))


def trna_supply(codon: str, trna_genes: Counter[str]) -> float:
    """tRNA genes able to read a codon, wobble pairs counted at a discount."""
    first, second, third = codon
    anticodon_end = COMPLEMENT[second] + COMPLEMENT[first]
    match_base, wobble_base, penalty = PAIRING[third]

    matching = trna_genes[match_base + anticodon_end]
    if codon in NO_WOBBLE_CODONS:
        return float(matching)
    wobbling = trna_genes[wobble_base + anticodon_end]
    return float(matching + (1 - penalty) * wobbling)


def tai_weights(trna_genes: Counter[str], sense_codons: Sequence[str]) -> np.ndarray:
    """tAI weight of each codon, scaled so the best-served codon is 1.

    A codon with no tRNA at all gets the geometric mean of the others, the
    convention of dos Reis et al.: a zero would make the inverse infinite, and
    such codons are read by a tRNA that GtRNAdb assigns to another anticodon.
    """
    weight = np.array([trna_supply(c, trna_genes) for c in sense_codons], dtype=float)
    weight = weight / weight.max()
    n_zero = int((weight == 0).sum())
    if n_zero:
        weight[weight == 0] = _geometric_mean(weight[weight > 0])
        logger.info("%d codons had no tRNA and took the geometric mean weight", n_zero)
    return weight


def tai_waiting_time(weight: np.ndarray) -> np.ndarray:
    """Turn tAI weights into a waiting time comparable with dwell times.

    The inverse of the weight, rescaled so a typical codon is 1 -- the same
    convention as the measured tables, so the two can be swapped into the cost
    calculation without changing anything else.
    """
    waiting = 1.0 / np.asarray(weight, dtype=float)
    return waiting / _geometric_mean(waiting)
