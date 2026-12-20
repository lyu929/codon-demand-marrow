"""The standard genetic code and the 61 sense codons.

This module is pure: it depends on nothing but the standard library and numpy,
holds no state, and reads no files. Everything downstream that needs to know
what a codon is imports it from here, so there is exactly one definition of
codon order in the project.

Codon order matters. ``SENSE_CODONS`` is alphabetical (AAA, AAC, AAG, ...) and
every 61-long vector in this project -- codon counts, demand, dwell times, tAI
weights -- is indexed in that order. Mixing two orders would not raise an
error, it would quietly produce wrong numbers, so no other module may build its
own codon list.
"""

from __future__ import annotations

import itertools

import numpy as np

__all__ = [
    "STOP_CODONS",
    "GENETIC_CODE",
    "SENSE_CODONS",
    "CODON_INDEX",
    "CODON_AA",
    "N_SENSE_CODONS",
    "split_codons",
    "translate",
    "codon_label",
]

STOP_CODONS: frozenset[str] = frozenset({"TAA", "TAG", "TGA"})

# The standard code written in TCAG order, the conventional codon-table layout:
# first base varies slowest, third base fastest.
_AMINO_ACIDS_TCAG = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"

_TCAG_CODONS = ["".join(bases) for bases in itertools.product("TCAG", repeat=3)]

#: Codon -> single-letter amino acid, ``*`` for the three stop codons.
GENETIC_CODE: dict[str, str] = dict(zip(_TCAG_CODONS, _AMINO_ACIDS_TCAG))

_ALL_CODONS = ["".join(bases) for bases in itertools.product("ACGT", repeat=3)]

#: The 61 sense codons in alphabetical order. This is the canonical axis.
SENSE_CODONS: list[str] = [c for c in _ALL_CODONS if c not in STOP_CODONS]

#: Codon -> its position on the canonical axis.
CODON_INDEX: dict[str, int] = {codon: i for i, codon in enumerate(SENSE_CODONS)}

#: Amino acid of each sense codon, aligned to ``SENSE_CODONS``.
CODON_AA: np.ndarray = np.array([GENETIC_CODE[c] for c in SENSE_CODONS])

N_SENSE_CODONS: int = len(SENSE_CODONS)


def split_codons(sequence: str) -> list[str]:
    """Cut a coding sequence into codons.

    A trailing partial codon is returned as-is rather than dropped, so that a
    sequence whose length is not a multiple of three stays visible to the
    caller instead of being silently trimmed.
    """
    return [sequence[i : i + 3] for i in range(0, len(sequence), 3)]


def translate(sequence: str) -> str:
    """Translate a coding sequence in frame 0, ``*`` for stops.

    Raises ``KeyError`` on a partial or non-ACGT codon, which is what makes
    this usable as a frame check: a silent wrong answer would be worse.
    """
    return "".join(GENETIC_CODE[codon] for codon in split_codons(sequence))


def codon_label(codon: str) -> str:
    """Human-readable codon label, e.g. ``'D-GAT'``, for figures and logs."""
    return f"{GENETIC_CODE[codon]}-{codon}"
