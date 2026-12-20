"""Minimal FASTA reading, for plain or gzipped files."""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from pathlib import Path

__all__ = ["read_fasta", "sequence_lengths"]


def _open_text(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path)


def read_fasta(path: Path | str) -> Iterator[tuple[str, str]]:
    """Yield ``(header, sequence)`` for each record, header without its ``>``.

    Streams the file instead of loading it: the mouse cDNA FASTA is a few
    hundred MB and only two fields per record are ever needed.
    """
    header: str | None = None
    parts: list[str] = []
    with _open_text(path) as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header = line[1:].rstrip()
                parts = []
            else:
                parts.append(line.strip())
    if header is not None:
        yield header, "".join(parts)


def sequence_lengths(path: Path | str, wanted: set[str]) -> dict[str, int]:
    """Length of each wanted record, keyed by the first word of its header.

    Used for transcript lengths, where the sequence itself is not needed, so
    nothing but the lengths is kept in memory.
    """
    lengths: dict[str, int] = {}
    for header, sequence in read_fasta(path):
        name = header.split()[0]
        if name in wanted:
            lengths[name] = len(sequence)
    return lengths
