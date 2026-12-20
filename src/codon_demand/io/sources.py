"""The eight input files, where they come from, and how to fetch them.

Every external file is declared here with its URL and its expected size, so
``codon-demand fetch`` is a single auditable step and the rest of the pipeline
never reaches the network. That separation is what lets the analysis run on a
machine without internet, and what makes "which version of Ensembl was this?"
answerable after the fact.

Sizes are checked, not just presence. A truncated download leaves a file that
exists and parses far enough to produce nonsense -- a half-read FASTA simply
has fewer genes, and nothing downstream would notice.
"""

from __future__ import annotations

import hashlib
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["Source", "SOURCES", "fetch_all", "resolve", "verify"]

_FIGSHARE = "https://ndownloader.figshare.com/files/"
_ENSEMBL = "https://ftp.ensembl.org/pub/release-110/fasta/mus_musculus/"
_MGI = "https://www.informatics.jax.org/downloads/reports/"
_PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7196831.1/"
_GTRNADB = "https://gtrnadb.ucsc.edu/genomes/eukaryota/Mmusc39/"


@dataclass(frozen=True)
class Source:
    """One external input file."""

    key: str
    relative_path: str
    url: str
    description: str
    #: Approximate size in MB; a download under half of this is treated as truncated.
    expected_mb: float
    #: Optional sha256, filled in after the first verified download.
    sha256: str | None = None

    def path(self, data_dir: Path) -> Path:
        return data_dir / self.relative_path


SOURCES: dict[str, Source] = {
    source.key: source
    for source in [
        Source(
            key="counts",
            relative_path="FACS.zip",
            url=_FIGSHARE + "10700143",
            description="Tabula Muris FACS/Smart-seq2 count matrices, all tissues",
            expected_mb=1200.0,
        ),
        Source(
            key="annotations",
            relative_path="annotations_facs.csv",
            url=_FIGSHARE + "13088129",
            description="Published cell type of each FACS cell",
            expected_mb=5.0,
        ),
        Source(
            key="metadata",
            relative_path="metadata_FACS.csv",
            url=_FIGSHARE + "10842785",
            description="Mouse and sort gate of each plate",
            expected_mb=0.05,
        ),
        Source(
            key="cds",
            relative_path="Mus_musculus.GRCm39.cds.all.fa.gz",
            url=_ENSEMBL + "cds/Mus_musculus.GRCm39.cds.all.fa.gz",
            description="Ensembl 110 coding sequences, for codon counts",
            expected_mb=25.0,
        ),
        Source(
            key="cdna",
            relative_path="Mus_musculus.GRCm39.cdna.all.fa.gz",
            url=_ENSEMBL + "cdna/Mus_musculus.GRCm39.cdna.all.fa.gz",
            description="Ensembl 110 full transcripts, for transcript lengths",
            expected_mb=55.0,
        ),
        Source(
            key="synonyms",
            relative_path="MRK_List2.rpt",
            url=_MGI + "MRK_List2.rpt",
            description="MGI marker list, old and current gene names",
            expected_mb=10.0,
        ),
        Source(
            key="dwell",
            relative_path="gobet/pnas.1918145117.sd01.xlsx",
            url=_PMC + "pnas.1918145117.sd01.xlsx",
            description="Gobet et al. 2020 Dataset S1, ribosome dwell times",
            expected_mb=0.2,
        ),
        Source(
            key="trna",
            relative_path="gtrnadb/mm39-tRNAs.tar.gz",
            url=_GTRNADB + "mm39-tRNAs.tar.gz",
            description="GtRNAdb mouse tRNA genes, for tAI",
            expected_mb=0.5,
        ),
    ]
}


def resolve(key: str, data_dir: Path) -> Path:
    """Local path of one source, checking it is there."""
    source = SOURCES[key]
    path = source.path(data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing ({source.description}). Run `codon-demand fetch` first."
        )
    return path


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify(source: Source, path: Path) -> None:
    """Check a downloaded file's size, and its checksum when one is recorded."""
    size_mb = path.stat().st_size / 1e6
    if size_mb < source.expected_mb / 2:
        raise ValueError(
            f"{path} is {size_mb:.1f} MB but about {source.expected_mb:.0f} MB was "
            "expected; the download looks truncated. Delete it and fetch again."
        )
    if source.sha256:
        digest = sha256(path)
        if digest != source.sha256:
            raise ValueError(
                f"{path} has sha256 {digest}, expected {source.sha256}. "
                "The remote file has changed, so results may not be reproducible."
            )


def fetch_all(data_dir: Path, force: bool = False) -> dict[str, Path]:
    """Download every missing source into ``data_dir``.

    Downloads to a ``.part`` file and renames on success, so an interrupted
    fetch cannot leave a half-file that looks complete to the next run.
    """
    data_dir = Path(data_dir)
    paths: dict[str, Path] = {}

    for key, source in SOURCES.items():
        path = source.path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)

        if path.exists() and not force:
            verify(source, path)
            logger.info(
                "have %-46s %7.1f MB", source.relative_path, path.stat().st_size / 1e6
            )
        else:
            logger.info("fetching %s (%s)", source.relative_path, source.description)
            partial = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(source.url, partial)
            partial.replace(path)
            verify(source, path)
            logger.info(
                "fetched %-46s %7.1f MB",
                source.relative_path,
                path.stat().st_size / 1e6,
            )

        paths[key] = path

    return paths
