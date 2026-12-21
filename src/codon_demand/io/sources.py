"""The eight input files, where they come from, and how to fetch them.

Every external file is declared here with its URL, so ``codon-demand fetch`` is
a single auditable step and the rest of the pipeline never reaches the network.
That separation is what lets the analysis run on a machine without internet, and
what makes "which version of Ensembl was this?" answerable after the fact.

**Downloads are verified against the server's own ``Content-Length``**, not
against a size written into this file. An earlier version of this module
carried a hand-estimated ``expected_mb`` per source and rejected anything under
half of it; the estimate for the Tabula Muris archive was wrong, so a complete
download was reported as truncated. Comparing bytes received to bytes promised
needs no estimate, catches a genuinely cut-off transfer, and cannot go stale
when a host re-publishes a file.

Two further guards cover what ``Content-Length`` does not. A floor rejects a
response far too small to be data at all, which is what an HTML error page
served with status 200 looks like. And the size of every file that downloads
cleanly is recorded in ``sizes.json``, so a later fetch compares against a
measured number rather than a guessed one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = [
    "Source",
    "SOURCES",
    "fetch_all",
    "resolve",
    "verify",
    "download",
    "SIZES_FILE",
]

_FIGSHARE = "https://ndownloader.figshare.com/files/"
_ENSEMBL = "https://ftp.ensembl.org/pub/release-110/fasta/mus_musculus/"
_MGI = "https://www.informatics.jax.org/downloads/reports/"
_PMC = "https://pmc-oa-opendata.s3.amazonaws.com/PMC7196831.1/"
_GTRNADB = "https://gtrnadb.ucsc.edu/genomes/eukaryota/Mmusc39/"

#: Anything smaller than this is not one of these files. An HTML error page
#: served with status 200 is a few kB; the smallest real input here is the
#: plate metadata CSV, tens of kB.
MIN_PLAUSIBLE_BYTES = 10_000

#: Where measured sizes are recorded, inside the data directory.
SIZES_FILE = "sizes.json"

#: Read size for streaming a download.
CHUNK_BYTES = 1 << 20

#: Sent with every request. urllib's default is ``Python-urllib/3.x``, which
#: some hosts refuse outright -- GtRNAdb answers it with 403. This names the
#: tool and where to complain about it rather than impersonating a browser,
#: which is what a well-behaved scripted download should do.
USER_AGENT = (
    "codon-demand-marrow/1.0.0 "
    "(+https://github.com/lyu929/codon-demand-marrow; academic data fetch)"
)


@dataclass(frozen=True)
class Source:
    """One external input file."""

    key: str
    relative_path: str
    url: str
    description: str
    #: Optional sha256, for pinning a file once a release records one.
    sha256: str | None = None
    #: Human-facing download page, quoted when the direct URL is refused. A
    #: host that blocks scripted downloads still serves a browser, so naming
    #: the page and the destination turns a dead end into one manual step.
    page: str | None = None

    def manual_instructions(self, data_dir: Path) -> str:
        """What to do by hand when this source cannot be fetched."""
        where = self.page or self.url
        return (
            f"Download {self.description} from {where} "
            f"and save it as {self.path(data_dir)}"
        )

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
        ),
        Source(
            key="annotations",
            relative_path="annotations_facs.csv",
            url=_FIGSHARE + "13088129",
            description="Published cell type of each FACS cell",
        ),
        Source(
            key="metadata",
            relative_path="metadata_FACS.csv",
            url=_FIGSHARE + "10842785",
            description="Mouse and sort gate of each plate",
        ),
        Source(
            key="cds",
            relative_path="Mus_musculus.GRCm39.cds.all.fa.gz",
            url=_ENSEMBL + "cds/Mus_musculus.GRCm39.cds.all.fa.gz",
            description="Ensembl 110 coding sequences, for codon counts",
        ),
        Source(
            key="cdna",
            relative_path="Mus_musculus.GRCm39.cdna.all.fa.gz",
            url=_ENSEMBL + "cdna/Mus_musculus.GRCm39.cdna.all.fa.gz",
            description="Ensembl 110 full transcripts, for transcript lengths",
        ),
        Source(
            key="synonyms",
            relative_path="MRK_List2.rpt",
            url=_MGI + "MRK_List2.rpt",
            description="MGI marker list, old and current gene names",
        ),
        Source(
            key="dwell",
            relative_path="gobet/pnas.1918145117.sd01.xlsx",
            url=_PMC + "pnas.1918145117.sd01.xlsx",
            description="Gobet et al. 2020 Dataset S1, ribosome dwell times",
            page="https://pmc.ncbi.nlm.nih.gov/articles/PMC7196831/",
        ),
        Source(
            key="trna",
            relative_path="gtrnadb/mm39-tRNAs.tar.gz",
            url=_GTRNADB + "mm39-tRNAs.tar.gz",
            description="GtRNAdb mouse tRNA genes, for tAI",
            page="https://gtrnadb.ucsc.edu/genomes/eukaryota/Mmusc39/",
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


def sha256(path: Path, chunk_size: int = CHUNK_BYTES) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------
# Recorded sizes
# --------------------------------------------------------------------------


def _sizes_path(data_dir: Path) -> Path:
    return Path(data_dir) / SIZES_FILE


def read_sizes(data_dir: Path) -> dict[str, int]:
    path = _sizes_path(data_dir)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning("%s is not readable JSON and will be rewritten", path)
        return {}


def record_size(data_dir: Path, key: str, size: int) -> None:
    """Remember a file's measured size, so later runs compare against fact."""
    sizes = read_sizes(data_dir)
    sizes[key] = size
    _sizes_path(data_dir).write_text(json.dumps(dict(sorted(sizes.items())), indent=2))


# --------------------------------------------------------------------------
# Download and verification
# --------------------------------------------------------------------------


def verify(source: Source, path: Path, data_dir: Path | None = None) -> None:
    """Check a file already on disk.

    Only two things can be checked without the network: that the file is big
    enough to be data at all, and that it still has the size it had when it was
    downloaded. Both are facts, neither is an estimate.
    """
    size = path.stat().st_size
    if size < MIN_PLAUSIBLE_BYTES:
        raise ValueError(
            f"{path} is only {size} bytes, too small to be {source.description}. "
            "The server probably returned an error page. Delete it and fetch again."
        )

    if data_dir is not None:
        recorded = read_sizes(data_dir).get(source.key)
        if recorded is not None and recorded != size:
            raise ValueError(
                f"{path} is {size} bytes but was {recorded} when it was downloaded. "
                "Delete it and fetch again, or delete the recorded size in "
                f"{_sizes_path(data_dir)} if the change is expected."
            )

    if source.sha256:
        digest = sha256(path)
        if digest != source.sha256:
            raise ValueError(
                f"{path} has sha256 {digest}, expected {source.sha256}. "
                "The remote file has changed, so results may not be reproducible."
            )


def download(source: Source, path: Path) -> int:
    """Download one source, verifying the byte count against the server's own.

    Streams to a ``.part`` file and renames on success, so an interrupted fetch
    cannot leave a half-file that looks complete to the next run. Returns the
    number of bytes written.
    """
    # Before the .part file is opened, not after: two of these sources live in
    # a subdirectory, and the rename at the end is too late to create it.
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")

    request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response:
        header = response.headers.get("Content-Length")
        promised = int(header) if header and header.isdigit() else None
        if promised:
            logger.info("  %s: %.1f MB to fetch", source.relative_path, promised / 1e6)

        written = 0
        with open(partial, "wb") as handle:
            while chunk := response.read(CHUNK_BYTES):
                handle.write(chunk)
                written += len(chunk)

    if promised is not None and written != promised:
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"{source.relative_path} was cut off: received {written} of the "
            f"{promised} bytes the server promised. Fetch it again."
        )
    if written < MIN_PLAUSIBLE_BYTES:
        partial.unlink(missing_ok=True)
        raise ValueError(
            f"{source.relative_path} came back as only {written} bytes, too small "
            f"to be {source.description}. The server probably returned an error page."
        )
    if promised is None:
        logger.info(
            "  %s: server sent no Content-Length, so only the floor was checked",
            source.relative_path,
        )

    partial.replace(path)
    return written


def fetch_all(data_dir: Path, force: bool = False) -> dict[str, Path]:
    """Download every missing source into ``data_dir``.

    One failure does not stop the rest: with eight files from five hosts, an
    outage at one of them should not block the other seven. Failures are
    collected and raised together at the end, naming every file that is still
    missing.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    failures: dict[str, str] = {}

    for key, source in SOURCES.items():
        path = source.path(data_dir)
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            if path.exists() and not force:
                verify(source, path, data_dir)
                logger.info(
                    "have     %-46s %8.1f MB",
                    source.relative_path,
                    path.stat().st_size / 1e6,
                )
            else:
                logger.info(
                    "fetching %s (%s)", source.relative_path, source.description
                )
                written = download(source, path)
                verify(source, path)
                record_size(data_dir, key, written)
                logger.info(
                    "fetched  %-46s %8.1f MB", source.relative_path, written / 1e6
                )
            paths[key] = path
        except Exception as error:  # noqa: BLE001 - every failure is reported below
            failures[key] = f"{error}\n    {source.manual_instructions(data_dir)}"
            logger.error("failed   %-46s %s", source.relative_path, error)
            logger.error("         %s", source.manual_instructions(data_dir))

    if failures:
        lines = "\n".join(f"  {key}: {message}" for key, message in failures.items())
        raise ValueError(
            f"{len(failures)} of {len(SOURCES)} inputs could not be fetched:\n{lines}\n"
            "The others are in place; run `codon-demand fetch` again to retry these."
        )

    logger.info("all %d inputs present in %s", len(paths), data_dir)
    return paths
