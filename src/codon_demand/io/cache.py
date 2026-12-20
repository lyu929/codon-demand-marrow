"""On-disk artifacts, so each stage can be re-run on its own.

The pipeline is a chain: cells, reference, demand, cost, figures. Clustering
takes minutes and the permutation tests take longer, so re-running the whole
chain to redraw a figure is the difference between a pipeline somebody uses and
one they abandon. Each stage writes its outputs here and the next stage reads
them, which also means a stage can be inspected in a notebook without rerunning
anything.

Artifacts carry the code version and the config they were produced from. A
stale artifact -- one written by a different config -- is refused rather than
loaded, because silently mixing results from two parameter sets is the kind of
bug that survives all the way into a figure.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = ["Cache", "config_fingerprint"]


def _plain(value: Any) -> Any:
    """Turn a config object into something JSON can hash deterministically."""
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _plain(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def config_fingerprint(config: Any, keys: list[str] | None = None) -> str:
    """Short hash of the config settings a stage depends on.

    ``keys`` names the sections that matter for one stage, so that changing,
    say, figure colours does not invalidate the permutation tests.
    """
    plain = _plain(config)
    if keys is not None:
        plain = {k: plain[k] for k in keys}
    encoded = json.dumps(plain, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()[:12]


class Cache:
    """Pickle-backed artifact store keyed by stage name."""

    def __init__(self, directory: Path | str, version: str):
        self.directory = Path(directory)
        self.version = version
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, stage: str) -> Path:
        return self.directory / f"{stage}.pkl"

    def exists(self, stage: str, fingerprint: str) -> bool:
        path = self._path(stage)
        if not path.exists():
            return False
        try:
            with open(path, "rb") as handle:
                header = pickle.load(handle)
        except Exception:
            logger.warning("artifact %s could not be read and will be rebuilt", path)
            return False
        return (
            header.get("fingerprint") == fingerprint
            and header.get("version") == self.version
        )

    def save(self, stage: str, fingerprint: str, payload: Any) -> Path:
        path = self._path(stage)
        partial = path.with_suffix(".pkl.part")
        with open(partial, "wb") as handle:
            pickle.dump(
                {"fingerprint": fingerprint, "version": self.version, "stage": stage},
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        partial.replace(path)
        logger.info("saved artifact %s (%.1f MB)", path, path.stat().st_size / 1e6)
        return path

    def load(self, stage: str, fingerprint: str | None = None) -> Any:
        path = self._path(stage)
        if not path.exists():
            raise FileNotFoundError(
                f"artifact {path} is missing. Run the stage that produces it, "
                f"or `codon-demand run --from {stage}`."
            )
        with open(path, "rb") as handle:
            header = pickle.load(handle)
            payload = pickle.load(handle)

        if fingerprint is not None and header.get("fingerprint") != fingerprint:
            raise ValueError(
                f"artifact {path} was written under a different config "
                f"({header.get('fingerprint')} vs {fingerprint}). Re-run that stage "
                "rather than mixing results from two parameter sets."
            )
        if header.get("version") != self.version:
            logger.warning(
                "artifact %s was written by version %s, running %s",
                path,
                header.get("version"),
                self.version,
            )
        return payload

    def clear(self, stage: str | None = None) -> None:
        targets = [self._path(stage)] if stage else sorted(self.directory.glob("*.pkl"))
        for path in targets:
            if path.exists():
                path.unlink()
                logger.info("removed %s", path)
