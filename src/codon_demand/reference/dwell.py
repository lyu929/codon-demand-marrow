"""Ribosome dwell times from Gobet et al. 2020, PNAS, Dataset S1.

The table holds log2 dwell times, centred on zero, for the E, P and A sites of
the ribosome, for several experiments. ``2 ** value`` is therefore the time
relative to a typical codon: 1 is average, 2 is twice as slow.

The A site is where the codon is decoded, so it is the default. Fed mice
without cycloheximide are the default experiment: cycloheximide freezes
elongating ribosomes and distorts the very quantity being measured.

These are mouse *liver* times. Using them for marrow assumes tRNA pools are
similar across tissues, which is exactly the assumption that cannot be checked
here -- hence :func:`load_all_experiments`, which repeats the analysis with
every mammalian table in the dataset so the conclusion can be shown not to rest
on one of them.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "DwellTimes",
    "load_dwell_sheets",
    "read_dwell",
    "relative_dwell_time",
    "MAIN_EXPERIMENT",
    "MAMMALIAN_EXPERIMENTS",
]

#: Fed mice, no cycloheximide, the experiment used for every headline number.
MAIN_EXPERIMENT = "Liver_Gobet_AL_NOCHX_DT"

#: Every mammalian table in Dataset S1, for the sensitivity analysis.
MAMMALIAN_EXPERIMENTS: dict[str, str] = {
    "liver, fed, no CHX (main)": "Liver_Gobet_AL_NOCHX_DT",
    "liver, fed, CHX": "Liver_Gobet_AL_CHX_DT",
    "liver, fasted, no CHX": "Liver_Gobet_FA_NOCHX_DT",
    "liver, fasted, CHX": "Liver_Gobet_FA_CHX_DT",
    "liver, Atger data": "Liver_Atger_DT",
    "liver, Howard data": "Liver_Howard_DT",
    "mouse kidney": "Kidney_Castelo_DT",
    "human cells": "Human_Lintner_DT",
}

_SHEETS = ("DTs_dataset_1", "DTs_dataset_2")


class DwellTimes:
    """Lazy reader over Dataset S1's sheets.

    The workbook is read once and kept, because the sensitivity analysis pulls
    a dozen columns out of it and re-reading an xlsx per column is slow.
    """

    def __init__(self, sheets: Sequence[pd.DataFrame]):
        self._sheets = list(sheets)

    @classmethod
    def from_file(cls, path: Path | str) -> DwellTimes:
        sheets = [pd.read_excel(path, sheet_name=name) for name in _SHEETS]
        logger.info("read %d dwell-time sheets from %s", len(sheets), path)
        return cls(sheets)

    def available(self) -> list[str]:
        """Experiment column names present in the workbook."""
        names: list[str] = []
        for sheet in self._sheets:
            names.extend(c for c in sheet.columns[2:] if isinstance(c, str))
        return names

    def log2(
        self, experiment: str, site: str, sense_codons: Sequence[str]
    ) -> pd.Series:
        """log2 dwell time of the 61 codons at one ribosome site."""
        if site not in ("E", "P", "A"):
            raise ValueError(f"site must be E, P or A; got {site!r}")
        for sheet in self._sheets:
            if experiment in sheet.columns:
                position = sheet.iloc[:, 0]
                at_site = sheet[position == site].set_index("codon")
                values = at_site[experiment].reindex(list(sense_codons))
                if values.isna().any():
                    missing = values.index[values.isna()].tolist()
                    raise ValueError(
                        f"{experiment} at site {site} has no value for {missing[:5]}"
                    )
                return values
        raise KeyError(
            f"experiment {experiment!r} not in Dataset S1; available: "
            f"{', '.join(self.available()[:8])}..."
        )


def load_dwell_sheets(path: Path | str) -> DwellTimes:
    return DwellTimes.from_file(path)


def read_dwell(
    dwell: DwellTimes,
    sense_codons: Sequence[str],
    experiment: str = MAIN_EXPERIMENT,
    site: str = "A",
) -> pd.Series:
    """log2 dwell times, with a check that the table really is centred."""
    values = dwell.log2(experiment, site, sense_codons)
    if abs(values.mean()) > 1e-3:
        raise ValueError(
            f"{experiment} at site {site} has mean log2 dwell "
            f"{values.mean():.4f}, expected ~0. The table is meant to be centred; "
            "an uncentred one would shift every cost by a constant factor."
        )
    return values


def relative_dwell_time(log2_dwell: pd.Series) -> np.ndarray:
    """Convert log2 dwell times to a relative time where a typical codon is 1."""
    return np.asarray(2.0 ** np.asarray(log2_dwell, dtype=float))


def three_site_dwell(
    dwell: DwellTimes,
    sense_codons: Sequence[str],
    experiment: str = MAIN_EXPERIMENT,
) -> np.ndarray:
    """Relative dwell time summed over the E, P and A sites.

    log2 times add, so summing in log space multiplies the relative times --
    the total time a codon occupies the ribosome rather than the decoding step
    alone.
    """
    total = sum(dwell.log2(experiment, site, sense_codons) for site in "EPA")
    return relative_dwell_time(total)
