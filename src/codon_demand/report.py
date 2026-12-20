"""Write every number the report quotes to a file.

A figure shows a trend; a claim in the text is a specific number, and six
months later nobody can tell whether "0.52%" came from this run or an earlier
one. Each table here is written to ``tables/`` as CSV, so a sentence in the
report can be checked against a file rather than against memory.

``summary.json`` holds the scalars -- the numbers that appear inline in
sentences and have no natural table.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .analysis.composition import variance_between_types
from .config import Config
from .reference.genetic_code import SENSE_CODONS, codon_label

logger = logging.getLogger(__name__)

__all__ = ["write_tables", "build_summary"]


def build_summary(config: Config, results: dict[str, Any]) -> dict[str, Any]:
    """Collect the scalar results that the report quotes in prose."""
    cells = results["cells"]
    types = cells["cell_types"]
    summary: dict[str, Any] = {
        "n_cells": int(cells["counts"].shape[0]),
        "n_genes": int(cells["counts"].shape[1]),
        "n_cell_types": len(types),
        "n_mice": int(pd.Series(cells["mouse"]).nunique()),
        "rrna_read_share": cells["gene_filter"].rrna_read_share,
        **{f"cluster_{k}": v for k, v in cells["agreement"].items()},
        "n_clusters": cells["embedding"].n_clusters,
        "modularity": cells["embedding"].modularity,
    }

    if "codons" in results:
        mapping = results["codons"]["mapping"]
        table = results["codons"]["codon_table"]
        summary.update(
            {
                "match_rate_symbols_only": mapping.direct_gene_rate,
                "match_rate_with_synonyms": mapping.final_gene_rate,
                "match_rate_reads": mapping.final_read_rate,
                "n_genes_with_codons": len(table),
                "n_genes_with_inner_stop": len(table.genes_with_inner_stop),
            }
        )

    if "demand" in results:
        demand_out = results["demand"]
        summary.update(
            {
                "variance_between_types": demand_out["cell_test"].observed,
                "variance_null_max": demand_out["cell_test"].null_max,
                "variance_p_value": demand_out["cell_test"].p_value,
                "mouse_variance_explained": demand_out["mouse_test"].observed,
                "mouse_null_max": demand_out["mouse_test"].null_max,
                "mouse_p_value": demand_out["mouse_test"].p_value,
                "amino_acid_fraction": demand_out["amino_acid_fraction"],
                "synonymous_fraction": demand_out["synonymous_fraction"],
                "variance_without_top_genes": variance_between_types(
                    demand_out["demand_without_top"]
                ),
                "variance_without_top_null_max": demand_out["null_without_top_max"],
                "largest_codon_share_difference_pp": float(
                    (
                        demand_out["demand"].max(axis=0)
                        - demand_out["demand"].min(axis=0)
                    ).max()
                    * 100
                ),
            }
        )

    if "cost" in results:
        cost_out = results["cost"]
        summary.update(
            {
                "spread_percent": cost_out["spread_percent"],
                "gap_percent": cost_out["gap_percent"],
                "gap_amino_acid_only_percent": cost_out["gap_amino_acid_only"],
                "slowest_type": str(cost_out["cost"][0].idxmax()),
                "fastest_type": str(cost_out["cost"][0].idxmin()),
                "dwell_experiment": config.dwell.experiment,
                "dwell_site": config.dwell.site,
            }
        )

    return summary


def write_tables(config: Config, results: dict[str, Any]) -> list[str]:
    """Write every result table to ``tables/`` and return the paths."""
    out = Path(config.paths.tables)
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def write(frame: pd.DataFrame | pd.Series, name: str) -> None:
        path = out / f"{name}.csv"
        frame.to_csv(path)
        written.append(str(path))

    cells = results["cells"]
    types = cells["cell_types"]

    write(cells["cell_types"].sizes.rename("n_cells"), "cell_type_sizes")
    write(
        cells["cell_filter"].percentile_loss_by_type.rename("share_lost"),
        "percentile_filter_loss_by_type",
    )

    if "codons" in results:
        mapping = results["codons"]["mapping"]
        write(mapping.unmatched_by_reads.head(50).rename("reads"), "unmatched_genes")

    if "demand" in results:
        demand_out = results["demand"]
        write(
            pd.DataFrame(demand_out["demand"], index=types.names, columns=SENSE_CODONS),
            "codon_demand",
        )
        write(
            pd.DataFrame(
                demand_out["deviation"], index=types.names, columns=SENSE_CODONS
            ),
            "codon_demand_clr_deviation",
        )
        write(demand_out["distance"].rename("aitchison_distance"), "type_distance")

    if "cost" in results:
        cost_out = results["cost"]
        write(cost_out["cost"], "cost_by_genes_removed")
        write(cost_out["sensitivity"].set_index("variant"), "sensitivity_variants")
        write(cost_out["sweep"].set_index("genes removed"), "gene_removal_sweep")
        for n_removed, frame in cost_out["per_mouse"].items():
            write(frame, f"cost_per_mouse_top{n_removed}_removed")
        contributions = cost_out["codon_contributions"].sort_values(ascending=False)
        contributions.index = [codon_label(c) for c in contributions.index]
        write(contributions.rename("contribution_to_gap"), "codon_contributions_to_gap")
        write(
            pd.Series(cost_out["dwell_time"], index=SENSE_CODONS).rename(
                "relative_dwell"
            ),
            "dwell_times",
        )
        write(
            pd.Series(cost_out["tai_time"], index=SENSE_CODONS).rename(
                "tai_waiting_time"
            ),
            "tai_waiting_times",
        )

    summary = build_summary(config, results)
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    written.append(str(summary_path))

    logger.info("wrote %d tables to %s", len(written), out)
    return written
