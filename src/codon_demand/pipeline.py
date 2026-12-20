"""Stage definitions and the dependency graph between them.

Six stages:

    reference ─┐
               ├─> codons ─> demand ─> cost ─> figures
    cells ─────┘

``reference`` depends only on the genome annotation and ``cells`` only on the
experiment, so neither waits for the other -- which also means a change to the
cell filters does not force the coding sequences to be parsed again.

What gets cached is chosen by what is expensive to recompute, not by what is
large. Clustering and the permutation tests take minutes, so their results are
stored. The normalised expression matrix is hundreds of megabytes but is two
cheap operations away from the sparse counts, so it is rebuilt on demand by
:func:`expression_matrix` instead of being written to disk.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import __version__
from .analysis import composition, permutation
from .analysis import cost as cost_mod
from .analysis import demand as demand_mod
from .analysis.sensitivity import Variant, run_variants, sweep_genes_removed
from .cells import abundance, embed, load, qc
from .cells.types import build_cell_types
from .config import Config
from .io import sources
from .io.cache import Cache, config_fingerprint
from .io.fasta import sequence_lengths
from .reference import codon_counts, gene_map, tai, transcripts
from .reference import dwell as dwell_mod
from .reference.genetic_code import CODON_AA, SENSE_CODONS

logger = logging.getLogger(__name__)

__all__ = ["STAGE_ORDER", "run", "expression_matrix", "Stage"]

STAGE_ORDER = ["reference", "cells", "codons", "demand", "cost", "figures"]

#: Config sections each stage's cache key depends on. Changing figure colours
#: must not invalidate the permutation tests, and changing the seed must
#: invalidate everything downstream of it.
_FINGERPRINT_KEYS: dict[str, list[str]] = {
    "reference": ["reference"],
    "cells": ["cell_qc", "embedding", "statistics", "cell_types"],
    "codons": ["cell_qc", "embedding", "reference", "statistics", "cell_types"],
    "demand": ["cell_qc", "embedding", "reference", "statistics", "cell_types"],
    "cost": ["cell_qc", "embedding", "reference", "statistics", "cell_types", "dwell"],
    "figures": [
        "cell_qc",
        "embedding",
        "reference",
        "statistics",
        "cell_types",
        "dwell",
    ],
}


@dataclass
class Stage:
    name: str
    needs: list[str]
    run: Callable[[Config, dict[str, Any]], Any]


# --------------------------------------------------------------------------
# Helpers shared by stages
# --------------------------------------------------------------------------


def expression_matrix(cells: dict[str, Any]) -> pd.DataFrame:
    """Rebuild the normalised expression matrix from the cached sparse counts.

    Not cached: two cheap operations on a matrix that would otherwise be the
    largest artifact in the project by an order of magnitude.
    """
    frame = pd.DataFrame(
        cells["counts"].toarray(),
        index=cells["cell_index"],
        columns=cells["gene_names"],
    )
    return embed.normalise(frame)


def _mapped_gene_reads(cells: dict[str, Any], codons: dict[str, Any]) -> sp.csr_matrix:
    """Raw counts of the genes that have a codon count, in codon-table order."""
    return cells["counts_all_genes"][:, codons["gene_positions"]].astype(float)


# --------------------------------------------------------------------------
# Stage: reference  (genome annotation only)
# --------------------------------------------------------------------------


def stage_reference(config: Config, _upstream: dict[str, Any]) -> dict[str, Any]:
    data = config.paths.data
    cds = transcripts.load_coding_sequences(sources.resolve("cds", data))
    best_cds = transcripts.choose_one_transcript_per_gene(cds)
    current_name = gene_map.load_mgi_synonyms(
        sources.resolve("synonyms", data), extra=config.reference.extra_synonyms
    )
    return {"best_cds": best_cds, "current_name": current_name}


# --------------------------------------------------------------------------
# Stage: cells  (experiment only)
# --------------------------------------------------------------------------


def stage_cells(config: Config, _upstream: dict[str, Any]) -> dict[str, Any]:
    data = config.paths.data
    cfg = config.cell_qc

    raw = load.load_counts(sources.resolve("counts", data), cfg.counts_member)
    cell_info = load.load_cell_info(
        sources.resolve("annotations", data),
        sources.resolve("metadata", data),
        raw.cell_names,
        cfg.tissue,
    )

    cell_filter = qc.filter_cells(
        raw.matrix,
        raw.gene_names,
        cell_info,
        min_genes=cfg.min_genes_per_cell,
        min_reads=cfg.min_reads_per_cell,
        spike_in_prefix=cfg.spike_in_prefix,
        percentile_range=tuple(cfg.percentile_range),
    )

    kept_counts = raw.matrix[cell_filter.keep]
    kept_info = cell_info[cell_filter.keep]

    gene_filter = qc.filter_genes(
        kept_counts,
        raw.gene_names,
        min_cells=cfg.min_cells_per_gene,
        spike_in_prefix=cfg.spike_in_prefix,
        exclude_genes=cfg.exclude_genes,
    )

    label = kept_info["cell_ontology_class"].values
    cell_types = build_cell_types(
        label,
        short_names=config.cell_types.short_names,
        groups=config.cell_types.groups,
        min_cells=config.statistics.min_cells_per_type,
    )

    expression = pd.DataFrame(
        kept_counts[:, gene_filter.keep].toarray(),
        index=kept_info.index,
        columns=raw.gene_names[gene_filter.keep],
    )
    expression = embed.normalise(expression)

    variable_genes = embed.select_variable_genes(
        expression,
        n_genes=config.embedding.n_variable_genes,
        n_bins=config.embedding.n_mean_bins,
    )
    embedding = embed.embed_and_cluster(
        expression,
        variable_genes,
        n_components=config.embedding.n_components,
        n_neighbors=config.embedding.umap_neighbors,
        min_dist=config.embedding.umap_min_dist,
        cluster_k=config.embedding.cluster_k,
        seed=config.statistics.seed,
    )
    agreement = embed.cluster_agreement(label, embedding.cluster)

    return {
        # Sparse, so cheap to store; expression is rebuilt from this.
        "counts": kept_counts[:, gene_filter.keep].tocsr(),
        "counts_all_genes": kept_counts.tocsr(),
        "gene_names": raw.gene_names[gene_filter.keep],
        "all_gene_names": raw.gene_names,
        "cell_index": kept_info.index,
        "cell_info": kept_info,
        "label": label,
        "mouse": kept_info["mouse.id"].values,
        "gate": kept_info["subtissue"].values,
        "cell_types": cell_types,
        "embedding": embedding,
        "agreement": agreement,
        "cell_filter": cell_filter,
        "gene_filter": gene_filter,
    }


# --------------------------------------------------------------------------
# Stage: codons  (joins the two)
# --------------------------------------------------------------------------


def stage_codons(config: Config, upstream: dict[str, Any]) -> dict[str, Any]:
    cells, reference = upstream["cells"], upstream["reference"]
    data = config.paths.data

    matrix_genes = cells["gene_names"]
    reads_per_gene = pd.Series(
        np.asarray(cells["counts_all_genes"].sum(axis=0)).ravel(),
        index=cells["all_gene_names"],
    )

    mapping = gene_map.build_gene_map(
        matrix_genes=matrix_genes,
        ensembl_symbols=reference["best_cds"].index,
        current_name=reference["current_name"],
        all_matrix_symbols=set(cells["all_gene_names"]),
        reads_per_gene=reads_per_gene,
    )
    gene_map.check_match_rate(mapping, config.reference.min_match_rate)

    genes, positions = gene_map.map_positions(
        matrix_genes, mapping.mapping, cells["all_gene_names"]
    )
    chosen = reference["best_cds"].loc[[mapping.mapping[g] for g in genes]]

    # Transcript length comes from the cDNA file: reads cover the whole
    # transcript, UTRs included, not only the coding part.
    lengths = sequence_lengths(sources.resolve("cdna", data), set(chosen["transcript"]))
    transcript_length = chosen["transcript"].map(lengths).to_numpy(dtype=float)
    if np.isnan(transcript_length).any():
        missing = chosen.index[np.isnan(transcript_length)][:5].tolist()
        raise ValueError(
            f"no cDNA record for the chosen transcript of {missing}; "
            "the CDS and cDNA files must come from the same Ensembl release"
        )

    table = codon_counts.build_codon_table(
        genes=genes,
        sequences=chosen["sequence"].tolist(),
        transcripts=chosen["transcript"].tolist(),
        transcript_length=transcript_length,
    )
    codon_counts.check_reading_frame(
        table,
        reference["best_cds"],
        mapping.mapping,
        check_gene=config.reference.frame_check_gene,
        expected_protein_start=config.reference.frame_check_protein,
        check_codon=config.reference.frame_check_codon,
        max_inner_stop_fraction=config.reference.max_inner_stop_fraction,
    )

    return {"mapping": mapping, "codon_table": table, "gene_positions": positions}


# --------------------------------------------------------------------------
# Stage: demand  (layer B)
# --------------------------------------------------------------------------


def stage_demand(config: Config, upstream: dict[str, Any]) -> dict[str, Any]:
    cells, codons = upstream["cells"], upstream["codons"]
    stats = config.statistics
    table = codons["codon_table"]
    types = cells["cell_types"]

    gene_reads = _mapped_gene_reads(cells, codons)
    tpm = abundance.abundance_tpm(gene_reads, table.transcript_length)
    cpm = abundance.abundance_cpm(gene_reads)

    cell_codons = demand_mod.count_cell_codons(tpm, table.counts)
    demand = demand_mod.type_demand(cell_codons, cells["label"], types.labels)

    deviation = composition.deviation_from_average(demand)
    amino_acid_part, synonymous_part = composition.split_amino_acid_and_synonymous(
        deviation, CODON_AA
    )
    total_variation = float((deviation**2).sum())

    # Test 1: shuffle labels over cells.
    in_types = np.isin(cells["label"], types.labels)
    type_code = pd.Categorical(
        cells["label"][in_types], categories=types.labels
    ).codes.astype(int)
    null_cells, null_per_type = permutation.shuffle_over_cells(
        cell_codons[in_types], type_code, stats.n_shuffles, stats.seed
    )
    observed = composition.variance_between_types(demand)
    cell_test = permutation.PermutationResult(
        observed=observed,
        null=null_cells,
        p_value=permutation.permutation_p(null_cells, observed),
        n_shuffles=stats.n_shuffles,
        null_per_type=null_per_type,
    )
    logger.info("cell-level permutation test: %s", cell_test.summary())

    # Test 2: shuffle within mice, so the mouse is the replicate.
    profiles = permutation.build_mouse_profiles(
        cell_codons,
        cells["label"],
        cells["mouse"],
        types.labels,
        min_cells=stats.min_cells_per_profile,
    )
    mouse_test = permutation.shuffle_within_mice(profiles, stats.n_shuffles, stats.seed)
    logger.info(
        "within-mouse permutation test over %d profiles: %s",
        len(profiles),
        mouse_test.summary(),
    )

    # Does the 50-cell cut-off change the answer? Repeat test 1 on every label.
    all_labels = list(types.sizes.index)
    all_codes = pd.Categorical(cells["label"], categories=all_labels).codes.astype(int)
    null_all, _ = permutation.shuffle_over_cells(
        cell_codons, all_codes, stats.n_shuffles, stats.seed
    )
    demand_all = demand_mod.type_demand(cell_codons, cells["label"], all_labels)

    # Control: does the difference survive without the most abundant genes?
    type_abundance = demand_mod.type_mean_abundance(tpm, cells["label"], types.labels)
    by_abundance = demand_mod.rank_genes_by_abundance(type_abundance)
    top_n = stats.genes_removed[1] if len(stats.genes_removed) > 1 else 50
    codons_without_top = demand_mod.count_cell_codons(
        tpm, table.counts, by_abundance[:top_n]
    )
    demand_without_top = demand_mod.type_demand(
        codons_without_top, cells["label"], types.labels
    )
    null_without_top, _ = permutation.shuffle_over_cells(
        codons_without_top[in_types], type_code, stats.n_shuffles, stats.seed
    )

    return {
        "tpm": tpm,
        "cpm": cpm,
        "cell_codons": cell_codons,
        "demand": demand,
        "deviation": deviation,
        "amino_acid_fraction": float((amino_acid_part**2).sum() / total_variation),
        "synonymous_fraction": float((synonymous_part**2).sum() / total_variation),
        "distance": pd.Series(
            composition.distance_from_average(demand), index=types.names
        ),
        "cell_test": cell_test,
        "mouse_test": mouse_test,
        "mouse_profiles": profiles,
        "all_label_observed": composition.variance_between_types(demand_all),
        "all_label_null_max": float(null_all.max()),
        "type_abundance": type_abundance,
        "by_abundance": by_abundance,
        "top_n_removed": top_n,
        "codons_without_top": codons_without_top,
        "demand_without_top": demand_without_top,
        "null_without_top_max": float(null_without_top.max()),
        "in_types": in_types,
        "type_code": type_code,
    }


# --------------------------------------------------------------------------
# Stage: cost  (layer C)
# --------------------------------------------------------------------------


def stage_cost(config: Config, upstream: dict[str, Any]) -> dict[str, Any]:
    cells, codons, demand_out = (
        upstream["cells"],
        upstream["codons"],
        upstream["demand"],
    )
    stats = config.statistics
    data = config.paths.data
    types = cells["cell_types"]
    table = codons["codon_table"]
    tpm = demand_out["tpm"]
    by_abundance = demand_out["by_abundance"]

    slow = types.group_members(config.cell_types.slow_group)
    fast = types.group_members(config.cell_types.fast_group)

    dwell_sheets = dwell_mod.load_dwell_sheets(sources.resolve("dwell", data))
    log2_dwell = dwell_mod.read_dwell(
        dwell_sheets, SENSE_CODONS, config.dwell.experiment, config.dwell.site
    )
    dwell_time = dwell_mod.relative_dwell_time(log2_dwell)

    trna_genes = tai.count_trna_genes(
        sources.resolve("trna", data), config.reference.trna_member
    )
    tai_time = tai.tai_waiting_time(tai.tai_weights(trna_genes, SENSE_CODONS))

    # Cost with all genes, and with the most abundant genes removed.
    cost_table = pd.DataFrame(index=types.names)
    intervals: dict[int, np.ndarray] = {}
    for n_removed in stats.genes_removed:
        cell_codons = demand_mod.count_cell_codons(
            tpm, table.counts, by_abundance[:n_removed]
        )
        cost_table[n_removed] = cost_mod.type_cost(
            demand_mod.type_demand(cell_codons, cells["label"], types.labels),
            dwell_time,
            types.names,
        )
        intervals[n_removed] = cost_mod.bootstrap_interval(
            cell_codons,
            cells["label"],
            types.labels,
            dwell_time,
            n_bootstrap=stats.n_bootstrap,
            seed=stats.seed,
        )

    main_cost = cost_table[0]

    # Per-mouse repetition of the group comparison.
    per_mouse: dict[int, pd.DataFrame] = {}
    for n_removed in stats.genes_removed:
        cell_codons = demand_mod.count_cell_codons(
            tpm, table.counts, by_abundance[:n_removed]
        )
        frame = pd.DataFrame(
            index=types.names, columns=np.unique(cells["mouse"]), dtype=float
        )
        for cell_type, name in zip(types.labels, types.names):
            for one_mouse in frame.columns:
                chosen = (cells["label"] == cell_type) & (cells["mouse"] == one_mouse)
                if chosen.sum() >= stats.min_cells_per_profile:
                    frame.loc[name, one_mouse] = cost_mod.pooled_cost(
                        cell_codons[chosen].mean(axis=0), dwell_time
                    )
        per_mouse[n_removed] = frame

    # Sensitivity: every decision that could have gone the other way.
    variants: list[Variant] = []
    cell_codons_main = demand_out["cell_codons"]
    codons_without_top = demand_out["codons_without_top"]

    for name, experiment in dwell_mod.MAMMALIAN_EXPERIMENTS.items():
        times = dwell_mod.relative_dwell_time(
            dwell_sheets.log2(experiment, config.dwell.site, SENSE_CODONS)
        )
        variants.append(
            Variant(name, cell_codons_main, codons_without_top, times, cells["label"])
        )
    variants.append(
        Variant(
            "E + P + A sites",
            cell_codons_main,
            codons_without_top,
            dwell_mod.three_site_dwell(
                dwell_sheets, SENSE_CODONS, config.dwell.experiment
            ),
            cells["label"],
        )
    )
    variants.append(
        Variant(
            "tAI instead of dwell times",
            cell_codons_main,
            codons_without_top,
            tai_time,
            cells["label"],
        )
    )

    # Reads without the length correction.
    cpm = demand_out["cpm"]
    cpm_abundance = demand_mod.type_mean_abundance(cpm, cells["label"], types.labels)
    by_cpm = demand_mod.rank_genes_by_abundance(cpm_abundance)
    variants.append(
        Variant(
            "reads not corrected for length",
            demand_mod.count_cell_codons(cpm, table.counts),
            demand_mod.count_cell_codons(
                cpm, table.counts, by_cpm[: demand_out["top_n_removed"]]
            ),
            dwell_time,
            cells["label"],
        )
    )

    # Stricter gene filters.
    gene_reads = _mapped_gene_reads(cells, codons)
    cells_with_gene = np.asarray((gene_reads > 0).sum(axis=0)).ravel()
    top_n = demand_out["top_n_removed"]
    for min_cells in stats.min_cells_sweep:
        too_rare = np.where(cells_with_gene < min_cells)[0]
        variants.append(
            Variant(
                f"genes in >= {min_cells} cells",
                demand_mod.count_cell_codons(tpm, table.counts, too_rare),
                demand_mod.count_cell_codons(
                    tpm, table.counts, np.union1d(too_rare, by_abundance[:top_n])
                ),
                dwell_time,
                cells["label"],
            )
        )

    # The percentile cell filter from homework 3.
    passes_percentile = cells["cell_filter"].keep_percentile[cells["cell_filter"].keep]
    variants.append(
        Variant(
            "percentile cell filter",
            cell_codons_main[passes_percentile],
            codons_without_top[passes_percentile],
            dwell_time,
            cells["label"][passes_percentile],
        )
    )

    sensitivity = run_variants(
        variants, main_cost, types.labels, types.names, slow, fast
    )

    sweep = sweep_genes_removed(
        counts_for=lambda n: demand_mod.count_cell_codons(
            tpm, table.counts, by_abundance[:n]
        ),
        cell_label=cells["label"],
        types=types.labels,
        type_names=types.names,
        dwell_time=dwell_time,
        reference_cost=main_cost,
        gene_counts=stats.genes_removed_sweep,
        watch_types=config.cell_types.watch_types or types.names[:1],
        slow=slow,
        fast=fast,
    )

    # How much of the gap is amino-acid composition rather than codon choice?
    same_choice = cost_mod.amino_acid_only_demand(demand_out["demand"], CODON_AA)
    gap_amino_acid_only = cost_mod.percent_gap(
        cost_mod.type_cost(same_choice, dwell_time, types.names), slow, fast
    )

    contributions = cost_mod.codon_contributions_to_gap(
        demand_out["demand"], dwell_time, types.names, SENSE_CODONS, slow, fast
    )

    gene_cost = codon_counts.codon_cost_per_gene(table, dwell_time)

    return {
        "log2_dwell": log2_dwell,
        "dwell_time": dwell_time,
        "tai_time": tai_time,
        "trna_genes": trna_genes,
        "cost": cost_table,
        "intervals": intervals,
        "per_mouse": per_mouse,
        "sensitivity": sensitivity,
        "sweep": sweep,
        "spread_percent": {
            n: cost_mod.percent_spread(cost_table[n]) for n in stats.genes_removed
        },
        "gap_percent": {
            n: cost_mod.percent_gap(cost_table[n], slow, fast)
            for n in stats.genes_removed
        },
        "gap_amino_acid_only": gap_amino_acid_only,
        "codon_contributions": contributions,
        "gene_cost": gene_cost,
        "slow_group": slow,
        "fast_group": fast,
    }


# --------------------------------------------------------------------------
# Stage: figures
# --------------------------------------------------------------------------


def stage_figures(config: Config, upstream: dict[str, Any]) -> dict[str, Any]:
    from .figures import draw_all

    return {"written": draw_all(config, upstream)}


STAGES: dict[str, Stage] = {
    "reference": Stage("reference", [], stage_reference),
    "cells": Stage("cells", [], stage_cells),
    "codons": Stage("codons", ["reference", "cells"], stage_codons),
    "demand": Stage("demand", ["cells", "codons"], stage_demand),
    "cost": Stage("cost", ["cells", "codons", "demand"], stage_cost),
    "figures": Stage("figures", ["cells", "codons", "demand", "cost"], stage_figures),
}


def run(
    config: Config,
    target: str = "figures",
    force_from: str | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run the pipeline up to ``target``, reusing cached stages where valid.

    ``force_from`` recomputes that stage and everything after it, which is what
    you want after changing code rather than config -- the fingerprint only sees
    config.
    """
    if target not in STAGES:
        raise ValueError(f"unknown stage {target!r}; expected one of {STAGE_ORDER}")

    config.ensure_directories()
    cache = Cache(config.paths.artifacts, __version__)

    if force_from is not None and force_from not in STAGES:
        raise ValueError(f"unknown stage {force_from!r}; expected one of {STAGE_ORDER}")

    forced_index = STAGE_ORDER.index(force_from) if force_from else len(STAGE_ORDER)
    wanted = STAGE_ORDER[: STAGE_ORDER.index(target) + 1]
    results: dict[str, Any] = {}

    for index, name in enumerate(wanted):
        stage = STAGES[name]
        fingerprint = config_fingerprint(config, _FINGERPRINT_KEYS[name])
        forced = index >= forced_index

        if use_cache and not forced and cache.exists(name, fingerprint):
            logger.info("stage %s: using cached artifact", name)
            results[name] = cache.load(name, fingerprint)
            continue

        logger.info("stage %s: running", name)
        upstream = {dep: results[dep] for dep in stage.needs}
        payload = stage.run(config, upstream)
        results[name] = payload
        if use_cache and name != "figures":
            cache.save(name, fingerprint, payload)

    return results
