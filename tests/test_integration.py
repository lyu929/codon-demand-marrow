"""End-to-end run of the analysis layers on synthetic data.

The unit tests check each piece; this checks that they compose -- that the
gene axis, the codon axis and the cell axis still line up once real objects are
passed between modules. Axis mix-ups are the failure mode that unit tests miss,
because each function is correct about its own arguments.

Synthetic data is built with a known answer: one cell type is given extra copies
of a gene rich in a slow codon, so demand and cost must both move in a
predictable direction. The cells stage itself is not exercised here -- it needs
scprep, umap-learn and phenograph, and what it produces (labels and an
embedding) is supplied directly.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from codon_demand.analysis.composition import (
    deviation_from_average,
    split_amino_acid_and_synonymous,
    variance_between_types,
)
from codon_demand.analysis.cost import percent_gap, percent_spread, type_cost
from codon_demand.analysis.demand import (
    count_cell_codons,
    rank_genes_by_abundance,
    type_demand,
    type_mean_abundance,
)
from codon_demand.analysis.permutation import (
    build_mouse_profiles,
    permutation_p,
    shuffle_over_cells,
    shuffle_within_mice,
)
from codon_demand.analysis.sensitivity import Variant, run_variants, sweep_genes_removed
from codon_demand.cells.abundance import abundance_cpm, abundance_tpm
from codon_demand.io.cache import Cache, config_fingerprint
from codon_demand.reference.codon_counts import build_codon_table
from codon_demand.reference.genetic_code import CODON_AA, CODON_INDEX, SENSE_CODONS

N_GENES = 60
N_CELLS_PER_TYPE = 40
# Five types, not three: the within-mouse test shuffles labels inside each
# mouse, so with k types per mouse the null has only k! arrangements to draw
# from. Three types give 6, too coarse to resolve p < 0.05 however strong the
# signal -- which is a property of the test, not a bug, and the reason the real
# dataset's 15 types matter.
TYPES = ["slowtype", "fasttype", "middle1", "middle2", "middle3"]
SLOW_CODON = "GAT"
FAST_CODON = "GCC"


@pytest.fixture(scope="module")
def world():
    """A small but complete dataset with a planted, known signal."""
    rng = np.random.default_rng(0)

    # Genes: random coding sequences, plus one deliberately rich in the slow codon.
    sequences = []
    for gene in range(N_GENES):
        if gene == 0:
            body = SLOW_CODON * 40
        elif gene == 1:
            body = FAST_CODON * 40
        else:
            picks = rng.choice(SENSE_CODONS, size=40)
            body = "".join(picks)
        sequences.append("ATG" + body + "TAA")

    genes = [f"Gene{i}" for i in range(N_GENES)]
    table = build_codon_table(
        genes=genes,
        sequences=sequences,
        transcripts=[f"{g}-t1" for g in genes],
        transcript_length=rng.integers(800, 4000, size=N_GENES).astype(float),
    )

    # Cells: baseline expression, with a different gene boosted in each type,
    # so every type has its own codon signature rather than only two of them.
    boosted_gene = {cell_type: index for index, cell_type in enumerate(TYPES)}
    label, mouse, rows = [], [], []
    for cell_type in TYPES:
        for i in range(N_CELLS_PER_TYPE):
            counts = rng.lognormal(3.0, 0.4, size=N_GENES)
            counts[boosted_gene[cell_type]] *= 12.0
            rows.append(counts)
            label.append(cell_type)
            mouse.append(f"mouse{i % 3}")

    gene_reads = sp.csr_matrix(np.array(rows))
    return {
        "table": table,
        "gene_reads": gene_reads,
        "label": np.array(label),
        "mouse": np.array(mouse),
    }


@pytest.fixture(scope="module")
def dwell_time():
    """Flat dwell times, with one slow codon and one fast one."""
    times = np.ones(len(SENSE_CODONS))
    times[CODON_INDEX[SLOW_CODON]] = 3.0
    times[CODON_INDEX[FAST_CODON]] = 0.4
    return times


@pytest.fixture(scope="module")
def analysed(world, dwell_time):
    """Run layers B and C the way the pipeline does."""
    table = world["table"]
    tpm = abundance_tpm(world["gene_reads"], table.transcript_length)
    cell_codons = count_cell_codons(tpm, table.counts)
    demand = type_demand(cell_codons, world["label"], TYPES)
    cost = type_cost(demand, dwell_time, TYPES)
    return {"tpm": tpm, "cell_codons": cell_codons, "demand": demand, "cost": cost}


# --------------------------------------------------------------------------
# Axes line up
# --------------------------------------------------------------------------


def test_codon_table_and_abundance_share_a_gene_axis(world, analysed):
    assert world["gene_reads"].shape[1] == world["table"].counts.shape[0]
    assert analysed["cell_codons"].shape == (
        len(TYPES) * N_CELLS_PER_TYPE,
        len(SENSE_CODONS),
    )


def test_demand_has_one_row_per_type_and_sums_to_one(analysed):
    assert analysed["demand"].shape == (len(TYPES), len(SENSE_CODONS))
    np.testing.assert_allclose(analysed["demand"].sum(axis=1), 1.0)


def test_cost_is_indexed_by_type_name(analysed):
    assert list(analysed["cost"].index) == TYPES


# --------------------------------------------------------------------------
# The planted signal comes out
# --------------------------------------------------------------------------


def test_the_boosted_type_demands_more_of_the_slow_codon(analysed):
    demand = analysed["demand"]
    slow_position = CODON_INDEX[SLOW_CODON]
    slow_demand = demand[TYPES.index("slowtype"), slow_position]
    for other in ("middle1", "middle2", "middle3", "fasttype"):
        assert slow_demand > demand[TYPES.index(other), slow_position]


def test_the_boosted_type_costs_more(analysed):
    cost = analysed["cost"]
    assert cost.idxmax() == "slowtype"
    assert cost.idxmin() == "fasttype"
    assert percent_spread(cost) > 0


def test_the_group_gap_has_the_expected_sign(analysed):
    gap = percent_gap(analysed["cost"], slow=["slowtype"], fast=["fasttype"])
    assert gap > 0


def test_removing_the_responsible_gene_collapses_the_signal(world, dwell_time):
    """The control must actually work: drop gene 0 and the slow type falls back."""
    table = world["table"]
    tpm = abundance_tpm(world["gene_reads"], table.transcript_length)

    with_gene = type_cost(
        type_demand(count_cell_codons(tpm, table.counts), world["label"], TYPES),
        dwell_time,
        TYPES,
    )
    without_gene = type_cost(
        type_demand(
            count_cell_codons(tpm, table.counts, drop_genes=[0, 1]),
            world["label"],
            TYPES,
        ),
        dwell_time,
        TYPES,
    )
    assert percent_spread(without_gene) < percent_spread(with_gene)


# --------------------------------------------------------------------------
# Both permutation tests run on real objects
# --------------------------------------------------------------------------


def test_cell_level_permutation_detects_the_signal(world, analysed):
    type_code = np.array([TYPES.index(one) for one in world["label"]])
    null, distances = shuffle_over_cells(
        analysed["cell_codons"], type_code, n_shuffles=100, seed=0
    )
    observed = variance_between_types(analysed["demand"])
    assert distances.shape == (100, len(TYPES))
    assert permutation_p(null, observed) < 0.05


def test_within_mouse_permutation_runs_and_detects_the_signal(world, analysed):
    profiles = build_mouse_profiles(
        analysed["cell_codons"],
        world["label"],
        world["mouse"],
        TYPES,
        min_cells=5,
    )
    assert len(profiles) == len(TYPES) * 3
    result = shuffle_within_mice(profiles, n_shuffles=100, seed=0)
    assert result.p_value < 0.05


# --------------------------------------------------------------------------
# Variation split and sensitivity harness
# --------------------------------------------------------------------------


def test_variation_split_percentages_sum_to_one(analysed):
    deviation = deviation_from_average(analysed["demand"])
    amino_acid_part, synonymous_part = split_amino_acid_and_synonymous(
        deviation, CODON_AA
    )
    total = float((deviation**2).sum())
    shares = (
        float((amino_acid_part**2).sum()) / total,
        float((synonymous_part**2).sum()) / total,
    )
    assert sum(shares) == pytest.approx(1.0, rel=1e-9)
    assert all(0 <= share <= 1 for share in shares)


def test_sensitivity_table_has_a_row_per_variant(world, analysed, dwell_time):
    table = world["table"]
    tpm = analysed["tpm"]
    cpm = abundance_cpm(world["gene_reads"])
    type_abundance = type_mean_abundance(tpm, world["label"], TYPES)
    by_abundance = rank_genes_by_abundance(type_abundance)
    without_top = count_cell_codons(tpm, table.counts, by_abundance[:5])

    variants = [
        Variant(
            "main", analysed["cell_codons"], without_top, dwell_time, world["label"]
        ),
        Variant(
            "flat dwell times",
            analysed["cell_codons"],
            without_top,
            np.ones(len(SENSE_CODONS)),
            world["label"],
        ),
        Variant(
            "no length correction",
            count_cell_codons(cpm, table.counts),
            count_cell_codons(cpm, table.counts, by_abundance[:5]),
            dwell_time,
            world["label"],
        ),
    ]
    result = run_variants(
        variants, analysed["cost"], TYPES, TYPES, slow=["slowtype"], fast=["fasttype"]
    )

    assert len(result) == 3
    assert list(result["variant"]) == [
        "main",
        "flat dwell times",
        "no length correction",
    ]
    # The main variant is the reference, so it must agree with itself exactly.
    main = result.set_index("variant").loc["main"]
    assert main["rank corr. with main"] == pytest.approx(1.0)
    assert main["slow vs fast %"] == pytest.approx(
        percent_gap(analysed["cost"], ["slowtype"], ["fasttype"])
    )
    # Flat dwell times remove the mechanism, so the gap must shrink towards zero.
    flat = result.set_index("variant").loc["flat dwell times"]
    assert abs(flat["slow vs fast %"]) < abs(main["slow vs fast %"])


def test_gene_removal_sweep_covers_every_cut_off(world, analysed, dwell_time):
    table = world["table"]
    tpm = analysed["tpm"]
    type_abundance = type_mean_abundance(tpm, world["label"], TYPES)
    by_abundance = rank_genes_by_abundance(type_abundance)

    sweep = sweep_genes_removed(
        counts_for=lambda n: count_cell_codons(tpm, table.counts, by_abundance[:n]),
        cell_label=world["label"],
        types=TYPES,
        type_names=TYPES,
        dwell_time=dwell_time,
        reference_cost=analysed["cost"],
        gene_counts=[0, 1, 5, 10],
        watch_types=["slowtype"],
        slow=["slowtype"],
        fast=["fasttype"],
    )
    assert list(sweep["genes removed"]) == [0, 1, 5, 10]
    assert "rank of slowtype" in sweep.columns
    assert sweep["rank of slowtype"].between(1, len(TYPES)).all()


# --------------------------------------------------------------------------
# Artifact cache
# --------------------------------------------------------------------------


def test_cache_round_trip(tmp_path):
    cache = Cache(tmp_path, version="1.0.0")
    payload = {"numbers": np.arange(5), "text": "hello"}
    cache.save("demand", "abc123", payload)

    assert cache.exists("demand", "abc123")
    loaded = cache.load("demand", "abc123")
    np.testing.assert_array_equal(loaded["numbers"], payload["numbers"])
    assert loaded["text"] == "hello"


def test_cache_refuses_a_different_fingerprint(tmp_path):
    """Mixing results from two parameter sets must fail, not silently load."""
    cache = Cache(tmp_path, version="1.0.0")
    cache.save("demand", "abc123", {"x": 1})
    assert not cache.exists("demand", "different")
    with pytest.raises(ValueError, match="different config"):
        cache.load("demand", "different")


def test_cache_reports_a_missing_stage_clearly(tmp_path):
    cache = Cache(tmp_path, version="1.0.0")
    with pytest.raises(FileNotFoundError, match="is missing"):
        cache.load("demand")


def test_cache_clear(tmp_path):
    cache = Cache(tmp_path, version="1.0.0")
    cache.save("demand", "abc", {"x": 1})
    cache.save("cost", "abc", {"x": 2})
    cache.clear("demand")
    assert not cache.exists("demand", "abc")
    assert cache.exists("cost", "abc")
    cache.clear()
    assert not cache.exists("cost", "abc")


def test_config_fingerprint_is_stable_and_sensitive():
    from codon_demand.config import Config

    config = Config()
    first = config_fingerprint(config, ["statistics"])
    assert first == config_fingerprint(Config(), ["statistics"])

    from dataclasses import replace

    changed = replace(config, statistics=replace(config.statistics, seed=99))
    assert config_fingerprint(changed, ["statistics"]) != first
    # A section the key does not name must not affect it.
    other = replace(config, dwell=replace(config.dwell, site="P"))
    assert config_fingerprint(other, ["statistics"]) == first
