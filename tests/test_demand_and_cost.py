"""Codon demand and translation cost, against hand-computed values.

Hand-computed rather than only property-based: the demand formula is a weighted
sum that is easy to get subtly wrong (transposed, double-normalised, weighted by
the wrong axis), and every such mistake still yields a 61-vector summing to 1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from codon_demand.analysis.cost import (
    amino_acid_only_demand,
    bootstrap_interval,
    codon_contributions_to_gap,
    percent_gap,
    percent_spread,
    pooled_cost,
    type_cost,
)
from codon_demand.analysis.demand import (
    count_cell_codons,
    rank_genes_by_abundance,
    type_demand,
    type_mean_abundance,
)
from codon_demand.cells.abundance import (
    abundance_cpm,
    abundance_tpm,
    scale_rows_to_million,
)

# --------------------------------------------------------------------------
# A tiny world: 3 genes, 3 codons, 4 cells, 2 cell types
# --------------------------------------------------------------------------

CODON_COUNTS = np.array(
    [
        [2, 0, 1],  # gene 0
        [0, 3, 0],  # gene 1
        [1, 1, 1],  # gene 2
    ],
    dtype=float,
)

ABUNDANCE = np.array(
    [
        [10.0, 0.0, 0.0],  # cell 0, type A: gene 0 only
        [10.0, 0.0, 0.0],  # cell 1, type A
        [0.0, 10.0, 0.0],  # cell 2, type B: gene 1 only
        [0.0, 10.0, 0.0],  # cell 3, type B
    ]
)

LABEL = np.array(["A", "A", "B", "B"])
TYPES = ["A", "B"]


def test_count_cell_codons_by_hand():
    codons = count_cell_codons(ABUNDANCE, CODON_COUNTS)
    # Cell 0 holds 10 copies of gene 0, which carries 2, 0, 1 codons.
    np.testing.assert_allclose(codons[0], [20.0, 0.0, 10.0])
    np.testing.assert_allclose(codons[2], [0.0, 30.0, 0.0])


def test_count_cell_codons_accepts_a_sparse_matrix():
    dense = count_cell_codons(ABUNDANCE, CODON_COUNTS)
    sparse = count_cell_codons(sp.csr_matrix(ABUNDANCE), CODON_COUNTS)
    np.testing.assert_allclose(dense, sparse)


def test_dropping_a_gene_equals_removing_its_column():
    """Zeroing a row of the codon table must equal excluding that gene."""
    with_drop = count_cell_codons(ABUNDANCE, CODON_COUNTS, drop_genes=[0])
    kept = [1, 2]
    by_slicing = count_cell_codons(ABUNDANCE[:, kept], CODON_COUNTS[kept])
    np.testing.assert_allclose(with_drop, by_slicing)


def test_count_cell_codons_does_not_mutate_the_codon_table():
    before = CODON_COUNTS.copy()
    count_cell_codons(ABUNDANCE, CODON_COUNTS, drop_genes=[0, 1])
    np.testing.assert_array_equal(CODON_COUNTS, before)


def test_count_cell_codons_rejects_a_gene_axis_mismatch():
    with pytest.raises(ValueError, match="gene axis"):
        count_cell_codons(ABUNDANCE[:, :2], CODON_COUNTS)


def test_type_demand_rows_sum_to_one():
    codons = count_cell_codons(ABUNDANCE, CODON_COUNTS)
    demand = type_demand(codons, LABEL, TYPES)
    np.testing.assert_allclose(demand.sum(axis=1), 1.0)


def test_type_demand_by_hand():
    codons = count_cell_codons(ABUNDANCE, CODON_COUNTS)
    demand = type_demand(codons, LABEL, TYPES)
    # Type A: 20, 0, 10 -> 2/3, 0, 1/3. Type B: 0, 30, 0 -> 0, 1, 0.
    np.testing.assert_allclose(demand[0], [2 / 3, 0.0, 1 / 3])
    np.testing.assert_allclose(demand[1], [0.0, 1.0, 0.0])


def test_type_demand_ignores_unlisted_labels():
    label = np.array(["A", "A", "B", "C"])
    codons = count_cell_codons(ABUNDANCE, CODON_COUNTS)
    demand = type_demand(codons, label, ["A", "B"])
    assert demand.shape == (2, 3)
    np.testing.assert_allclose(demand[1], [0.0, 1.0, 0.0])


def test_type_demand_rejects_an_absent_label():
    codons = count_cell_codons(ABUNDANCE, CODON_COUNTS)
    with pytest.raises(ValueError, match="no cells carry"):
        type_demand(codons, LABEL, ["A", "Z"])


def test_type_demand_weights_cells_equally_within_a_type():
    # A type's demand is the mean over its cells, so doubling one cell's depth
    # must move it. (Pooling by sum instead would be a different estimator.)
    uneven = ABUNDANCE.copy()
    uneven[0] *= 5
    codons = count_cell_codons(uneven, CODON_COUNTS)
    demand = type_demand(codons, LABEL, TYPES)
    np.testing.assert_allclose(demand[0], [2 / 3, 0.0, 1 / 3])  # same genes, same ratio


# --------------------------------------------------------------------------
# Abundance units
# --------------------------------------------------------------------------


def test_scale_rows_to_million():
    scaled = scale_rows_to_million(sp.csr_matrix(ABUNDANCE))
    np.testing.assert_allclose(np.asarray(scaled.sum(axis=1)).ravel(), 1e6)


def test_scale_rows_rejects_an_empty_cell():
    empty = np.vstack([ABUNDANCE, np.zeros(3)])
    with pytest.raises(ValueError, match="no reads"):
        scale_rows_to_million(sp.csr_matrix(empty))


def test_tpm_divides_by_transcript_length():
    """The length correction is the point of TPM; check it actually happens."""
    reads = sp.csr_matrix(np.array([[100.0, 100.0]]))
    lengths = np.array([1000.0, 2000.0])
    tpm = abundance_tpm(reads, lengths).toarray()[0]
    # Equal reads from a transcript twice as long means half the molecules.
    assert tpm[0] == pytest.approx(2 * tpm[1])
    assert tpm.sum() == pytest.approx(1e6)


def test_cpm_does_not_divide_by_length():
    reads = sp.csr_matrix(np.array([[100.0, 100.0]]))
    cpm = abundance_cpm(reads).toarray()[0]
    assert cpm[0] == pytest.approx(cpm[1])


def test_tpm_rejects_a_length_mismatch():
    with pytest.raises(ValueError):
        abundance_tpm(sp.csr_matrix(ABUNDANCE), np.array([1000.0, 2000.0]))


def test_tpm_rejects_a_zero_length():
    with pytest.raises(ValueError, match="positive"):
        abundance_tpm(sp.csr_matrix(ABUNDANCE), np.array([1000.0, 0.0, 500.0]))


# --------------------------------------------------------------------------
# Cost
# --------------------------------------------------------------------------

DWELL = np.array([1.0, 2.0, 0.5])


def test_type_cost_by_hand():
    demand = np.array([[2 / 3, 0.0, 1 / 3], [0.0, 1.0, 0.0]])
    cost = type_cost(demand, DWELL, TYPES)
    assert cost["A"] == pytest.approx(2 / 3 * 1.0 + 1 / 3 * 0.5)
    assert cost["B"] == pytest.approx(2.0)


def test_pooled_cost_normalises_its_input():
    assert pooled_cost(np.array([20.0, 0.0, 10.0]), DWELL) == pytest.approx(
        2 / 3 * 1.0 + 1 / 3 * 0.5
    )
    # Scaling the profile must not change the cost.
    assert pooled_cost(np.array([200.0, 0.0, 100.0]), DWELL) == pytest.approx(
        pooled_cost(np.array([20.0, 0.0, 10.0]), DWELL)
    )


def test_percent_spread():
    cost = pd.Series({"a": 1.0, "b": 1.01, "c": 1.005})
    assert percent_spread(cost) == pytest.approx(1.0)


def test_percent_gap_is_a_ratio_of_group_means():
    cost = pd.Series({"p1": 1.02, "p2": 1.04, "m1": 1.00, "m2": 1.00})
    assert percent_gap(cost, ["p1", "p2"], ["m1", "m2"]) == pytest.approx(3.0)


def test_percent_gap_weights_types_not_cells():
    # Group means are unweighted, so a type is a type however many cells it had.
    cost = pd.Series({"p1": 1.10, "p2": 1.00, "m1": 1.00})
    assert percent_gap(cost, ["p1", "p2"], ["m1"]) == pytest.approx(5.0)


def test_amino_acid_only_demand_preserves_amino_acid_shares():
    """Each type keeps its amino-acid composition and loses its codon choice."""
    codon_aa = np.array(["A", "A", "B"])
    demand = np.array([[0.5, 0.1, 0.4], [0.1, 0.5, 0.4]])
    same_choice = amino_acid_only_demand(demand, codon_aa)

    for row in range(2):
        # Amino acid A's total share is unchanged...
        assert same_choice[row, :2].sum() == pytest.approx(demand[row, :2].sum())
        assert same_choice[row, 2] == pytest.approx(demand[row, 2])
    # ...but both types now split it the same way.
    np.testing.assert_allclose(
        same_choice[0, :2] / same_choice[0, :2].sum(),
        same_choice[1, :2] / same_choice[1, :2].sum(),
    )
    np.testing.assert_allclose(same_choice.sum(axis=1), 1.0)


def test_codon_contributions_sum_to_the_gap():
    """Contributions must add up to the gap, or they are not a decomposition."""
    rng = np.random.default_rng(3)
    demand = rng.dirichlet(np.ones(3) * 50, size=4)
    names = ["p1", "p2", "m1", "m2"]
    slow, fast = ["p1", "p2"], ["m1", "m2"]

    contributions = codon_contributions_to_gap(
        demand, DWELL, names, ["c0", "c1", "c2"], slow, fast
    )
    cost = type_cost(demand, DWELL, names)
    average_cost = demand.mean(axis=0) @ DWELL
    # Contributions are differences in cost, relative to the average type.
    expected = cost[slow].mean() - cost[fast].mean()
    assert contributions.sum() == pytest.approx(expected, abs=1e-12)
    # The percent gap is that difference over the fast group's cost.
    assert percent_gap(cost, slow, fast) == pytest.approx(
        expected / cost[fast].mean() * 100
    )
    assert average_cost > 0


def test_bootstrap_interval_brackets_the_point_estimate():
    rng = np.random.default_rng(4)
    cell_codons = rng.lognormal(0, 0.2, size=(200, 3)) * 100
    label = np.array(["A"] * 100 + ["B"] * 100)
    interval = bootstrap_interval(
        cell_codons, label, ["A", "B"], DWELL, n_bootstrap=200, seed=0
    )
    assert interval.shape == (2, 2)
    for k, cell_type in enumerate(["A", "B"]):
        point = pooled_cost(cell_codons[label == cell_type].mean(axis=0), DWELL)
        assert interval[0, k] <= point <= interval[1, k]


def test_bootstrap_interval_is_reproducible():
    rng = np.random.default_rng(5)
    cell_codons = rng.lognormal(0, 0.2, size=(80, 3)) * 100
    label = np.array(["A"] * 40 + ["B"] * 40)
    kwargs = dict(
        cell_label=label, types=["A", "B"], dwell_time=DWELL, n_bootstrap=50, seed=7
    )
    first = bootstrap_interval(cell_codons, **kwargs)
    second = bootstrap_interval(cell_codons, **kwargs)
    np.testing.assert_array_equal(first, second)


# --------------------------------------------------------------------------
# Gene ranking
# --------------------------------------------------------------------------


def test_type_mean_abundance_and_ranking():
    abundance = type_mean_abundance(ABUNDANCE, LABEL, TYPES)
    np.testing.assert_allclose(abundance, [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
    # Genes 0 and 1 tie on the type-average; gene 2 is last either way.
    assert rank_genes_by_abundance(abundance)[-1] == 2


def test_ranking_averages_over_types_not_cells():
    """A type with many cells must not decide the ranking on its own."""
    abundance = np.array([[1.0, 100.0], [100.0, 1.0]])
    order = rank_genes_by_abundance(abundance)
    assert set(order) == {0, 1}  # tied, so neither dominates
