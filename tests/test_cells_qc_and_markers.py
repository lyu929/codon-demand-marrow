"""Cell and gene filtering, and the marker-gene checks.

Both are pure given a counts matrix, so they are tested on a small synthetic
one. The filtering tests exist mainly to pin down the claim the analysis rests
on: that a percentile rule removes an uneven share of each cell type while
fixed cut-offs do not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from codon_demand.cells.markers import (
    gate_composition,
    percent_expressing,
    top_markers,
    welch_t,
)
from codon_demand.cells.qc import filter_cells, filter_genes

# --------------------------------------------------------------------------
# A small counts matrix: 6 cells, 5 genes, one of them a spike-in
# --------------------------------------------------------------------------


@pytest.fixture
def counts_world():
    #            GeneA  GeneB  Rn45s  Rare  ERCC-1
    rows = [
        [100, 200, 5000, 0, 10],  # deep cell
        [120, 180, 4800, 0, 12],
        [90, 210, 5200, 1, 9],
        [2, 3, 50, 0, 1],  # shallow cell
        [1, 4, 40, 0, 1],
        [3, 2, 60, 0, 2],
    ]
    matrix = sp.csr_matrix(np.array(rows, dtype=float))
    gene_names = pd.Index(["GeneA", "GeneB", "Rn45s", "Rare", "ERCC-1"])
    cell_info = pd.DataFrame(
        {
            "cell_ontology_class": ["big", "big", "big", "small", "small", "small"],
            "mouse.id": ["m1", "m1", "m2", "m1", "m2", "m2"],
            "subtissue": ["KLS", "KLS", "B-cells", "B-cells", "B-cells", "KLS"],
        },
        index=[f"cell{i}" for i in range(6)],
    )
    return matrix, gene_names, cell_info


def test_fixed_cut_offs_keep_the_deep_cells(counts_world):
    matrix, gene_names, cell_info = counts_world
    result = filter_cells(
        matrix,
        gene_names,
        cell_info,
        min_genes=2,
        min_reads=1000,
        spike_in_prefix="ERCC-",
        percentile_range=(20.0, 90.0),
    )
    assert result.keep.tolist() == [True, True, True, False, False, False]


def test_spike_ins_are_excluded_from_the_read_count(counts_world):
    """ERCC reads are a technical control, not evidence of a healthy cell."""
    matrix, gene_names, cell_info = counts_world
    result = filter_cells(
        matrix,
        gene_names,
        cell_info,
        min_genes=1,
        min_reads=1,
        spike_in_prefix="ERCC-",
        percentile_range=(20.0, 90.0),
    )
    # Cell 0: 100 + 200 + 5000 + 0 = 5300, with the 10 ERCC reads left out.
    assert result.reads.iloc[0] == 5300


def test_percentile_rule_removes_an_uneven_share_per_type(counts_world):
    """The decision behind fixed cut-offs, made measurable."""
    matrix, gene_names, cell_info = counts_world
    result = filter_cells(
        matrix,
        gene_names,
        cell_info,
        min_genes=2,
        min_reads=1000,
        spike_in_prefix="ERCC-",
        percentile_range=(20.0, 90.0),
    )
    loss = result.percentile_loss_by_type
    assert set(loss.index) == {"big", "small"}
    # The two types do not lose the same share, which is the whole point.
    assert loss["big"] != loss["small"]


def test_gene_filter_drops_spike_ins_rare_genes_and_rrna(counts_world):
    matrix, gene_names, _ = counts_world
    result = filter_genes(
        matrix,
        gene_names,
        min_cells=2,
        spike_in_prefix="ERCC-",
        exclude_genes=["Rn45s"],
    )
    kept = gene_names[result.keep].tolist()
    assert kept == ["GeneA", "GeneB"]
    assert "Rare" not in kept  # seen in 1 cell
    assert "ERCC-1" not in kept
    assert "Rn45s" not in kept


def test_gene_filter_reports_the_excluded_read_share(counts_world):
    """Rn45s is a fifth of real reads; the number belongs in the log."""
    matrix, gene_names, _ = counts_world
    result = filter_genes(
        matrix,
        gene_names,
        min_cells=1,
        spike_in_prefix="ERCC-",
        exclude_genes=["Rn45s"],
    )
    assert 0.9 < result.rrna_read_share < 1.0  # dominated by Rn45s here


def test_gene_filter_rejects_an_unknown_excluded_gene(counts_world):
    matrix, gene_names, _ = counts_world
    with pytest.raises(ValueError, match="not in the matrix"):
        filter_genes(
            matrix,
            gene_names,
            min_cells=1,
            spike_in_prefix="ERCC-",
            exclude_genes=["NotAGene"],
        )


# --------------------------------------------------------------------------
# Markers
# --------------------------------------------------------------------------


@pytest.fixture
def expression():
    rng = np.random.default_rng(0)
    n_per_type = 30
    frame = pd.DataFrame(
        {
            "Marker": np.concatenate(
                [rng.normal(5, 0.5, n_per_type), rng.normal(1, 0.5, n_per_type)]
            ),
            "Flat": rng.normal(3, 0.5, 2 * n_per_type),
            "Sparse": np.concatenate(
                [np.zeros(n_per_type), rng.normal(2, 0.3, n_per_type)]
            ),
        }
    )
    label = np.array(["A"] * n_per_type + ["B"] * n_per_type)
    return frame, label


def test_welch_t_is_positive_for_an_enriched_gene(expression):
    frame, label = expression
    statistic = welch_t(frame.values[label == "A"], frame.values[label == "B"])
    assert statistic[0] > 5  # Marker, much higher in A
    assert abs(statistic[1]) < 3  # Flat
    assert statistic[2] < -5  # Sparse, absent from A


def test_welch_t_is_antisymmetric(expression):
    frame, label = expression
    forward = welch_t(frame.values[label == "A"], frame.values[label == "B"])
    backward = welch_t(frame.values[label == "B"], frame.values[label == "A"])
    np.testing.assert_allclose(forward, -backward, rtol=1e-12)


def test_welch_t_handles_unequal_variance():
    """Welch, not Student: groups here differ in size and spread by 10x."""
    rng = np.random.default_rng(1)
    small = rng.normal(0, 5, size=(5, 1))
    large = rng.normal(0, 0.5, size=(500, 1))
    statistic = welch_t(small, large)
    assert np.isfinite(statistic).all()


def test_top_markers_finds_the_enriched_gene(expression):
    frame, label = expression
    markers = top_markers(frame, label, ["A", "B"], n_genes=1)
    assert markers["A"] == ["Marker"]
    assert markers["B"] == ["Sparse"]


def test_percent_expressing_counts_any_read(expression):
    frame, label = expression
    table = percent_expressing(frame, label, ["Sparse"], ["A", "B"])
    assert table.loc["A", "Sparse"] == 0  # not detected in any A cell
    assert table.loc["B", "Sparse"] == 100


def test_percent_expressing_uses_display_names(expression):
    frame, label = expression
    table = percent_expressing(
        frame, label, ["Marker"], ["A"], display_names={"A": "Type A"}
    )
    assert list(table.index) == ["Type A"]


def test_percent_expressing_rejects_an_unknown_gene(expression):
    frame, label = expression
    with pytest.raises(ValueError, match="not in the expression matrix"):
        percent_expressing(frame, label, ["Ghost"], ["A"])


def test_gate_composition_detects_a_confounded_sort_gate():
    """The batch-effect check: one group almost entirely from one gate."""
    gate = np.array(["KLS"] * 50 + ["B-cells"] * 50)
    selected = np.array([True] * 49 + [False] * 51)
    inside, outside = gate_composition(gate, selected, "KLS")
    assert inside == pytest.approx(1.0)
    assert outside < 0.05
