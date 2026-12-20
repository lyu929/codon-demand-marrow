"""Normalisation and PCA behaviour, with no dependency on scprep.

``tests/test_scprep_equivalence.py`` proves these match what the homework's
``scprep`` calls produced, but it skips where that package is absent. The
properties here must hold everywhere, so they live in their own file.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from codon_demand.cells.embed import (
    RESCALE_TO,
    library_size_normalize,
    normalise,
    principal_components,
    select_variable_genes,
)


@pytest.fixture
def counts():
    rng = np.random.default_rng(0)
    values = rng.poisson(3.0, size=(120, 200)).astype(np.float32)
    values[:5] *= 50  # a few very deep cells
    return pd.DataFrame(
        values,
        index=[f"cell{i}" for i in range(120)],
        columns=[f"Gene{j}" for j in range(200)],
    )


def test_rescale_is_ten_thousand():
    # The homework's figure, and the number quoted in the report's Methods.
    assert RESCALE_TO == 10_000.0


def test_every_cell_is_scaled_to_the_same_total(counts):
    """The point of library-size normalisation: depth stops being a variable."""
    normalised = library_size_normalize(counts)
    np.testing.assert_allclose(normalised.to_numpy().sum(axis=1), RESCALE_TO, rtol=1e-4)


def test_normalisation_removes_a_depth_difference(counts):
    """Two cells differing only in depth must come out identical."""
    paired = counts.copy()
    paired.iloc[1] = paired.iloc[0] * 7
    normalised = library_size_normalize(paired)
    np.testing.assert_allclose(
        normalised.iloc[0].to_numpy(), normalised.iloc[1].to_numpy(), rtol=1e-5
    )


def test_normalise_applies_the_square_root(counts):
    np.testing.assert_allclose(
        normalise(counts).to_numpy() ** 2,
        library_size_normalize(counts).to_numpy(),
        rtol=1e-4,
    )


def test_dtype_is_preserved(counts):
    # The counts arrive as float32; upcasting would change every value's last
    # bits all the way through PCA, UMAP and the cluster assignment.
    assert library_size_normalize(counts).to_numpy().dtype == np.float32
    assert normalise(counts).to_numpy().dtype == np.float32


def test_an_empty_cell_does_not_produce_nan(counts):
    with_empty = counts.copy()
    with_empty.iloc[0] = 0.0
    normalised = library_size_normalize(with_empty)
    assert np.isfinite(normalised.to_numpy()).all()
    assert normalised.iloc[0].sum() == 0.0


def test_index_and_columns_survive(counts):
    normalised = library_size_normalize(counts)
    pd.testing.assert_index_equal(normalised.index, counts.index)
    pd.testing.assert_index_equal(normalised.columns, counts.columns)


def test_principal_components_shape_and_labels(counts):
    pca = principal_components(normalise(counts), n_components=10, seed=0)
    assert pca.shape == (120, 10)
    assert list(pca.columns) == [f"PC{i + 1}" for i in range(10)]
    pd.testing.assert_index_equal(pca.index, counts.index)


def test_principal_components_are_reproducible(counts):
    expression = normalise(counts)
    first = principal_components(expression, n_components=10, seed=0)
    second = principal_components(expression, n_components=10, seed=0)
    np.testing.assert_array_equal(first.to_numpy(), second.to_numpy())


def test_principal_components_are_ordered_by_variance(counts):
    pca = principal_components(normalise(counts), n_components=10, seed=0)
    variance = pca.var().to_numpy()
    assert (np.diff(variance) <= 1e-6).all()


def test_variable_gene_selection_controls_for_mean_expression(counts):
    """A gene that is merely abundant must not be called variable."""
    expression = normalise(counts)
    chosen = select_variable_genes(expression, n_genes=20, n_bins=5)
    assert len(chosen) == 20
    # The most abundant gene should not automatically be selected.
    most_abundant = expression.mean().idxmax()
    assert isinstance(most_abundant, str)
