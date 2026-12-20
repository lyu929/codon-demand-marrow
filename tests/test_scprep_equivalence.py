"""The scprep replacement produces bit-identical results.

The homework used ``scprep`` for library-size normalisation and PCA. This
project calls ``sklearn`` directly instead, because ``scprep`` is unmaintained
and its metadata forces pip to downgrade and rebuild pandas, which fails on
current Python. Dropping a dependency is only safe if the numbers do not move,
so this module asserts it against ``scprep`` itself.

The whole file skips where ``scprep`` is not installed, so it does not make the
package depend on what it is trying to remove. Run it once in an environment
that has ``scprep`` (``pip install --no-deps scprep decorator``) to confirm the
equivalence; CI runs without it and skips.

Inputs are float32, the dtype the counts actually arrive in: scprep did not
upcast, so neither does the replacement, and testing in float64 would hide a
dtype regression that changes the last bits of every value downstream.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from codon_demand.cells.embed import (
    library_size_normalize,
    normalise,
    principal_components,
)

scprep = pytest.importorskip(
    "scprep", reason="scprep is not installed; equivalence unchecked"
)


@pytest.fixture
def counts():
    """A counts matrix shaped like the real one, in the real dtype."""
    rng = np.random.default_rng(0)
    values = rng.poisson(3.0, size=(120, 200)).astype(np.float32)
    # A few very deep cells and a few shallow ones, as in the real data.
    values[:5] *= 50
    values[5:10] = np.maximum(values[5:10] - 2, 0)
    return pd.DataFrame(
        values,
        index=[f"cell{i}" for i in range(120)],
        columns=[f"Gene{j}" for j in range(200)],
    )


def test_library_size_normalize_matches_scprep(counts):
    mine = library_size_normalize(counts)
    theirs = scprep.normalize.library_size_normalize(counts)
    np.testing.assert_array_equal(mine.to_numpy(), theirs.to_numpy())


def test_library_size_normalize_keeps_the_dtype(counts):
    """float32 in, float32 out -- scprep did not upcast and neither do we."""
    mine = library_size_normalize(counts)
    theirs = scprep.normalize.library_size_normalize(counts)
    assert mine.to_numpy().dtype == theirs.to_numpy().dtype == np.float32


def test_library_size_normalize_keeps_index_and_columns(counts):
    mine = library_size_normalize(counts)
    theirs = scprep.normalize.library_size_normalize(counts)
    pd.testing.assert_index_equal(mine.index, theirs.index)
    pd.testing.assert_index_equal(mine.columns, theirs.columns)


def test_normalise_matches_scprep(counts):
    """The full normalisation step: L1 to 10,000 counts, then square root."""
    mine = normalise(counts)
    theirs = scprep.transform.sqrt(scprep.normalize.library_size_normalize(counts))
    np.testing.assert_array_equal(mine.to_numpy(), np.asarray(theirs))


def test_principal_components_match_scprep(counts):
    expression = normalise(counts)
    mine = principal_components(expression, n_components=10, seed=0)
    theirs = scprep.reduce.pca(expression, n_components=10, method="dense", seed=0)
    np.testing.assert_array_equal(mine.to_numpy(), np.asarray(theirs))


def test_principal_components_match_scprep_column_names(counts):
    expression = normalise(counts)
    mine = principal_components(expression, n_components=10, seed=0)
    theirs = scprep.reduce.pca(expression, n_components=10, method="dense", seed=0)
    assert (
        list(mine.columns) == list(theirs.columns) == [f"PC{i + 1}" for i in range(10)]
    )
    pd.testing.assert_index_equal(mine.index, theirs.index)


def test_a_cell_with_no_reads_does_not_divide_by_zero(counts):
    """scprep guards an empty row; the replacement must guard it the same way."""
    with_empty = counts.copy()
    with_empty.iloc[0] = 0.0
    mine = library_size_normalize(with_empty)
    theirs = scprep.normalize.library_size_normalize(with_empty)
    np.testing.assert_array_equal(mine.to_numpy(), theirs.to_numpy())
    assert np.isfinite(mine.to_numpy()).all()
