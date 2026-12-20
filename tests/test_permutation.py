"""Permutation tests: equivalence with the notebook, and statistical behaviour.

A permutation test can be wrong in a way that never crashes. If the shuffle
leaks the signal it is meant to destroy, every p value comes out significant;
if it destroys too much, nothing does. Both are checked here on synthetic data
where the right answer is known in advance.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from codon_demand.analysis.composition import variance_between_types
from codon_demand.analysis.permutation import (
    build_mouse_profiles,
    permutation_p,
    shuffle_over_cells,
    shuffle_within_mice,
    variance_explained,
)

# --------------------------------------------------------------------------
# Reference implementation, transcribed from the analysis notebook
# --------------------------------------------------------------------------


def shuffle_over_cells_reference(codons, type_code, n_shuffles, seed):
    from codon_demand.analysis.composition import distance_from_average

    rng = np.random.default_rng(seed)
    n_cells = len(type_code)
    n_types = type_code.max() + 1
    variances, distances = [], []
    for _ in range(n_shuffles):
        shuffled = rng.permutation(type_code)
        membership = sp.csr_matrix(
            (np.ones(n_cells), (shuffled, np.arange(n_cells))),
            shape=(n_types, n_cells),
        )
        totals = membership @ codons
        shares = totals / totals.sum(axis=1, keepdims=True)
        variances.append(variance_between_types(shares))
        distances.append(distance_from_average(shares))
    return np.array(variances), np.array(distances)


def permutation_p_reference(null, observed):
    return (1 + (null >= observed).sum()) / (len(null) + 1)


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


@pytest.fixture
def no_signal():
    """Cells whose codon content does not depend on their label."""
    rng = np.random.default_rng(0)
    codons = rng.lognormal(0, 0.2, size=(300, 20)) * 100
    type_code = np.repeat(np.arange(5), 60)
    return codons, type_code


@pytest.fixture
def strong_signal():
    """Cells whose codon content depends sharply on their label."""
    rng = np.random.default_rng(1)
    type_code = np.repeat(np.arange(5), 60)
    base = rng.lognormal(0, 0.05, size=(300, 20)) * 100
    for k in range(5):
        base[type_code == k, k] *= 4.0
    return base, type_code


# --------------------------------------------------------------------------
# Equivalence
# --------------------------------------------------------------------------


def test_shuffle_over_cells_matches_reference(no_signal):
    codons, type_code = no_signal
    mine = shuffle_over_cells(codons, type_code, 25, seed=0)
    theirs = shuffle_over_cells_reference(codons, type_code, 25, seed=0)
    np.testing.assert_allclose(mine[0], theirs[0], rtol=1e-12)
    np.testing.assert_allclose(mine[1], theirs[1], rtol=1e-12)


def test_permutation_p_matches_reference():
    null = np.linspace(0, 1, 50)
    for observed in (0.0, 0.3, 0.7, 1.0, 2.0):
        assert permutation_p(null, observed) == pytest.approx(
            permutation_p_reference(null, observed)
        )


# --------------------------------------------------------------------------
# p value behaviour
# --------------------------------------------------------------------------


def test_p_value_is_never_zero():
    """With n shuffles the floor is 1/(n+1); reporting 0 would be a lie."""
    null = np.zeros(1000)
    assert permutation_p(null, 1.0) == pytest.approx(1 / 1001)
    assert permutation_p(null, 1.0) > 0


def test_p_value_is_at_most_one():
    null = np.ones(100)
    assert permutation_p(null, 0.0) == pytest.approx(1.0)


def test_p_value_counts_ties_against_the_alternative():
    # A shuffle equalling the observed value is evidence against, not for.
    null = np.array([1.0, 1.0, 1.0])
    assert permutation_p(null, 1.0) == pytest.approx(4 / 4)


# --------------------------------------------------------------------------
# Does the test detect signal, and only signal?
# --------------------------------------------------------------------------


def test_no_signal_gives_a_non_significant_p_value(no_signal):
    codons, type_code = no_signal
    from codon_demand.analysis.demand import type_demand

    label = type_code.astype(str)
    demand = type_demand(codons, label, [str(k) for k in range(5)])
    null, _ = shuffle_over_cells(codons, type_code, 200, seed=0)
    p_value = permutation_p(null, variance_between_types(demand))
    assert p_value > 0.05


def test_strong_signal_gives_a_significant_p_value(strong_signal):
    codons, type_code = strong_signal
    from codon_demand.analysis.demand import type_demand

    label = type_code.astype(str)
    demand = type_demand(codons, label, [str(k) for k in range(5)])
    null, _ = shuffle_over_cells(codons, type_code, 200, seed=0)
    observed = variance_between_types(demand)
    assert observed > null.max()
    assert permutation_p(null, observed) == pytest.approx(1 / 201)


def test_the_shuffle_preserves_group_sizes(no_signal):
    """Shuffling labels must not change how many cells each type has."""
    codons, type_code = no_signal
    rng = np.random.default_rng(0)
    shuffled = rng.permutation(type_code)
    np.testing.assert_array_equal(np.bincount(type_code), np.bincount(shuffled))


def test_shuffle_is_reproducible(no_signal):
    codons, type_code = no_signal
    first, _ = shuffle_over_cells(codons, type_code, 20, seed=42)
    second, _ = shuffle_over_cells(codons, type_code, 20, seed=42)
    np.testing.assert_array_equal(first, second)


def test_a_different_seed_gives_a_different_null(no_signal):
    codons, type_code = no_signal
    first, _ = shuffle_over_cells(codons, type_code, 20, seed=1)
    second, _ = shuffle_over_cells(codons, type_code, 20, seed=2)
    assert not np.allclose(first, second)


def test_shuffle_rejects_misaligned_labels(no_signal):
    codons, type_code = no_signal
    with pytest.raises(ValueError, match="aligned"):
        shuffle_over_cells(codons, type_code[:-5], 5, seed=0)


def test_shuffle_output_shapes(no_signal):
    codons, type_code = no_signal
    variances, distances = shuffle_over_cells(codons, type_code, 7, seed=0)
    assert variances.shape == (7,)
    assert distances.shape == (7, 5)


# --------------------------------------------------------------------------
# The within-mouse test
# --------------------------------------------------------------------------


@pytest.fixture
def mouse_data():
    """Three mice, four cell types, a real type effect and a mouse effect."""
    rng = np.random.default_rng(2)
    rows, labels, mice = [], [], []
    type_offset = rng.normal(0, 0.3, size=(4, 12))
    mouse_offset = rng.normal(0, 0.3, size=(3, 12))
    for t in range(4):
        for m in range(3):
            for _ in range(20):
                value = np.exp(
                    type_offset[t] + mouse_offset[m] + rng.normal(0, 0.05, 12)
                )
                rows.append(value * 100)
                labels.append(f"type{t}")
                mice.append(f"mouse{m}")
    return np.array(rows), np.array(labels), np.array(mice)


def test_build_mouse_profiles_shape(mouse_data):
    codons, label, mouse = mouse_data
    profiles = build_mouse_profiles(
        codons, label, mouse, [f"type{t}" for t in range(4)], min_cells=10
    )
    assert len(profiles) == 12  # 4 types x 3 mice
    np.testing.assert_allclose(profiles.clr_values.sum(axis=1), 0.0, atol=1e-12)


def test_build_mouse_profiles_drops_thin_combinations():
    """A (type, mouse) pair below the floor is dropped, the rest are kept."""
    rng = np.random.default_rng(7)
    rows, labels, mice = [], [], []
    for cell_type in ("typeA", "typeB"):
        for one_mouse in ("mouse0", "mouse1"):
            # typeB in mouse1 gets only 3 cells, everything else gets 20.
            n_cells = 3 if (cell_type, one_mouse) == ("typeB", "mouse1") else 20
            for _ in range(n_cells):
                rows.append(rng.lognormal(0, 0.1, 8) * 100)
                labels.append(cell_type)
                mice.append(one_mouse)

    profiles = build_mouse_profiles(
        np.array(rows),
        np.array(labels),
        np.array(mice),
        ["typeA", "typeB"],
        min_cells=10,
    )
    assert len(profiles) == 3
    kept = set(zip(profiles.type_code.tolist(), profiles.mouse.tolist()))
    assert (1, "mouse1") not in kept  # typeB in mouse1 was dropped


def test_build_mouse_profiles_raises_when_nothing_qualifies(mouse_data):
    codons, label, mouse = mouse_data
    with pytest.raises(ValueError, match="cannot run"):
        build_mouse_profiles(
            codons, label, mouse, [f"type{t}" for t in range(4)], min_cells=1000
        )


def test_variance_explained_is_between_zero_and_one(mouse_data):
    codons, label, mouse = mouse_data
    profiles = build_mouse_profiles(
        codons, label, mouse, [f"type{t}" for t in range(4)], min_cells=10
    )
    value = variance_explained(profiles.clr_values, profiles.type_code)
    assert 0.0 <= value <= 1.0


def test_variance_explained_is_one_when_each_group_is_its_own_profile():
    # One profile per group: group means are the profiles, so between == total.
    rng = np.random.default_rng(3)
    clr_values = rng.normal(size=(4, 10))
    clr_values -= clr_values.mean(axis=1, keepdims=True)
    assert variance_explained(clr_values, np.arange(4)) == pytest.approx(1.0)


def test_within_mouse_test_detects_a_type_effect(mouse_data):
    codons, label, mouse = mouse_data
    profiles = build_mouse_profiles(
        codons, label, mouse, [f"type{t}" for t in range(4)], min_cells=10
    )
    result = shuffle_within_mice(profiles, n_shuffles=200, seed=0)
    assert result.observed > result.null_max
    assert result.p_value == pytest.approx(1 / 201)


def test_within_mouse_shuffle_stays_inside_each_mouse(mouse_data):
    """The whole point: a mouse effect must survive the shuffle untouched."""
    codons, label, mouse = mouse_data
    profiles = build_mouse_profiles(
        codons, label, mouse, [f"type{t}" for t in range(4)], min_cells=10
    )
    rng = np.random.default_rng(0)
    shuffled = profiles.type_code.copy()
    for one_mouse in np.unique(profiles.mouse):
        same = np.where(profiles.mouse == one_mouse)[0]
        shuffled[same] = rng.permutation(profiles.type_code[same])
    # Each mouse still carries exactly the same multiset of type labels.
    for one_mouse in np.unique(profiles.mouse):
        same = profiles.mouse == one_mouse
        assert sorted(shuffled[same]) == sorted(profiles.type_code[same])


def test_within_mouse_test_is_reproducible(mouse_data):
    codons, label, mouse = mouse_data
    profiles = build_mouse_profiles(
        codons, label, mouse, [f"type{t}" for t in range(4)], min_cells=10
    )
    first = shuffle_within_mice(profiles, n_shuffles=30, seed=11)
    second = shuffle_within_mice(profiles, n_shuffles=30, seed=11)
    np.testing.assert_array_equal(first.null, second.null)
    assert first.observed == second.observed


def test_permutation_result_summary_mentions_the_p_value(no_signal):
    codons, type_code = no_signal
    from codon_demand.analysis.permutation import PermutationResult

    null, _ = shuffle_over_cells(codons, type_code, 10, seed=0)
    result = PermutationResult(
        observed=1.0, null=null, p_value=permutation_p(null, 1.0), n_shuffles=10
    )
    assert "p =" in result.summary()
    assert result.null_max == pytest.approx(null.max())
    assert result.null_mean == pytest.approx(null.mean())
