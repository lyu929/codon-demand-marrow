"""Compositional statistics, including equivalence with the original formulas.

The ``*_reference`` functions are the expressions as they were written in the
analysis notebook. Comparing against them is what makes the refactor safe to
trust: the package must produce the same numbers, not merely plausible ones.
"""

from __future__ import annotations

import numpy as np
import pytest

from codon_demand.analysis.composition import (
    clr,
    deviation_from_average,
    distance_from_average,
    normalise_rows,
    split_amino_acid_and_synonymous,
    variance_between_types,
)
from codon_demand.reference.genetic_code import CODON_AA, N_SENSE_CODONS

# --------------------------------------------------------------------------
# Reference implementations, transcribed from the analysis notebook
# --------------------------------------------------------------------------


def clr_reference(shares):
    log_shares = np.log(shares)
    return log_shares - log_shares.mean(axis=-1, keepdims=True)


def deviation_reference(shares):
    transformed = clr_reference(shares)
    return transformed - transformed.mean(axis=0)


def distance_reference(shares):
    deviation = deviation_reference(shares)
    return np.sqrt((deviation**2).sum(axis=1))


def variance_reference(shares):
    return (distance_reference(shares) ** 2).sum() / len(shares)


def split_reference(deviation, codon_aa):
    amino_acid_part = np.zeros_like(deviation)
    for amino_acid in np.unique(codon_aa):
        same_aa = codon_aa == amino_acid
        group_mean = deviation[:, same_aa].mean(axis=1, keepdims=True)
        amino_acid_part[:, same_aa] = group_mean
    return amino_acid_part, deviation - amino_acid_part


@pytest.fixture
def shares():
    """A plausible table of 15 cell types x 61 codons."""
    rng = np.random.default_rng(0)
    raw = rng.lognormal(mean=0.0, sigma=0.3, size=(15, N_SENSE_CODONS))
    return normalise_rows(raw)


# --------------------------------------------------------------------------
# Equivalence with the notebook
# --------------------------------------------------------------------------


def test_clr_matches_reference(shares):
    np.testing.assert_allclose(clr(shares), clr_reference(shares), rtol=1e-12)


def test_deviation_matches_reference(shares):
    np.testing.assert_allclose(
        deviation_from_average(shares), deviation_reference(shares), rtol=1e-12
    )


def test_distance_matches_reference(shares):
    np.testing.assert_allclose(
        distance_from_average(shares), distance_reference(shares), rtol=1e-12
    )


def test_variance_matches_reference(shares):
    assert variance_between_types(shares) == pytest.approx(
        variance_reference(shares), rel=1e-12
    )


def test_split_matches_reference(shares):
    deviation = deviation_from_average(shares)
    mine = split_amino_acid_and_synonymous(deviation, CODON_AA)
    theirs = split_reference(deviation, CODON_AA)
    np.testing.assert_allclose(mine[0], theirs[0], rtol=1e-12)
    np.testing.assert_allclose(mine[1], theirs[1], rtol=1e-12)


# --------------------------------------------------------------------------
# Mathematical properties
# --------------------------------------------------------------------------


def test_normalise_rows_sum_to_one(shares):
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)


def test_clr_rows_sum_to_zero(shares):
    np.testing.assert_allclose(clr(shares).sum(axis=1), 0.0, atol=1e-12)


def test_clr_is_scale_invariant(shares):
    # The defining property: CLR sees proportions, so rescaling a row by any
    # positive constant must not move it. This is why normalisation before CLR
    # is a convenience rather than a requirement.
    scaled = shares * np.array([[1.0], [7.0], [0.01]] + [[1.0]] * (len(shares) - 3))
    # atol as well as rtol: CLR values near zero make a pure relative tolerance
    # meaningless, and the quantity of interest is the absolute shift.
    np.testing.assert_allclose(clr(scaled), clr(shares), rtol=1e-10, atol=1e-14)


def test_clr_rejects_a_zero_share(shares):
    broken = shares.copy()
    broken[0, 0] = 0.0
    with pytest.raises(ValueError, match="positive"):
        clr(broken)


def test_clr_rejects_a_negative_share(shares):
    broken = shares.copy()
    broken[2, 5] = -1e-9
    with pytest.raises(ValueError, match="positive"):
        clr(broken)


def test_identical_compositions_have_zero_variance():
    one_row = normalise_rows(np.full((1, N_SENSE_CODONS), 3.0))
    identical = np.repeat(one_row, 10, axis=0)
    assert variance_between_types(identical) == pytest.approx(0.0, abs=1e-20)
    np.testing.assert_allclose(distance_from_average(identical), 0.0, atol=1e-12)


def test_variance_grows_as_types_move_apart():
    rng = np.random.default_rng(1)
    base = rng.lognormal(0, 0.1, size=(6, N_SENSE_CODONS))
    near = normalise_rows(base)
    far = normalise_rows(base**3)
    assert variance_between_types(far) > variance_between_types(near)


def test_variance_is_the_mean_squared_distance(shares):
    distance = distance_from_average(shares)
    assert variance_between_types(shares) == pytest.approx(
        (distance**2).mean(), rel=1e-12
    )


def test_split_parts_add_back_to_the_deviation(shares):
    deviation = deviation_from_average(shares)
    amino_acid_part, synonymous_part = split_amino_acid_and_synonymous(
        deviation, CODON_AA
    )
    np.testing.assert_allclose(amino_acid_part + synonymous_part, deviation, atol=1e-12)


def test_split_parts_are_orthogonal(shares):
    # The two parts are projections onto complementary subspaces, so their
    # squared magnitudes partition the total variation -- which is what lets
    # the report quote them as percentages that sum to 100.
    deviation = deviation_from_average(shares)
    amino_acid_part, synonymous_part = split_amino_acid_and_synonymous(
        deviation, CODON_AA
    )
    assert float((amino_acid_part * synonymous_part).sum()) == pytest.approx(
        0.0, abs=1e-10
    )
    total = float((deviation**2).sum())
    parts = float((amino_acid_part**2).sum()) + float((synonymous_part**2).sum())
    assert parts == pytest.approx(total, rel=1e-10)


def test_synonymous_part_is_zero_when_codons_of_an_amino_acid_move_together():
    # Build a deviation that is constant within each amino acid: by
    # construction it is pure amino-acid composition.
    rng = np.random.default_rng(2)
    per_aa = {aa: rng.normal() for aa in np.unique(CODON_AA)}
    row = np.array([per_aa[aa] for aa in CODON_AA])
    deviation = np.stack([row, -row])
    amino_acid_part, synonymous_part = split_amino_acid_and_synonymous(
        deviation, CODON_AA
    )
    np.testing.assert_allclose(synonymous_part, 0.0, atol=1e-12)
    np.testing.assert_allclose(amino_acid_part, deviation, atol=1e-12)
