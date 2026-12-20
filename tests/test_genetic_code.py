"""The codon axis, and the frame machinery that nothing else can check."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from codon_demand.reference.genetic_code import (
    CODON_AA,
    CODON_INDEX,
    GENETIC_CODE,
    N_SENSE_CODONS,
    SENSE_CODONS,
    STOP_CODONS,
    codon_label,
    split_codons,
    translate,
)


def test_sixty_one_sense_codons():
    assert N_SENSE_CODONS == 61
    assert len(SENSE_CODONS) == 61
    assert len(set(SENSE_CODONS)) == 61


def test_no_stop_codon_on_the_sense_axis():
    assert not (set(SENSE_CODONS) & STOP_CODONS)


def test_sense_codons_are_alphabetical():
    # Every downstream 61-vector relies on this order. A silent reordering
    # would mispair codons with dwell times and still produce numbers.
    assert sorted(SENSE_CODONS) == SENSE_CODONS


def test_codon_index_is_consistent_with_the_axis():
    for position, codon in enumerate(SENSE_CODONS):
        assert CODON_INDEX[codon] == position


def test_genetic_code_covers_all_64_codons():
    all_codons = {"".join(b) for b in itertools.product("ACGT", repeat=3)}
    assert set(GENETIC_CODE) == all_codons


def test_genetic_code_has_exactly_three_stops():
    stops = {codon for codon, aa in GENETIC_CODE.items() if aa == "*"}
    assert stops == set(STOP_CODONS)


@pytest.mark.parametrize(
    "codon,amino_acid",
    [
        ("ATG", "M"),  # start
        ("TGG", "W"),  # only Trp codon
        ("GCC", "A"),
        ("GAT", "D"),
        ("GAA", "E"),
        ("AAT", "N"),
        ("TGT", "C"),
        ("GTT", "V"),
        ("TTT", "F"),
        ("CCC", "P"),
    ],
)
def test_known_codon_assignments(codon, amino_acid):
    assert GENETIC_CODE[codon] == amino_acid
    assert CODON_AA[CODON_INDEX[codon]] == amino_acid


def test_codon_aa_is_aligned_to_the_axis():
    assert len(CODON_AA) == N_SENSE_CODONS
    for codon, amino_acid in zip(SENSE_CODONS, CODON_AA):
        assert GENETIC_CODE[codon] == amino_acid


def test_each_amino_acid_has_at_least_one_codon():
    # 20 amino acids, all represented among the sense codons.
    assert len(set(CODON_AA)) == 20


def test_split_codons_cuts_in_threes():
    assert split_codons("ATGGCCTAA") == ["ATG", "GCC", "TAA"]


def test_split_codons_keeps_a_partial_tail_visible():
    # Dropping it silently is how an off-by-one frame hides.
    assert split_codons("ATGGC") == ["ATG", "GC"]


def test_translate_a_known_sequence():
    assert translate(
        "ATGGATGATGATATAGCAGCACTAGTAGTAGATAATGGCAGTGGCATGTGCAAAGCAGGC"
    ) == ("MDDDIAALVVDNGSGMCKAG")


def test_translate_rejects_a_partial_codon():
    # The guarantee that makes translate() usable as a frame check.
    with pytest.raises(KeyError):
        translate("ATGGC")


def test_translate_rejects_non_acgt():
    with pytest.raises(KeyError):
        translate("ATGNNN")


def test_frame_shift_changes_the_protein():
    sequence = "ATGGATGATGATATAGCAGCACTAGTA"
    assert translate(sequence) != translate(sequence[1:-2])


def test_codon_label():
    assert codon_label("GAT") == "D-GAT"
    assert codon_label("ATG") == "M-ATG"


def test_codon_aa_is_a_numpy_array_for_boolean_masking():
    # split_amino_acid_and_synonymous masks with CODON_AA == aa.
    assert isinstance(CODON_AA, np.ndarray)
    assert (CODON_AA == "M").sum() == 1
    assert (CODON_AA == "L").sum() == 6
