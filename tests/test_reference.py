"""Gene mapping, codon counting and the frame checks.

The frame checks are tested by breaking the frame on purpose. A check that has
never been seen to fire is not known to work, and this one guards the single
failure mode that would corrupt every number in the project without raising
anything.
"""

from __future__ import annotations

import gzip
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from codon_demand.io.fasta import read_fasta, sequence_lengths
from codon_demand.reference.codon_counts import (
    build_codon_table,
    check_reading_frame,
    codon_cost_per_gene,
)
from codon_demand.reference.gene_map import (
    build_gene_map,
    check_match_rate,
    map_positions,
)
from codon_demand.reference.genetic_code import CODON_INDEX, N_SENSE_CODONS
from codon_demand.reference.tai import tai_waiting_time, tai_weights, trna_supply
from codon_demand.reference.transcripts import choose_one_transcript_per_gene

# --------------------------------------------------------------------------
# FASTA
# --------------------------------------------------------------------------


def test_read_fasta_plain(tmp_path):
    path = tmp_path / "x.fa"
    path.write_text(">a one\nATG\nGCC\n>b two\nTTT\n")
    assert list(read_fasta(path)) == [("a one", "ATGGCC"), ("b two", "TTT")]


def test_read_fasta_gzipped(tmp_path):
    path = tmp_path / "x.fa.gz"
    with gzip.open(path, "wt") as handle:
        handle.write(">a\nATGGCC\n")
    assert list(read_fasta(path)) == [("a", "ATGGCC")]


def test_read_fasta_on_an_empty_file(tmp_path):
    path = tmp_path / "empty.fa"
    path.write_text("")
    assert list(read_fasta(path)) == []


def test_sequence_lengths_keeps_only_what_was_asked_for(tmp_path):
    path = tmp_path / "x.fa"
    path.write_text(">t1 desc\nATGGCC\n>t2 desc\nTTTTTTTTT\n")
    assert sequence_lengths(path, {"t1"}) == {"t1": 6}


# --------------------------------------------------------------------------
# Transcript choice
# --------------------------------------------------------------------------


def _cds_frame(rows):
    return pd.DataFrame(rows, columns=["transcript", "symbol", "sequence"])


def test_longest_atg_transcript_wins():
    cds = _cds_frame(
        [
            ("t1", "G", "ATGAAATAA"),
            ("t2", "G", "ATGAAAAAATAA"),  # longer
        ]
    )
    best = choose_one_transcript_per_gene(cds)
    assert best.loc["G", "transcript"] == "t2"


def test_atg_start_beats_length():
    cds = _cds_frame(
        [
            ("t1", "G", "ATGAAATAA"),
            ("t2", "G", "CTGAAAAAATAA"),  # longer but no ATG
        ]
    )
    best = choose_one_transcript_per_gene(cds)
    assert best.loc["G", "transcript"] == "t1"


def test_out_of_frame_transcript_is_dropped():
    cds = _cds_frame([("t1", "G", "ATGAAATA"), ("t2", "G", "ATGAAATAA")])
    best = choose_one_transcript_per_gene(cds)
    assert best.loc["G", "transcript"] == "t2"


def test_transcript_without_a_stop_is_dropped():
    cds = _cds_frame([("t1", "G", "ATGAAAAAA"), ("t2", "G", "ATGAAATAA")])
    best = choose_one_transcript_per_gene(cds)
    assert best.loc["G", "transcript"] == "t2"


def test_mitochondrial_genes_are_dropped():
    """mt- genes use another genetic code, so the standard table lies about them."""
    cds = _cds_frame([("t1", "mt-Co1", "ATGAAATAA"), ("t2", "Actb", "ATGAAATAA")])
    best = choose_one_transcript_per_gene(cds)
    assert "mt-Co1" not in best.index
    assert "Actb" in best.index


def test_transcript_id_breaks_ties_deterministically():
    cds = _cds_frame([("t9", "G", "ATGAAATAA"), ("t1", "G", "ATGAAATAA")])
    assert choose_one_transcript_per_gene(cds).loc["G", "transcript"] == "t1"


# --------------------------------------------------------------------------
# Gene mapping
# --------------------------------------------------------------------------


@pytest.fixture
def mapping_inputs():
    matrix_genes = pd.Index(["Actb", "H2afz", "Gnb2l1", "Mystery", "Dup1", "Dup2"])
    ensembl = pd.Index(["Actb", "H2az1", "Rack1", "Target"])
    current_name = {
        "H2afz": "H2az1",
        "Gnb2l1": "Rack1",
        "Dup1": "Target",
        "Dup2": "Target",  # two matrix genes, one Ensembl gene
    }
    reads = pd.Series(
        [100, 50, 50, 10, 5, 5],
        index=["Actb", "H2afz", "Gnb2l1", "Mystery", "Dup1", "Dup2"],
    )
    return matrix_genes, ensembl, current_name, reads


def test_direct_and_synonym_matching(mapping_inputs):
    matrix_genes, ensembl, current_name, reads = mapping_inputs
    result = build_gene_map(
        matrix_genes, ensembl, current_name, set(matrix_genes), reads
    )
    assert result.direct == {"Actb": "Actb"}
    assert result.via_synonym == {"H2afz": "H2az1", "Gnb2l1": "Rack1"}
    assert "Mystery" not in result.mapping


def test_colliding_synonyms_are_both_dropped(mapping_inputs):
    """Two matrix genes must never land on one Ensembl gene."""
    matrix_genes, ensembl, current_name, reads = mapping_inputs
    result = build_gene_map(
        matrix_genes, ensembl, current_name, set(matrix_genes), reads
    )
    assert "Dup1" not in result.mapping
    assert "Dup2" not in result.mapping


def test_a_synonym_is_not_used_when_the_matrix_already_has_the_new_name():
    """The existing column is the gene; the old-named column is something else."""
    matrix_genes = pd.Index(["Old", "New"])
    result = build_gene_map(
        matrix_genes,
        pd.Index(["New"]),
        {"Old": "New"},
        {"Old", "New"},
        pd.Series([1, 1], index=["Old", "New"]),
    )
    assert "Old" not in result.mapping
    assert result.mapping == {"New": "New"}


def test_match_rates_are_reported(mapping_inputs):
    matrix_genes, ensembl, current_name, reads = mapping_inputs
    result = build_gene_map(
        matrix_genes, ensembl, current_name, set(matrix_genes), reads
    )
    assert result.direct_gene_rate == pytest.approx(1 / 6)
    assert result.final_gene_rate == pytest.approx(3 / 6)
    assert result.final_read_rate == pytest.approx(200 / 220)
    assert "MGI synonyms" in result.summary()


def test_match_rate_floor_raises_when_too_little_matched(mapping_inputs):
    matrix_genes, ensembl, current_name, reads = mapping_inputs
    result = build_gene_map(
        matrix_genes, ensembl, current_name, set(matrix_genes), reads
    )
    with pytest.raises(ValueError, match="below the floor"):
        check_match_rate(result, floor=0.85)
    check_match_rate(result, floor=0.4)  # must not raise


def test_map_positions_preserves_matrix_order():
    genes, positions = map_positions(
        pd.Index(["b", "a", "c"]),
        {"a": "a", "c": "c"},
        pd.Index(["a", "b", "c"]),
    )
    assert genes == ["a", "c"]
    np.testing.assert_array_equal(positions, [0, 2])


def test_unmatched_genes_are_ranked_by_reads(mapping_inputs):
    matrix_genes, ensembl, current_name, reads = mapping_inputs
    result = build_gene_map(
        matrix_genes, ensembl, current_name, set(matrix_genes), reads
    )
    assert result.unmatched_by_reads.index[0] == "Mystery"


# --------------------------------------------------------------------------
# Codon counting and the frame checks
# --------------------------------------------------------------------------

# Beta-actin's first 20 codons plus a stop, enough for the real frame check.
ACTB_CDS = "ATGGATGATGATATAGCAGCACTAGTAGTAGATAATGGCAGTGGCATGTGCAAAGCAGGCTAA"
ACTB_PROTEIN = "MDDDIAALVVDNGSGMCKAG"


def _table_for(sequences: dict[str, str]):
    genes = list(sequences)
    return build_codon_table(
        genes=genes,
        sequences=[sequences[g] for g in genes],
        transcripts=[f"{g}-t1" for g in genes],
        transcript_length=np.full(len(genes), 1000.0),
    )


def test_codon_table_shape_and_counts():
    table = _table_for({"Actb": ACTB_CDS})
    assert table.counts.shape == (1, N_SENSE_CODONS)
    # GCA appears twice in the sequence above; count it directly to be sure.
    direct = Counter(ACTB_CDS[i : i + 3] for i in range(0, len(ACTB_CDS), 3))
    for codon, n in direct.items():
        if codon in CODON_INDEX:
            assert table.counts[0, CODON_INDEX[codon]] == n


def test_stop_codon_is_not_counted():
    table = _table_for({"G": "ATGTAA"})
    assert table.counts.sum() == 1  # only ATG


def test_frame_checks_pass_on_a_correct_sequence():
    table = _table_for({"Actb": ACTB_CDS})
    best_cds = pd.DataFrame({"sequence": [ACTB_CDS]}, index=["Actb"])
    check_reading_frame(
        table, best_cds, {"Actb": "Actb"}, expected_protein_start=ACTB_PROTEIN
    )


def test_frame_check_catches_an_off_by_one_frame():
    """The check that matters: a shifted frame raises instead of computing."""
    shifted = ACTB_CDS[1:] + "A"
    table = _table_for({"Actb": shifted})
    best_cds = pd.DataFrame({"sequence": [shifted]}, index=["Actb"])
    with pytest.raises(ValueError, match="reading-frame check failed"):
        check_reading_frame(
            table, best_cds, {"Actb": "Actb"}, expected_protein_start=ACTB_PROTEIN
        )


def test_frame_check_catches_widespread_inner_stops():
    sequences = {f"G{i}": "ATGTAACCCTAA" for i in range(10)}
    sequences["Actb"] = ACTB_CDS
    table = _table_for(sequences)
    best_cds = pd.DataFrame(
        {"sequence": [sequences[g] for g in table.genes]}, index=table.genes
    )
    with pytest.raises(ValueError, match="inside the frame"):
        check_reading_frame(
            table,
            best_cds,
            {"Actb": "Actb"},
            expected_protein_start=ACTB_PROTEIN,
            max_inner_stop_fraction=0.01,
        )


def test_a_few_inner_stops_are_tolerated():
    """Selenoproteins read through a stop; a handful must not fail the run."""
    sequences = {f"G{i}": "ATGCCCTAA" for i in range(200)}
    sequences["Sel"] = "ATGTAACCCTAA"
    sequences["Actb"] = ACTB_CDS
    table = _table_for(sequences)
    best_cds = pd.DataFrame(
        {"sequence": [sequences[g] for g in table.genes]}, index=table.genes
    )
    check_reading_frame(
        table, best_cds, {"Actb": "Actb"}, expected_protein_start=ACTB_PROTEIN
    )


def test_codon_cost_per_gene_is_a_weighted_mean():
    table = _table_for({"G": "ATGATGTAA"})  # two ATG codons
    dwell = np.ones(N_SENSE_CODONS)
    dwell[CODON_INDEX["ATG"]] = 3.0
    assert codon_cost_per_gene(table, dwell)["G"] == pytest.approx(3.0)


# --------------------------------------------------------------------------
# tAI
# --------------------------------------------------------------------------


def test_trna_supply_counts_exact_and_wobble_pairs():
    # Codon GAT: exact anticodon is ATC, wobble partner is GTC.
    genes = Counter({"ATC": 4, "GTC": 2})
    # third base T -> match 'A', wobble 'G', penalty 0.41
    assert trna_supply("GAT", genes) == pytest.approx(4 + (1 - 0.41) * 2)


def test_methionine_and_tryptophan_have_no_wobble_partner():
    genes = Counter({"CAT": 5, "TAT": 9})  # ATG exact is CAT
    assert trna_supply("ATG", genes) == pytest.approx(5)


def test_tai_weights_are_scaled_to_one():
    genes = Counter(dict.fromkeys(("ATC", "GTC", "CAT", "CCA"), 3))
    from codon_demand.reference.genetic_code import SENSE_CODONS

    weight = tai_weights(genes, SENSE_CODONS)
    assert weight.max() == pytest.approx(1.0)
    assert (weight > 0).all()  # zeros are filled with the geometric mean


def test_tai_waiting_time_is_centred_on_one():
    from codon_demand.reference.genetic_code import SENSE_CODONS

    genes = Counter(dict.fromkeys(("ATC", "GTC", "CAT", "CCA"), 3))
    waiting = tai_waiting_time(tai_weights(genes, SENSE_CODONS))
    # Geometric mean is 1, the same convention the measured tables use.
    assert float(np.exp(np.log(waiting).mean())) == pytest.approx(1.0)


def test_tai_waiting_time_is_inverse_to_supply():
    """A better-served codon must wait less."""
    from codon_demand.reference.genetic_code import SENSE_CODONS

    genes = Counter({"ATC": 10, "GTC": 1, "CAT": 1, "CCA": 1})
    weight = tai_weights(genes, SENSE_CODONS)
    waiting = tai_waiting_time(weight)
    best, worst = int(np.argmax(weight)), int(np.argmin(weight))
    assert waiting[best] < waiting[worst]
