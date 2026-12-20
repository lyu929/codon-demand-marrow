"""The clustering stage, run end to end on synthetic populations.

Skipped where ``umap-learn`` and ``phenograph`` are absent, which is the
default install -- so this does not make the package depend on them. Run it in
an environment with the ``cluster`` extra to check the stage itself.

What is asserted is deliberately not the adjusted Rand index. PhenoGraph tends
to split a clean synthetic population into two clusters, which costs ARI
heavily while losing no information: every cell still sits in a cluster whose
majority label is its own. That is why :func:`cluster_agreement` reports three
numbers rather than one, and the test checks the two that answer "were the
populations recovered" instead of the one that answers "were they recovered at
exactly this granularity".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("umap", reason="umap-learn not installed (cluster extra)")
pytest.importorskip("phenograph", reason="phenograph not installed (cluster extra)")

from codon_demand.cells.embed import (  # noqa: E402  (after importorskip by design)
    cluster_agreement,
    embed_and_cluster,
    normalise,
    select_variable_genes,
)

N_PER_TYPE = 60
N_GENES = 200
N_TYPES = 3


@pytest.fixture(scope="module")
def populations():
    """Three populations, each over-expressing its own block of genes."""
    rng = np.random.default_rng(0)
    blocks, labels = [], []
    for k in range(N_TYPES):
        counts = rng.poisson(3.0, size=(N_PER_TYPE, N_GENES)).astype(np.float32)
        counts[:, k * 30 : (k + 1) * 30] *= 8
        blocks.append(counts)
        labels += [f"type{k}"] * N_PER_TYPE

    n_cells = N_TYPES * N_PER_TYPE
    frame = pd.DataFrame(
        np.vstack(blocks),
        index=[f"cell{i}" for i in range(n_cells)],
        columns=[f"Gene{j}" for j in range(N_GENES)],
    )
    return frame, np.array(labels)


@pytest.fixture(scope="module")
def embedding(populations):
    counts, _ = populations
    expression = normalise(counts)
    variable_genes = select_variable_genes(expression, n_genes=80, n_bins=10)
    return embed_and_cluster(
        expression,
        variable_genes,
        n_components=8,
        n_neighbors=15,
        min_dist=0.5,
        cluster_k=15,
        seed=0,
    )


def test_shapes(embedding, populations):
    counts, _ = populations
    assert embedding.pca.shape == (len(counts), 8)
    assert embedding.umap.shape == (len(counts), 2)
    assert embedding.cluster.shape == (len(counts),)


def test_cluster_numbering_starts_at_zero(embedding):
    assert embedding.cluster.min() == 0
    assert embedding.n_clusters == embedding.cluster.max() + 1


def test_modularity_is_reported(embedding):
    # A positive modularity means the graph really has community structure.
    assert 0.0 < embedding.modularity < 1.0


def test_the_planted_populations_are_recovered(embedding, populations):
    _, label = populations
    scores = cluster_agreement(label, embedding.cluster)
    assert scores["majority_label_share"] > 0.95
    assert scores["normalised_mutual_information"] > 0.7


def test_no_cluster_mixes_two_populations(embedding, populations):
    """Over-splitting is acceptable; merging two populations is not."""
    _, label = populations
    table = pd.crosstab(embedding.cluster, label)
    for cluster, row in table.iterrows():
        assert row.max() / row.sum() > 0.9, f"cluster {cluster} mixes populations"


def test_the_umap_pipeline_is_pinned(populations):
    """A umap upgrade must not silently change the published embeddings.

    umap-learn warns that its coming default initialisation and optimiser
    "produces different embeddings" — with the same seed, on upgrade, without
    an error. The stage pins the legacy pipeline that the published figures
    came from. If that pin ever stops applying, this fails.
    """
    import warnings

    counts, _ = populations
    expression = normalise(counts)
    variable_genes = select_variable_genes(expression, n_genes=40, n_bins=5)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        embed_and_cluster(
            expression,
            variable_genes,
            n_components=5,
            n_neighbors=10,
            min_dist=0.5,
            cluster_k=10,
            seed=0,
        )


def test_variable_genes_are_carried_through(embedding):
    assert len(embedding.variable_genes) == 80
    assert list(embedding.pca.columns) == [f"PC{i + 1}" for i in range(8)]
