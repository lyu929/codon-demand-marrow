"""Normalisation, variable gene selection, PCA, UMAP and clustering.

The same steps as homework 3 and 4, so that the cell types this project builds
on are recovered the way the course taught: library-size normalisation, square
root, 2,000 variable genes, 30 principal components, UMAP for display and
PhenoGraph for the clusters.

``umap-learn`` and ``phenograph`` are imported inside the functions rather than
at module level. They are heavy, and they are needed only by this stage -- the
codon and statistics modules, and their tests, must import without them.

The homework used ``scprep`` for normalisation and PCA. That dependency is gone
here, not replaced: ``scprep`` is a thin wrapper, and the two calls this
analysis made resolve to ``sklearn.preprocessing.normalize`` and
``sklearn.decomposition.PCA``, which are called directly below. The numbers are
therefore identical by construction rather than by reimplementation -- see
``tests/test_scprep_equivalence.py``, which asserts it against ``scprep`` itself
wherever that package is installed. Dropping it also unblocks installation:
``scprep`` is unmaintained and its metadata forces pip to downgrade and rebuild
pandas, which fails on current Python.

Dispersion is compared only between genes of similar mean expression. Variance
rises with the mean, so ranking genes by raw dispersion would return the most
highly expressed genes rather than the most variable ones; binning by mean and
z-scoring inside each bin removes that trend.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "Embedding",
    "library_size_normalize",
    "normalise",
    "select_variable_genes",
    "principal_components",
    "embed_and_cluster",
]

#: Counts each cell is scaled to before the square root, as in homework 3.
RESCALE_TO = 10_000.0


def library_size_normalize(
    expression: pd.DataFrame, rescale: float = RESCALE_TO
) -> pd.DataFrame:
    """Scale every cell to ``rescale`` total counts.

    L1 normalisation per row, then multiplication by ``rescale``. Counts are
    non-negative, so the L1 norm is the library size.

    ``sklearn.preprocessing.normalize`` is used rather than a hand-written
    division because it is the call ``scprep`` made: going through the same
    function keeps the result bit-identical, and it already guards a row of
    zeros against division by zero. dtype is deliberately not forced -- the
    counts arrive as float32 and the homework kept them there, so upcasting
    here would change the last bits of every value downstream.
    """
    from sklearn.preprocessing import normalize

    scaled = normalize(expression.to_numpy(), norm="l1", axis=1) * rescale
    return pd.DataFrame(scaled, index=expression.index, columns=expression.columns)


def normalise(expression: pd.DataFrame) -> pd.DataFrame:
    """Library-size normalise to 10,000 counts per cell, then square root.

    The square root is a variance-stabilising transform for count data: without
    it the most highly expressed genes dominate the principal components simply
    because their variance scales with their mean.
    """
    return np.sqrt(library_size_normalize(expression))


def principal_components(
    expression: pd.DataFrame, n_components: int, seed: int
) -> pd.DataFrame:
    """Dense PCA, returned with the cell index kept and columns ``PC1..PCn``.

    This is what ``scprep.reduce.pca(..., method="dense")`` did: densify, then
    ``sklearn.decomposition.PCA``. scprep's other methods use random
    projections for sparse input; the homework asked for ``dense``, which takes
    neither.
    """
    from sklearn.decomposition import PCA

    model = PCA(n_components, random_state=seed)
    values = model.fit_transform(expression.to_numpy())
    logger.info(
        "PCA: %d components explain %.1f%% of the variance",
        n_components,
        model.explained_variance_ratio_.sum() * 100,
    )
    return pd.DataFrame(
        values,
        index=expression.index,
        columns=[f"PC{i + 1}" for i in range(n_components)],
    )


def select_variable_genes(
    expression: pd.DataFrame, n_genes: int, n_bins: int
) -> pd.Index:
    """The ``n_genes`` most variable genes, controlling for mean expression."""
    gene_mean = expression.mean()
    gene_variance = expression.var()
    dispersion = np.log(gene_variance / gene_mean)

    mean_bin = pd.qcut(gene_mean, n_bins, labels=False)
    by_bin = dispersion.groupby(mean_bin)
    dispersion_z = (dispersion - by_bin.transform("mean")) / by_bin.transform("std")

    chosen = dispersion_z.sort_values(ascending=False).index[:n_genes]
    logger.info(
        "selected %d variable genes over %d mean-expression bins", len(chosen), n_bins
    )
    return chosen


@dataclass
class Embedding:
    """PCA, UMAP coordinates and cluster assignment of the cells."""

    pca: pd.DataFrame
    umap: np.ndarray
    cluster: np.ndarray
    modularity: float
    variable_genes: pd.Index

    @property
    def n_clusters(self) -> int:
        return int(self.cluster.max()) + 1


def embed_and_cluster(
    expression: pd.DataFrame,
    variable_genes: pd.Index,
    n_components: int,
    n_neighbors: int,
    min_dist: float,
    cluster_k: int,
    seed: int,
) -> Embedding:
    """Reduce, embed and cluster.

    Leiden is used inside PhenoGraph because, unlike its default, it honours the
    random seed -- without that the cluster numbering, and therefore every
    figure, changes between runs.
    """
    import phenograph
    import umap

    pca = principal_components(
        expression[variable_genes], n_components=n_components, seed=seed
    )

    # umap-learn is changing its default initialisation and optimiser, and the
    # new pipeline "produces different embeddings" -- silently, on upgrade,
    # with the same seed. The published figures came from the legacy pipeline,
    # so pin it. The argument does not exist before umap-learn 0.6, hence the
    # introspection rather than a bare keyword.
    umap_options: dict[str, object] = {
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "random_state": seed,
    }
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        umap_options["compatibility_layout"] = True
    else:
        logger.info("umap-learn predates compatibility_layout; using its only pipeline")

    # random_state forces n_jobs to 1: umap cannot be both parallel and
    # reproducible, and reproducible is what this project needs.
    umap_xy = umap.UMAP(**umap_options).fit_transform(pca.values)

    # PhenoGraph writes progress to stdout and stderr; silence it so the
    # pipeline's own log stays readable.
    with (
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        cluster, _, modularity = phenograph.cluster(
            pca.values,
            k=cluster_k,
            clustering_algo="leiden",
            seed=seed,
            n_jobs=1,
        )

    logger.info(
        "%d clusters from PhenoGraph (k=%d), modularity %.2f",
        int(cluster.max()) + 1,
        cluster_k,
        modularity,
    )
    return Embedding(
        pca=pca,
        umap=np.asarray(umap_xy),
        cluster=np.asarray(cluster),
        modularity=float(modularity),
        variable_genes=variable_genes,
    )


def cluster_agreement(label: np.ndarray, cluster: np.ndarray) -> dict[str, float]:
    """How well the clusters agree with the published labels.

    Three numbers because they answer different questions: the adjusted Rand
    index is strict about splitting a type across clusters, mutual information
    is not, and the majority share says how many cells would be labelled
    correctly by taking each cluster's most common label.
    """
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    label_by_cluster = pd.crosstab(label, cluster)
    majority_share = label_by_cluster.max().sum() / label_by_cluster.values.sum()

    scores = {
        "adjusted_rand_index": float(adjusted_rand_score(label, cluster)),
        "normalised_mutual_information": float(
            normalized_mutual_info_score(label, cluster)
        ),
        "majority_label_share": float(majority_share),
    }
    logger.info(
        "cluster agreement: ARI %.2f, NMI %.2f, %.0f%% of cells carry their "
        "cluster's majority label",
        scores["adjusted_rand_index"],
        scores["normalised_mutual_information"],
        scores["majority_label_share"] * 100,
    )
    return scores
