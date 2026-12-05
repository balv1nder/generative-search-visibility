"""One embedding vector per (query, source) pair, and a classifier on top of it.

The professor's suggestion: instead of describing a pair with a few hand-made numbers,
describe it with embeddings and let a classifier learn what matters.

Pair vector = [q, s, |q - s|, q * s]
- q: the query's embedding.
- s: the source's embedding = normalised mean of its chunk embeddings (the same chunks
  as in ``embeddings.add_embedding_features``).
- |q - s|: how far apart they are in each dimension; q * s: where they agree.

With a 1,024-dimensional model this is 4,096 numbers per pair, far more than the ~100
pairs we have. ``pca_classifier`` therefore compresses the vector with PCA to a few
components before logistic regression. All steps are fitted inside each training fold,
so the held-out query never influences the compression.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .embeddings import Embedder, chunk_words
from .pairs import source_text


def query_and_source_vectors(
    pairs: pd.DataFrame,
    rows: Sequence[Mapping[str, object]],
    embedder: Embedder,
    source_char_limit: int | None = None,
    chunk_size: int = 200,
    chunk_overlap: int = 50,
    query_prefix: str = "",
    document_prefix: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Return (q, s): one query vector and one source vector per pair, both L2-normalised."""
    keys = list(zip(pairs["row_idx"].astype(int), pairs["source"].astype(int)))
    query_texts = [query_prefix + str(rows[row_idx]["query"]) for row_idx, _ in keys]
    q = embedder.embed(query_texts)
    s = []
    for row_idx, source in keys:
        text = source_text(rows[row_idx]["sources"][source - 1])  # type: ignore[index]
        if source_char_limit is not None:
            text = text[:source_char_limit]
        chunks = [document_prefix + c for c in chunk_words(text, chunk_size, chunk_overlap)]
        mean = embedder.embed(chunks).mean(axis=0)
        s.append(mean / np.linalg.norm(mean))
    return np.asarray(q), np.asarray(s)


def pair_vectors(q: np.ndarray, s: np.ndarray) -> np.ndarray:
    """[q, s, |q - s|, q * s], one row per pair."""
    if q.shape != s.shape:
        raise ValueError("q and s must have the same shape")
    return np.hstack([q, s, np.abs(q - s), q * s])


def pca_classifier(n_embedding_columns: int, n_components: int, n_extra_columns: int = 0, C: float = 1.0) -> Pipeline:
    """Model for a matrix whose first ``n_embedding_columns`` columns are the pair vector and
    whose last ``n_extra_columns`` columns are other features (e.g. position).

    Embedding columns: standardise -> PCA(n_components) -> standardise.
    Extra columns: standardise. Then logistic regression.
    """
    if n_components < 1:
        raise ValueError("n_components must be positive")
    embedding_part = make_pipeline(StandardScaler(), PCA(n_components=n_components, random_state=0), StandardScaler())
    transformers = [("embedding", embedding_part, list(range(n_embedding_columns)))]
    if n_extra_columns:
        extra = list(range(n_embedding_columns, n_embedding_columns + n_extra_columns))
        transformers.append(("extra", StandardScaler(), extra))
    return Pipeline([
        ("features", ColumnTransformer(transformers)),
        ("classifier", LogisticRegression(max_iter=1000, C=C)),
    ])


def query_share_of_variance(vectors: np.ndarray, row_idx: Sequence[int], n_components: int = 20) -> list[float]:
    """Diagnostic: for each PCA component of the pair vectors (fitted on all pairs), the
    share of its variance explained by WHICH QUERY a pair belongs to (eta squared).

    Near 1 means the component mostly encodes the query's topic, which is the same for all
    sources of a query and so cannot tell them apart.
    """
    components = PCA(n_components=n_components, random_state=0).fit_transform(StandardScaler().fit_transform(vectors))
    groups = pd.Series(list(row_idx))
    shares = []
    for column in components.T:
        values = pd.Series(column)
        group_means = values.groupby(groups.values).transform("mean")
        shares.append(float(group_means.var() / values.var()))
    return shares
