"""Embedding-based relevance features for (query, source) pairs.

An embedding model maps a text to a vector; texts with similar meaning get vectors
pointing in similar directions. Relevance of a source to a query = cosine similarity of
their vectors.

Embedding models only read the start of a long text (mxbai-embed-large: ~512 tokens,
all-MiniLM-L6-v2: ~256), so a source is split into overlapping word chunks and every
chunk is compared with the query. Per pair we keep:
- ``<name>_first``: similarity to the first chunk only (what a truncating model sees),
- ``<name>_max``: similarity to the best-matching chunk,
- ``<name>_top3``: mean similarity of the three best chunks (fewer if the source is short).

Backends: Ollama (local, e.g. ``mxbai-embed-large``) and sentence-transformers
(optional, e.g. on Colab). ``CachedEmbedder`` stores vectors on disk so reruns are free.
"""
from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import numpy as np
import pandas as pd

from .pairs import source_text


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return one L2-normalised row vector per text."""


def _normalise(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("embedding model returned a zero vector")
    return vectors / norms


class OllamaEmbedder:
    """Embeddings from a local Ollama server (``POST /api/embed``)."""

    def __init__(self, model: str, base_url: str = "http://127.0.0.1:11434", timeout_seconds: float = 600.0, batch_size: int = 16):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.model = model
        self.name = f"ollama:{model}"
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            payload = json.dumps({"model": self.model, "input": batch, "truncate": True}).encode("utf-8")
            request = urllib.request.Request(
                f"{self.base_url}/api/embed", data=payload, headers={"Content-Type": "application/json"}, method="POST"
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    body = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Ollama embed request failed ({error.code}): {detail}") from error
            embeddings = body.get("embeddings") if isinstance(body, dict) else None
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise ValueError("Ollama returned an invalid embeddings payload")
            vectors.extend(embeddings)
        return _normalise(np.asarray(vectors, dtype=np.float32))


class SentenceTransformerEmbedder:
    """Embeddings from a Hugging Face sentence-transformers model (optional dependency)."""

    def __init__(self, model_id: str, device: str | None = None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # imported only when used

        self.name = f"st:{model_id}"
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_id, device=device)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


class CachedEmbedder:
    """Wraps an embedder; vectors are stored in ``<cache_dir>/<model>.npz`` keyed by text hash."""

    def __init__(self, embedder: Embedder, cache_dir: str | Path):
        self.embedder = embedder
        self.name = embedder.name
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in embedder.name)
        self.path = Path(cache_dir) / f"{safe}.npz"
        self._cache: dict[str, np.ndarray] = {}
        if self.path.is_file():
            with np.load(self.path) as stored:
                self._cache = {key: stored[key] for key in stored.files}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        keys = [self._key(text) for text in texts]
        missing = sorted({key: text for key, text in zip(keys, texts) if key not in self._cache}.items())
        self.hits += len(texts) - sum(1 for key in keys if key not in self._cache)
        if missing:
            self.misses += len(missing)
            vectors = self.embedder.embed([text for _, text in missing])
            for (key, _), vector in zip(missing, vectors):
                self._cache[key] = vector
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("wb") as handle:  # overwrite in place
                np.savez(handle, **self._cache)
        return np.stack([self._cache[key] for key in keys])


def chunk_words(text: str, size: int = 200, overlap: int = 50) -> list[str]:
    """Split text into chunks of ``size`` words, each overlapping the previous by ``overlap``.

    An empty text gives one empty chunk so every source has at least one score.
    """
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def add_embedding_features(
    pairs: pd.DataFrame,
    rows: Sequence[Mapping[str, object]],
    embedder: Embedder,
    name: str,
    source_char_limit: int | None = None,
    chunk_size: int = 200,
    chunk_overlap: int = 50,
    query_prefix: str = "",
    document_prefix: str = "",
) -> pd.DataFrame:
    """Return a copy of ``pairs`` with ``<name>_first``, ``<name>_max``, ``<name>_top3``
    and ``<name>_n_chunks`` columns.

    ``source_char_limit`` must match what the engine read when the labels were made
    (None = full source). Prefixes are model-specific instructions, e.g. mxbai expects
    queries to start with "Represent this sentence for searching relevant passages: ".
    """
    if source_char_limit is not None and source_char_limit < 1:
        raise ValueError("source_char_limit must be positive when provided")
    keys = list(zip(pairs["row_idx"].astype(int), pairs["source"].astype(int)))
    queries = {row_idx: query_prefix + str(rows[row_idx]["query"]) for row_idx, _ in keys}
    chunks: dict[tuple[int, int], list[str]] = {}
    for row_idx, source in keys:
        text = source_text(rows[row_idx]["sources"][source - 1])  # type: ignore[index]
        if source_char_limit is not None:
            text = text[:source_char_limit]
        chunks[(row_idx, source)] = [document_prefix + chunk for chunk in chunk_words(text, chunk_size, chunk_overlap)]

    query_ids = sorted(queries)
    query_vectors = dict(zip(query_ids, embedder.embed([queries[q] for q in query_ids])))
    flat = [chunk for key in keys for chunk in chunks[key]]
    chunk_vectors = embedder.embed(flat)

    records, offset = [], 0
    for key in keys:
        count = len(chunks[key])
        similarities = chunk_vectors[offset : offset + count] @ query_vectors[key[0]]
        offset += count
        ordered = np.sort(similarities)[::-1]
        records.append(
            {
                f"{name}_first": float(similarities[0]),
                f"{name}_max": float(ordered[0]),
                f"{name}_top3": float(ordered[:3].mean()),
                f"{name}_n_chunks": count,
            }
        )
    return pd.concat([pairs, pd.DataFrame.from_records(records, index=pairs.index)], axis=1)
