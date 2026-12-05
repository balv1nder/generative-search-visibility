from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from geo_visibility.embeddings import (
    CachedEmbedder,
    OllamaEmbedder,
    add_embedding_features,
    chunk_words,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class HashingEmbedder:
    """Deterministic stand-in for a real model: bag of hashed words, 64 dimensions."""

    name = "fake:hashing"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        vectors = np.full((len(texts), 64), 1e-3, dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                vectors[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class ChunkTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self) -> None:
        self.assertEqual(chunk_words("a b c", size=5, overlap=1), ["a b c"])
        self.assertEqual(chunk_words("", size=5, overlap=1), [""])

    def test_chunks_overlap_and_cover_the_end(self) -> None:
        words = [f"w{i}" for i in range(10)]
        chunks = chunk_words(" ".join(words), size=4, overlap=1)
        self.assertEqual(chunks[0].split(), words[0:4])
        self.assertEqual(chunks[1].split(), words[3:7])
        self.assertEqual(chunks[-1].split()[-1], "w9")

    def test_invalid_sizes(self) -> None:
        with self.assertRaises(ValueError):
            chunk_words("a", size=3, overlap=3)


class OllamaEmbedderTests(unittest.TestCase):
    def test_batches_requests_and_normalises(self) -> None:
        sent = []

        def fake_urlopen(request, timeout):
            body = json.loads(request.data)
            sent.append(body)
            self.assertTrue(request.full_url.endswith("/api/embed"))
            return io.BytesIO(json.dumps({"embeddings": [[3.0, 4.0]] * len(body["input"])}).encode())

        with patch("urllib.request.urlopen", fake_urlopen):
            vectors = OllamaEmbedder("mxbai-embed-large", batch_size=2).embed(["a", "b", "c"])
        self.assertEqual([len(b["input"]) for b in sent], [2, 1])
        self.assertEqual(sent[0]["model"], "mxbai-embed-large")
        np.testing.assert_allclose(vectors[0], [0.6, 0.8], rtol=1e-6)

    def test_rejects_wrong_count(self) -> None:
        with patch("urllib.request.urlopen", lambda r, timeout: io.BytesIO(b'{"embeddings": []}')):
            with self.assertRaises(ValueError):
                OllamaEmbedder("m").embed(["a"])


class CacheTests(unittest.TestCase):
    def test_second_run_uses_disk_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            first = HashingEmbedder()
            CachedEmbedder(first, directory).embed(["alpha", "beta", "alpha"])
            self.assertEqual(first.calls, [["alpha", "beta"]])
            second = HashingEmbedder()
            cached = CachedEmbedder(second, directory)
            vectors = cached.embed(["beta", "alpha"])
            self.assertEqual(second.calls, [])
            self.assertEqual((cached.hits, cached.misses), (2, 0))
            np.testing.assert_allclose(vectors[1], HashingEmbedder().embed(["alpha"])[0], rtol=1e-6)


class FeatureTests(unittest.TestCase):
    def test_best_chunk_finds_relevant_text_after_the_first_chunk(self) -> None:
        filler = " ".join(["banana bread recipe"] * 30)  # 90 irrelevant words first
        rows = [{"query": "solar panel efficiency", "sources": [
            {"cleaned_text": filler + " solar panel efficiency is about 22 percent"},
            {"cleaned_text": "football results"},
        ]}]
        pairs = pd.DataFrame({"row_idx": [0, 0], "source": [1, 2]})
        data = add_embedding_features(pairs, rows, HashingEmbedder(), "fake", chunk_size=40, chunk_overlap=10)
        first = data.iloc[0]
        self.assertGreater(first["fake_n_chunks"], 1)
        self.assertGreater(first["fake_max"], first["fake_first"])
        self.assertGreaterEqual(first["fake_max"], first["fake_top3"])
        self.assertEqual(data.iloc[1]["fake_n_chunks"], 1)

    def test_char_limit_and_prefixes(self) -> None:
        rows = [{"query": "q", "sources": [{"cleaned_text": "one two three four five six"}]}]
        pairs = pd.DataFrame({"row_idx": [0], "source": [1]})
        embedder = HashingEmbedder()
        add_embedding_features(pairs, rows, embedder, "fake", source_char_limit=7,
                               query_prefix="query: ", document_prefix="passage: ")
        self.assertEqual(embedder.calls, [["query: q"], ["passage: one two"]])


class ScriptSmokeTest(unittest.TestCase):
    def test_runs_on_ronitas_pairs_with_fake_embedder(self) -> None:
        runs_path = REPO_ROOT / "data/raw/ronita-hypotheses/geo_hypothesis_runs.jsonl"
        if not runs_path.is_file() or not (REPO_ROOT / "data/raw/geo-bench/test.jsonl").is_file():
            self.skipTest("local data not present")
        from scripts.embedding_features import run

        with tempfile.TemporaryDirectory() as directory:
            config = {
                "dataset_path": "data/raw/geo-bench/test.jsonl",
                "runs_path": str(runs_path),
                "reference_pairs_path": "data/raw/ronita-hypotheses/geo_pairs_features.csv",
                "output_dir": directory, "cache_dir": directory,
                "source_char_limit": 2500, "cited_threshold": 0.5, "logreg_C": 1.0,
                "chunk_words": 200, "chunk_overlap": 50,
                "models": [{"name": "fake", "backend": "fake"}],
            }
            result = run(config, REPO_ROOT, embedder_factory=lambda spec: HashingEmbedder())
            self.assertEqual(len(result["data"]), 100)
            self.assertIn("fake_max", set(result["single"]["feature"]))
            self.assertEqual(len(result["models"]), 4)
            self.assertTrue((Path(directory) / "models.csv").is_file())


if __name__ == "__main__":
    unittest.main()
