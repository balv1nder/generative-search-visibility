"""Embedding relevance features on Ronita's pairs: do they beat TF-IDF?

For every model in the config: embed queries and chunked sources, compute first-chunk,
best-chunk and top-3-chunk similarities, then report
1. each feature on its own (AUC, Spearman with WC, top-1 hit) next to TF-IDF and
   Ronita's MiniLM ``semantic_sim``, and
2. the all-features LOQO logistic regression with ``semantic_sim`` swapped for each
   embedding feature (her baseline: AUC 0.673).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from geo_visibility.embeddings import (
    CachedEmbedder,
    OllamaEmbedder,
    SentenceTransformerEmbedder,
    add_embedding_features,
)
from geo_visibility.evaluate import model_comparison, single_feature_table
from geo_visibility.features import add_text_features
from geo_visibility.pairs import build_pairs, load_answer_runs, load_geo_bench_rows

BASE_FEATURES = ["position", "query_overlap", "tfidf_sim", "log_words_full",
                 "numbers_per100", "quotes_per100", "citephrases_per100"]


def make_embedder(spec: dict):
    if spec["backend"] == "ollama":
        return OllamaEmbedder(spec["model"], base_url=spec.get("ollama_url", "http://127.0.0.1:11434"))
    if spec["backend"] == "sentence-transformers":
        return SentenceTransformerEmbedder(spec["model"], device=spec.get("device"))
    raise ValueError(f"unknown backend {spec['backend']!r}")


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True).stdout.strip()


def run(config: dict, repo_root: Path, embedder_factory=make_embedder) -> dict:
    def path(key: str) -> Path:
        value = Path(config[key])
        return value if value.is_absolute() else repo_root / value

    rows = load_geo_bench_rows(path("dataset_path"))
    runs = load_answer_runs(path("runs_path"))
    pairs = build_pairs(runs, rows, cited_threshold=float(config["cited_threshold"]))
    limit = config.get("source_char_limit")
    data = add_text_features(pairs, rows, source_char_limit=limit)
    reference = pd.read_csv(path("reference_pairs_path"))[["row_idx", "source", "semantic_sim"]]
    data = data.merge(reference, on=["row_idx", "source"], how="left", validate="one_to_one")

    embedding_features: list[str] = []
    cache_stats = {}
    for spec in config["models"]:
        embedder = CachedEmbedder(embedder_factory(spec), path("cache_dir"))
        data = add_embedding_features(
            data, rows, embedder, spec["name"], source_char_limit=limit,
            chunk_size=int(config["chunk_words"]), chunk_overlap=int(config["chunk_overlap"]),
            query_prefix=spec.get("query_prefix", ""), document_prefix=spec.get("document_prefix", ""),
        )
        embedding_features += [f"{spec['name']}_{kind}" for kind in ("first", "max", "top3")]
        cache_stats[spec["name"]] = {"embedder": embedder.name, "cache_hits": embedder.hits, "computed": embedder.misses}

    compared = ["tfidf_sim", "semantic_sim"] + embedding_features
    single = single_feature_table(data, compared)
    C = float(config["logreg_C"])
    feature_sets = {"all features, Ronita's MiniLM (baseline)": BASE_FEATURES + ["semantic_sim"]}
    for feature in embedding_features:
        feature_sets[f"all features, {feature} instead of MiniLM"] = BASE_FEATURES + [feature]
    models = model_comparison(data, feature_sets, C=C)

    output_dir = path("output_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_dir / "pairs_embedding_features.csv", index=False)
    single.to_csv(output_dir / "single_features.csv", index=False)
    models.to_csv(output_dir / "models.csv", index=False)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git(repo_root, "rev-parse", "HEAD"),
        "git_worktree_dirty": bool(_git(repo_root, "status", "--porcelain")),
        "config": config,
        "embedders": cache_stats,
        "mean_chunks_per_source": {s["name"]: float(data[f"{s['name']}_n_chunks"].mean()) for s in config["models"]},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"data": data, "single": single, "models": models, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    result = run(tomllib.loads(args.config.read_text(encoding="utf-8")), repo_root)
    pd.set_option("display.width", 160)
    print("Chunks per source:", result["summary"]["mean_chunks_per_source"])
    print("Embedding calls:", result["summary"]["embedders"])
    print("\nEach relevance feature on its own (TF-IDF to beat: AUC 0.721):\n",
          result["single"].round(3).to_string(index=False))
    print("\nLOQO logistic regression, all features (baseline AUC 0.673):\n",
          result["models"][["model", "auc", "accuracy", "top1_hit"]].round(3).to_string(index=False))
    print(f"\nWrote {result['summary']['config']['output_dir']}")


if __name__ == "__main__":
    main()
