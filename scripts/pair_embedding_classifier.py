"""Classifier on pair embeddings [q, s, |q-s|, q*s] (professor's suggestion).

For each PCA size: (a) pair vector only, (b) + position, (c) + Ronita's eight hand-made
features. Every variant is evaluated leave-one-query-out and compared with Ronita's
all-features model by query bootstrap. All variants are reported.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geo_visibility.embeddings import CachedEmbedder
from geo_visibility.evaluate import loqo_predictions_from_matrix, query_bootstrap, top1_hit_rate
from geo_visibility.pair_embeddings import (
    pair_vectors,
    pca_classifier,
    query_and_source_vectors,
    query_share_of_variance,
)
from geo_visibility.pairs import load_geo_bench_rows


class CacheOnly:
    """Backend that refuses to compute: every vector must already be in the cache."""

    def __init__(self, name: str):
        self.name = name

    def embed(self, texts):
        raise RuntimeError(
            f"{len(texts)} text(s) not in the {self.name} cache. Run scripts/embedding_features.py "
            "first with the same model, prefixes, character limit and chunk settings."
        )


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True).stdout.strip()


def run(config: dict, repo_root: Path, embedder=None) -> dict:
    def path(key: str) -> Path:
        value = Path(config[key])
        return value if value.is_absolute() else repo_root / value

    rows = load_geo_bench_rows(path("dataset_path"))
    data = pd.read_csv(path("pairs_path"))
    embedder = embedder or CachedEmbedder(CacheOnly(config["embedder_name"]), path("cache_dir"))
    q, s = query_and_source_vectors(
        data, rows, embedder, source_char_limit=config.get("source_char_limit"),
        chunk_size=int(config["chunk_words"]), chunk_overlap=int(config["chunk_overlap"]),
        query_prefix=config.get("query_prefix", ""), document_prefix=config.get("document_prefix", ""),
    )
    vectors = pair_vectors(q, s)
    C = float(config["logreg_C"])
    hand = list(config["hand_features"])

    predictions: dict[str, pd.Series] = {
        "Ronita's all features (reference)": loqo_predictions_from_matrix(
            data, data[hand], lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=C))),
    }
    for k in config["pca_components"]:
        for label, extra in (("", []), (" + position", list(config["position_feature"])), (" + all hand features", hand)):
            X = np.hstack([vectors, data[extra].to_numpy()]) if extra else vectors
            factory = (lambda k=k, n_extra=len(extra):
                       pca_classifier(vectors.shape[1], k, n_extra_columns=n_extra, C=C))
            predictions[f"pair vector, PCA {k}{label}"] = loqo_predictions_from_matrix(data, X, factory)

    reference = "Ronita's all features (reference)"
    table = query_bootstrap(data, predictions, reference, n_resamples=int(config["n_resamples"]),
                            seed=int(config["seed"]), confidence=float(config["confidence"]))
    table["accuracy"] = [float(((predictions[n] >= 0.5).astype(int) == data["cited"]).mean()) for n in table["score"]]
    table["top1_hit"] = [top1_hit_rate(data, predictions[n]) for n in table["score"]]

    output_dir = path("output_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "models.csv", index=False)
    pd.DataFrame(predictions).assign(row_idx=data["row_idx"], source=data["source"], cited=data["cited"]) \
        .to_csv(output_dir / "loqo_predictions.csv", index=False)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git(repo_root, "rev-parse", "HEAD"),
        "git_worktree_dirty": bool(_git(repo_root, "status", "--porcelain")),
        "config": config,
        "pair_vector_dimensions": int(vectors.shape[1]),
        "query_share_of_variance_by_component": query_share_of_variance(vectors, data["row_idx"], max(config["pca_components"])),
        "n_pairs": int(len(data)),
        "n_queries": int(data["row_idx"].nunique()),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"table": table, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    result = run(tomllib.loads(args.config.read_text(encoding="utf-8")), repo_root)
    t = result["table"]
    shown = pd.DataFrame({
        "model": t["score"],
        "LOQO AUC [95%]": [f"{a:.3f} [{l:.2f}, {h:.2f}]" for a, l, h in zip(t.auc, t.ci_low, t.ci_high)],
        "vs reference [95%]": [f"{d:+.3f} [{l:+.2f}, {h:+.2f}]" for d, l, h in zip(t.diff_vs_ref, t.diff_ci_low, t.diff_ci_high)],
        "wins": [f"{x:.0%}" for x in t.share_better],
        "accuracy": t["accuracy"].round(2),
        "top-1": t["top1_hit"].round(2),
    })
    pd.set_option("display.width", 200)
    print(f"Pair vector: {result['summary']['pair_vector_dimensions']} numbers per pair, "
          f"{result['summary']['n_pairs']} pairs from {result['summary']['n_queries']} queries\n")
    print(shown.to_string(index=False))
    shares = result["summary"]["query_share_of_variance_by_component"]
    print("\nDiagnostic: share of each PCA component's variance explained by which query a pair belongs to")
    print("  components 1-5:", " ".join(f"{x:.2f}" for x in shares[:5]),
          f"| mean of components 11-{len(shares)}: {sum(shares[10:]) / max(len(shares[10:]), 1):.2f}")


if __name__ == "__main__":
    main()
