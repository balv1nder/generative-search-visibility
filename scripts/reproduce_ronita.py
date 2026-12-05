"""Reproduce Ronita's citation-prediction numbers from her saved answers.

Reads her answer log, rebuilds the (query, source) pairs and features with
``geo_visibility.pairs`` / ``features`` / ``evaluate``, writes our results, and prints
them next to hers. A match means both codebases agree on labels, features and
evaluation; a mismatch points to a bug on one side.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from geo_visibility.evaluate import (
    model_comparison,
    single_feature_table,
    stability_summary,
    standardised_coefficients,
)
from geo_visibility.features import TEXT_FEATURES, add_text_features
from geo_visibility.pairs import build_pairs, load_answer_runs, load_geo_bench_rows

# Her model names (cell F) -> feature sets. None = majority-class baseline.
RELEVANCE = ["query_overlap", "tfidf_sim", "semantic_sim"]
ALL_FEATURES = ["position", "query_overlap", "tfidf_sim", "semantic_sim", "log_words_full",
                "numbers_per100", "quotes_per100", "citephrases_per100"]
FEATURE_SETS: dict[str, list[str] | None] = {
    "majority class (always the most common label)": None,
    "rank only (H2)": ["position"],
    "query-word overlap only (teacher baseline, H1)": ["query_overlap"],
    "relevance features (H1)": RELEVANCE,
    "content features, no position (H1+H3+H4)": [f for f in ALL_FEATURES if f != "position"],
    "all features": ALL_FEATURES,
}


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))

    def path(key: str) -> Path:
        value = Path(config[key])
        return value if value.is_absolute() else repo_root / value

    rows = load_geo_bench_rows(path("dataset_path"))
    runs = load_answer_runs(path("runs_path"))
    pairs = build_pairs(runs, rows, cited_threshold=float(config["cited_threshold"]))
    data = add_text_features(pairs, rows, source_char_limit=config.get("source_char_limit"))

    reference = pd.read_csv(path("reference_pairs_path"))
    keys = ["row_idx", "source"]
    if config.get("semantic_sim_from_reference", False):
        data = data.merge(reference[keys + ["semantic_sim"]], on=keys, how="left", validate="one_to_one")
        if data["semantic_sim"].isna().any():
            raise ValueError("semantic_sim missing for some pairs in the reference CSV")
    features = [f for f in ALL_FEATURES if f in data]

    stability = stability_summary(pairs, runs)
    single = single_feature_table(data, features)
    models = model_comparison(
        data, {name: fs for name, fs in FEATURE_SETS.items() if fs is None or set(fs) <= set(data)},
        C=float(config["logreg_C"]),
    )
    coefficients = standardised_coefficients(data, features, C=float(config["logreg_C"]))

    # ---- compare with her outputs ----
    merged = data.merge(reference, on=keys, suffixes=("", "_ref"), validate="one_to_one")
    label_cols = ["cite_rate", "cited", "mean_wc", "mean_pawc"]
    pair_diffs = {
        column: float((merged[column] - merged[f"{column}_ref"]).abs().max())
        for column in label_cols + [f for f in TEXT_FEATURES if f in reference] + ["words_shown"]
    }
    reference_models = pd.read_csv(path("reference_models_path")).rename(
        columns={"AUC": "auc_ref", "accuracy": "accuracy_ref", "top-1 hit": "top1_hit_ref"}
    )
    model_check = models.merge(reference_models, on="model", how="left")

    output_dir = path("output_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_dir / "pairs_features.csv", index=False)
    single.to_csv(output_dir / "single_features.csv", index=False)
    model_check.to_csv(output_dir / "models.csv", index=False)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git(repo_root, "rev-parse", "HEAD"),
        "git_worktree_dirty": bool(_git(repo_root, "status", "--porcelain")),
        "config": config,
        "n_pairs": int(len(data)),
        "n_queries": int(data["row_idx"].nunique()),
        "cited_share": float(data["cited"].mean()),
        "stability": stability,
        "coefficients": coefficients.to_dict(),
        "max_abs_diff_vs_reference": pair_diffs,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    pd.set_option("display.width", 160)
    print(f"{len(data)} pairs from {data['row_idx'].nunique()} queries | cited: {data['cited'].mean():.0%}")
    print("\nStability (H0):", {k: round(v, 3) for k, v in stability.items()})
    print("\nLargest per-pair difference vs her CSV (0 = identical):")
    for column, diff in pair_diffs.items():
        print(f"  {column:20s} {diff:.2e}")
    print("\nSingle features:\n", single.round(3).to_string(index=False))
    print("\nLOQO models (ours vs hers):\n",
          model_check[["model", "auc", "auc_ref", "accuracy", "accuracy_ref", "top1_hit", "top1_hit_ref"]]
          .round(3).to_string(index=False))
    print("\nStandardised coefficients (all features, fitted on all pairs):\n", coefficients.round(2).to_string())
    print(f"\nWrote {output_dir}")


if __name__ == "__main__":
    main()
