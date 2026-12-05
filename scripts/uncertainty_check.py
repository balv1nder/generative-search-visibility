"""How sure are we? Query-bootstrap intervals for AUCs and AUC differences.

Part 1 compares single relevance scores with TF-IDF. Part 2 compares the combined
leave-one-query-out models (Ronita's MiniLM feature vs an mxbai feature). For Part 2 the
LOQO predictions are computed once on the real data, then resampled; the models are not
refitted in each resample.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from geo_visibility.evaluate import LOWER_IS_BETTER, loqo_predictions, query_bootstrap


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True).stdout.strip()


def run(config: dict, repo_root: Path) -> dict[str, pd.DataFrame]:
    def path(key: str) -> Path:
        value = Path(config[key])
        return value if value.is_absolute() else repo_root / value

    data = pd.read_csv(path("pairs_path"))
    settings = dict(n_resamples=int(config["n_resamples"]), seed=int(config["seed"]),
                    confidence=float(config["confidence"]))

    single_scores = {name: (-data[name] if name in LOWER_IS_BETTER else data[name]) for name in config["single_scores"]}
    single = pd.concat(
        [query_bootstrap(data, single_scores, reference, **settings).assign(reference=reference)
         for reference in config["single_references"]],
        ignore_index=True,
    )

    model_scores = {
        f"all features + {variant}": loqo_predictions(data, list(config["base_features"]) + [variant], C=float(config["logreg_C"]))
        for variant in config["model_variants"]
    }
    model_reference = f"all features + {config['model_reference']}"
    models = query_bootstrap(data, model_scores, model_reference, **settings).assign(reference=model_reference)

    output_dir = path("output_dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    single.to_csv(output_dir / "single_scores.csv", index=False)
    models.to_csv(output_dir / "models.csv", index=False)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git(repo_root, "rev-parse", "HEAD"),
        "git_worktree_dirty": bool(_git(repo_root, "status", "--porcelain")),
        "config": config,
        "n_pairs": int(len(data)),
        "n_queries": int(data["row_idx"].nunique()),
    }
    (output_dir / "summary.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"single": single, "models": models}


def _show(table: pd.DataFrame) -> str:
    out = pd.DataFrame({
        "score": table["score"],
        "AUC [95% interval]": [f"{a:.3f} [{l:.2f}, {h:.2f}]" for a, l, h in zip(table.auc, table.ci_low, table.ci_high)],
        "difference vs reference [95% interval]": [
            f"{d:+.3f} [{l:+.2f}, {h:+.2f}]" for d, l, h in zip(table.diff_vs_ref, table.diff_ci_low, table.diff_ci_high)],
        "wins in % of resamples": [f"{s:.0%}" for s in table.share_better],
    })
    return out.to_string(index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    result = run(config, repo_root)
    pd.set_option("display.width", 180)
    for reference, table in result["single"].groupby("reference", sort=False):
        print(f"Part 1: each score on its own (reference: {reference})\n")
        print(_show(table.reset_index(drop=True)) + "\n")
    print(f"Part 2: combined LOQO model (reference: all features + {config['model_reference']})\n")
    print(_show(result["models"]))
    print(f"\n{config['n_resamples']} query resamples, seed {config['seed']}. Wrote {config['output_dir']}")


if __name__ == "__main__":
    main()
