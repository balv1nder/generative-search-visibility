"""Analyse a pilot run with a random source order per answer (one row per answer and source).

Part 1  Citation rate by prompt slot and by GEO-bench rank, with query-bootstrap intervals.
Part 2  Each feature on its own (AUC), compared with the prompt slot.
Part 3  Leave-one-query-out models: slot only, rank only, content only, slot + content, ...
Part 4  Supervisor's extra questions: sources cited per answer and per query, slot x length,
        sources never cited.
Parts 1-3 are repeated on a robustness subset (see config). Results go to output_dir.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from geo_visibility.answers import load_pilot_rows
from geo_visibility.evaluate import (
    LOWER_IS_BETTER,
    loqo_predictions,
    query_bootstrap,
    rate_by_group_bootstrap,
    top1_hit_rate,
    within_query_bootstrap,
)
from geo_visibility.features import add_text_features
from geo_visibility.pairs import load_geo_bench_rows


def _git(repo_root: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True).stdout.strip()


def build_rows(config: dict, repo_root: Path) -> pd.DataFrame:
    """Answer-level rows with content features; ``position`` = slot shown in that answer."""
    def path(key: str) -> Path:
        value = Path(config[key])
        return value if value.is_absolute() else repo_root / value

    rows = load_geo_bench_rows(path("dataset_path"))
    data = load_pilot_rows(path("run_path"), rows)
    pairs = data[["row_idx", "source"]].drop_duplicates().reset_index(drop=True)
    features = add_text_features(pairs, rows, source_char_limit=None).drop(columns=["position"])
    data = data.merge(features, on=["row_idx", "source"], how="left", validate="many_to_one")
    data["position"] = data["prompt_position"]
    return data


def analyse(data: pd.DataFrame, config: dict) -> dict[str, pd.DataFrame]:
    settings = dict(n_resamples=int(config["n_resamples"]), seed=int(config["seed"]),
                    confidence=float(config["confidence"]))
    content = list(config["content_features"])
    C = float(config["logreg_C"])

    by_slot = rate_by_group_bootstrap(data, "position", **settings)
    by_rank = rate_by_group_bootstrap(data, "rank", **settings)

    single_names = ["position", "rank"] + content
    single = query_bootstrap(
        data, {f: (-data[f] if f in LOWER_IS_BETTER else data[f]) for f in single_names}, "position", **settings)

    model_sets = {
        "slot only": ["position"],
        "GEO-bench rank only": ["rank"],
        "content only": content,
        "slot + content": ["position"] + content,
        "slot + content + rank": ["position", "rank"] + content,
    }
    predictions = {name: loqo_predictions(data, features, C=C) for name, features in model_sets.items()}
    models = query_bootstrap(data, predictions, "slot only", **settings)
    models["accuracy"] = [float(((predictions[m] >= 0.5).astype(int) == data["cited"]).mean()) for m in models["score"]]
    oriented = {f: (-data[f] if f in LOWER_IS_BETTER else data[f]) for f in single_names}
    single_within = within_query_bootstrap(data, oriented, "position", **settings)
    models_within = within_query_bootstrap(data, predictions, "slot only", **settings)
    return {"by_slot": by_slot, "by_rank": by_rank, "single": single, "models": models,
            "single_within": single_within, "models_within": models_within}


def supervisor_questions(data: pd.DataFrame) -> dict[str, object]:
    per_answer = data.groupby(["row_idx", "sample"])["cited"].sum()
    per_query = data.groupby("row_idx")["cited"].mean()
    long_source = data["log_words_full"] > data["log_words_full"].median()
    slot_by_length = (data.assign(length=long_source.map({True: "long", False: "short"}))
                      .pivot_table(index="length", columns="position", values="cited", aggfunc="mean"))
    by_source = data.groupby(["row_idx", "source"]).agg(times_cited=("cited", "sum"),
                                                         log_words_full=("log_words_full", "first"),
                                                         tfidf_sim=("tfidf_sim", "first"))
    never = by_source["times_cited"] == 0
    return {
        "sources_cited_per_answer": per_answer.value_counts().sort_index().to_dict(),
        "mean_sources_cited_per_answer": float(per_answer.mean()),
        "share_of_sources_cited_per_query": {"min": float(per_query.min()), "median": float(per_query.median()),
                                             "max": float(per_query.max())},
        "cite_rate_by_slot_short_vs_long": slot_by_length.round(3).to_dict(orient="index"),
        "never_cited_sources": int(never.sum()),
        "always_cited_sources": int((by_source["times_cited"] == data["sample"].nunique()).sum()),
        "never_vs_other_mean_features": by_source.groupby(never.map({True: "never cited", False: "cited at least once"}))
        [["log_words_full", "tfidf_sim"]].mean().round(3).to_dict(orient="index"),
    }


def run(config: dict, repo_root: Path) -> dict:
    data = build_rows(config, repo_root)
    keep = pd.Series(True, index=data.index)
    if config.get("robustness_drop_single_citation_group"):
        keep &= ~data["single_citation_group"]
    if config.get("robustness_drop_capped"):
        keep &= ~data["hit_output_cap"]
    subsets = {"all": data, "robustness": data[keep].reset_index(drop=True)}
    results = {name: analyse(subset, config) for name, subset in subsets.items()}
    extras = supervisor_questions(data)

    output_dir = Path(config["output_dir"])
    output_dir = output_dir if output_dir.is_absolute() else repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_dir / "answer_rows.csv", index=False)
    for name, tables in results.items():
        for table_name, table in tables.items():
            table.to_csv(output_dir / f"{name}_{table_name}.csv", index=False)
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git(repo_root, "rev-parse", "HEAD"),
        "git_worktree_dirty": bool(_git(repo_root, "status", "--porcelain")),
        "config": config,
        "rows": {name: int(len(s)) for name, s in subsets.items()},
        "answers": {name: int(s.groupby(["row_idx", "sample"]).ngroups) for name, s in subsets.items()},
        "queries": {name: int(s["row_idx"].nunique()) for name, s in subsets.items()},
        "cited_share": {name: float(s["cited"].mean()) for name, s in subsets.items()},
        "supervisor_questions": extras,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return {"results": results, "summary": summary}


def _interval(a: float, low: float, high: float, digits: int = 2) -> str:
    return f"{a:.{digits}f} [{low:.2f}, {high:.2f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", help="Override run_path (e.g. a results file on Google Drive)")
    parser.add_argument("--dataset", help="Override dataset_path")
    parser.add_argument("--output-dir", help="Override output_dir")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    for key, value in (("run_path", args.run), ("dataset_path", args.dataset), ("output_dir", args.output_dir)):
        if value:
            config[key] = value
    out = run(config, repo_root)
    summary = out["summary"]
    pd.set_option("display.width", 200)
    for name, tables in out["results"].items():
        print(f"\n===== {name.upper()}: {summary['answers'][name]} answers, {summary['rows'][name]} rows, "
              f"{summary['queries'][name]} queries, cited {summary['cited_share'][name]:.3f} =====")
        for key, label in (("by_slot", "position"), ("by_rank", "rank")):
            t = tables[key]
            print(f"\nCite rate by {'PROMPT SLOT' if key == 'by_slot' else 'GEO-BENCH RANK'} [95%], and difference from {label} 1:")
            print(pd.DataFrame({label: t[label], "rows": t["n_rows"],
                                "cite rate": [_interval(*v) for v in zip(t.rate, t.ci_low, t.ci_high)],
                                "minus first": [f"{d:+.2f} [{l:+.2f}, {h:+.2f}]" for d, l, h in zip(t.diff_vs_first, t.diff_ci_low, t.diff_ci_high)]}).to_string(index=False))
        t = tables["single"]
        print("\nEach feature on its own, AUC [95%] (reference: prompt slot):")
        print(pd.DataFrame({"feature": t.score, "AUC": [_interval(*v, digits=3) for v in zip(t.auc, t.ci_low, t.ci_high)],
                            "vs slot": [f"{d:+.3f} [{l:+.2f}, {h:+.2f}]" for d, l, h in zip(t.diff_vs_ref, t.diff_ci_low, t.diff_ci_high)]}).to_string(index=False))
        t = tables["single_within"]
        print(f"\nEach feature on its own, WITHIN-QUERY AUC [95%] ({t.n_queries_used.iloc[0]} queries; reference: prompt slot):")
        print(pd.DataFrame({"feature": t.score, "AUC": [_interval(*v, digits=3) for v in zip(t.auc, t.ci_low, t.ci_high)],
                            "vs slot": [f"{d:+.3f} [{l:+.2f}, {h:+.2f}]" for d, l, h in zip(t.diff_vs_ref, t.diff_ci_low, t.diff_ci_high)]}).to_string(index=False))
        t = tables["models_within"]
        print(f"\nLOQO models, WITHIN-QUERY AUC [95%] ({t.n_queries_used.iloc[0]} queries; reference: slot only):")
        print(pd.DataFrame({"model": t.score, "AUC": [_interval(*v, digits=3) for v in zip(t.auc, t.ci_low, t.ci_high)],
                            "vs slot only": [f"{d:+.3f} [{l:+.2f}, {h:+.2f}]" for d, l, h in zip(t.diff_vs_ref, t.diff_ci_low, t.diff_ci_high)],
                            "wins": [f"{w:.0%}" for w in t.share_better]}).to_string(index=False))
        t = tables["models"]
        print("\nLOQO models, POOLED AUC [95%] (reference: slot only; affected by between-query base rates):")
        print(pd.DataFrame({"model": t.score, "AUC": [_interval(*v, digits=3) for v in zip(t.auc, t.ci_low, t.ci_high)],
                            "vs slot only": [f"{d:+.3f} [{l:+.2f}, {h:+.2f}]" for d, l, h in zip(t.diff_vs_ref, t.diff_ci_low, t.diff_ci_high)],
                            "wins": [f"{w:.0%}" for w in t.share_better], "accuracy": t.accuracy.round(2)}).to_string(index=False))
    print("\n===== SUPERVISOR'S EXTRA QUESTIONS (all answers) =====")
    print(json.dumps(summary["supervisor_questions"], indent=2))


if __name__ == "__main__":
    main()
