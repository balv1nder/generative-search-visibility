#!/usr/bin/env python3
"""Run the locally configured, query-capped GEO pilot."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
import sys
import tomllib
from typing import Mapping

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from geo_visibility.pilot import (  # noqa: E402
    MAX_GEO_BENCH_QUERIES,
    MAX_PILOT_QUERIES,
    PAPER_PROTOCOLS,
    run_pilot,
)
from geo_visibility.providers import (  # noqa: E402
    CachedProvider,
    HFConfig,
    HFProvider,
    LLMRequest,
    OllamaConfig,
    OllamaProvider,
)
from geo_visibility.schema import DatasetColumns, QueryExample, load_dataset  # noqa: E402


def _summary(records: list[dict[str, object]], query_count: int) -> dict[str, object]:
    return {
        "queries": query_count,
        "source_records": len(records),
        "cited_rate": (
            sum(bool(record["cited"]) for record in records) / len(records)
            if records
            else 0.0
        ),
        "mean_word_count": (
            sum(float(record["word_count"]) for record in records) / len(records)
            if records
            else 0.0
        ),
        "mean_position_adjusted_word_count": (
            sum(float(record["position_adjusted_word_count"]) for record in records)
            / len(records)
            if records
            else 0.0
        ),
    }


def _write_json_atomic(path: Path, result: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary_path.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Override dataset_path in the config")
    parser.add_argument("--output", type=Path, help="Override output_path in the config")
    parser.add_argument("--cache-dir", type=Path, help="Override cache_dir in the config")
    parser.add_argument(
        "--protocol",
        choices=("standard", "geo-paper", "geo-paper-verbatim"),
        default="standard",
        help="Use the GEO paper's source-index citation prompt and sampling defaults",
    )
    parser.add_argument(
        "--citation-reminder",
        action="store_true",
        help=(
            "geo-paper only: repeat the question and citation rule after the search "
            "results (a deviation from the paper's prompt; recorded in the output)"
        ),
    )
    parser.add_argument(
        "--query-id",
        help="Run only this query ID (useful for isolating a slow input row)",
    )
    parser.add_argument("--query-limit", type=int, help="Override the configured query limit")
    parser.add_argument(
        "--provider",
        choices=("ollama", "huggingface"),
        help="ollama (default; model from GEO_OLLAMA_MODEL) or huggingface (GPU, e.g. Colab)",
    )
    parser.add_argument("--hf-model", help="Hugging Face model id (default: config hf_model or Qwen/Qwen3-4B)")
    parser.add_argument("--hf-dtype", help="torch dtype name for the Hugging Face model (default float16)")
    parser.add_argument("--hf-top-k", type=int, help="top_k sampling for Hugging Face (default 20)")
    parser.add_argument(
        "--hf-disable-sdpa-gqa",
        action="store_true",
        help="T4 memory workaround for long prompts (from Ronita's notebook); not needed on L4/A100",
    )
    parser.add_argument(
        "--invalid-citations",
        choices=("error", "drop"),
        help="error (default): stop on a citation like [6] with 5 sources; drop: ignore and count it",
    )
    parser.add_argument(
        "--source-order",
        choices=("original", "permuted"),
        help=(
            "original (default): sources in GEO-bench order; permuted: a fresh random order "
            "for every answer, reproducible from the seed (separates position from content)"
        ),
    )
    parser.add_argument(
        "--max-input-rows",
        type=int,
        help="Read at most this many rows (useful for a tiny smoke test)",
    )
    parser.add_argument(
        "--source-char-limit",
        type=int,
        help="Truncate each source to this many characters in the model prompt",
    )
    parser.add_argument(
        "--ollama-timeout-seconds",
        type=float,
        help="Override the Ollama request timeout in seconds (default: config value or 600)",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        help="Maximum tokens generated per answer",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        help="Ollama context window size in tokens; records prompt_eval_count for verification",
    )
    parser.add_argument(
        "--no-max-output-tokens",
        action="store_true",
        help="Do not set a maximum generated-token count",
    )
    parser.add_argument("--temperature", type=float, help="Override generation temperature")
    parser.add_argument("--top-p", type=float, help="Override top-p sampling")
    parser.add_argument(
        "--repetitions",
        type=int,
        help="Responses per query (defaults to 5 for geo-paper, otherwise 1)",
    )
    args = parser.parse_args()
    if args.max_output_tokens is not None and args.no_max_output_tokens:
        parser.error("--max-output-tokens and --no-max-output-tokens are mutually exclusive")
    if args.num_ctx is not None and args.num_ctx < 1:
        parser.error("--num-ctx must be greater than zero")
    if args.citation_reminder and args.protocol != "geo-paper":
        parser.error("--citation-reminder requires --protocol geo-paper")
    with args.config.open("rb") as file:
        config = tomllib.load(file)

    repo_root = Path.cwd()
    dataset_path = args.dataset or repo_root / config["dataset_path"]
    output_path = args.output or repo_root / config["output_path"]
    cache_dir = args.cache_dir or repo_root / config.get("cache_dir", ".llm_cache")
    columns = DatasetColumns(**config.get("columns", {}))
    queries = load_dataset(dataset_path, columns, max_rows=args.max_input_rows)
    if args.query_id is not None:
        queries = [query for query in queries if query.id == args.query_id]
        if not queries:
            raise ValueError(
                f"Query ID {args.query_id!r} was not found in the loaded dataset rows"
            )
    # Explicit query selection: 0-based GEO-bench row numbers (the same numbering as
    # Ronita's row_idx). Our query IDs are 1-based ("query-N"), hence the +1.
    row_indices = config.get("query_row_indices")
    query_ids = None
    if row_indices is not None:
        if args.query_id is not None:
            parser.error("--query-id cannot be combined with query_row_indices in the config")
        query_ids = [f"query-{int(row) + 1}" for row in row_indices]
    source_order = args.source_order or config.get("source_order", "original")
    provider_name = args.provider or config.get("provider", "ollama")
    invalid_citations = args.invalid_citations or config.get("invalid_citations", "error")
    hf_config = None
    if provider_name == "ollama":
        ollama_config = OllamaConfig.from_env()
        model_name = ollama_config.model
    else:
        hf_config = HFConfig(
            model_id=args.hf_model or config.get("hf_model", "Qwen/Qwen3-4B"),
            dtype=args.hf_dtype or config.get("hf_dtype", "float16"),
            top_k=args.hf_top_k if args.hf_top_k is not None else config.get("hf_top_k", 20),
            disable_sdpa_gqa=args.hf_disable_sdpa_gqa or bool(config.get("hf_disable_sdpa_gqa", False)),
        )
        model_name = hf_config.model_id
    ollama_timeout_seconds = (
        args.ollama_timeout_seconds
        if args.ollama_timeout_seconds is not None
        else float(config.get("ollama_timeout_seconds", 600.0))
    )
    protocol = args.protocol
    if args.no_max_output_tokens or protocol in PAPER_PROTOCOLS:
        max_output_tokens = args.max_output_tokens
    elif args.max_output_tokens is not None:
        max_output_tokens = args.max_output_tokens
    else:
        max_output_tokens = int(config.get("max_output_tokens", 512))
    temperature = (
        args.temperature
        if args.temperature is not None
        else 0.7
        if protocol in PAPER_PROTOCOLS
        else float(config.get("temperature", 0.0))
    )
    top_p = (
        args.top_p
        if args.top_p is not None
        else None
        if protocol in PAPER_PROTOCOLS
        else float(config["top_p"])
        if "top_p" in config
        else None
    )
    repetitions = (
        args.repetitions
        if args.repetitions is not None
        else 5
        if protocol in PAPER_PROTOCOLS
        else int(config.get("repetitions", 1))
    )
    source_char_limit = (
        args.source_char_limit
        if args.source_char_limit is not None
        else None
        if protocol in PAPER_PROTOCOLS
        else config.get("source_char_limit")
    )
    base_provider = (
        OllamaProvider(ollama_config, timeout_seconds=ollama_timeout_seconds)
        if provider_name == "ollama"
        else HFProvider(hf_config)
    )
    provider = CachedProvider(base_provider, cache_dir)
    query_limit = (
        args.query_limit
        if args.query_limit is not None
        else MAX_GEO_BENCH_QUERIES
        if protocol in PAPER_PROTOCOLS
        else int(config.get("query_limit", 24))
    )
    max_query_limit = (
        MAX_GEO_BENCH_QUERIES if protocol in PAPER_PROTOCOLS else MAX_PILOT_QUERIES
    )
    if query_ids is not None:
        query_limit = len(query_ids)  # explicit selection; recorded for clarity
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    git_status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    metadata: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "dataset_path": str(dataset_path.resolve()),
        "git_worktree_dirty": bool(git_status.strip()),
        "protocol": protocol,
        "citation_reminder": args.citation_reminder,
        "source_order": source_order,
        "query_row_indices": row_indices,
        "query_limit": query_limit,
        "repetitions": repetitions,
        "max_input_rows": args.max_input_rows,
        "source_char_limit": source_char_limit,
        "max_output_tokens": max_output_tokens,
        "num_ctx": args.num_ctx,
        "ollama_timeout_seconds": ollama_timeout_seconds,
        "seed": int(config.get("seed", 20261104)),
        "temperature": temperature,
        "top_p": top_p,
        "provider": provider_name,
        "model": model_name,
        "hf_config": asdict(hf_config) if hf_config is not None else None,
        "invalid_citations": invalid_citations,
    }
    partial_output_path = output_path.with_name(output_path.name + ".partial")
    checkpoint_written = False

    def log_query_start(query: QueryExample, request: LLMRequest) -> None:
        is_cached = provider.is_cached(request)
        status = "cache hit" if is_cached else "generating"
        source_count = min(len(query.sources), 5) if protocol in PAPER_PROTOCOLS else len(query.sources)
        print(
            f"{status}: query {query.id} with {source_count} sources "
            f"(seed {request.seed}, {len(request.prompt)} prompt characters)",
            flush=True,
        )

    def save_checkpoint(
        records: list[dict[str, object]],
        completed_query_ids: list[str],
        answers: list[dict[str, object]],
    ) -> None:
        nonlocal checkpoint_written
        checkpoint = {
            **metadata,
            "status": "in_progress",
            "completed_queries": len(completed_query_ids),
            "selected_query_ids": completed_query_ids,
            "answers": answers,
            "records": records,
            "summary": _summary(records, len(completed_query_ids)),
        }
        _write_json_atomic(partial_output_path, checkpoint)
        checkpoint_written = True
        print(
            f"Checkpoint saved after query {completed_query_ids[-1]}: "
            f"{partial_output_path}",
            flush=True,
        )
        capped = sum(bool(answer.get("hit_output_cap")) for answer in answers)
        if capped:
            print(
                f"Note: {capped} answer(s) so far stopped at the output-token cap "
                "(done_reason 'length'); they are flagged with hit_output_cap in the output.",
                flush=True,
            )

    try:
        records, selected_query_ids, answers = run_pilot(
            queries=queries,
            provider=provider,
            model=model_name,
            query_limit=query_limit,
            seed=int(config.get("seed", 20261104)),
            temperature=temperature,
            top_p=top_p,
            source_char_limit=source_char_limit,
            max_output_tokens=max_output_tokens,
            num_ctx=args.num_ctx,
            protocol=protocol,
            repetitions=repetitions,
            max_query_limit=max_query_limit,
            citation_reminder=args.citation_reminder,
            source_order=source_order,
            query_ids=query_ids,
            invalid_citations=invalid_citations,
            on_query_start=log_query_start,
            on_query_complete=save_checkpoint,
        )
    except Exception:
        if checkpoint_written:
            print(
                f"Run stopped; completed-query checkpoint is at {partial_output_path}",
                file=sys.stderr,
            )
        raise

    result = {
        **metadata,
        "status": "complete",
        "completed_queries": len(selected_query_ids),
        "selected_query_ids": selected_query_ids,
        "answers": answers,
        "records": records,
        "summary": _summary(records, len(selected_query_ids)),
    }
    _write_json_atomic(output_path, result)
    partial_output_path.unlink(missing_ok=True)
    print(json.dumps(result["summary"], indent=2))
    print(f"Saved pilot output to {output_path}")


if __name__ == "__main__":
    main()


# Here’s the path the program takes:

# 1. **`scripts/run_pilot.py`** starts the run. It reads your command-line options and the settings in **`experiments/configs/pilot.toml`**. Options you type, such as the dataset path and query limit, can override the config.

# 2. **`schema.py`** reads the dataset row and checks its contents. It turns the question and its source entries into a format the rest of the code can use.

# 3. **`pilot.py`** chooses the one question, prepares the question plus source snippets, and asks for an answer with source labels.

# 4. **`providers.py`** sends that request to Ollama and gets its answer back. It also handles the response cache, which can reuse an answer from an earlier matching run.

# 5. **`metrics.py`** uses the answer and its source labels to calculate WC and PAWC.

# 6. The script saves the answer and the per-source results to your output JSON file.

# For the output:

### What the keys mean

# - **`git_commit`** is an ID for the version of the code used. It’s like a label saying “which copy of the program ran.” It does **not** mean the program made a Git commit.

# - **`git_worktree_dirty`** says whether the code folder had uncommitted changes when it ran. It is just a note; it does not change the answer.

# - **`dataset_path`** tells you which data file was read.

# - **`query_limit: 1`** means “ask Ollama about at most one question.”

# - **`max_input_rows: 1`** means “read at most one row from the file.” This is also a safety limit. Since both are 1, only one question was used.

# - **`source_char_limit: 1000`** means only the first 1,000 characters of each article were sent to Ollama—not the full article.

# - **`temperature`** and **`top_p`** are settings that affect how Ollama writes. They don’t describe the article or score. They help record the conditions of the run so it can be repeated.

# - **`provider: ollama`** means the program used Ollama to generate the answer.

# - **`model: llama3.2:3b`** is the model you selected.

# - **`query_ids`** are labels the program uses to identify the row it selected. They aren’t extra questions you typed in the command.