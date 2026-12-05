"""Analysis rows from a pilot output file: one row per (answer, source).

With a random source order per answer (``source_order = "permuted"``), the same source
sits in a different prompt slot in each answer, so its label must stay per answer:
"was this source cited in THIS answer, shown in THIS slot". Averaging over answers (as
``pairs.build_pairs`` does for Ronita's fixed-order runs) would mix slots.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

CITATION_GROUP_RE = re.compile(r"(?:\s*\[\d+\])+")


def citation_groups(answer: str) -> int:
    """Number of citation groups in an answer; "[1][2]" next to each other count as one."""
    return len(CITATION_GROUP_RE.findall(answer))


def _row_idx(query_id: str) -> int:
    match = re.fullmatch(r"query-(\d+)", query_id)
    if not match:
        raise ValueError(f"unexpected query id {query_id!r} (expected 'query-N', 1-based)")
    return int(match.group(1)) - 1  # 0-based GEO-bench row, Ronita's numbering


def _source_number(doc_id: str) -> int:
    match = re.fullmatch(r"source-(\d+)", doc_id)
    if not match:
        raise ValueError(f"unexpected source id {doc_id!r} (expected 'source-N')")
    return int(match.group(1))


def load_pilot_rows(path: str | Path, rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Read a pilot output JSON into one row per (answer, source).

    Columns: row_idx (0-based), query, source (1-based GEO-bench position), sample,
    prompt_position (slot shown in that answer), rank (GEO-bench position), cited (0/1),
    word_count, pawc, n_cited_in_answer, citation_groups, single_citation_group,
    hit_output_cap.

    Every record is checked against the dataset (query text and source URL), so rows can
    never be paired with the wrong query or source.
    """
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    answers = {(a["query_id"], int(a["sample_index"])): a for a in result["answers"]}
    records = []
    for record in result["records"]:
        key = (record["query_id"], int(record["sample_index"]))
        answer = answers[key]
        row_idx = _row_idx(record["query_id"])
        source = _source_number(record["doc_id"])
        dataset_row = rows[row_idx]
        if record["query"] != dataset_row["query"]:
            raise ValueError(f"{record['query_id']}: query text does not match dataset row {row_idx}")
        expected_url = dataset_row["sources"][source - 1].get("url")  # type: ignore[index]
        if record.get("doc_url") and expected_url and record["doc_url"] != expected_url:
            raise ValueError(f"{record['query_id']} {record['doc_id']}: URL does not match the dataset")
        groups = citation_groups(str(answer["answer"]))
        records.append(
            {
                "row_idx": row_idx,
                "query": record["query"],
                "source": source,
                "sample": key[1],
                "prompt_position": int(record.get("prompt_position", record["rank"])),
                "rank": int(record["rank"]),
                "cited": int(bool(record["cited"])),
                "word_count": float(record["word_count"]),
                "pawc": float(record["position_adjusted_word_count"]),
                "n_cited_in_answer": len(answer["cited_source_ids"]),
                "citation_groups": groups,
                "single_citation_group": groups == 1,
                "hit_output_cap": bool(answer.get("hit_output_cap", False)),
            }
        )
    return pd.DataFrame.from_records(records)
