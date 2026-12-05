"""Turn repeated engine answers into one labelled row per (query, source) pair.

This is the unit of analysis for citation prediction: for each query, each of its
sources becomes one row with a label ("was it cited?") built from several answers.
Ported from Ronita's ``ronita_geo_hypotheses.ipynb`` (cell B, label part).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import pandas as pd

# A pair is labelled "cited" when at least this share of its answers cite it.
# With 3 answers per query this is a majority vote (2 of 3).
DEFAULT_CITED_THRESHOLD = 0.5


@dataclass(frozen=True)
class AnswerRun:
    """One generated answer, scored per source.

    ``wc`` and ``pawc`` are indexed by the source's ORIGINAL position in the dataset
    row (0 = first source), even when the sources were shown to the model in a
    different order.
    """

    row_idx: int  # 0-based line number in GEO-bench test.jsonl
    query: str
    order: str  # "original" or "reversed"
    sample: int
    model: str
    wc: tuple[float, ...]
    pawc: tuple[float, ...]


def load_answer_runs(path: str | Path) -> list[AnswerRun]:
    """Read a JSONL file of answers in the format of ``geo_hypothesis_runs.jsonl``."""
    runs: list[AnswerRun] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            wc = tuple(float(value) for value in record["wc"])
            pawc = tuple(float(value) for value in record["pawc"])
            if len(wc) != len(pawc):
                raise ValueError(f"{path}:{line_number}: wc and pawc have different lengths")
            runs.append(
                AnswerRun(
                    row_idx=int(record["row_idx"]),
                    query=str(record["query"]),
                    order=str(record["order"]),
                    sample=int(record["sample"]),
                    model=str(record.get("model", "")),
                    wc=wc,
                    pawc=pawc,
                )
            )
    return runs


def load_geo_bench_rows(path: str | Path) -> list[dict]:
    """Read GEO-bench JSONL rows as-is. List index = ``row_idx`` (0-based)."""
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def source_text(source: Mapping[str, object]) -> str:
    """The text the engine is given for a source: cleaned text, else raw text."""
    return str(source.get("cleaned_text") or source.get("raw_text") or "")


def build_pairs(
    runs: Iterable[AnswerRun],
    rows: Sequence[Mapping[str, object]],
    orders: Sequence[str] = ("original",),
    cited_threshold: float = DEFAULT_CITED_THRESHOLD,
) -> pd.DataFrame:
    """One row per (query, source) with citation labels averaged over answers.

    Only answers whose ``order`` is in ``orders`` are used. Every answer's query text
    is checked against ``rows[row_idx]`` so that a 0-based/1-based mix-up fails loudly
    instead of silently pairing answers with the wrong sources.

    Columns: row_idx, query, source (1-based position), n_answers, cite_rate, cited,
    mean_wc, mean_pawc.
    """
    by_query: dict[int, list[AnswerRun]] = {}
    for run in runs:
        if run.order not in orders:
            continue
        if not 0 <= run.row_idx < len(rows):
            raise ValueError(f"row_idx {run.row_idx} is outside the dataset (0..{len(rows) - 1})")
        row = rows[run.row_idx]
        if run.query != row["query"]:
            raise ValueError(
                f"row_idx {run.row_idx}: answer query {run.query!r} does not match dataset "
                f"query {row['query']!r} (is row_idx 0-based in both?)"
            )
        n_sources = len(row["sources"])  # type: ignore[arg-type]
        if len(run.wc) != n_sources:
            raise ValueError(
                f"row_idx {run.row_idx}: answer scores {len(run.wc)} sources, dataset row has {n_sources}"
            )
        by_query.setdefault(run.row_idx, []).append(run)

    records = []
    for row_idx in sorted(by_query):
        answers = by_query[row_idx]
        for index in range(len(answers[0].wc)):
            wcs = [answer.wc[index] for answer in answers]
            cite_rate = sum(value > 0 for value in wcs) / len(wcs)
            records.append(
                {
                    "row_idx": row_idx,
                    "query": answers[0].query,
                    "source": index + 1,
                    "n_answers": len(answers),
                    "cite_rate": cite_rate,
                    "cited": int(cite_rate >= cited_threshold),
                    "mean_wc": sum(wcs) / len(wcs),
                    "mean_pawc": sum(answer.pawc[index] for answer in answers) / len(answers),
                }
            )
    return pd.DataFrame.from_records(records)
