"""Step A: answer-level rows from a pilot output, per-slot rates, within-query AUC."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from geo_visibility.answers import citation_groups, load_pilot_rows
from geo_visibility.evaluate import (
    loqo_predictions,
    query_bootstrap,
    rate_by_group_bootstrap,
    within_query_bootstrap,
)

ROWS = [
    {"query": "q0", "sources": [{"cleaned_text": "a", "url": "u0"}, {"cleaned_text": "b", "url": "u1"}]},
    {"query": "q1", "sources": [{"cleaned_text": "c", "url": "v0"}, {"cleaned_text": "d", "url": "v1"}]},
]


def _pilot(records, answers):
    return {"answers": answers, "records": records}


def _record(query_id, query, sample, doc, rank, slot, cited, url):
    return {"query_id": query_id, "query": query, "sample_index": sample, "doc_id": doc, "doc_url": url,
            "rank": rank, "prompt_position": slot, "cited": cited, "word_count": 0.5 if cited else 0.0,
            "position_adjusted_word_count": 0.4 if cited else 0.0}


class LoadPilotRowsTests(unittest.TestCase):
    def _write(self, payload) -> Path:
        directory = Path(tempfile.mkdtemp())
        path = directory / "run.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_rows_and_flags(self) -> None:
        answers = [{"query_id": "query-2", "sample_index": 1, "answer": "Fact one. Fact two. [2]",
                    "cited_source_ids": ["source-1"], "hit_output_cap": False}]
        records = [_record("query-2", "q1", 1, "source-1", 1, 2, True, "v0"),
                   _record("query-2", "q1", 1, "source-2", 2, 1, False, "v1")]
        data = load_pilot_rows(self._write(_pilot(records, answers)), ROWS)
        self.assertEqual(list(data["row_idx"]), [1, 1])  # query-2 is 0-based row 1
        self.assertEqual(list(data["prompt_position"]), [2, 1])
        self.assertEqual(list(data["cited"]), [1, 0])
        self.assertTrue(data["single_citation_group"].all())

    def test_mismatched_query_or_url_fails(self) -> None:
        answers = [{"query_id": "query-1", "sample_index": 1, "answer": "x [1]", "cited_source_ids": []}]
        wrong_query = [_record("query-1", "q1", 1, "source-1", 1, 1, False, "u0")]
        with self.assertRaisesRegex(ValueError, "query text"):
            load_pilot_rows(self._write(_pilot(wrong_query, answers)), ROWS)
        wrong_url = [_record("query-1", "q0", 1, "source-1", 1, 1, False, "v0")]
        with self.assertRaisesRegex(ValueError, "URL"):
            load_pilot_rows(self._write(_pilot(wrong_url, answers)), ROWS)

    def test_citation_groups(self) -> None:
        self.assertEqual(citation_groups("A [1]. B [2][3]. C [1] [4]"), 3)
        self.assertEqual(citation_groups("No citations."), 0)


def _slot_data() -> pd.DataFrame:
    # 6 queries x 4 answers x 3 slots; slot 1 always cited, slot 3 never; the query's base
    # rate varies through slot 2 so queries differ.
    records = []
    for q in range(6):
        for answer in range(4):
            for slot in (1, 2, 3):
                cited = 1 if slot == 1 else int(slot == 2 and answer < q % 4)
                records.append({"row_idx": q, "sample": answer, "position": slot, "rank": (slot + answer) % 3 + 1,
                                "cited": cited})
    return pd.DataFrame(records)


class RateAndWithinQueryTests(unittest.TestCase):
    def test_rate_by_slot(self) -> None:
        table = rate_by_group_bootstrap(_slot_data(), "position", n_resamples=200, seed=1).set_index("position")
        self.assertEqual(table.loc[1, "rate"], 1.0)
        self.assertEqual(table.loc[3, "rate"], 0.0)
        self.assertEqual(table.loc[1, "diff_vs_first"], 0.0)
        self.assertLess(table.loc[3, "diff_ci_high"], 0)

    def test_within_query_auc_is_perfect_for_slot_and_skips_constant_queries(self) -> None:
        data = _slot_data()
        data.loc[data.row_idx == 0, "cited"] = 1  # query 0: everything cited -> no within-query AUC
        table = within_query_bootstrap(data, {"slot": -data["position"], "noise": data["rank"].astype(float)},
                                       "slot", n_resamples=200, seed=1).set_index("score")
        self.assertEqual(table.loc["slot", "n_queries_used"], 5)
        self.assertGreater(table.loc["slot", "auc"], 0.9)

    def test_no_signal_feature_is_penalised_by_pooled_but_not_within_query_auc(self) -> None:
        # A feature with no information: the pooled LOQO AUC drops below 0.5 because predictions
        # follow the training base rate; the within-query AUC of the raw feature stays at 0.5.
        rng = np.random.default_rng(0)
        rows = []
        for q in range(20):
            rate = 0.2 + 0.6 * (q % 5) / 4
            for k in range(25):
                rows.append({"row_idx": q, "rank": k % 5 + 1, "cited": int(rng.random() < rate)})
        data = pd.DataFrame(rows)
        pooled = query_bootstrap(data, {"m": loqo_predictions(data, ["rank"])}, "m", n_resamples=50).iloc[0]["auc"]
        within = within_query_bootstrap(data, {"rank": data["rank"].astype(float)}, "rank", n_resamples=50).iloc[0]["auc"]
        self.assertLess(pooled, 0.45)
        self.assertAlmostEqual(within, 0.5, delta=0.1)


if __name__ == "__main__":
    unittest.main()
