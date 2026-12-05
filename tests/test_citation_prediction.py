from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from geo_visibility import evaluate
from geo_visibility.evaluate import (
    loqo_evaluate,
    single_feature_table,
    stability_summary,
)
from geo_visibility.features import add_text_features
from geo_visibility.pairs import AnswerRun, build_pairs, load_answer_runs, source_text


def _rows() -> list[dict]:
    return [
        {"query": "solar panel efficiency", "sources": [
            {"cleaned_text": "Solar panel efficiency is 22 percent according to a 2023 study."},
            {"cleaned_text": "A recipe for banana bread with walnuts and butter."},
        ]},
        {"query": "tallest mountain", "sources": [
            {"cleaned_text": "", "raw_text": "Everest is the tallest mountain on Earth."},
            {"cleaned_text": "Football results from the weekend."},
        ]},
    ]


def _run(row_idx: int, query: str, wc: tuple[float, ...], sample: int = 0, order: str = "original") -> AnswerRun:
    return AnswerRun(row_idx=row_idx, query=query, order=order, sample=sample, model="m", wc=wc, pawc=wc)


class BuildPairsTests(unittest.TestCase):
    def test_majority_label_and_means(self) -> None:
        runs = [
            _run(0, "solar panel efficiency", (0.6, 0.0), sample=0),
            _run(0, "solar panel efficiency", (0.3, 0.2), sample=1),
            _run(0, "solar panel efficiency", (0.0, 0.0), sample=2),
        ]
        pairs = build_pairs(runs, _rows())
        first, second = pairs.iloc[0], pairs.iloc[1]
        self.assertAlmostEqual(first["cite_rate"], 2 / 3)
        self.assertEqual(first["cited"], 1)
        self.assertAlmostEqual(first["mean_wc"], 0.3)
        self.assertAlmostEqual(second["cite_rate"], 1 / 3)
        self.assertEqual(second["cited"], 0)
        self.assertEqual(list(pairs["source"]), [1, 2])

    def test_reversed_answers_are_ignored_by_default(self) -> None:
        runs = [
            _run(0, "solar panel efficiency", (0.5, 0.0)),
            _run(0, "solar panel efficiency", (0.0, 0.5), order="reversed"),
        ]
        pairs = build_pairs(runs, _rows())
        self.assertEqual(pairs.iloc[0]["n_answers"], 1)
        self.assertEqual(pairs.iloc[1]["cited"], 0)

    def test_query_mismatch_fails_loudly(self) -> None:
        # A 1-based row index would pair this answer with the wrong query.
        with self.assertRaisesRegex(ValueError, "does not match"):
            build_pairs([_run(1, "solar panel efficiency", (0.5, 0.0))], _rows())

    def test_source_count_mismatch_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "sources"):
            build_pairs([_run(0, "solar panel efficiency", (0.5, 0.0, 0.1))], _rows())

    def test_load_answer_runs_reads_jsonl(self) -> None:
        record = {"row_idx": 0, "query": "q", "order": "original", "sample": 0, "model": "m",
                  "wc": [0.5, 0.0], "pawc": [0.4, 0.0]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runs.jsonl"
            path.write_text(json.dumps(record) + "\n\n", encoding="utf-8")
            runs = load_answer_runs(path)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].pawc, (0.4, 0.0))

    def test_source_text_falls_back_to_raw_text(self) -> None:
        self.assertEqual(source_text({"cleaned_text": "", "raw_text": "raw"}), "raw")


class FeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [_run(0, "solar panel efficiency", (0.5, 0.0)), _run(1, "tallest mountain", (0.5, 0.0))]
        self.rows = _rows()
        self.pairs = build_pairs(runs, self.rows)

    def test_relevant_source_scores_higher(self) -> None:
        data = add_text_features(self.pairs, self.rows)
        query0 = data[data["row_idx"] == 0].set_index("source")
        self.assertGreater(query0.loc[1, "tfidf_sim"], query0.loc[2, "tfidf_sim"])
        self.assertEqual(query0.loc[1, "query_overlap"], 1.0)
        self.assertGreater(query0.loc[1, "numbers_per100"], 0)
        self.assertGreater(query0.loc[1, "citephrases_per100"], 0)
        self.assertEqual(list(query0["position"]), [1.0, 2.0])
        # Uses raw_text when cleaned_text is empty.
        query1 = data[data["row_idx"] == 1].set_index("source")
        self.assertGreater(query1.loc[1, "tfidf_sim"], 0)

    def test_char_limit_applies_to_shown_text_but_not_full_length(self) -> None:
        full = add_text_features(self.pairs, self.rows)
        cut = add_text_features(self.pairs, self.rows, source_char_limit=10)
        self.assertLess(cut.loc[0, "words_shown"], full.loc[0, "words_shown"])
        self.assertTrue(math.isclose(cut.loc[0, "log_words_full"], full.loc[0, "log_words_full"]))

    def test_rejects_non_positive_char_limit(self) -> None:
        with self.assertRaises(ValueError):
            add_text_features(self.pairs, self.rows, source_char_limit=0)


def _toy_data() -> pd.DataFrame:
    # 4 queries x 3 sources; the first slot is always cited and has the highest WC.
    records = []
    for row_idx in range(4):
        for position in (1, 2, 3):
            records.append({"row_idx": row_idx, "source": position, "position": float(position),
                            "noise": float((row_idx * 7 + position * 3) % 5),
                            "cited": int(position == 1), "mean_wc": 0.6 if position == 1 else 0.1,
                            "cite_rate": 1.0 if position == 1 else 0.0})
    return pd.DataFrame(records)


class EvaluateTests(unittest.TestCase):
    def test_position_is_oriented_lower_is_better(self) -> None:
        table = single_feature_table(_toy_data(), ["position"]).set_index("feature")
        self.assertEqual(table.loc["position", "auc"], 1.0)
        self.assertEqual(table.loc["position", "top1_hit"], 1.0)

    def test_loqo_never_trains_on_the_held_out_query(self) -> None:
        data = _toy_data()
        seen: list[tuple[set[int], set[int]]] = []
        real_make_pipeline = evaluate.make_pipeline

        class Recorder:
            def __init__(self) -> None:
                self.model = real_make_pipeline(evaluate.StandardScaler(), evaluate.LogisticRegression())
                self.train_queries: set[int] = set()

            def fit(self, X, y):
                self.train_queries = set(data.loc[X.index, "row_idx"])
                self.model.fit(X, y)
                return self

            def predict_proba(self, X):
                seen.append((self.train_queries, set(data.loc[X.index, "row_idx"])))
                return self.model.predict_proba(X)

        with patch.object(evaluate, "make_pipeline", lambda *steps: Recorder()):
            result = loqo_evaluate(data, ["position"])
        self.assertEqual(len(seen), 4)
        for train_queries, test_queries in seen:
            self.assertEqual(len(test_queries), 1)
            self.assertFalse(train_queries & test_queries)
        self.assertEqual(result["auc"], 1.0)

    def test_stability_summary(self) -> None:
        pairs = pd.DataFrame({"row_idx": [0, 0], "source": [1, 2], "cite_rate": [1.0, 0.5]})
        runs = [_run(0, "q", (0.5, 0.5), sample=0), _run(0, "q", (0.5, 0.0), sample=1)]
        summary = stability_summary(pairs, runs)
        self.assertAlmostEqual(summary["ceiling"], 0.75)
        self.assertAlmostEqual(summary["stable_pairs"], 0.5)
        self.assertAlmostEqual(summary["jaccard"], 0.5)


if __name__ == "__main__":
    unittest.main()


class QueryBootstrapTests(unittest.TestCase):
    def test_perfect_score_has_no_uncertainty_and_ties_have_zero_difference(self) -> None:
        from geo_visibility.evaluate import query_bootstrap

        data = _toy_data()
        perfect = -data["position"]
        table = query_bootstrap(data, {"perfect": perfect, "copy": perfect.copy()}, "perfect",
                                n_resamples=200, seed=1).set_index("score")
        self.assertEqual((table.loc["perfect", "ci_low"], table.loc["perfect", "ci_high"]), (1.0, 1.0))
        self.assertEqual(table.loc["copy", "diff_ci_low"], 0.0)
        self.assertEqual(table.loc["copy", "share_better"], 0.0)

    def test_same_seed_same_result(self) -> None:
        from geo_visibility.evaluate import query_bootstrap

        data = _toy_data()
        scores = {"noise": data["noise"], "position": -data["position"]}
        first = query_bootstrap(data, scores, "position", n_resamples=100, seed=7)
        second = query_bootstrap(data, scores, "position", n_resamples=100, seed=7)
        pd.testing.assert_frame_equal(first, second)

    def test_unknown_reference(self) -> None:
        from geo_visibility.evaluate import query_bootstrap

        with self.assertRaises(ValueError):
            query_bootstrap(_toy_data(), {"a": _toy_data()["noise"]}, "b")
