"""Step 4: explicit query selection and random source order per answer."""
from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

from geo_visibility.pilot import (
    build_answer_prompt,
    run_pilot,
    select_queries_by_id,
    source_permutation,
)
from geo_visibility.providers import LLMRequest, LLMResponse
from geo_visibility.schema import DatasetColumns, QueryExample, SourceDocument, load_dataset


def _query(query_id: str = "query-1") -> QueryExample:
    return QueryExample(
        id=query_id,
        query="which fruit is yellow",
        sources=tuple(SourceDocument(id=f"source-{i}", text=f"fruit{i} facts") for i in range(1, 6)),
    )


class CiteFruit3Provider:
    """Always cites whichever prompt slot contains the text 'fruit3', so a correct
    mapping must credit source-3 regardless of where it was shown."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.prompts.append(request.prompt)
        blocks = re.findall(r"\[(\d)\]\n(fruit\d) facts", request.prompt)
        slot = next(index for index, text in blocks if text == "fruit3")
        return LLMResponse(text=f"Bananas are yellow. [{slot}]", model="fake", provider="fake")


class PermutationTests(unittest.TestCase):
    def test_permutation_is_reproducible_and_complete(self) -> None:
        first = source_permutation(7, "query-1", 0, 5)
        self.assertEqual(first, source_permutation(7, "query-1", 0, 5))
        self.assertEqual(sorted(first), [0, 1, 2, 3, 4])
        orders = {tuple(source_permutation(7, "query-1", k, 5)) for k in range(10)}
        self.assertGreater(len(orders), 1)

    def test_citations_follow_the_source_not_the_slot(self) -> None:
        provider = CiteFruit3Provider()
        records, _, answers = run_pilot(
            [_query()], provider, "fake", query_limit=1, seed=11, protocol="geo-paper",
            repetitions=6, source_order="permuted", max_query_limit=1000,
        )
        self.assertGreater(len(set(provider.prompts)), 1)  # orders really differ
        for answer in answers:
            self.assertEqual(answer["cited_source_ids"], ["source-3"])
            self.assertEqual(sorted(answer["shown_source_ids"]), [f"source-{i}" for i in range(1, 6)])
        cited = [r for r in records if r["cited"]]
        self.assertEqual({r["doc_id"] for r in cited}, {"source-3"})
        self.assertEqual({r["rank"] for r in cited}, {3})  # GEO-bench rank never changes
        self.assertGreater(len({r["prompt_position"] for r in cited}), 1)  # but the slot does
        for answer, group in zip(answers, [records[i:i + 5] for i in range(0, len(records), 5)]):
            for record in group:
                self.assertEqual(answer["shown_source_ids"][record["prompt_position"] - 1], record["doc_id"])

    def test_original_order_keeps_prompts_byte_identical(self) -> None:
        provider = CiteFruit3Provider()
        records, _, _ = run_pilot([_query()], provider, "fake", query_limit=1, seed=11,
                                  protocol="geo-paper", repetitions=2, citation_reminder=True,
                                  max_query_limit=1000)
        expected = build_answer_prompt(_query(), None, "geo-paper", citation_reminder=True)
        self.assertEqual(provider.prompts, [expected, expected])
        self.assertTrue(all(r["prompt_position"] == r["rank"] for r in records))

    def test_select_queries_by_id(self) -> None:
        queries = [_query("query-1"), _query("query-2"), _query("query-3")]
        self.assertEqual([q.id for q in select_queries_by_id(queries, ["query-3", "query-1"])],
                         ["query-3", "query-1"])
        with self.assertRaisesRegex(ValueError, "not found"):
            select_queries_by_id(queries, ["query-9"])
        with self.assertRaisesRegex(ValueError, "duplicates"):
            select_queries_by_id(queries, ["query-1", "query-1"])

    def test_query_ids_bypass_random_selection(self) -> None:
        provider = CiteFruit3Provider()
        _, selected, _ = run_pilot([_query("query-1"), _query("query-2")], provider, "fake",
                                   query_limit=1, seed=1, protocol="geo-paper", repetitions=1,
                                   query_ids=["query-2"], max_query_limit=1000)
        self.assertEqual(selected, ["query-2"])


class RawTextFallbackTests(unittest.TestCase):
    def test_empty_cleaned_text_uses_raw_text_only_when_configured(self) -> None:
        row = {"query": "q", "sources": [{"cleaned_text": "", "raw_text": "raw words", "url": "u"}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            base = dict(query_id="", source_id="", source_text="cleaned_text", source_title="")
            with self.assertRaises(ValueError):
                load_dataset(path, DatasetColumns(**base))
            loaded = load_dataset(path, DatasetColumns(**base, source_text_fallback="raw_text"))
        self.assertEqual(loaded[0].sources[0].text, "raw words")


if __name__ == "__main__":
    unittest.main()


class DoneReasonTests(unittest.TestCase):
    def test_ollama_done_reason_is_recorded_and_flagged(self) -> None:
        import io
        from unittest.mock import patch

        from geo_visibility.providers import OllamaConfig, OllamaProvider

        def fake_urlopen(request, timeout):
            if request.full_url.endswith("/api/tags"):
                body = {"models": [{"name": "m", "digest": "d1"}]}
            else:
                body = {"response": "Cut off mid sent [1]", "model": "m", "done_reason": "length",
                        "prompt_eval_count": 10, "eval_count": 1024}
            return io.BytesIO(json.dumps(body).encode())

        provider = OllamaProvider(OllamaConfig(base_url="http://x", model="m"))
        with patch("urllib.request.urlopen", fake_urlopen):
            response = provider.generate(LLMRequest(prompt="p", model="m", max_output_tokens=1024))
            self.assertEqual(response.done_reason, "length")
            _, _, answers = run_pilot([_query()], provider, "m", query_limit=1, seed=1,
                                      protocol="geo-paper", repetitions=1, max_output_tokens=1024,
                                      max_query_limit=1000)
        self.assertTrue(answers[0]["hit_output_cap"])
        self.assertEqual(answers[0]["done_reason"], "length")

    def test_old_cached_responses_without_done_reason_still_load(self) -> None:
        old = {"text": "t", "model": "m", "provider": "ollama", "provider_version": None,
               "prompt_eval_count": 1, "eval_count": 2}
        self.assertIsNone(LLMResponse(**old).done_reason)
