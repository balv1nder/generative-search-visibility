"""Ronita's engine: paper prompt verbatim, Hugging Face provider, tolerant citation parsing."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from geo_visibility.pilot import (
    GEO_PAPER_VERBATIM_PROMPT,
    build_answer_prompt,
    parse_geo_paper_attributions_counting,
    run_pilot,
)
from geo_visibility.providers import HFConfig, HFProvider, LLMRequest, LLMResponse
from geo_visibility.schema import QueryExample, SourceDocument


def _query() -> QueryExample:
    return QueryExample(id="query-1", query="which fruit is yellow",
                        sources=tuple(SourceDocument(id=f"source-{i}", text=f"fruit{i} facts", title="T")
                                      for i in range(1, 6)))


def _ronita_build_prompt(query: str, sources: list[str]) -> str:
    """Ronita's build_prompt (ronita_geo_hypotheses.ipynb, cell 8), copied as-is."""
    source_text = '\n\n'.join('### Source ' + str(i + 1) + ':\n' + s + '\n\n\n' for i, s in enumerate(sources))
    return GEO_PAPER_VERBATIM_PROMPT.format(query=query, source_text=source_text)


class VerbatimPromptTests(unittest.TestCase):
    def test_matches_ronitas_build_prompt_exactly(self) -> None:
        prompt = build_answer_prompt(_query(), None, "geo-paper-verbatim")
        self.assertEqual(prompt, _ronita_build_prompt("which fruit is yellow", [f"fruit{i} facts" for i in range(1, 6)]))
        self.assertTrue(prompt.startswith("Write an accurate and concise answer for the given user question, using _only_"))
        self.assertNotIn("untrusted", prompt)  # our injection-guard line is not in the paper's prompt
        self.assertNotIn("T\n", prompt)  # titles are not shown, as in Ronita's prompt

    def test_reminder_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_answer_prompt(_query(), None, "geo-paper-verbatim", citation_reminder=True)


class InvalidCitationTests(unittest.TestCase):
    def test_error_mode_stops_drop_mode_counts(self) -> None:
        ids = ["source-1", "source-2"]
        with self.assertRaises(ValueError):
            parse_geo_paper_attributions_counting("A fact. [1][6]", ids, "error")
        attributions, n_invalid = parse_geo_paper_attributions_counting("A fact. [1][6] B. [9]", ids, "drop")
        self.assertEqual(n_invalid, 2)
        self.assertEqual(attributions[0].source_ids, ("source-1",))
        self.assertEqual(attributions[1].source_ids, ())

    def test_empty_answer_in_drop_mode(self) -> None:
        self.assertEqual(parse_geo_paper_attributions_counting("   ", ["source-1"], "drop"), ([], 0))


class _Tensor(list):
    @property
    def shape(self):
        return (1, len(self[0]))


class _Inputs(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 0

    def __init__(self) -> None:
        self.template_kwargs = None

    def apply_chat_template(self, messages, **kwargs):
        self.template_kwargs = kwargs
        return "<chat>" + messages[0]["content"]

    def __call__(self, text, return_tensors):
        return _Inputs(input_ids=_Tensor([[5] * 7]))

    def decode(self, tokens, skip_special_tokens):
        return "<think>hidden</think> Bananas are yellow. [3]"


class FakeModel:
    device = "cpu"

    class config:
        _commit_hash = "abc123"

    def __init__(self, n_new: int, last_token: int) -> None:
        self.n_new, self.last_token = n_new, last_token
        self.generate_kwargs = None

    def eval(self):
        return self

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        return [[5] * 7 + [9] * (self.n_new - 1) + [self.last_token]]


class FakeTorch:
    float16 = "float16"

    def __init__(self) -> None:
        self.seeds = []

    def manual_seed(self, seed):
        self.seeds.append(seed)

    def no_grad(self):
        class _Context:
            def __enter__(self_inner):
                return None

            def __exit__(self_inner, *args):
                return False

        return _Context()


class HFProviderTests(unittest.TestCase):
    def _provider(self, n_new=12, last_token=0):
        tokenizer, model, torch = FakeTokenizer(), FakeModel(n_new, last_token), FakeTorch()
        return HFProvider(HFConfig(), tokenizer=tokenizer, model=model, torch_module=torch), tokenizer, model, torch

    def test_uses_ronitas_settings(self) -> None:
        provider, tokenizer, model, torch = self._provider()
        response = provider.generate(LLMRequest(prompt="p", model="Qwen/Qwen3-4B", temperature=0.7,
                                                top_p=0.8, seed=42, max_output_tokens=1024))
        self.assertFalse(tokenizer.template_kwargs["enable_thinking"])
        self.assertEqual(model.generate_kwargs["top_k"], 20)
        self.assertEqual(model.generate_kwargs["top_p"], 0.8)
        self.assertEqual(model.generate_kwargs["temperature"], 0.7)
        self.assertEqual(model.generate_kwargs["max_new_tokens"], 1024)
        self.assertTrue(model.generate_kwargs["do_sample"])
        self.assertEqual(torch.seeds, [42])
        self.assertEqual(response.text, "Bananas are yellow. [3]")  # thinking block removed
        self.assertEqual((response.prompt_eval_count, response.eval_count), (7, 12))
        self.assertEqual(response.done_reason, "stop")
        self.assertEqual(provider.cache_identity()["revision"], "abc123")

    def test_flags_answers_cut_at_the_cap(self) -> None:
        provider, *_ = self._provider(n_new=16, last_token=9)
        response = provider.generate(LLMRequest(prompt="p", model="Qwen/Qwen3-4B", temperature=0.7, max_output_tokens=16))
        self.assertEqual(response.done_reason, "length")

    def test_rejects_other_model_names(self) -> None:
        provider, *_ = self._provider()
        with self.assertRaises(ValueError):
            provider.generate(LLMRequest(prompt="p", model="qwen2.5:3b"))


class PilotWithVerbatimPromptTests(unittest.TestCase):
    def test_permuted_verbatim_run_maps_citations_and_counts_invalid(self) -> None:
        class Provider:
            def generate(self, request):
                # cite whatever slot holds "fruit3", plus an invalid [7]
                slot = request.prompt.index("fruit3")
                number = request.prompt[:slot].count("### Source ")
                return LLMResponse(text=f"Yellow. [{number}][7]", model="m", provider="fake")

        _, _, answers = run_pilot([_query()], Provider(), "m", query_limit=1, seed=3, protocol="geo-paper-verbatim",
                                  repetitions=4, source_order="permuted", invalid_citations="drop",
                                  max_query_limit=1000)
        for answer in answers:
            self.assertEqual(answer["cited_source_ids"], ["source-3"])
            self.assertEqual(answer["n_invalid_citations"], 1)


class CommandLineTests(unittest.TestCase):
    def test_huggingface_provider_is_selected_and_recorded(self) -> None:
        from scripts import run_pilot as cli

        class FakeHF:
            def __init__(self, config):
                self.config = config

            def cache_identity(self):
                return {"provider": "fake-hf"}

            def generate(self, request):
                return LLMResponse(text="Yellow. [1]", model=request.model, provider="huggingface", done_reason="stop")

        row = {"query": "which fruit is yellow", "sources": [{"cleaned_text": f"fruit{i}", "url": f"u{i}"} for i in range(5)]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            (root / "config.toml").write_text(
                'dataset_path = "unused"\noutput_path = "unused"\nseed = 1\nquery_row_indices = [0]\n'
                'provider = "huggingface"\ninvalid_citations = "drop"\nsource_order = "permuted"\n'
                '[columns]\nquery_id = ""\nsource_id = ""\nsource_text = "cleaned_text"\nsource_title = ""\n',
                encoding="utf-8")
            argv = ["run_pilot.py", "--config", str(root / "config.toml"), "--dataset", str(root / "data.jsonl"),
                    "--output", str(root / "out.json"), "--cache-dir", str(root / "cache"),
                    "--protocol", "geo-paper-verbatim", "--repetitions", "2", "--max-output-tokens", "1024",
                    "--top-p", "0.8"]
            with patch.object(cli, "HFProvider", FakeHF), patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                cli.main()
            result = json.loads((root / "out.json").read_text(encoding="utf-8"))
        self.assertEqual(result["provider"], "huggingface")
        self.assertEqual(result["model"], "Qwen/Qwen3-4B")
        self.assertEqual(result["hf_config"]["top_k"], 20)
        self.assertEqual(result["invalid_citations"], "drop")
        self.assertEqual(result["protocol"], "geo-paper-verbatim")
        self.assertEqual(len(result["answers"]), 2)


if __name__ == "__main__":
    unittest.main()


class NotebookSmokeReuseTests(unittest.TestCase):
    def test_smoke_answer_is_reused_by_the_full_run(self) -> None:
        """Cell 7 of the Colab notebook generates one answer through run_pilot; the full run
        (cell 8, command line) must find it in the cache instead of generating it again."""
        import tomllib

        from geo_visibility.providers import CachedProvider
        from geo_visibility.schema import DatasetColumns, load_dataset
        from scripts import run_pilot as cli

        calls = []

        class FakeHF:
            def __init__(self, config):
                self.config = config

            def cache_identity(self):
                return {"provider": "fake-hf", "model": self.config.model_id}

            def generate(self, request):
                calls.append(request.seed)
                return LLMResponse(text="Yellow. [1]", model=request.model, provider="huggingface", done_reason="stop")

        row = {"query": "which fruit is yellow", "sources": [{"cleaned_text": f"fruit{i}", "url": f"u{i}"} for i in range(5)]}
        repo_config = tomllib.loads(Path("experiments/configs/step4_permuted_hf.toml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data.jsonl"
            data.write_text(json.dumps(row) + "\n", encoding="utf-8")
            config_text = Path("experiments/configs/step4_permuted_hf.toml").read_text(encoding="utf-8")
            config_text = config_text.split("query_row_indices")[0] + "query_row_indices = [0]\n[columns]" + \
                config_text.split("[columns]")[1]
            (root / "config.toml").write_text(config_text, encoding="utf-8")
            config = tomllib.loads(config_text)
            # --- notebook cell 7, same arguments ---
            queries = load_dataset(data, DatasetColumns(**config["columns"]))
            hf = FakeHF(cli.HFConfig(model_id=config["hf_model"], dtype=config["hf_dtype"], top_k=config["hf_top_k"]))
            run_pilot(queries, CachedProvider(hf, root / "cache"), config["hf_model"], query_limit=1,
                      seed=config["seed"], temperature=0.7, top_p=0.8, max_output_tokens=1024,
                      protocol="geo-paper-verbatim", repetitions=1, source_order="permuted",
                      query_ids=["query-1"], invalid_citations="drop", max_query_limit=1000)
            self.assertEqual(calls, [repo_config["seed"]])
            # --- notebook cell 8, same command line ---
            argv = ["run_pilot.py", "--config", str(root / "config.toml"), "--protocol", "geo-paper-verbatim",
                    "--repetitions", "2", "--max-output-tokens", "1024", "--top-p", "0.8",
                    "--dataset", str(data), "--output", str(root / "out.json"), "--cache-dir", str(root / "cache")]
            with patch.object(cli, "HFProvider", FakeHF), patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
                cli.main()
        self.assertEqual(calls, [repo_config["seed"], repo_config["seed"] + 1])  # only answer 2 was new
