"""Provider-neutral generation interface and an optional local Ollama adapter."""
# part that talks to a model. 
# It defines a common way to send a request and receive a response.
from __future__ import annotations

import hashlib
import json
import re
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class LLMRequest:
    prompt: str
    model: str
    temperature: float = 0.0
    top_p: float | None = None
    seed: int | None = None
    response_format: str | dict[str, object] | None = None
    max_output_tokens: int | None = None
    num_ctx: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    provider_version: str | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    # Why generation stopped, as reported by the backend (Ollama: "stop" = finished,
    # "length" = hit max_output_tokens). None for older cached responses.
    done_reason: str | None = None


class LLMProvider(Protocol):
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate one response for a fully specified request."""


@dataclass(frozen=True)
class OllamaConfig:
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> "OllamaConfig":
        model = os.environ.get("GEO_OLLAMA_MODEL", "").strip()
        if not model:
            raise ValueError(
                "Set GEO_OLLAMA_MODEL to an installed Ollama model tag; no model is hard-coded."
            )
        base_url = os.environ.get("GEO_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        return cls(base_url=base_url, model=model)


class OllamaProvider:
    def __init__(self, config: OllamaConfig, timeout_seconds: float = 600.0):
        if timeout_seconds <= 0:
            raise ValueError("Ollama timeout must be greater than zero seconds")
        self.config = config
        self.timeout_seconds = timeout_seconds
        self._model_digest: str | None = None

    def _timeout_error(self, endpoint: str) -> RuntimeError:
        return RuntimeError(
            f"Ollama timed out after {self.timeout_seconds:g} seconds during {endpoint}. "
            "Increase ollama_timeout_seconds in the pilot config or pass "
            "--ollama-timeout-seconds; confirm the Ollama service and model are available."
        )

    def _resolve_model_digest(self) -> str:
        if self._model_digest is not None:
            return self._model_digest
        endpoint = f"{self.config.base_url}/api/tags"
        request = urllib.request.Request(endpoint, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except TimeoutError as error:
            raise self._timeout_error("/api/tags") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise self._timeout_error("/api/tags") from error
            raise
        if not isinstance(body, dict) or not isinstance(body.get("models"), list):
            raise ValueError("Ollama returned an invalid model-list payload")
        for model in body["models"]:
            if (
                isinstance(model, dict)
                and model.get("name") == self.config.model
                and isinstance(model.get("digest"), str)
            ):
                self._model_digest = model["digest"]
                return self._model_digest
        raise ValueError(
            f"Configured Ollama model {self.config.model!r} is not installed; "
            "install it explicitly before running the pilot."
        )

    def cache_identity(self) -> dict[str, str]:
        return {
            "provider": "ollama",
            "base_url": self.config.base_url,
            "model": self.config.model,
            "model_digest": self._resolve_model_digest(),
        }

    def generate(self, request: LLMRequest) -> LLMResponse:
        if request.model != self.config.model:
            raise ValueError("request model must match the configured Ollama model tag")
        if request.max_output_tokens is not None and request.max_output_tokens < 1:
            raise ValueError("max_output_tokens must be greater than zero")
        if request.num_ctx is not None and request.num_ctx < 1:
            raise ValueError("num_ctx must be greater than zero")
        model_digest = self._resolve_model_digest()
        options: dict[str, object] = {"temperature": request.temperature}
        if request.top_p is not None:
            options["top_p"] = request.top_p
        if request.seed is not None:
            options["seed"] = request.seed
        if request.max_output_tokens is not None:
            options["num_predict"] = request.max_output_tokens
        if request.num_ctx is not None:
            options["num_ctx"] = request.num_ctx
        payload_value: dict[str, object] = {
            "model": request.model,
            "prompt": request.prompt,
            "stream": False,
            "options": options,
        }
        if request.response_format is not None:
            payload_value["format"] = request.response_format
        payload = json.dumps(payload_value).encode("utf-8")
        http_request = urllib.request.Request(
            f"{self.config.base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=self.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama request failed ({error.code}): {detail}") from error
        except TimeoutError as error:
            raise self._timeout_error("/api/generate") from error
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise self._timeout_error("/api/generate") from error
            raise
        if not isinstance(body, dict) or not isinstance(body.get("response"), str):
            raise ValueError("Ollama returned an invalid response payload")
        returned_model = body.get("model")
        if not isinstance(returned_model, str) or not returned_model:
            raise ValueError("Ollama response did not identify the model used")
        return LLMResponse(
            text=body["response"],
            model=returned_model,
            provider="ollama",
            provider_version=model_digest,
            prompt_eval_count=body.get("prompt_eval_count"),
            eval_count=body.get("eval_count"),
            done_reason=body.get("done_reason"),
        )


THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S)


@dataclass(frozen=True)
class HFConfig:
    """Settings for a Hugging Face chat model. Defaults = Ronita's engine
    (ronita_geo_hypotheses.ipynb, cells 3 and 7): Qwen/Qwen3-4B in float16, thinking off,
    top_k 20. Temperature, top_p, seed and max new tokens come from each LLMRequest."""

    model_id: str = "Qwen/Qwen3-4B"
    dtype: str = "float16"
    top_k: int | None = 20
    enable_thinking: bool = False
    device_map: str = "auto"
    default_max_new_tokens: int = 1024  # used when a request sets no cap; HF always needs one
    # Ronita's T4 workaround (from Dana): disables grouped-query attention inside SDPA so long
    # prompts fit in T4 memory. Not needed on L4/A100.
    disable_sdpa_gqa: bool = False


class HFProvider:
    """Runs a Hugging Face chat model on the local GPU (Colab). ``tokenizer`` and ``model``
    can be passed in (tests, or reusing an already loaded model)."""

    def __init__(self, config: HFConfig = HFConfig(), tokenizer=None, model=None, torch_module=None):
        self.config = config
        if torch_module is None:
            import torch as torch_module  # imported only when this provider is used
        self.torch = torch_module
        if tokenizer is None or model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = tokenizer or AutoTokenizer.from_pretrained(config.model_id)
            model = model or AutoModelForCausalLM.from_pretrained(
                config.model_id, dtype=getattr(torch_module, config.dtype), device_map=config.device_map
            )
        self.tokenizer = tokenizer
        self.model = model
        self.model.eval()
        if config.disable_sdpa_gqa:
            try:
                import transformers.integrations.sdpa_attention as sdpa_module

                sdpa_module.use_gqa_in_sdpa = lambda *args, **kwargs: False
            except Exception:  # older/newer transformers without this hook
                pass

    def _revision(self) -> str | None:
        return getattr(getattr(self.model, "config", None), "_commit_hash", None)

    def cache_identity(self) -> dict[str, object]:
        return {
            "provider": "huggingface",
            "model": self.config.model_id,
            "revision": self._revision(),
            "dtype": self.config.dtype,
            "top_k": self.config.top_k,
            "enable_thinking": self.config.enable_thinking,
        }

    def generate(self, request: LLMRequest) -> LLMResponse:
        if request.model != self.config.model_id:
            raise ValueError("request model must match the configured Hugging Face model id")
        if request.response_format is not None:
            raise ValueError("HFProvider does not support constrained response formats")
        max_new_tokens = request.max_output_tokens or self.config.default_max_new_tokens
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": request.prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config.enable_thinking,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        generation: dict[str, object] = {"max_new_tokens": max_new_tokens, "do_sample": request.temperature > 0}
        if request.temperature > 0:
            generation["temperature"] = request.temperature
            if request.top_p is not None:
                generation["top_p"] = request.top_p
            if self.config.top_k is not None:
                generation["top_k"] = self.config.top_k
        self.torch.manual_seed(request.seed if request.seed is not None else 0)
        with self.torch.no_grad():
            output = self.model.generate(**inputs, **generation)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        new_tokens = output[0][prompt_tokens:]
        answer = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        answer = THINK_BLOCK_RE.sub("", answer).strip()
        n_new = int(len(new_tokens))
        last = int(new_tokens[-1]) if n_new else None
        hit_cap = n_new >= max_new_tokens and last != getattr(self.tokenizer, "eos_token_id", None)
        return LLMResponse(
            text=answer,
            model=self.config.model_id,
            provider="huggingface",
            provider_version=self._revision(),
            prompt_eval_count=prompt_tokens,
            eval_count=n_new,
            done_reason="length" if hit_cap else "stop",
        )


class CachedProvider:
    """Disk cache keyed by provider, model tag, prompt, and sampling parameters."""

    def __init__(self, provider: LLMProvider, cache_dir: str | Path):
        self.provider = provider
        self.cache_dir = Path(cache_dir)

    def _cache_file(self, request: LLMRequest) -> Path:
        identity = {
            "provider": (
                self.provider.cache_identity()
                if callable(getattr(self.provider, "cache_identity", None))
                else type(self.provider).__name__
            ),
            "request": asdict(request),
        }
        cache_key = hashlib.sha256(
            json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{cache_key}.json"

    def is_cached(self, request: LLMRequest) -> bool:
        return self._cache_file(request).is_file()

    def generate(self, request: LLMRequest) -> LLMResponse:
        cache_file = self._cache_file(request)
        if cache_file.is_file():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if not isinstance(cached, dict):
                raise ValueError(f"Invalid cached response: {cache_file}")
            return LLMResponse(**cached)

        result = self.provider.generate(request)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary_file = cache_file.with_suffix(".tmp")
        temporary_file.write_text(
            json.dumps(asdict(result), ensure_ascii=False), encoding="utf-8"
        )
        temporary_file.replace(cache_file)
        return result
