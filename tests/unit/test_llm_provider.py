"""Unit tests for the pluggable Chat-page LLM backend (Scaleway cloud / local Ollama)."""
from __future__ import annotations

import pytest
from litellm.types.utils import Choices, Message, ModelResponse

from cogmaps import config
from cogmaps.rag.llm_clients import MistralClient, OllamaClient, ScalewayClient, build_llm_client
from cogmaps.services.settings import LLMSettings
from tests.unit.llm_streams import stream_chunks


def _settings(**overrides) -> LLMSettings:
    base = {
        "provider": "scaleway",
        "model": "llama-3.3-70b-instruct",
        "scaleway_api_key": "key",
        "ollama_host": "http://localhost:11434",
    }
    base.update(overrides)
    return LLMSettings(**base)


# ── config.llm_provider ──

def test_llm_provider_defaults_to_scaleway(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert config.llm_provider() == "scaleway"


def test_llm_provider_normalises_case_and_whitespace(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "  Ollama  ")
    assert config.llm_provider() == "ollama"


def test_llm_provider_empty_falls_back_to_default(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "")
    assert config.llm_provider() == config.DEFAULT_LLM_PROVIDER


# ── config.ollama_host / ollama_models ──

def test_ollama_host_default(monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    assert config.ollama_host() == config.DEFAULT_OLLAMA_HOST


def test_ollama_host_override(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://gpu-box:11434")
    assert config.ollama_host() == "http://gpu-box:11434"


def test_ollama_models_parsing(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODELS", " qwen2.5:7b , llama3.1 ,, ")
    assert config.ollama_models() == ["qwen2.5:7b", "llama3.1"]


def test_ollama_models_empty(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)
    assert config.ollama_models() == []


# ── config._int_env / qdrant_port / max_analysis_documents ──
#
# `.env.example` ships several int-typed vars as bare `NAME=` placeholders
# (e.g. MAX_ANALYSIS_DOCUMENTS=) for the user to fill in — copied as-is into
# `.env`, the var is *set* to an empty string, not absent.
# `int(os.getenv(name, default))` only falls back to `default` when the var
# is missing entirely, so these tests verify an empty-but-present var still
# falls back cleanly instead of raising `ValueError: invalid literal for
# int() with base 10: ''`.

def test_qdrant_port_falls_back_to_default_when_unset(monkeypatch):
    monkeypatch.delenv("QDRANT_PORT", raising=False)
    assert config.qdrant_port() == 6333


def test_qdrant_port_falls_back_to_default_when_set_but_empty(monkeypatch):
    monkeypatch.setenv("QDRANT_PORT", "")
    assert config.qdrant_port() == 6333


def test_qdrant_port_parses_a_real_override(monkeypatch):
    monkeypatch.setenv("QDRANT_PORT", "7000")
    assert config.qdrant_port() == 7000


def test_qdrant_port_falls_back_on_garbage_value(monkeypatch):
    monkeypatch.setenv("QDRANT_PORT", "not-a-port")
    assert config.qdrant_port() == 6333


def test_qdrant_host_falls_back_to_default_when_set_but_empty(monkeypatch):
    monkeypatch.setenv("QDRANT_HOST", "")
    assert config.qdrant_host() == "localhost"


def test_max_analysis_documents_falls_back_when_set_but_empty(monkeypatch):
    monkeypatch.setenv("MAX_ANALYSIS_DOCUMENTS", "")
    assert config.max_analysis_documents() == 3000


def test_max_analysis_documents_parses_a_real_override(monkeypatch):
    monkeypatch.setenv("MAX_ANALYSIS_DOCUMENTS", "500")
    assert config.max_analysis_documents() == 500


# ── OllamaClient ──

def test_ollama_client_strips_trailing_slash_from_host():
    client = OllamaClient(model="qwen2.5:7b", host="http://localhost:11434/")
    assert client.host == "http://localhost:11434"
    assert client.litellm_model == "ollama_chat/qwen2.5:7b"
    assert client.model == "qwen2.5:7b"


# ── build_llm_client factory ──

def test_build_llm_client_selects_ollama():
    client = build_llm_client(_settings(provider="ollama", model="qwen2.5:7b"))
    assert isinstance(client, OllamaClient)
    assert client.model == "qwen2.5:7b"


def test_build_llm_client_defaults_to_scaleway():
    client = build_llm_client(_settings(provider="scaleway", model="llama-3.3-70b-instruct",
                                         scaleway_api_key="secret-key"))
    assert isinstance(client, ScalewayClient)
    assert client.model == "llama-3.3-70b-instruct"
    assert client.api_key == "secret-key"


# ── ScalewayClient routes through litellm's native "scaleway/" provider ──

def test_scaleway_client_uses_the_native_litellm_provider(monkeypatch):
    client = ScalewayClient(model="glm-5.3", api_key="k")
    assert client.litellm_model == "scaleway/glm-5.3"

    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return ModelResponse(choices=[Choices(finish_reason="stop", index=0, message=Message(content="hi"))])

    monkeypatch.setattr("litellm.completion", fake_completion)
    client.chat("sys", "q")
    assert captured["model"] == "scaleway/glm-5.3"
    assert captured["api_key"] == "k"
    # No api_base override — litellm's "scaleway/" provider already knows it.
    assert captured["api_base"] is None


# ── Reasoning is never shown in the answer ──

def _fake_completion_response(message: dict, finish_reason: str = "stop") -> ModelResponse:
    return ModelResponse(choices=[Choices(finish_reason=finish_reason, index=0, message=Message(**message))])


def _scaleway_reply(monkeypatch, message, finish_reason="stop"):
    response = _fake_completion_response(message, finish_reason)
    monkeypatch.setattr("litellm.completion", lambda **kw: response)
    return ScalewayClient(model="glm-5.3", api_key="key")


def test_strip_reasoning_removes_think_blocks():
    from cogmaps.rag.llm_clients import strip_reasoning

    assert strip_reasoning("<think>let me see</think>\n\nThe answer [Chunk 1].") == "The answer [Chunk 1]."
    assert strip_reasoning("<think>cut off mid-thought") == ""
    assert strip_reasoning("Plain answer.") == "Plain answer."


def test_scaleway_client_hides_reasoning_content(monkeypatch):
    client = _scaleway_reply(monkeypatch, {"content": "The answer [Chunk 1].", "reasoning_content": "Step 1..."})
    assert client.chat("sys", "q") == "The answer [Chunk 1]."


def test_scaleway_client_explains_reasoning_that_ate_the_budget(monkeypatch):
    client = _scaleway_reply(monkeypatch, {"content": "", "reasoning_content": "Step 1..."}, finish_reason="length")
    with pytest.raises(RuntimeError, match="token budget"):
        client.chat("sys", "q")


def test_ollama_client_strips_inline_think_block(monkeypatch):
    response = _fake_completion_response({"content": "<think>hmm</think>The answer."})
    monkeypatch.setattr("litellm.completion", lambda **kw: response)
    assert OllamaClient(model="qwen3:8b", host="http://localhost:11434").chat("sys", "q") == "The answer."


# ── MistralClient & provider routing ──

def test_build_llm_client_selects_mistral():
    client = build_llm_client(_settings(provider="mistral", model="mistral-large-4",
                                        mistral_api_key="mistral-secret"))
    assert isinstance(client, MistralClient)
    assert client.model == "mistral-large-4"
    assert client.litellm_model == "mistral/mistral-large-4"
    assert client.api_key == "mistral-secret"


def test_mistral_client_routes_through_litellm_and_normalizes_base_url(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_BASE_URL", "https://api.mistral.ai/v1/chat/completions")
    client = MistralClient(model="mistral-large-4", api_key="m-key")
    assert client.api_base == "https://api.mistral.ai/v1"

    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return _fake_completion_response({"content": "hello from mistral"})

    monkeypatch.setattr("litellm.completion", fake_completion)
    assert client.chat("sys", "q") == "hello from mistral"
    assert captured["model"] == "mistral/mistral-large-4"
    assert captured["api_key"] == "m-key"
    assert captured["api_base"] == "https://api.mistral.ai/v1"
    assert captured["temperature"] == 0.1


def test_provider_completion_kwargs_routes_scaleway_and_mistral(monkeypatch):
    from cogmaps.config import provider_completion_kwargs

    monkeypatch.delenv("MISTRAL_API_BASE_URL", raising=False)
    assert provider_completion_kwargs("glm-5.3", "scw-k") == {
        "model": "scaleway/glm-5.3",
        "api_key": "scw-k",
    }
    assert provider_completion_kwargs("mistral/mistral-large-4", "m-k") == {
        "model": "mistral/mistral-large-4",
        "api_key": "m-k",
        "top_p": 1.0,
    }
    monkeypatch.setenv("MISTRAL_API_BASE_URL", "https://custom.mistral.example/v1/chat/completions")
    assert provider_completion_kwargs("mistral/mistral-large-4", "m-k") == {
        "model": "mistral/mistral-large-4",
        "api_key": "m-k",
        "top_p": 1.0,
        "api_base": "https://custom.mistral.example/v1",
    }


def test_normalize_api_base():
    from cogmaps.config import normalize_api_base

    assert normalize_api_base(" https://x/v1/chat/completions/ ") == "https://x/v1"
    assert normalize_api_base("https://x/v1") == "https://x/v1"
    assert normalize_api_base("") is None
    assert normalize_api_base(None) is None


# ── Streamed answers ──

def _streamed(monkeypatch, chunks) -> list[dict]:
    sent: list[dict] = []

    def fake_completion(**kwargs):
        sent.append(kwargs)
        return iter(chunks)

    monkeypatch.setattr("litellm.completion", fake_completion)
    return sent


def test_scaleway_client_streams_the_answer_and_its_impacts(monkeypatch):
    sent = _streamed(monkeypatch, stream_chunks("The answer ", "[Chunk 1]."))
    recorded = []
    pieces = list(ScalewayClient(model="glm-5.3", api_key="key").chat_stream("sys", "q", record=recorded.append))
    assert "".join(pieces) == "The answer [Chunk 1]."
    assert sent[0]["model"] == "scaleway/glm-5.3" and sent[0]["stream"] is True
    assert sent[0]["stream_options"] == {"include_usage": True}
    assert [(c.model, c.input_tokens) for c in recorded] == [("scaleway/glm-5.3", 900)]


def test_ollama_streams_without_asking_for_the_usage(monkeypatch):
    sent = _streamed(monkeypatch, stream_chunks("<think>hmm", "</think>\n\nThe ", "answer.", model="ollama_chat/qwen3:8b"))
    client = OllamaClient(model="qwen3:8b", host="http://localhost:11434")
    assert "".join(client.chat_stream("sys", "q")) == "The answer."
    assert "stream_options" not in sent[0] and sent[0]["api_base"] == "http://localhost:11434"


@pytest.mark.parametrize("pieces, shown", [
    (["<think>a", "b</think>", " The answer."], "The answer."),
    (["<", "thi", "nk>x</th", "ink>\n", "Answer"], "Answer"),
    (["  <think>one</think><think>two</think>", "Answer <think> kept"], "Answer <think> kept"),
    (["<b>Bold</b> answer"], "<b>Bold</b> answer"),
    (["<", "th"], "<th"),  # never became a tag
    (["<think>cut off mid-thought"], ""),
])
def test_reasoning_blocks_are_dropped_however_the_answer_is_split(pieces, shown):
    from cogmaps.rag.llm_clients import _ReasoningFilter

    reasoning = _ReasoningFilter()
    assert "".join(reasoning.feed(p) for p in pieces) + reasoning.flush() == shown


def test_streamed_reasoning_that_ate_the_budget_is_explained(monkeypatch):
    _streamed(monkeypatch, stream_chunks(reasoning="Step 1...", finish_reason="length"))
    with pytest.raises(RuntimeError, match="token budget"):
        list(ScalewayClient(model="glm-5.3", api_key="key").chat_stream("sys", "q"))


def test_an_empty_streamed_answer_is_an_error(monkeypatch):
    _streamed(monkeypatch, stream_chunks("  "))
    with pytest.raises(RuntimeError, match="empty answer"):
        list(ScalewayClient(model="glm-5.3", api_key="key").chat_stream("sys", "q"))


def test_streamed_request_errors_are_readable(monkeypatch):
    import litellm

    def refused(**kwargs):
        raise litellm.AuthenticationError("bad key", "scaleway", "glm-5.3")

    monkeypatch.setattr("litellm.completion", refused)
    with pytest.raises(RuntimeError, match="Scaleway API 401"):
        list(ScalewayClient(model="glm-5.3", api_key="key").chat_stream("sys", "q"))
