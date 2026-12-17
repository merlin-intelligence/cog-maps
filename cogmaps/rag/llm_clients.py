"""LLM chat-completion clients for the RAG answer-generation pipeline (Scaleway, Ollama).

Every backend goes through litellm's native provider support — Scaleway via
``scaleway/<name>`` (it already knows Scaleway's base URL and auth header;
only ``api_key`` needs passing), Ollama via ``ollama_chat/<name>`` — instead of
a hand-rolled HTTP client per vendor. The OLAF tool-calling agent
(:mod:`cogmaps.ontology.agent`) uses the same ``scaleway/`` provider. Swapping
or adding a cloud provider is then a one-line change (model prefix, maybe
``api_key``) rather than a new client class.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from openai import APIConnectionError, APIError

from cogmaps.config import chat_max_tokens, mistral_api_base, mistral_api_key, normalize_api_base
from cogmaps.core.llm_impacts import (
    INTERACTIVE_RETRY,
    completion_with_retry,
    stream_completion_with_retry,
)

if TYPE_CHECKING:
    from cogmaps.core.llm_impacts import LLMCallImpact
    from cogmaps.services.settings import LLMSettings

logger = logging.getLogger(__name__)

# Some reasoning models (DeepSeek-R1, Qwen3… on Ollama or Scaleway) inline their
# chain of thought in the answer text instead of a separate field.
_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove inline ``<think>…</think>`` blocks (and a dangling unclosed one) from a model answer."""
    text = _THINK_BLOCK.sub("", text)
    if re.match(r"\s*<think>", text, re.IGNORECASE):
        return ""  # reasoning cut off before the answer even started
    return text.strip()


def _request_kwargs(
    *,
    model: str,
    api_base: str | None,
    api_key: str | None,
    system_prompt: str,
    user_content: str,
    timeout: int,
    max_tokens: int | None,
    temperature: float | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "model": model,
        "api_base": api_base,
        "api_key": api_key,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "timeout": timeout,
    }
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if temperature is not None:
        kwargs["temperature"] = temperature
    return kwargs


def _request_error(vendor: str, e: APIError) -> RuntimeError:
    """A readable error for a failed request (APIConnectionError is an APIError)."""
    if isinstance(e, APIConnectionError):
        logger.error("Cannot reach %s: %s", vendor, e)
        return RuntimeError(f"Cannot reach {vendor}: {e}")
    status = getattr(e, "status_code", "?")
    logger.error("%s API error %s: %s", vendor, status, e)
    return RuntimeError(f"{vendor} API {status}: {e}")


def _chat_completion(
    *,
    vendor: str,
    model: str,
    api_base: str | None,
    api_key: str | None,
    system_prompt: str,
    user_content: str,
    timeout: int,
    max_tokens: int | None = None,
    temperature: float | None = None,
) -> str:
    """Shared litellm.completion call + response handling for every provider.

    ``model`` is litellm's provider-prefixed form (e.g. ``"scaleway/<name>"``,
    ``"ollama_chat/<name>"``). Raises on transport/HTTP errors or empty content.
    """
    logger.info("%s chat: model=%s prompt=%r", vendor, model, user_content[:80])
    kwargs = _request_kwargs(model=model, api_base=api_base, api_key=api_key, system_prompt=system_prompt,
                             user_content=user_content, timeout=timeout, max_tokens=max_tokens,
                             temperature=temperature)
    try:
        response = completion_with_retry(retry=INTERACTIVE_RETRY, **kwargs)
    except APIError as e:
        raise _request_error(vendor, e) from e

    choice = response.choices[0]
    msg = choice.message
    # Reasoning models return their chain of thought separately
    # (reasoning_content / reasoning) — only the answer is shown to the user.
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        logger.debug("%s reasoning (not shown): %s", vendor, reasoning[:500])
    answer = strip_reasoning(msg.get("content") or "")

    if not answer:
        if reasoning and choice.finish_reason == "length":
            raise RuntimeError(
                f"{model} used its whole token budget reasoning and produced no answer — "
                "raise CHAT_MAX_TOKENS, or pick a non-reasoning model."
            )
        logger.error("%s empty content in response: %s", vendor, response)
        raise RuntimeError(f"Empty content in response: {response}")
    logger.debug("%s chat done: answer_len=%d", vendor, len(answer))
    return answer


class _ReasoningFilter:
    """Drops leading ``<think>…</think>`` blocks from an answer that arrives in pieces.

    The streamed counterpart of :func:`strip_reasoning`, for the blocks reasoning
    models put before their answer; the answer's own leading whitespace goes too.
    """

    _OPEN = "<think>"

    def __init__(self) -> None:
        self._pending = ""
        self._thinking = False
        self._answering = False

    def feed(self, text: str) -> str:
        """The part of ``text`` that can be shown now."""
        if self._answering:
            return text
        self._pending += text
        while True:
            if self._thinking:
                end = re.search(r"</think>", self._pending, re.IGNORECASE)
                if end is None:
                    return ""
                self._pending = self._pending[end.end():]
                self._thinking = False
            head = self._pending.lstrip()
            if not head or self._OPEN.startswith(head.lower()):
                return ""  # may still turn into a <think> tag
            if head.lower().startswith(self._OPEN):
                self._pending = head[len(self._OPEN):]
                self._thinking = True
                continue
            self._answering = True
            self._pending = ""
            return head

    def flush(self) -> str:
        """What is left once the stream ends: nothing of an unclosed reasoning block."""
        return "" if self._thinking else self._pending.lstrip()


def _chat_stream(
    *,
    vendor: str,
    model: str,
    api_base: str | None,
    api_key: str | None,
    system_prompt: str,
    user_content: str,
    timeout: int,
    max_tokens: int | None = None,
    temperature: float | None = None,
    record: Callable[[LLMCallImpact], None] | None = None,
) -> Iterator[str]:
    """:func:`_chat_completion`, yielding the answer as it is written.

    Raises like it, also after some text was yielded (the connection may drop).
    ``record`` receives the request's impacts once it ends.
    """
    logger.info("%s chat (streamed): model=%s prompt=%r", vendor, model, user_content[:80])
    kwargs = _request_kwargs(model=model, api_base=api_base, api_key=api_key, system_prompt=system_prompt,
                             user_content=user_content, timeout=timeout, max_tokens=max_tokens,
                             temperature=temperature)
    if not model.startswith("ollama"):
        # The usage in the last chunk; Ollama's are counted by litellm instead.
        kwargs["stream_options"] = {"include_usage": True}

    reasoning = _ReasoningFilter()
    answered = thought = False
    finish_reason = None
    try:
        for chunk in stream_completion_with_retry(retry=INTERACTIVE_RETRY, record=record, **kwargs):
            if not chunk.choices:
                continue  # the usage-only last chunk
            choice = chunk.choices[0]
            delta = choice.delta
            thought = thought or bool(getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None))
            finish_reason = choice.finish_reason or finish_reason
            text = reasoning.feed(delta.content or "")
            if text:
                answered = True
                yield text
    except APIError as e:
        raise _request_error(vendor, e) from e
    text = reasoning.flush()
    if text:
        answered = True
        yield text
    if not answered:
        if (thought or reasoning._thinking) and finish_reason == "length":
            raise RuntimeError(
                f"{model} used its whole token budget reasoning and produced no answer — "
                "raise CHAT_MAX_TOKENS, or pick a non-reasoning model."
            )
        raise RuntimeError(f"{model} returned an empty answer.")


class _LiteLLMClient:
    """What every client shares: one system + user turn, whole or streamed."""

    vendor: str
    litellm_model: str
    api_base: str | None = None
    api_key: str | None = None
    timeout: int = 120
    max_tokens: int | None = None
    temperature: float | None = None

    def _request(self, system_prompt: str, user_content: str) -> dict[str, Any]:
        return {
            "vendor": self.vendor, "model": self.litellm_model, "api_base": self.api_base,
            "api_key": self.api_key, "system_prompt": system_prompt, "user_content": user_content,
            "timeout": self.timeout, "max_tokens": self.max_tokens, "temperature": self.temperature,
        }

    def chat(self, system_prompt: str, user_content: str) -> str:
        """Single-turn chat completion. Raises on transport/HTTP errors or empty content."""
        return _chat_completion(**self._request(system_prompt, user_content))

    def chat_stream(
        self, system_prompt: str, user_content: str, record: Callable[[LLMCallImpact], None] | None = None,
    ) -> Iterator[str]:
        """:meth:`chat`'s answer, in pieces as the model writes it; impacts go to ``record``."""
        return _chat_stream(**self._request(system_prompt, user_content), record=record)


class ScalewayClient(_LiteLLMClient):
    """Client for Scaleway Generative APIs, via litellm's native ``scaleway/`` provider.

    litellm already knows Scaleway's base URL and auth header for this
    provider, so only the model id and API key are passed.
    """

    def __init__(self, model: str, api_key: str):
        self.model = model
        self.api_key = api_key
        self.litellm_model = f"scaleway/{model}"
        self.vendor = "Scaleway"
        self.max_tokens = chat_max_tokens()
        self.temperature = 0.7
        logger.debug("ScalewayClient: model=%s", self.model)


class MistralClient(_LiteLLMClient):
    """Client for the Mistral AI API (``https://api.mistral.ai/v1/chat/completions``).

    Routes through litellm's native ``mistral/`` provider (respecting an optional
    ``MISTRAL_API_BASE_URL`` override), so retries, Langfuse tracing and impact
    tracking work identically to :class:`ScalewayClient`.
    """

    def __init__(self, model: str = "mistral-large-4", api_key: str = "", api_base: str | None = None):
        self.model = model.removeprefix("mistral/")
        self.api_key = api_key or mistral_api_key()
        self.api_base = normalize_api_base(api_base) if api_base is not None else mistral_api_base()
        self.litellm_model = f"mistral/{self.model}"
        self.vendor = "Mistral"
        self.max_tokens = chat_max_tokens()
        self.temperature = 0.1
        logger.debug("MistralClient: model=%s api_base=%s", self.model, self.api_base)


class OllamaClient(_LiteLLMClient):
    """Client for a local Ollama server, via litellm's ``ollama_chat`` provider.

    Exposes the same ``chat(system_prompt, user_content)`` interface as
    :class:`ScalewayClient`, so the Chat page stays provider-agnostic. No API key
    is required — generation happens entirely on the local machine. Unlike
    :class:`ScalewayClient`, no ``max_tokens``/``temperature`` are forced, so
    Ollama keeps using each model's own defaults.
    """

    def __init__(self, model: str, host: str):
        self.model = model
        self.host = host.rstrip("/")
        self.litellm_model = f"ollama_chat/{model}"
        self.vendor = "Ollama"
        self.api_base = self.host
        self.timeout = 600
        logger.debug("OllamaClient: host=%s model=%s", self.host, self.model)


def build_llm_client(settings: LLMSettings):
    """Construct the chat client for the user's selected provider and model."""
    logger.info("Building LLM client: provider=%s model=%s", settings.provider, settings.model)
    if settings.provider == "ollama":
        return OllamaClient(model=settings.model, host=settings.ollama_host)
    if settings.provider == "mistral":
        return MistralClient(model=settings.model, api_key=settings.mistral_api_key)
    return ScalewayClient(model=settings.model, api_key=settings.scaleway_api_key)
