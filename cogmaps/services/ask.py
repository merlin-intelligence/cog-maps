"""Asking a collection a question: retrieving the context, then generating the answer.

Framework-independent. The two steps are separate so that a front end can show the
references while the language model writes the answer.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

from cogmaps.qdrant.store import QdrantStore
from cogmaps.services.resources import get_embedder, load_nlp
from cogmaps.services.settings import UserSettings, llm_settings_for, provider_label, provider_ready

if TYPE_CHECKING:
    from cogmaps.core.llm_impacts import LLMCallImpact

# The RAG pipeline (torch, spaCy, litellm…) is imported on first use, not with the
# web API: importing it takes minutes on a cold disk.

logger = logging.getLogger(__name__)

MAX_CHUNKS_PER_METHOD = 20


class AskError(Exception):
    """Asking failed or can't be done; the message is safe to show to the user.

    ``reason`` is ``llm_unavailable`` (no usable model), ``retrieval_failed`` or ``llm_failed``.
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def retrieve(
    settings: UserSettings, collection: str, prompt: str, num_similar: int, num_graph: int,
) -> list[dict]:
    """The chunks of ``collection`` to answer ``prompt`` from (see :func:`retrieve_context`)."""
    from cogmaps.rag.pipeline import retrieve_context

    try:
        return retrieve_context(
            QdrantStore(settings.qdrant_host, settings.qdrant_port),
            get_embedder(settings.device),
            load_nlp(),
            collection,
            prompt,
            num_similar,
            num_graph,
        )
    except Exception as e:
        logger.exception("Retrieval failed for collection %r", collection)
        raise AskError("retrieval_failed", f"Searching the collection failed: {e}") from e


def check_llm_ready(settings: UserSettings) -> None:
    """Raise :class:`AskError` unless the user's language model can answer."""
    if provider_ready(settings.llm_provider) and settings.llm_model:
        return
    if settings.llm_provider == "ollama":
        message = ("Ollama is offline or has no model. Start it (ollama serve), pull a model "
                   "(ollama pull qwen2.5:7b), then pick it in Settings.")
    else:
        message = (f"No {provider_label(settings.llm_provider)} API key is configured. "
                   "Pick another provider in Settings, or ask an administrator.")
    raise AskError("llm_unavailable", message)


def stream_answer(
    settings: UserSettings, prompt: str, retrieved: list[dict], record: Callable[[LLMCallImpact], None],
) -> Iterator[str]:
    """The language model's answer to ``prompt`` from ``retrieved``, in pieces as it is written.

    A missing model raises at once; a failure while answering raises :class:`AskError`
    from the iteration, possibly after some pieces. The request goes to ``record``,
    also when it fails or is cut short: its impact happened all the same.
    """
    from cogmaps.rag.llm_clients import build_llm_client
    from cogmaps.rag.pipeline import stream_answer as pipeline_stream_answer

    check_llm_ready(settings)
    client = build_llm_client(llm_settings_for(settings))
    return _as_ask_errors(pipeline_stream_answer(client, prompt, retrieved, record))


def _as_ask_errors(pieces: Iterator[str]) -> Iterator[str]:
    try:
        yield from pieces
    except Exception as e:
        logger.exception("Answer generation failed")
        raise AskError("llm_failed", f"The language model could not answer: {e}") from e
