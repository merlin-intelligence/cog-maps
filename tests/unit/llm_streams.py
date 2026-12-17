"""Streamed LLM answers for tests, built from litellm's own chunk types (no request, no mock call)."""
from __future__ import annotations

from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices, Usage


def stream_chunks(
    *pieces: str, model: str = "scaleway/glm-5.3", prompt_tokens: int = 900, finish_reason: str = "stop",
    reasoning: str | None = None,
) -> list[ModelResponseStream]:
    """The chunks of an answer written as ``pieces``, then its finish, then the usage-only chunk."""
    chunks = [
        ModelResponseStream(model=model, choices=[StreamingChoices(
            index=0, delta=Delta(content=piece, role="assistant" if i == 0 else None), finish_reason=None,
        )])
        for i, piece in enumerate(pieces)
    ]
    if reasoning:
        chunks.insert(0, ModelResponseStream(model=model, choices=[StreamingChoices(
            index=0, delta=Delta(content=None, reasoning_content=reasoning, role="assistant"), finish_reason=None,
        )]))
    chunks.append(ModelResponseStream(model=model, choices=[StreamingChoices(
        index=0, delta=Delta(content=None), finish_reason=finish_reason,
    )]))
    chunks.append(ModelResponseStream(model=model, choices=[], usage=Usage(
        prompt_tokens=prompt_tokens, completion_tokens=10 * len(pieces), total_tokens=prompt_tokens + 10 * len(pieces),
    )))
    return chunks
