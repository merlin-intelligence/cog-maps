"""Tests of cogmaps.services.ask and of the references the Ask API builds from retrieved chunks."""
from __future__ import annotations

import pytest

from cogmaps.api.routers.ask import _references
from cogmaps.rag import pipeline
from cogmaps.services import ask
from cogmaps.services.settings import UserSettings
from tests.unit.llm_streams import stream_chunks


def _settings(**changes) -> UserSettings:
    base = {"llm_provider": "scaleway", "llm_model": "glm-5.3", "device": "cpu",
            "qdrant_host": "localhost", "qdrant_port": 6333}
    return UserSettings(**{**base, **changes})


def _chunk(text, source="Similarity Search", **extra):
    return {"text": text, "filename": "a.pdf", "chunk_number": 1, "source_type": source, "score": 0.5, **extra}


def test_references_say_how_each_chunk_was_found_and_whether_it_fit(monkeypatch):
    monkeypatch.setattr(pipeline, "MAX_CONTEXT_CHARS", 120)
    retrieved = [
        _chunk("x" * 40),
        _chunk("y" * 40, "Similarity Search + Graph (semantic_bridge)", methods=["semantic_bridge"]),
        _chunk("z" * 40, "Graph (supported_diversity)", methods=["supported_diversity"], score=None),
    ]
    refs = _references(retrieved)
    assert [r.found_by for r in refs] == [["similarity"], ["similarity", "graph"], ["graph"]]
    assert [r.methods for r in refs] == [[], ["semantic_bridge"], ["supported_diversity"]]
    # Each piece is ~80 characters with its header: only the first fits in 120.
    assert [r.in_context for r in refs] == [True, False, False]
    assert [r.number for r in refs] == [1, 2, 3]


def test_build_context_numbers_chunks_and_counts_those_that_fit(monkeypatch):
    context, fit = pipeline.build_context([_chunk("alpha"), _chunk("beta")])
    assert fit == 2
    assert "--- Chunk 1 (Similarity Search) ---\nalpha" in context and "--- Chunk 2" in context
    monkeypatch.setattr(pipeline, "MAX_CONTEXT_CHARS", 10)
    context, fit = pipeline.build_context([_chunk("alpha")])
    assert fit == 0 and "omitted" in context


@pytest.mark.parametrize(("settings", "expected"), [
    (_settings(llm_provider="ollama", llm_model=""), "Ollama is offline"),
    (_settings(llm_provider="mistral", llm_model="mistral-large-4"), "No Mistral API key"),
])
def test_check_llm_ready_explains_what_is_missing(monkeypatch, settings, expected):
    monkeypatch.setattr(ask, "provider_ready", lambda provider: False)
    with pytest.raises(ask.AskError) as e:
        ask.check_llm_ready(settings)
    assert e.value.reason == "llm_unavailable" and expected in str(e.value)


def _stream_from(monkeypatch, *outcomes):
    """litellm.completion streaming ``outcomes`` in turn: chunks, or an error raised at that point."""
    def fake_completion(**kwargs):
        for item in outcomes:
            if isinstance(item, Exception):
                raise item
            yield item

    monkeypatch.setattr("litellm.completion", fake_completion)


def test_stream_answer_writes_the_answer_and_records_the_request(monkeypatch):
    monkeypatch.setenv("SCALEWAY_API_KEY", "sk")
    _stream_from(monkeypatch, *stream_chunks("Because ", "[Chunk 1]."))
    recorded = []
    assert "".join(ask.stream_answer(_settings(), "Why?", [_chunk("alpha")], recorded.append)) == "Because [Chunk 1]."
    assert [c.model for c in recorded] == ["scaleway/glm-5.3"]


def test_stream_answer_records_the_request_even_when_it_fails(monkeypatch):
    monkeypatch.setenv("SCALEWAY_API_KEY", "sk")
    chunks = stream_chunks("Because ")
    _stream_from(monkeypatch, chunks[0], RuntimeError("connection dropped"))
    recorded = []
    pieces = ask.stream_answer(_settings(), "Why?", [_chunk("alpha")], recorded.append)
    assert next(pieces) == "Because "
    with pytest.raises(ask.AskError) as e:
        next(pieces)
    assert e.value.reason == "llm_failed" and "connection dropped" in str(e.value)
    assert [c.model for c in recorded] == ["scaleway/glm-5.3"]


def test_stream_answer_refuses_at_once_without_a_model(monkeypatch):
    monkeypatch.delenv("SCALEWAY_API_KEY", raising=False)
    monkeypatch.setattr(ask, "provider_ready", lambda provider: False)
    with pytest.raises(ask.AskError) as e:
        ask.stream_answer(_settings(), "Why?", [_chunk("alpha")], [].append)  # not even read
    assert e.value.reason == "llm_unavailable"
