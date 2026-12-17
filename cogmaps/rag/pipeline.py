"""Hybrid RAG answer-generation pipeline: similarity + graph retrieval, then an LLM call."""
from __future__ import annotations

import tempfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from cogmaps.config import MAX_CONTEXT_CHARS
from cogmaps.graph.explorer import GraphExplorer
from cogmaps.qdrant.store import QdrantStore

if TYPE_CHECKING:
    from cogmaps.core.embeddings import EmbeddingModel


@dataclass
class AnswerResult:
    """Result of :func:`answer_question`: the LLM answer plus the chunks used as context."""
    answer: str
    retrieved: list[dict] = field(default_factory=list)


def retrieve_context(
    store: QdrantStore,
    embedder: EmbeddingModel,
    nlp,
    collection: str,
    prompt: str,
    num_similar: int,
    num_graph: int,
) -> list[dict]:
    """The chunks to answer ``prompt`` from: similarity search, then graph exploration.

    Blends plain cosine-similarity retrieval with up to ``num_graph`` new chunks from
    the Graph Explorer's consensus ranking (spectral attention / semantic bridges /
    supported diversity). Each chunk is a dict with ``text``, ``filename``,
    ``chunk_number``, ``source_type``, ``methods`` and ``score`` (``None`` for graph chunks).
    """
    # 1. Similarity retrieval
    query_vec = embedder.encode_query(prompt).tolist()
    sim_chunks = store.similarity_search(collection, query_vec, limit=num_similar)
    for c in sim_chunks:
        c["source_type"] = "Similarity Search"
    retrieved = list(sim_chunks)

    # 2. Graph retrieval (spectral_attention/semantic_bridge/supported_diversity)
    # — only ranked_chunks is used below, so skip pyvis HTML/Excel rendering
    # (render_artifacts=False) that the Graph Explorer page needs but a chat answer doesn't.
    with tempfile.TemporaryDirectory() as tmp_dir:
        explorer = GraphExplorer(nlp, store=store, embedder=embedder)
        artifacts = explorer.explore(collection, prompt, output_dir=tmp_dir, render_artifacts=False)

        added = 0
        for ch in artifacts.ranked_chunks:
            # A chunk already retrieved by similarity only gains its graph
            # methods: it doesn't count towards num_graph, which is the number
            # of *new* chunks the graph contributes (relabelling still happens
            # with num_graph=0).
            existing = next((c for c in retrieved if c["text"] == ch["text"]), None)
            if existing is not None:
                existing_methods = list(existing.get("methods") or [])
                for m in ch.get("methods", []):
                    if m not in existing_methods:
                        existing_methods.append(m)
                existing["methods"] = existing_methods
                methods_str = ", ".join(existing_methods)
                existing["source_type"] = (
                    f"Similarity Search + Graph ({methods_str})"
                    if methods_str
                    else "Similarity Search + Graph"
                )
            elif added < num_graph:
                methods_str = ", ".join(ch.get("methods", []))
                retrieved.append({
                    "text": ch["text"],
                    "filename": ch["filename"],
                    "chunk_number": ch["chunk_id"],
                    "methods": ch.get("methods", []),
                    "source_type": f"Graph ({methods_str})" if methods_str else "Graph",
                    "score": None,
                })
                added += 1
    return retrieved


def build_context(retrieved: list[dict]) -> tuple[str, int]:
    """The LLM context from the ``retrieved`` chunks, numbered from 1, and how many of them fit.

    Capped at ``MAX_CONTEXT_CHARS``: the chunks past the cap are left out, and the
    context says so.
    """
    context = ""
    for i, c in enumerate(retrieved):
        piece = f"--- Chunk {i + 1} ({c['source_type']}) ---\n{c['text']}\n\n"
        if len(context) + len(piece) > MAX_CONTEXT_CHARS:
            context += "[... remaining retrieved chunks omitted to stay within the context limit ...]\n"
            return context, i
        context += piece
    return context, len(retrieved)


ANSWER_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the question based on the provided context. "
    "Explicitly cite the chunk number (e.g. [Chunk 1]) for every piece of information you use. "
    "Reply with the final answer only: do not describe your reasoning, your analysis of the "
    "chunks or the steps you followed."
)


def _answer_request(prompt: str, retrieved: list[dict]) -> str:
    """The user turn: the capped context, so a generous retrieval can't silently blow past the
    model's window, then the question."""
    context, _ = build_context(retrieved)
    return f"Context:\n{context}\n\nQuestion: {prompt}"


def generate_answer(llm_client, prompt: str, retrieved: list[dict]) -> str:
    """Ask ``llm_client`` to answer ``prompt`` from the ``retrieved`` chunks, citing them by number.

    ``llm_client`` exposes ``chat(system_prompt, user_content)`` (see :mod:`cogmaps.rag.llm_clients`).
    """
    return llm_client.chat(system_prompt=ANSWER_SYSTEM_PROMPT, user_content=_answer_request(prompt, retrieved))


def stream_answer(llm_client, prompt: str, retrieved: list[dict], record=None) -> Iterator[str]:
    """:func:`generate_answer`, in pieces as the model writes it (``llm_client.chat_stream``).

    ``record`` receives the request's impacts once it ends.
    """
    return llm_client.chat_stream(
        system_prompt=ANSWER_SYSTEM_PROMPT, user_content=_answer_request(prompt, retrieved), record=record,
    )


def answer_question(
    store: QdrantStore,
    embedder: EmbeddingModel,
    nlp,
    llm_client,
    collection: str,
    prompt: str,
    num_similar: int,
    num_graph: int,
) -> AnswerResult:
    """Retrieve context (:func:`retrieve_context`) and generate an answer (:func:`generate_answer`)."""
    retrieved = retrieve_context(store, embedder, nlp, collection, prompt, num_similar, num_graph)
    return AnswerResult(answer=generate_answer(llm_client, prompt, retrieved), retrieved=retrieved)
