"""Asking an ontology questions: the search agent, one conversation per session and ontology.

The agent (:mod:`cogmaps.ontology.search_agent`) runs in a worker thread, so
that a closed connection doesn't lose the answer: the worker stores each turn
in the conversation, with what the page shows under it (the part of the
ontology the agent used, the chunks it read, its trace). Its progress messages
are relayed to whoever follows it, as they come.
"""
from __future__ import annotations

import asyncio
import logging
import queue
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from cogmaps.config import ONTOLOGY_TOOLCALL_MODELS, api_key_for_model, model_provider, oxigraph_url
from cogmaps.services.ontologies import OntologyRef

if TYPE_CHECKING:
    from cogmaps.core.llm_impacts import LLMCallImpact
    from cogmaps.ontology.graph import OntologyGraph
    from cogmaps.ontology.search_agent import SearchConversation, SearchTurn
    from cogmaps.services.settings import UserSettings

logger = logging.getLogger(__name__)

# Conversations kept per session: the latest ones (one per ontology asked).
MAX_CONVERSATIONS = 5


class SearchError(Exception):
    """``reason``: busy (a question is being answered), llm_unavailable (no API key for the model)."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass
class TurnView:
    """One question, its answer, and what the page shows under it."""

    question: str
    answer: str
    model: str
    # The ontology's classes, individuals and properties the agent used.
    focus: list[str] = field(default_factory=list)
    # The focus and its direct neighbours; the focus alone. None: nothing used, or graph_error.
    graph: OntologyGraph | None = None
    focus_graph: OntologyGraph | None = None
    graph_error: str | None = None
    # {id, filename, chunk_number, text, cited}: the chunks cited in the answer first.
    chunks: list[dict[str, Any]] = field(default_factory=list)
    # {query, ok, result}
    sparql_queries: list[dict[str, Any]] = field(default_factory=list)
    # {call, ok}: "name(arg='value', …)".
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Conversation:
    """A session's conversation with one ontology."""

    ontology: OntologyRef
    agent: SearchConversation | None = None
    turns: list[TurnView] = field(default_factory=list)
    running: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass(frozen=True)
class AgentModel:
    """The session's model (picked in the header), as the agent would use it."""

    # As the header shows it, e.g. "mistral-large-4".
    label: str
    # Its tool-calling id (e.g. "mistral/mistral-large-4"); None if it can't call tools.
    id: str | None
    # Its API key is set.
    ready: bool

    def problem(self) -> SearchError | None:
        """Why the agent can't use it, if it can't."""
        if self.id is None:
            return SearchError(
                "model_unsupported",
                f"{self.label or 'This model'} can't call tools, which the agent needs: "
                "pick another model in the header.")
        if not self.ready:
            provider = "Mistral" if model_provider(self.id) == "mistral" else "Scaleway"
            return SearchError("llm_unavailable", f"No {provider} API key is configured: "
                                                  "pick another model in the header, or ask an administrator.")
        return None


def agent_model(settings: UserSettings) -> AgentModel:
    """The session's model, if the agent can use it (a tool-calling Scaleway or Mistral model)."""
    if settings.llm_provider == "mistral":
        model = f"mistral/{settings.llm_model}"
    elif settings.llm_provider == "scaleway":
        model = settings.llm_model
    else:  # Ollama: no tool calling through this agent
        model = ""
    if model not in ONTOLOGY_TOOLCALL_MODELS:
        return AgentModel(settings.llm_model, None, False)
    return AgentModel(settings.llm_model, model, bool(api_key_for_model(model)))


def conversation(data: dict[str, Any], ontology: OntologyRef) -> Conversation:
    """The conversation with ``ontology`` kept in a session's ``data``, new if there is none."""
    conversations: dict[tuple[str, str], Conversation] = data.setdefault("ontology_search", {})
    key = (ontology.collection, ontology.id)
    found = conversations.get(key)
    if found is None:
        found = conversations[key] = Conversation(ontology)
        # The oldest go first, unless they're answering.
        for old in [k for k, c in conversations.items() if k != key and not c.running]:
            if len(conversations) <= MAX_CONVERSATIONS:
                break
            del conversations[old]
    return found


def reset(conv: Conversation) -> None:
    """Forget the conversation's questions and answers."""
    with conv.lock:
        if conv.running:
            raise SearchError("busy", "A question is being answered: wait for its answer first.")
        conv.agent = None
        conv.turns = []


def ask(
    conv: Conversation,
    question: str,
    *,
    settings: UserSettings,
    record: Callable[[LLMCallImpact], None],
) -> Iterator[tuple[str, Any]]:
    """Answer ``question`` in the conversation; yields ``("log", message)`` as the agent works,
    then ``("turn", TurnView)`` or ``("error", message)``. The model is the session's.

    The checks are made, and the agent started, by this call: :class:`SearchError` then.
    """
    chosen = agent_model(settings)
    if (problem := chosen.problem()) is not None:
        raise problem
    assert chosen.id is not None
    model, key = chosen.id, api_key_for_model(chosen.id)
    with conv.lock:
        if conv.running:
            raise SearchError("busy", "A question is already being answered in this conversation.")
        conv.running = True

    events: queue.Queue[tuple[str, Any] | None] = queue.Queue()
    worker = threading.Thread(
        target=_answer, args=(conv, question, model, key, settings, record, events),
        name="ontology-search", daemon=True,
    )
    worker.start()
    return _relay(events)


def _relay(events: queue.Queue[tuple[str, Any] | None]) -> Iterator[tuple[str, Any]]:
    while (event := events.get()) is not None:
        yield event


def _answer(
    conv: Conversation,
    question: str,
    model: str,
    key: str,
    settings: UserSettings,
    record: Callable[[LLMCallImpact], None],
    events: queue.Queue[tuple[str, Any] | None],
) -> None:
    # Heavy imports (litellm, the MCP client, rdflib): only once a question is asked.
    from cogmaps.core.llm_impacts import record_llm_impacts
    from cogmaps.ontology.search_agent import SearchConversation, ask_collection

    try:
        if conv.agent is None:
            conv.agent = SearchConversation(conv.ontology.id)
        qdrant_url = f"http://{settings.qdrant_host}:{settings.qdrant_port}"
        with record_llm_impacts(record):
            turn = asyncio.run(ask_collection(
                conv.agent, question, qdrant_url=qdrant_url, collection=conv.ontology.collection,
                model=model, api_key=key, log=lambda message: events.put(("log", message)),
            ))
        events.put(("log", "Drawing the part of the ontology the answer used…"))
        view = turn_view(turn, conv.ontology, model, settings)
        conv.turns.append(view)
        events.put(("turn", view))
    except Exception as e:  # noqa: BLE001 — reported to the page
        logger.exception("Ontology search failed")
        events.put(("error", f"The search failed: {e}"))
    finally:
        with conv.lock:
            conv.running = False
        events.put(None)


def turn_view(turn: SearchTurn, ontology: OntologyRef, model: str, settings: UserSettings) -> TurnView:
    """Everything shown under an answer, computed once when it arrives."""
    from cogmaps.ontology.graph import extract_subgraph, ontology_graph
    from cogmaps.ontology.oxigraph_client import export_graph_ttl

    trace = turn.trace
    view = TurnView(
        question=turn.question, answer=turn.answer, model=model,
        sparql_queries=[{"query": q["query"], "ok": q["ok"], "result": q["result"]} for q in trace.sparql_queries],
        tool_calls=[
            {"call": f"{c.name}({', '.join(f'{k}={v!r}' for k, v in c.args.items())})", "ok": c.ok}
            for c in trace.tool_calls
        ],
    )
    try:
        ttl = export_graph_ttl(oxigraph_url(), ontology.graph)
        uris = list(trace.touched_uris)
        sub_ttl, focus = extract_subgraph(ttl, uris)
        if focus:
            focus_ttl, _ = extract_subgraph(ttl, uris, neighbors=False)
            view.focus = sorted(focus)
            view.graph = ontology_graph(sub_ttl, highlight=focus)
            view.focus_graph = ontology_graph(focus_ttl, highlight=focus)
    except Exception as e:  # noqa: BLE001 — the answer stands without its graph
        logger.exception("Could not build the answer's subgraph")
        view.graph_error = str(e)
    view.chunks = _chunks(turn, ontology.collection, settings)
    return view


def _chunks(turn: SearchTurn, collection: str, settings: UserSettings) -> list[dict[str, Any]]:
    """The chunks cited in the answer first (fetched if the agent didn't read them), then the others read."""
    read = {
        cid: {"id": cid, "filename": c.get("doc_id", ""), "chunk_number": c.get("chunk_index", 0),
              "text": c.get("text", "")}
        for cid, c in turn.trace.chunks_read.items()
    }
    cited = turn.cited_chunk_ids
    missing = [cid for cid in cited if cid not in read]
    fetched: dict[str, dict[str, Any]] = {}
    if missing:
        from cogmaps.qdrant.store import QdrantStore

        try:
            store = QdrantStore(settings.qdrant_host, settings.qdrant_port)
            for point in store.client.retrieve(collection, ids=missing, with_payload=True, with_vectors=False):
                payload = point.payload or {}
                fetched[str(point.id)] = {
                    "id": str(point.id), "filename": payload.get("filename", ""),
                    "chunk_number": payload.get("chunk_number", 0), "text": payload.get("text", ""),
                }
        except Exception:  # noqa: BLE001 — a cited id the model mistyped, or Qdrant hiccup
            logger.warning("Could not fetch cited chunks %s", missing, exc_info=True)
    found = {**fetched, **read}
    return (
        [{**found[cid], "cited": True} for cid in cited if cid in found]
        + [{**c, "cited": False} for cid, c in read.items() if cid not in cited]
    )
