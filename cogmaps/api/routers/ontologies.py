"""Exploring ontologies (the Explore ontology page): listing, Turtle, the explorer view, SPARQL,
and asking an ontology questions (the search agent, one conversation per session and ontology).

An ontology is reached through its collection: whoever can read the collection
can read its ontologies (404 otherwise). SPARQL queries only see the ontology
(see :mod:`cogmaps.services.ontologies`).
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated, Any, NoReturn

from fastapi import APIRouter, Depends, Path, Query
from fastapi.responses import Response
from fastapi.sse import EventSourceResponse

from cogmaps.api.deps import CurrentSession, session_settings
from cogmaps.api.errors import ApiError
from cogmaps.api.routers.ask import llm_calls
from cogmaps.api.routers.collections import _visible, find_collection, session_qdrant
from cogmaps.api.schemas import (
    ErrorDetail,
    ErrorResponse,
    OntologyConversation,
    OntologyQuestion,
    OntologySummary,
    OntologyTurn,
    SearchDone,
    SearchEvent,
    SearchFailed,
    SearchLog,
    SearchModel,
    SparqlRequest,
    SparqlResult,
)
from cogmaps.api.sessions import Session
from cogmaps.services import backend, ontology_search
from cogmaps.services import ontologies as ontology_service

router = APIRouter(tags=["ontologies"], responses={401: {"model": ErrorResponse}})

_ERRORS = {code: {"model": ErrorResponse} for code in (404, 502, 503)}
_ONTOLOGY_ERRORS = {"query_refused": 422, "query_failed": 422, "export_failed": 502}

CollectionId = Annotated[str, Path(min_length=1, max_length=255)]
OntologyId = Annotated[str, Path(min_length=1, max_length=255)]

# The explorer page runs its own scripts (vis-network from a CDN): served sandboxed, it
# has no access to the app's origin, cookies or API, even when opened on its own.
_EXPLORER_CSP = "sandbox allow-scripts allow-popups allow-downloads"


def _require_oxigraph() -> None:
    if not backend.oxigraph_reachable():
        raise ApiError(503, "oxigraph_unavailable", "Oxigraph, which stores the ontologies, is unreachable.")


def _ontology(session: Session, collection: str, ontology_id: str) -> ontology_service.OntologyRef:
    """The ontology, once the caller is known to see its collection (404 otherwise)."""
    find_collection(session, session_qdrant(session), collection)
    _require_oxigraph()
    ontology = ontology_service.find_ontology(collection, ontology_id)
    if ontology is None:
        raise ApiError(404, "not_found", "Ontology not found.")
    return ontology


def _turtle(ontology: ontology_service.OntologyRef) -> str:
    try:
        return ontology_service.turtle(ontology.id)
    except ontology_service.OntologyError as e:
        raise ApiError(502, e.reason, str(e)) from e


@router.get("/ontologies", response_model=list[OntologySummary], responses={503: {"model": ErrorResponse}})
def list_ontologies(session: CurrentSession) -> list[OntologySummary]:
    """The built ontologies of the collections the caller sees: their own collections' first."""
    collections = sorted(_visible(session, session_qdrant(session)), key=lambda c: (c.is_public, c.label))
    _require_oxigraph()
    return [
        OntologySummary(collection=c.id, collection_label=c.label, is_public=c.is_public, id=o.id, name=o.name)
        for c in collections
        for o in ontology_service.collection_ontologies(c.id)
    ]


@router.get("/ontologies/{collection}/{ontology_id}/turtle", response_class=Response, responses={
    **_ERRORS, 200: {"content": {"text/turtle": {}}, "description": "The ontology as Turtle (attachment)."},
})
def ontology_turtle(collection: CollectionId, ontology_id: OntologyId, session: CurrentSession) -> Response:
    ontology = _ontology(session, collection, ontology_id)
    return Response(
        _turtle(ontology).encode("utf-8"), media_type="text/turtle; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{ontology.id}.ttl"'},
    )


@router.get("/ontologies/{collection}/{ontology_id}/explorer", response_class=Response, responses={
    **_ERRORS, 200: {"content": {"text/html": {}}, "description": "The interactive explorer page."},
})
def ontology_explorer(
    collection: CollectionId, ontology_id: OntologyId, session: CurrentSession,
    download: Annotated[bool, Query(description="As an attachment, to keep the whole view as an .html file.")] = False,
) -> Response:
    """A standalone page to browse the ontology (search, 1- and 2-hop focus), for an iframe.

    Sandboxed by its Content-Security-Policy; its graph library loads from a CDN.
    """
    ontology = _ontology(session, collection, ontology_id)
    title = f"{collection} — {ontology.name}" if ontology.name else collection
    try:
        page = ontology_service.explorer_html(_turtle(ontology), title)
    except Exception as e:  # noqa: BLE001 — a Turtle the renderer can't read
        raise ApiError(502, "explorer_failed", f"The explorer view could not be drawn: {e}") from e
    headers = {"Content-Security-Policy": _EXPLORER_CSP, "Cache-Control": "private, max-age=15"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{ontology.id}_explorer.html"'
    return Response(page, media_type="text/html; charset=utf-8", headers=headers)


@router.post("/ontologies/{collection}/{ontology_id}/sparql", response_model=SparqlResult,
             responses={**_ERRORS, 422: {"model": ErrorResponse}})
def ontology_sparql(
    collection: CollectionId, ontology_id: OntologyId, request: SparqlRequest, session: CurrentSession,
) -> SparqlResult:
    """Run a read-only SPARQL query over the ontology.

    The ontology is the default graph and the only named graph; ``FROM`` clauses
    and ``SERVICE`` can't reach anything else.
    """
    ontology = _ontology(session, collection, ontology_id)
    try:
        result = ontology_service.run_sparql(ontology, request.query)
    except ontology_service.OntologyError as e:
        raise ApiError(_ONTOLOGY_ERRORS.get(e.reason, 502), e.reason, str(e)) from e
    return SparqlResult(
        kind=result.kind, variables=result.variables,
        rows=[{var: {k: str(v) for k, v in term.items()} for var, term in row.items()} for row in result.rows],
        boolean=result.boolean, turtle=result.turtle, truncated=result.truncated,
        max_rows=ontology_service.MAX_ROWS,
    )


# ── Asking questions ──

_SEARCH_ERRORS = {"busy": 409, "llm_unavailable": 409, "model_unsupported": 409}
# The LLM calls of the search agent, for the impacts footer (GET /api/llm-calls?page=…).
SEARCH_PAGE = "ontology_explorer"


def _raise_search(e: ontology_search.SearchError) -> NoReturn:
    raise ApiError(_SEARCH_ERRORS.get(e.reason, 502), e.reason, str(e)) from e


def _conversation(
    collection: CollectionId, ontology_id: OntologyId, session: CurrentSession,
) -> ontology_search.Conversation:
    return ontology_search.conversation(session.data, _ontology(session, collection, ontology_id))


def _turn(view: ontology_search.TurnView) -> OntologyTurn:
    return OntologyTurn.model_validate(asdict(view))


@router.get("/ontology-search/model", response_model=SearchModel)
def search_model(session: CurrentSession) -> SearchModel:
    """Whether the session's model, picked in the header, can answer questions about an ontology."""
    chosen = ontology_search.agent_model(session_settings(session))
    problem = chosen.problem()
    return SearchModel(model=chosen.label, supported=chosen.id is not None, ready=chosen.ready,
                       problem=str(problem) if problem else None)


@router.get("/ontologies/{collection}/{ontology_id}/conversation", response_model=OntologyConversation,
            responses=_ERRORS)
def get_conversation(
    conv: Annotated[ontology_search.Conversation, Depends(_conversation)],
) -> OntologyConversation:
    """This session's questions about the ontology, and their answers."""
    return OntologyConversation(turns=[_turn(t) for t in conv.turns], running=conv.running)


@router.delete("/ontologies/{collection}/{ontology_id}/conversation", status_code=204,
               responses={**_ERRORS, 409: {"model": ErrorResponse}})
def reset_conversation(conv: Annotated[ontology_search.Conversation, Depends(_conversation)]) -> None:
    """Start a new conversation: follow-up questions no longer see the earlier ones."""
    try:
        ontology_search.reset(conv)
    except ontology_search.SearchError as e:
        _raise_search(e)


def _search(
    body: OntologyQuestion,
    conv: Annotated[ontology_search.Conversation, Depends(_conversation)],
    session: CurrentSession,
) -> Iterator[tuple[str, Any]]:
    # A dependency, so that these errors are plain JSON answers, before any event is sent.
    question = body.question.strip()
    if not question:
        raise ApiError(400, "invalid_input", "Ask a question.")
    try:
        return ontology_search.ask(conv, question, settings=session_settings(session),
                                   record=llm_calls(session, SEARCH_PAGE).append)
    except ontology_search.SearchError as e:
        _raise_search(e)


@router.post("/ontologies/{collection}/{ontology_id}/conversation", response_class=EventSourceResponse,
             responses={**_ERRORS, 400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}})
def ask_ontology(events: Annotated[Iterator[tuple[str, Any]], Depends(_search)]) -> Iterator[SearchEvent]:
    """Ask the ontology a question, with the session's model; follow-ups keep the conversation's context.

    Server-sent events: ``log`` messages as the agent searches the ontology and reads
    chunks, then ``done`` with the answer, or ``error``. Closing the connection doesn't
    stop the agent: its answer is then in the conversation.
    """
    for kind, value in events:
        if kind == "log":
            yield SearchLog(message=value)
        elif kind == "turn":
            yield SearchDone(turn=_turn(value))
        else:
            yield SearchFailed(error=ErrorDetail(code="search_failed", message=value))
