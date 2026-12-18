"""Asking a collection a question, in two requests: the references, then the answer.

``POST /api/ask`` retrieves the context and returns the references at once;
``POST /api/ask/{id}/answer`` streams the language model's answer from them as
server-sent events. The retrieved chunks stay in the session in between: the
client never sends context.
"""
from __future__ import annotations

import secrets
from collections.abc import Iterator
from typing import TYPE_CHECKING, Annotated, NoReturn

from fastapi import APIRouter, Depends, Path, Query
from fastapi.sse import EventSourceResponse

from cogmaps.api.deps import CurrentSession, session_settings
from cogmaps.api.errors import ApiError
from cogmaps.api.routers.collections import find_collection, session_qdrant
from cogmaps.api.schemas import (
    AnswerDelta,
    AnswerDone,
    AnswerEvent,
    AnswerFailed,
    AskContext,
    AskRequest,
    ErrorDetail,
    ErrorResponse,
    LLMCall,
    Reference,
)
from cogmaps.api.sessions import Session
from cogmaps.services import ask as ask_service

if TYPE_CHECKING:
    from cogmaps.core.llm_impacts import LLMCallImpact

router = APIRouter(tags=["ask"], responses={401: {"model": ErrorResponse}})

# Questions kept per session for their answer to be asked: the latest ones only.
MAX_PENDING_QUESTIONS = 10

_ASK_ERRORS = {
    "llm_unavailable": (409, "llm_unavailable"),
    "retrieval_failed": (502, "retrieval_failed"),
    "llm_failed": (502, "llm_failed"),
}


def _raise(e: ask_service.AskError) -> NoReturn:
    status, code = _ASK_ERRORS.get(e.reason, (502, e.reason))
    raise ApiError(status, code, str(e)) from e


def _questions(session: Session) -> dict[str, dict]:
    return session.data.setdefault("ask", {})


def llm_calls(session: Session, page: str) -> list[LLMCallImpact]:
    """The session's language model requests made from ``page``."""
    return session.data.setdefault("llm_calls", {}).setdefault(page, [])


def _references(retrieved: list[dict]) -> list[Reference]:
    from cogmaps.rag.pipeline import build_context  # heavy imports: see services.ask

    _, in_context = build_context(retrieved)
    references = []
    for i, chunk in enumerate(retrieved):
        source = chunk.get("source_type", "")
        found_by = [m for m, label in (("similarity", "Similarity"), ("graph", "Graph")) if label in source]
        references.append(Reference(
            number=i + 1,
            filename=chunk["filename"],
            chunk_number=chunk["chunk_number"],
            text=chunk["text"],
            found_by=found_by or ["similarity"],
            methods=list(chunk.get("methods") or []),
            score=chunk.get("score"),
            in_context=i < in_context,
        ))
    return references


@router.post("/ask", response_model=AskContext, responses={
    400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
    502: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
})
def ask(body: AskRequest, session: CurrentSession) -> AskContext:
    """Find the chunks of the collection that answer the question; then ask for the answer."""
    if body.num_similar + body.num_graph == 0:
        raise ApiError(400, "invalid_input", "Retrieve at least one chunk, by similarity or by graph.")
    question = body.question.strip()
    if not question:
        raise ApiError(400, "invalid_input", "Ask a question.")
    settings = session_settings(session)
    store = session_qdrant(session)
    find_collection(session, store, body.collection)
    try:
        # No point searching if nothing can answer.
        ask_service.check_llm_ready(settings)
        retrieved = ask_service.retrieve(settings, body.collection, question, body.num_similar, body.num_graph)
    except ask_service.AskError as e:
        _raise(e)

    questions = _questions(session)
    question_id = secrets.token_urlsafe(12)
    questions[question_id] = {"question": question, "collection": body.collection, "retrieved": retrieved}
    while len(questions) > MAX_PENDING_QUESTIONS:
        questions.pop(next(iter(questions)))
    return AskContext(id=question_id, question=question, collection=body.collection,
                      references=_references(retrieved))


NOTHING_TO_ANSWER_FROM = "Nothing in this collection matches the question, so there is nothing to answer from."


class _Answering:
    """A question about to be answered: what is checked before the stream opens."""

    def __init__(self, question_id: str, model: str, pieces: Iterator[str] | None) -> None:
        self.question_id = question_id
        self.model = model
        self.pieces = pieces  # None: nothing was retrieved to answer from


def _answering(question_id: Annotated[str, Path(max_length=64)], session: CurrentSession) -> _Answering:
    # A dependency, so that these errors are plain JSON answers, before any event is sent.
    asked = _questions(session).get(question_id)
    if asked is None:
        raise ApiError(404, "not_found", "This question has expired. Ask it again.")
    settings = session_settings(session)
    if not asked["retrieved"]:
        return _Answering(question_id, settings.llm_model, None)
    try:
        pieces = ask_service.stream_answer(settings, asked["question"], asked["retrieved"],
                                           llm_calls(session, "ask").append)
    except ask_service.AskError as e:
        _raise(e)
    return _Answering(question_id, settings.llm_model, pieces)


@router.post("/ask/{question_id}/answer", response_class=EventSourceResponse, responses={
    404: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
})
def answer(answering: Annotated[_Answering, Depends(_answering)]) -> Iterator[AnswerEvent]:
    """The language model's answer to a question asked with ``POST /api/ask``, as it is written.

    Server-sent events: ``delta`` pieces to append, then ``done`` with the whole answer,
    or ``error`` if it could not be finished. Closing the connection stops the model.
    """
    if answering.pieces is None:
        yield AnswerDone(id=answering.question_id, answer=NOTHING_TO_ANSWER_FROM, model=answering.model)
        return
    written: list[str] = []
    try:
        for piece in answering.pieces:
            written.append(piece)
            yield AnswerDelta(text=piece)
    except ask_service.AskError as e:
        _, code = _ASK_ERRORS.get(e.reason, (502, e.reason))
        yield AnswerFailed(error=ErrorDetail(code=code, message=str(e)))
        return
    yield AnswerDone(id=answering.question_id, answer="".join(written).rstrip(), model=answering.model)


@router.get("/llm-calls", response_model=list[LLMCall])
def list_llm_calls(
    session: CurrentSession,
    page: Annotated[str, Query(pattern=r"^[a-z_]{1,32}$", description="The page that made them, e.g. ask.")],
) -> list[LLMCall]:
    """This session's language model requests from ``page``, oldest first, with their impact estimates."""
    return [LLMCall(**call.to_dict()) for call in llm_calls(session, page)]
