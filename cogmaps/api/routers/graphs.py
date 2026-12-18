"""Exploring a collection as a graph (the Explore graphs page).

``POST /api/graphs`` builds the knowledge and methods graphs around a prompt and
returns them as data, for the front end to draw. The files the explorer also
writes (standalone HTML graphs, eigenvalue plot, analysis, Excel data) stay in the
session, for ``GET /api/graphs/{id}/files/{kind}`` to download.
"""
from __future__ import annotations

import secrets
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, Path
from fastapi.responses import Response

from cogmaps.api.deps import CurrentSession, session_settings
from cogmaps.api.errors import ApiError
from cogmaps.api.routers.collections import find_collection, session_qdrant
from cogmaps.api.schemas import (
    DocumentColor,
    ErrorResponse,
    GraphData,
    GraphEdge,
    GraphExploration,
    GraphFile,
    GraphFileKind,
    GraphNode,
    GraphRequest,
    RankedChunk,
)
from cogmaps.api.sessions import Session
from cogmaps.config import METHOD_COLORS
from cogmaps.services import graphs as graphs_service

router = APIRouter(tags=["graphs"], responses={401: {"model": ErrorResponse}})

# Explorations whose files a session keeps for download: the latest ones only.
MAX_KEPT_EXPLORATIONS = 5

# The order the downloads are offered in.
_FILE_ORDER: tuple[GraphFileKind, ...] = ("graph_html", "methods_html", "eigenvalues_png", "analysis_txt",
                                          "data_xlsx")


def _explorations(session: Session) -> dict[str, dict[str, graphs_service.DownloadFile]]:
    return session.data.setdefault("graphs", {})


def _graph_data(data) -> GraphData:
    if data is None:
        return GraphData(nodes=[], edges=[])
    return GraphData(
        nodes=[GraphNode(
            id=n.id, label=n.label, kind=n.kind, text=n.text, color=n.color, size=n.size,
            filename=n.filename, chunk_number=_chunk_number(n.chunk_number), methods=list(n.methods),
        ) for n in data.nodes],
        edges=[GraphEdge(source=e.source, target=e.target, weight=e.weight) for e in data.edges],
    )


def _chunk_number(value) -> int | str | None:
    return value if value is None or isinstance(value, int | str) else str(value)


@router.post("/graphs", response_model=GraphExploration, responses={
    400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
    502: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
})
def explore(body: GraphRequest, session: CurrentSession) -> GraphExploration:
    """The knowledge and methods graphs of a collection around a prompt, and its ranked chunks."""
    prompt = body.prompt.strip()
    if not prompt:
        raise ApiError(400, "invalid_input", "Enter a concept, question or assertion to explore.")
    store = session_qdrant(session)
    collection = find_collection(session, store, body.collection)
    count, _ = store.collection_stats(body.collection)
    if not count:
        raise ApiError(409, "empty_collection", "This collection has no documents yet: add some first.")
    try:
        exploration = graphs_service.explore(session_settings(session), body.collection, prompt, collection.label)
    except graphs_service.GraphError as e:
        raise ApiError(502, "exploration_failed", str(e)) from e

    explorations = _explorations(session)
    exploration_id = secrets.token_urlsafe(12)
    explorations[exploration_id] = exploration.files
    while len(explorations) > MAX_KEPT_EXPLORATIONS:
        explorations.pop(next(iter(explorations)))

    art = exploration.artifacts
    return GraphExploration(
        id=exploration_id,
        collection=body.collection,
        prompt=prompt,
        graph=_graph_data(art.graph),
        methods_graph=_graph_data(art.methods_graph),
        eigenvalues=art.eigenvalues,
        ranked_chunks=[RankedChunk(
            rank=i + 1, filename=str(c["filename"]), chunk_number=_chunk_number(c["chunk_id"]), text=str(c["text"]),
            methods=list(c["methods"]), score=c["count"], themes=list(c["themes"]),
        ) for i, c in enumerate(art.ranked_chunks)],
        documents=[DocumentColor(filename=f, color=c) for f, c in art.document_colors.items()],
        method_colors=dict(METHOD_COLORS),
        files=[GraphFile(kind=kind, filename=exploration.files[kind].filename)
               for kind in _FILE_ORDER if kind in exploration.files],
    )


@router.get("/graphs/{exploration_id}/files/{kind}", response_class=Response, responses={
    200: {"content": {"application/octet-stream": {}}, "description": "The file, as an attachment."},
    404: {"model": ErrorResponse},
})
def download(
    exploration_id: Annotated[str, Path(max_length=64)], kind: GraphFileKind, session: CurrentSession,
) -> Response:
    """One of the files of an exploration made in this session."""
    file = _explorations(session).get(exploration_id, {}).get(kind)
    if file is None:
        raise ApiError(404, "not_found", "This graph has expired. Generate it again.")
    return Response(file.content, media_type=file.media_type, headers={
        # An attachment, never rendered here: the HTML graphs hold corpus text.
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(file.filename)}",
    })
