"""Analysing a collection's corpus (the Analyse corpus page): data to chart, and a word cloud."""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path
from fastapi.responses import Response

from cogmaps.api.deps import CurrentSession, session_settings
from cogmaps.api.errors import ApiError
from cogmaps.api.routers.collections import find_collection, session_qdrant
from cogmaps.api.schemas import (
    AnalysedDocument,
    CorpusAnalysis,
    DocumentTypeCount,
    DuplicatePair,
    ErrorResponse,
    LengthStats,
    TopicCluster,
    TopicModel,
)
from cogmaps.services import corpus as corpus_service

router = APIRouter(tags=["corpus"], responses={401: {"model": ErrorResponse}})

CollectionId = Annotated[str, Path(max_length=255)]


def _session_collection(session, collection: str) -> tuple[str, int]:
    """The session's Qdrant endpoint, once the collection is known to be visible to it."""
    find_collection(session, session_qdrant(session), collection)
    settings = session_settings(session)
    return settings.qdrant_host, settings.qdrant_port


@router.get("/collections/{collection}/analysis", response_model=CorpusAnalysis, responses={
    404: {"model": ErrorResponse}, 502: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
})
def analysis(collection: CollectionId, session: CurrentSession) -> CorpusAnalysis:
    """Inventory, sizes, topics and near-duplicates of a collection's documents."""
    host, port = _session_collection(session, collection)
    try:
        report = corpus_service.analyse(host, port, collection)
    except corpus_service.CorpusError as e:
        raise ApiError(502, "analysis_failed", str(e)) from e
    lengths = report.lengths or {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return CorpusAnalysis(
        collection=collection,
        documents_total=report.documents_total,
        analysed=report.analysed,
        missing_vectors=report.missing_vectors,
        types=[DocumentTypeCount(type=t, count=n) for t, n in report.types],
        lengths=LengthStats(**lengths),
        documents=[AnalysedDocument(title=d.title, type=d.doc_type, length=d.length, cluster=d.cluster,
                                    x=d.x, y=d.y) for d in report.documents],
        topics=None if report.topics is None else TopicModel(
            k=report.topics.k, silhouette=report.topics.silhouette,
            clusters=[TopicCluster(index=c.index, label=c.label, terms=c.terms, size=c.size)
                      for c in report.topics.clusters],
        ),
        near_duplicate_threshold=corpus_service.NEAR_DUPLICATE_THRESHOLD,
        near_duplicates=[DuplicatePair(a=p.a, b=p.b, score=p.score) for p in report.near_duplicates],
        has_wordcloud=report.has_wordcloud,
    )


@router.get("/collections/{collection}/analysis/wordcloud", response_class=Response, responses={
    200: {"content": {"image/png": {}}, "description": "The word cloud, on a transparent background."},
    404: {"model": ErrorResponse}, 502: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
})
def wordcloud(collection: CollectionId, session: CurrentSession) -> Response:
    """The word cloud of a collection's documents."""
    host, port = _session_collection(session, collection)
    try:
        png = corpus_service.wordcloud_png(host, port, collection)
    except corpus_service.CorpusError as e:
        raise ApiError(502, "wordcloud_failed", str(e)) from e
    if png is None:
        raise ApiError(404, "no_wordcloud", "This collection has no text to draw a word cloud from.")
    return Response(png, media_type="image/png")
