"""Collections, their documents and ontologies, and the seed ontologies: listing and deleting.

Access is checked on every route (see :func:`ensure_collection_access`): a
collection the caller can't see answers 404. Deletions run in the thread pool
(plain ``def`` routes): dropping an ontology calls OLAF and takes seconds.
"""
from __future__ import annotations

import datetime
from typing import Annotated, NoReturn

from fastapi import APIRouter, Path, Query

from cogmaps.api.deps import (
    AdminSession,
    CurrentSession,
    ensure_collection_access,
    is_admin,
    session_settings,
)
from cogmaps.api.errors import ApiError
from cogmaps.api.schemas import (
    CollectionDetail,
    CollectionSummary,
    DeletionReport,
    DocumentDay,
    DocumentInfo,
    DocumentsDeleted,
    ErrorResponse,
    OntologyInfo,
    SeedSummary,
)
from cogmaps.api.sessions import Session
from cogmaps.auth import users
from cogmaps.qdrant.store import QdrantStore
from cogmaps.services import backend, manage, seed_tasks

router = APIRouter(tags=["collections"], responses={401: {"model": ErrorResponse}})

_NOT_FOUND = {404: {"model": ErrorResponse}}
_DELETE_ERRORS = {
    403: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
    502: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
}
_MANAGE_ERRORS = {"busy": (409, "busy"), "oxigraph_unavailable": (503, "oxigraph_unavailable")}

CollectionId = Annotated[str, Path(min_length=1, max_length=255)]
IngestionDate = Annotated[datetime.date, Query(description="Day the documents were ingested (YYYY-MM-DD).")]


def session_qdrant(session: Session) -> QdrantStore:
    """The session's Qdrant, or 503 when it's unreachable (so listings aren't silently empty)."""
    settings = session_settings(session)
    if not backend.qdrant_reachable(settings.qdrant_host, settings.qdrant_port):
        raise ApiError(503, "qdrant_unavailable",
                       f"Qdrant is unreachable at {settings.qdrant_host}:{settings.qdrant_port}.")
    return QdrantStore(settings.qdrant_host, settings.qdrant_port)


def _summary(session: Session, label: str, qdrant_name: str) -> CollectionSummary:
    is_public = qdrant_name.startswith(users.PUBLIC_PREFIX)
    can_modify = is_admin(session) if is_public else True  # visible + private = own
    return CollectionSummary(id=qdrant_name, label=label, is_public=is_public, can_modify=can_modify)


def _visible(session: Session, store: QdrantStore) -> list[CollectionSummary]:
    return [
        _summary(session, label.removeprefix("[public] "), name)
        for label, name in users.list_visible_collections(session.username, store.list_collections())
    ]


def find_collection(
    session: Session, store: QdrantStore, collection: str, *, write: bool = False,
) -> CollectionSummary:
    """The collection, or 404 when it doesn't exist or the caller can't see it (403 if read-only)."""
    ensure_collection_access(session, collection, write=write)
    found = next((c for c in _visible(session, store) if c.id == collection), None)
    if found is None:
        raise ApiError(404, "not_found", "Collection not found.")
    return found


def _raise(e: manage.ManageError) -> NoReturn:
    status, code = _MANAGE_ERRORS.get(e.reason, (502, "deletion_failed"))
    raise ApiError(status, code, str(e)) from e


@router.get("/collections", response_model=list[CollectionSummary], responses={503: {"model": ErrorResponse}})
def list_collections(session: CurrentSession) -> list[CollectionSummary]:
    """The caller's own collections and the public ones, sorted by label."""
    return _visible(session, session_qdrant(session))


@router.get("/collections/{collection}", response_model=CollectionDetail,
            responses={**_NOT_FOUND, 503: {"model": ErrorResponse}})
def get_collection(collection: CollectionId, session: CurrentSession) -> CollectionDetail:
    store = session_qdrant(session)
    summary = find_collection(session, store, collection)
    chunk_count, _ = store.collection_stats(collection)
    known = backend.oxigraph_reachable()
    ontologies = [OntologyInfo(id=o.id, name=o.name) for o in manage.collection_ontologies(collection)] if known else []
    return CollectionDetail(**summary.model_dump(), chunk_count=chunk_count,
                            ontologies=ontologies, ontologies_known=known)


def _document_info(filename: str, days: dict[str, int]) -> DocumentInfo:
    return DocumentInfo(
        filename=filename,
        chunks=sum(days.values()),
        days=[
            DocumentDay(date=datetime.date.fromisoformat(day) if day else None, chunks=count)
            # Undated chunks first, then oldest to newest.
            for day, count in sorted(days.items())
        ],
    )


@router.get("/collections/{collection}/documents", response_model=list[DocumentInfo],
            responses={**_NOT_FOUND, 503: {"model": ErrorResponse}})
def list_documents(collection: CollectionId, session: CurrentSession) -> list[DocumentInfo]:
    """Every document of the collection by filename, with the days its chunks were added."""
    store = session_qdrant(session)
    find_collection(session, store, collection)
    inventory = backend.collection_inventory(store.host, store.port, collection)
    return [_document_info(name, days) for name, days in sorted(inventory.items())]


@router.delete("/collections/{collection}/documents", response_model=DocumentsDeleted, responses=_DELETE_ERRORS)
def delete_documents_of_day(
    collection: CollectionId, date: IngestionDate, session: CurrentSession,
) -> DocumentsDeleted:
    """Delete everything added to the collection on ``date``."""
    store = session_qdrant(session)
    find_collection(session, store, collection, write=True)
    deleted = manage.delete_documents(store, collection, date=date)
    return DocumentsDeleted(documents=len(deleted), chunks=sum(deleted.values()))


@router.delete("/collections/{collection}/documents/{filename:path}", response_model=DocumentsDeleted,
               responses=_DELETE_ERRORS)
def delete_document(
    collection: CollectionId, filename: str, session: CurrentSession,
    date: Annotated[datetime.date | None, Query(
        description="Only delete the chunks added on that day (YYYY-MM-DD); all of them by default.",
    )] = None,
) -> DocumentsDeleted:
    """Delete a document, or only what of it was added on ``date``; 404 if there's nothing to delete."""
    store = session_qdrant(session)
    find_collection(session, store, collection, write=True)
    deleted = manage.delete_documents(store, collection, filename=filename, date=date)
    if not deleted:
        raise ApiError(404, "not_found",
                       "No such document was added on that day." if date else "No such document.")
    return DocumentsDeleted(documents=1, chunks=deleted[filename])


@router.delete("/collections/{collection}", response_model=DeletionReport, responses=_DELETE_ERRORS)
def delete_collection(collection: CollectionId, session: CurrentSession) -> DeletionReport:
    """Delete the collection with its ontologies, their jobs and its domain blueprint."""
    store = session_qdrant(session)
    find_collection(session, store, collection, write=True)
    try:
        return DeletionReport(steps=manage.delete_collection(store, collection))
    except manage.ManageError as e:
        _raise(e)


@router.delete("/collections/{collection}/ontologies/{ontology_id}", response_model=DeletionReport,
               responses=_DELETE_ERRORS)
def delete_ontology(
    collection: CollectionId, ontology_id: Annotated[str, Path(min_length=1, max_length=255)],
    session: CurrentSession,
) -> DeletionReport:
    """Delete one of the collection's ontologies; the collection itself is never touched."""
    store = session_qdrant(session)
    find_collection(session, store, collection, write=True)
    if not backend.oxigraph_reachable():
        raise ApiError(503, "oxigraph_unavailable", "Oxigraph is unreachable.")
    if ontology_id not in {o.id for o in manage.collection_ontologies(collection)}:
        raise ApiError(404, "not_found", "Ontology not found.")
    try:
        return DeletionReport(steps=manage.delete_ontology(collection, ontology_id, store.host, store.port))
    except manage.ManageError as e:
        _raise(e)


@router.get("/seeds", response_model=list[SeedSummary], responses={503: {"model": ErrorResponse}})
def list_seeds(session: CurrentSession) -> list[SeedSummary]:
    """The seed ontologies, shared by every collection's ontologies."""
    settings = session_settings(session)
    if not backend.oxigraph_reachable():
        raise ApiError(503, "oxigraph_unavailable", "Oxigraph is unreachable.")
    return [
        SeedSummary(id=s.seed_id, triples=s.triples, indexed_entities=s.indexed_entities)
        for s in sorted(backend.oxigraph_seeds(settings.qdrant_host, settings.qdrant_port),
                        key=lambda s: s.seed_id)
    ]


@router.delete("/seeds/{seed_id}", response_model=DeletionReport,
               responses={403: {"model": ErrorResponse}, **_DELETE_ERRORS})
def delete_seed(
    seed_id: Annotated[str, Path(min_length=1, max_length=255)], session: AdminSession,
) -> DeletionReport:
    """Delete a seed ontology and its semantic index (admins only)."""
    settings = session_settings(session)
    if not backend.oxigraph_reachable():
        raise ApiError(503, "oxigraph_unavailable", "Oxigraph is unreachable.")
    if seed_id not in manage.seed_ids():
        raise ApiError(404, "not_found", "Seed not found.")
    if seed_tasks.running() is not None:
        raise ApiError(409, "busy", "A seed is being loaded or reindexed: wait for it to finish.")
    try:
        return DeletionReport(steps=manage.delete_seed(seed_id, settings.qdrant_host, settings.qdrant_port))
    except manage.ManageError as e:
        _raise(e)

