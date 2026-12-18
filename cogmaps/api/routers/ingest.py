"""Enriching a corpus (the Enrich corpus page): starting ingestion jobs and following them.

Jobs run in the background (``JobRunner``, one queue per Qdrant endpoint) and are
followed by polling :func:`job_progress`, which returns the status and the log
lines since the last poll. Ingesting into a collection needs write access to it.
Documents come from uploads only: ingesting folders of the server is left out, as it
would let a user read back any file the app can read.
"""
from __future__ import annotations

import datetime
from typing import Annotated, NoReturn

from fastapi import APIRouter, Path, Query, Request
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from cogmaps.api.deps import (
    CurrentSession,
    ensure_collection_access,
    is_admin,
    session_settings,
)
from cogmaps.api.errors import ApiError
from cogmaps.api.routers.collections import find_collection, session_qdrant
from cogmaps.api.schemas import (
    CollectionIngestState,
    ErrorResponse,
    IngestJob,
    IngestJobProgress,
    IngestOptions,
    IngestTarget,
    JobLogLine,
    ResumeRequest,
)
from cogmaps.api.sessions import Session
from cogmaps.auth import users
from cogmaps.config import max_upload_mb, ocr_available
from cogmaps.services import ingest
from cogmaps.services.resources import job_store

router = APIRouter(tags=["ingest"], responses={401: {"model": ErrorResponse}})

_MB = 1024 * 1024
# Room for the multipart boundaries and the form's own fields around the files.
_FORM_OVERHEAD = _MB
_MAX_FILES = 1000
# Log lines returned by one poll: the rest come with the next ones.
_MAX_LOG_LINES = 1000

_ERRORS = {code: {"model": ErrorResponse} for code in (403, 404, 409, 422, 503)}
_INGEST_ERRORS = {"busy": 409, "too_large": 413, "unsupported_format": 422,
                  "no_history": 404}

CollectionId = Annotated[str, Path(min_length=1, max_length=255)]


def _label(collection: str, username: str) -> str:
    if collection.startswith(users.PUBLIC_PREFIX):
        return collection.removeprefix(users.PUBLIC_PREFIX)
    return users.display_name_from(username, collection) or collection


def _job_view(job: dict, session: Session) -> IngestJob:
    return IngestJob(
        id=job["id"],
        status=job["status"],
        collection=job["collection"],
        collection_label=_label(job["collection"], session.username),
        is_public=job["collection"].startswith(users.PUBLIC_PREFIX),
        created_at=datetime.datetime.fromisoformat(job["created_at"]),
        updated_at=datetime.datetime.fromisoformat(job["updated_at"]),
        progress_current=job["progress_current"],
        progress_total=job["progress_total"],
    )


def _raise(e: ingest.IngestError) -> NoReturn:
    raise ApiError(_INGEST_ERRORS.get(e.reason, 422), e.reason, str(e)) from e


def _target_collection(session: Session, target: IngestTarget) -> str:
    """The Qdrant name to ingest into, once the caller may write to it."""
    if (target.collection is None) == (target.name is None):
        raise ApiError(422, "invalid_input", "Choose an existing collection or name a new one.")
    store = session_qdrant(session)
    if target.collection is not None:
        return find_collection(session, store, target.collection, write=True).id
    if target.public:
        if not is_admin(session):
            raise ApiError(403, "admin_only", "Only administrators can create public collections.")
        return users.public_collection_name(target.name)
    collection = users.private_collection_name(session.username, target.name)
    try:
        ensure_collection_access(session, collection, write=True)
    except ApiError as e:
        # Another user's prefix matches the name (user "bob" naming "admin_x" when "bob_admin" exists).
        raise ApiError(409, "name_unavailable", "This name can't be used: choose another one.") from e
    return collection


def _submit(session: Session, collection: str, directories: bytes) -> IngestJob:
    settings = session_settings(session)
    try:
        job_id = ingest.submit_exclusive_job(
            username=session.username, qdrant_collection=collection, directories=directories,
            device=settings.device, qdrant_host=settings.qdrant_host, qdrant_port=settings.qdrant_port,
        )
    except ingest.IngestError as e:
        _raise(e)
    return _job_view(job_store().get_job(job_id), session)


@router.get("/ingest/options", response_model=IngestOptions)
def options(session: CurrentSession) -> IngestOptions:
    admin = is_admin(session)
    return IngestOptions(
        upload_extensions=list(ingest.SUPPORTED_UPLOAD_EXTENSIONS),
        max_upload_mb=max_upload_mb(),
        ocr_available=ocr_available(),
        can_create_public=admin,
        device=session_settings(session).device,
    )


_UPLOAD_BODY = {
    "requestBody": {
        "required": True,
        "content": {"multipart/form-data": {"schema": {
            "type": "object",
            "required": ["files"],
            "properties": {
                "collection": {"type": "string", "description": "An existing collection's id."},
                "name": {"type": "string", "description": "A new collection's name."},
                "public": {"type": "boolean", "description": "A new collection visible to everyone (admins)."},
                "files": {"type": "array", "items": {"type": "string", "format": "binary"}},
            },
        }}},
    },
}


@router.post("/ingest/uploads", response_model=IngestJob, status_code=202, openapi_extra=_UPLOAD_BODY,
             responses={**_ERRORS, 411: {"model": ErrorResponse}, 413: {"model": ErrorResponse}})
async def upload(request: Request, session: CurrentSession) -> IngestJob:
    """Ingest uploaded files: they are kept in the caller's folder, then a job embeds them.

    The size is checked against ``Content-Length`` before the body is read, and again
    while the files are written.
    """
    limit = max_upload_mb() * _MB
    try:
        length = int(request.headers["content-length"])
    except (KeyError, ValueError):
        raise ApiError(411, "length_required", "The upload's size is required.") from None
    if length > limit + _FORM_OVERHEAD:
        raise ApiError(413, "too_large", f"The upload exceeds {max_upload_mb()} MB.")

    async with request.form(max_files=_MAX_FILES, max_fields=10) as form:
        try:
            target = IngestTarget(
                collection=form.get("collection") or None,
                name=form.get("name") or None,
                public=form.get("public") == "true",
            )
        except ValidationError:
            raise ApiError(422, "invalid_input",
                           "A collection name has letters, digits, '.', '_' or '-' (up to 63).") from None
        files = [f for f in form.getlist("files") if isinstance(f, UploadFile)]
        if not files:
            raise ApiError(422, "no_files", "Add at least one file.")
        unsupported = ingest.unsupported_uploads(f.filename or "" for f in files)
        if unsupported:
            raise ApiError(422, "unsupported_format", f"Unsupported format: {', '.join(unsupported[:5])}.")

        collection = await run_in_threadpool(_target_collection, session, target)
        try:
            upload_dir = await run_in_threadpool(
                ingest.save_upload_streams, session.username, collection,
                [(f.filename or "", f.file) for f in files], limit,
            )
        except ingest.IngestError as e:
            _raise(e)
    return await run_in_threadpool(_submit, session, collection, upload_dir.encode("utf-8"))


@router.post("/ingest/resume", response_model=IngestJob, status_code=202, responses=_ERRORS)
def resume(request: ResumeRequest, session: CurrentSession) -> IngestJob:
    """Ingest again what the caller ingested into the collection before: files already
    in it are skipped, so an interrupted ingestion picks up where it stopped."""
    collection = find_collection(session, session_qdrant(session), request.collection, write=True).id
    content = ingest.history_content(session.username, collection)
    if content is None:
        raise ApiError(404, "no_history", "Nothing to resume in this collection.")
    return _submit(session, collection, content)


@router.get("/ingest/collections/{collection}", response_model=CollectionIngestState, responses=_ERRORS)
def collection_state(collection: CollectionId, session: CurrentSession) -> CollectionIngestState:
    """The collection's latest ingestion (to follow one started elsewhere) and whether
    the caller can resume."""
    found = find_collection(session, session_qdrant(session), collection, write=True)
    latest = job_store().latest_job_for(found.id)
    return CollectionIngestState(
        collection=found.id,
        latest_job=_job_view(latest, session) if latest else None,
        resumable=ingest.history_content(session.username, found.id) is not None,
    )


@router.get("/ingest/jobs/{job_id}", response_model=IngestJobProgress, responses=_ERRORS)
def job_progress(
    job_id: Annotated[str, Path(min_length=1, max_length=64)],
    session: CurrentSession,
    after: Annotated[int, Query(ge=0, description="Id of the last log line already received.")] = 0,
) -> IngestJobProgress:
    """A job's status and progress, with its log lines after ``after``."""
    store = job_store()
    job = store.get_job(job_id)
    try:
        if job is None:
            raise ApiError(404, "not_found", "Job not found.")
        ensure_collection_access(session, job["collection"], write=True)
    except ApiError as e:
        # A job on a collection the caller can't change is as unknown to them as a missing one.
        raise ApiError(404, "not_found", "Job not found.") from e
    lines = store.get_logs(job_id, after_rowid=after)[:_MAX_LOG_LINES]
    return IngestJobProgress(
        job=_job_view(job, session),
        logs=[JobLogLine(id=rowid, message=message) for rowid, message in lines],
    )
