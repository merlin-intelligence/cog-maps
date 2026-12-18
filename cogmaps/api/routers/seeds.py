"""Loading and reindexing seed ontologies (admins, from the Manage page), in the background.

Listing and deleting seeds are in :mod:`cogmaps.api.routers.collections`. A load or a
reindex answers 202 with a task to poll (:func:`get_task`): they take minutes.
Loading from a URL lets the server fetch it, internal hosts included: admins only.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Request
from starlette.datastructures import UploadFile

from cogmaps.api.deps import AdminSession, session_settings
from cogmaps.api.errors import ApiError
from cogmaps.api.schemas import ErrorResponse, SeedTask, SeedUrlRequest
from cogmaps.api.sessions import Session
from cogmaps.config import max_upload_mb
from cogmaps.services import backend, manage, seed_tasks

router = APIRouter(tags=["seeds"], responses={401: {"model": ErrorResponse}, 403: {"model": ErrorResponse}})

_MB = 1024 * 1024
_FORMATS = ("ttl", "xml", "nt", "n3", "jsonld")
_RDF_EXTENSIONS = ("ttl", "turtle", "owl", "rdf", "xml", "nt", "n3", "jsonld", "json")
_ERRORS = {code: {"model": ErrorResponse} for code in (404, 409, 413, 422, 503)}
_TASK_ERRORS = {"busy": 409, "invalid_input": 422}


def _qdrant_url(session: Session) -> str:
    settings = session_settings(session)
    return f"http://{settings.qdrant_host}:{settings.qdrant_port}"


def _require_oxigraph() -> None:
    if not backend.oxigraph_reachable():
        raise ApiError(503, "oxigraph_unavailable", "Oxigraph is unreachable.")


def _view(task: seed_tasks.SeedTask) -> SeedTask:
    return SeedTask(id=task.id, kind=task.kind, seed_id=task.seed_id, source=task.source,
                    status=task.status, started_at=task.started_at, message=task.message)


def _started(start) -> SeedTask:
    try:
        return _view(start())
    except seed_tasks.SeedTaskError as e:
        raise ApiError(_TASK_ERRORS[e.reason], e.reason, str(e)) from e


_FILE_BODY = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object",
    "required": ["file"],
    "properties": {
        "file": {"type": "string", "format": "binary"},
        "seed_id": {"type": "string", "description": "Default: derived from the file name."},
        "format": {"type": "string", "enum": list(_FORMATS), "description": "Default: from the extension."},
    },
}}}}}


@router.post("/seeds/file", response_model=SeedTask, status_code=202, openapi_extra=_FILE_BODY,
             responses={**_ERRORS, 411: {"model": ErrorResponse}})
async def load_seed_file(request: Request, session: AdminSession) -> SeedTask:
    """Load (or replace) a seed from an RDF file: Turtle, RDF/XML, N-Triples, N3 or JSON-LD."""
    _require_oxigraph()
    try:
        length = int(request.headers["content-length"])
    except (KeyError, ValueError):
        raise ApiError(411, "length_required", "The upload's size is required.") from None
    if length > max_upload_mb() * _MB + _MB:
        raise ApiError(413, "too_large", f"The file exceeds {max_upload_mb()} MB.")
    async with request.form(max_files=1, max_fields=5) as form:
        upload = form.get("file")
        if not isinstance(upload, UploadFile) or not upload.filename:
            raise ApiError(422, "no_file", "Choose an RDF file.")
        filename = upload.filename
        if filename.rsplit(".", 1)[-1].lower() not in _RDF_EXTENSIONS:
            raise ApiError(422, "unsupported_format",
                           "An RDF file is .ttl, .owl, .rdf, .xml, .nt, .n3, .jsonld or .json.")
        fmt = str(form.get("format") or "") or None
        if fmt is not None and fmt not in _FORMATS:
            raise ApiError(422, "invalid_input", "Unknown format.")
        data = await upload.read()
        seed_id = str(form.get("seed_id") or "").strip() or None
    return _started(lambda: seed_tasks.load_from_file(
        data, filename, qdrant_url=_qdrant_url(session), seed_id=seed_id, fmt=fmt))


@router.post("/seeds/url", response_model=SeedTask, status_code=202, responses=_ERRORS)
def load_seed_url(request: SeedUrlRequest, session: AdminSession) -> SeedTask:
    """Load (or replace) a seed the server downloads from an http(s) URL."""
    _require_oxigraph()
    return _started(lambda: seed_tasks.load_from_url(
        request.url.strip(), qdrant_url=_qdrant_url(session), seed_id=request.seed_id, fmt=request.format))


@router.post("/seeds/{seed_id}/reindex", response_model=SeedTask, status_code=202, responses=_ERRORS)
def reindex_seed(seed_id: Annotated[str, Path(min_length=1, max_length=64)], session: AdminSession) -> SeedTask:
    """Rebuild a seed's semantic index from Oxigraph (a seed loaded before seeds were indexed)."""
    _require_oxigraph()
    if seed_id not in manage.seed_ids():
        raise ApiError(404, "not_found", "Seed not found.")
    return _started(lambda: seed_tasks.reindex(seed_id, qdrant_url=_qdrant_url(session)))


@router.get("/seed-tasks/{task_id}", response_model=SeedTask, responses={404: {"model": ErrorResponse}})
def get_task(task_id: Annotated[str, Path(min_length=1, max_length=64)], session: AdminSession) -> SeedTask:
    task = seed_tasks.get(task_id)
    if task is None:
        raise ApiError(404, "not_found", "Task not found (the server may have restarted).")
    return _view(task)


@router.get("/seed-tasks", response_model=SeedTask | None)
def current_task(session: AdminSession) -> SeedTask | None:
    """The seed load or reindex running now, if any: to follow it after a reload."""
    task = seed_tasks.running()
    return _view(task) if task else None
