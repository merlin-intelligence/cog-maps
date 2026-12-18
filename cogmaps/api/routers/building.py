"""Building ontologies (the Build ontology page): domain guidance, builds, reasoning, backups.

Building writes into the collection's ontologies: only collections the caller may
change are reached here (their own; public ones for admins). Jobs run in the
background on the ontology job runner, followed with ``GET /api/build/jobs/{id}``.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, NoReturn

from fastapi import APIRouter, Path, Query
from fastapi.responses import Response

from cogmaps.api.deps import CurrentSession, ensure_collection_access, session_settings
from cogmaps.api.errors import ApiError
from cogmaps.api.routers.ask import llm_calls as session_llm_calls
from cogmaps.api.routers.collections import find_collection, session_qdrant
from cogmaps.api.schemas import (
    ApplyRequest,
    BuildCollection,
    BuildJob,
    BuildJobProgress,
    BuildOntology,
    BuildRequest,
    CopyRequest,
    DiscoveryModel,
    DomainGuidance,
    EditChange,
    EditChat,
    EditRequest,
    EditTurnView,
    ErrorResponse,
    GuidanceText,
    JobLogLine,
    LLMCall,
    MergeRequest,
    OntologyBuildState,
    ReasoningRequest,
    SourceOntology,
)
from cogmaps.api.sessions import Session
from cogmaps.services import backend, building, ontology_editing
from cogmaps.services.ontologies import find_ontology
from cogmaps.services.resources import ontology_job_store

router = APIRouter(prefix="/build", tags=["build"], responses={401: {"model": ErrorResponse}})

# The session's LLM requests made from the page (domain discovery), for the impacts footer.
BUILD_PAGE = "ontology_building"
_MAX_LOG_LINES = 2000
_ERRORS = {code: {"model": ErrorResponse} for code in (403, 404, 503)}
_JOB_ERRORS = {**_ERRORS, 400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}}
_STATUS = {"busy": 409, "invalid_input": 400, "not_found": 404, "model_unsupported": 409,
           "llm_unavailable": 409, "discovery_failed": 502, "restore_failed": 502, "exists": 409,
           "apply_failed": 502}

CollectionId = Annotated[str, Path(min_length=1, max_length=255)]
OntologyId = Annotated[str, Path(min_length=1, max_length=255)]


def _raise(e: building.BuildError) -> NoReturn:
    raise ApiError(_STATUS.get(e.reason, 502), e.reason, str(e)) from e


def _require_oxigraph() -> None:
    if not backend.oxigraph_reachable():
        raise ApiError(503, "oxigraph_unavailable", "Oxigraph, which stores the ontologies, is unreachable.")


def _collection(session: Session, collection: str) -> str:
    """The collection, once the caller is known to be allowed to change it."""
    find_collection(session, session_qdrant(session), collection, write=True)
    _require_oxigraph()
    return collection


def _ontology(session: Session, collection: str, ontology_id: str) -> BuildOntology:
    _collection(session, collection)
    found = next((o for o in building.ontologies(collection) if o["id"] == ontology_id), None)
    if found is None:
        raise ApiError(404, "not_found", "Ontology not found.")
    return BuildOntology(**found)


def _job(job: dict) -> BuildJob:
    return BuildJob(
        id=job["id"], kind=job["job_type"], status=job["status"], ontology_id=job["ontology_id"],
        model=job["llm_model"], created_at=job["created_at"], updated_at=job["updated_at"],
        progress_current=job["progress_current"], progress_total=job["progress_total"],
        options=job["options"], result=job["result"],
    )


def _started(job_id: str) -> BuildJob:
    job = ontology_job_store().get_job(job_id)
    assert job is not None
    return _job(job)


@router.get("/collections/{collection}", response_model=BuildCollection, responses=_ERRORS)
def build_collection(collection: CollectionId, session: CurrentSession) -> BuildCollection:
    """The collection's ontologies, documents and the seeds a build can reuse."""
    _collection(session, collection)
    settings = session_settings(session)
    model, ready = building.discovery_model()
    return BuildCollection(
        collection=collection,
        ontologies=[BuildOntology(**o) for o in building.ontologies(collection)],
        documents=backend.collection_filenames(settings.qdrant_host, settings.qdrant_port, collection),
        seeds=building.seeds(),
        discovery=DiscoveryModel(model=model, ready=ready),
    )


# ── Domain guidance ──

@router.get("/collections/{collection}/guidance", response_model=DomainGuidance, responses=_ERRORS)
def get_guidance(collection: CollectionId, session: CurrentSession) -> DomainGuidance:
    _collection(session, collection)
    return DomainGuidance(**building.guidance(collection))


@router.post("/collections/{collection}/guidance/discover", response_model=DomainGuidance,
             responses={**_ERRORS, 409: {"model": ErrorResponse}, 502: {"model": ErrorResponse}})
def discover_guidance(collection: CollectionId, session: CurrentSession) -> DomainGuidance:
    """Have the discovery model profile the collection and write its domain guidelines (replaces them)."""
    _collection(session, collection)
    try:
        building.discover(collection, session_settings(session), session_llm_calls(session, BUILD_PAGE).append)
    except building.BuildError as e:
        _raise(e)
    return DomainGuidance(**building.guidance(collection))


@router.put("/collections/{collection}/guidance/blueprint", response_model=DomainGuidance, responses=_ERRORS)
def save_blueprint(collection: CollectionId, body: GuidanceText, session: CurrentSession) -> DomainGuidance:
    """Edit the discovered guidelines (empty: back to the generated text)."""
    _collection(session, collection)
    try:
        building.save_blueprint_text(collection, body.text)
    except building.BuildError as e:
        _raise(e)
    return DomainGuidance(**building.guidance(collection))


@router.put("/collections/{collection}/guidance/manual", response_model=DomainGuidance, responses=_ERRORS)
def save_manual(collection: CollectionId, body: GuidanceText, session: CurrentSession) -> DomainGuidance:
    """Save the guidelines written by hand."""
    _collection(session, collection)
    building.save_manual(collection, body.text)
    return DomainGuidance(**building.guidance(collection))


# ── Ontologies and jobs ──

@router.get("/collections/{collection}/ontologies/{ontology_id}", response_model=OntologyBuildState,
            responses=_ERRORS)
def ontology_state(collection: CollectionId, ontology_id: OntologyId, session: CurrentSession) -> OntologyBuildState:
    """The ontology's latest jobs, what its next build defaults to, and its backups."""
    ontology = _ontology(session, collection, ontology_id)
    return OntologyBuildState(
        ontology=ontology,
        jobs={kind: _job(job) for kind, job in building.latest_jobs(collection, ontology_id).items()},
        **building.defaults(collection, ontology_id),
        backups=building.backups(collection, ontology_id),
    )


@router.post("/collections/{collection}/builds", response_model=BuildJob, status_code=202, responses=_JOB_ERRORS)
def start_build(collection: CollectionId, body: BuildRequest, session: CurrentSession) -> BuildJob:
    """Build an ontology from documents: extends an existing one, or creates one named ``name``."""
    _collection(session, collection)
    try:
        if body.ontology_id:
            ontology_id = _ontology(session, collection, body.ontology_id).id
        elif body.name is not None:
            ontology_id = building.new_ontology_id(collection, body.name)
        else:
            raise building.BuildError("invalid_input", "Choose the ontology to build, or name a new one.")
        job_id = building.start_build(
            session_settings(session), collection, ontology_id,
            documents=body.documents, domain_mode=body.domain_mode, seed_ids=body.seed_ids,
        )
    except building.BuildError as e:
        _raise(e)
    return _started(job_id)


@router.post("/collections/{collection}/ontologies/{ontology_id}/reasoning", response_model=BuildJob,
             status_code=202, responses=_JOB_ERRORS)
def start_reasoning(
    collection: CollectionId, ontology_id: OntologyId, body: ReasoningRequest, session: CurrentSession,
) -> BuildJob:
    """Curate the ontology with the OWL reasoner and the reasoning agent (backed up first)."""
    _ontology(session, collection, ontology_id)
    try:
        job_id = building.start_reasoning(session_settings(session), collection, ontology_id, body.model_dump())
    except building.BuildError as e:
        _raise(e)
    return _started(job_id)


def _source(session: Session, source: SourceOntology) -> tuple[str, str]:
    """An ontology to merge or copy: of a collection the caller can see (404 otherwise)."""
    find_collection(session, session_qdrant(session), source.collection)
    if find_ontology(source.collection, source.id) is None:
        raise ApiError(404, "not_found", f"Ontology not found: {source.id}.")
    return source.collection, source.id


@router.post("/collections/{collection}/merges", response_model=BuildJob, status_code=202, responses=_JOB_ERRORS)
def start_merge(collection: CollectionId, body: MergeRequest, session: CurrentSession) -> BuildJob:
    """Merge two ontologies, of any collections the caller can see, into a new one of this collection."""
    _collection(session, collection)
    reference, other = _source(session, body.reference), _source(session, body.other)
    try:
        ontology_id = building.new_free_ontology_id(collection, body.name)
        job_id = building.start_merge(session_settings(session), collection, ontology_id,
                                      reference=reference, other=other, min_confidence=body.min_confidence)
    except building.BuildError as e:
        _raise(e)
    return _started(job_id)


@router.post("/collections/{collection}/copies", response_model=BuildJob, status_code=202, responses=_JOB_ERRORS)
def start_copy(collection: CollectionId, body: CopyRequest, session: CurrentSession) -> BuildJob:
    """Copy an ontology the caller can see into a new one of this collection, to edit it by chat."""
    _collection(session, collection)
    source = _source(session, body.source)
    try:
        ontology_id = building.new_free_ontology_id(collection, body.name)
        job_id = building.start_copy(session_settings(session), collection, ontology_id, source=source)
    except building.BuildError as e:
        _raise(e)
    return _started(job_id)


@router.get("/collections/{collection}/ontologies/{ontology_id}/alignment", response_class=Response,
            responses={**_ERRORS, 200: {"content": {"text/tab-separated-values": {}},
                                        "description": "The merge's alignment, in SSSOM (attachment)."}})
def download_alignment(collection: CollectionId, ontology_id: OntologyId, session: CurrentSession) -> Response:
    _ontology(session, collection, ontology_id)
    try:
        tsv = building.alignment(collection, ontology_id)
    except building.BuildError as e:
        _raise(e)
    return Response(tsv.encode("utf-8"), media_type="text/tab-separated-values; charset=utf-8", headers={
        "Content-Disposition": f'attachment; filename="{ontology_id}.alignment.sssom.tsv"'})


@router.get("/jobs/{job_id}", response_model=BuildJobProgress, responses=_ERRORS)
def job_progress(
    job_id: Annotated[str, Path(min_length=1, max_length=64)],
    session: CurrentSession,
    after: Annotated[int, Query(ge=0, description="Id of the last log line already received.")] = 0,
) -> BuildJobProgress:
    """A job's status, progress and result, with its log lines after ``after``."""
    store = ontology_job_store()
    job = store.get_job(job_id)
    try:
        if job is None:
            raise ApiError(404, "not_found", "Job not found.")
        ensure_collection_access(session, job["collection"], write=True)
    except ApiError as e:
        # A job on a collection the caller can't change is as unknown to them as a missing one.
        raise ApiError(404, "not_found", "Job not found.") from e
    lines = store.get_logs(job_id, after_rowid=after)[:_MAX_LOG_LINES]
    return BuildJobProgress(job=_job(job), logs=[JobLogLine(id=rowid, message=m) for rowid, m in lines])


@router.get("/collections/{collection}/ontologies/{ontology_id}/llm-calls", response_model=list[LLMCall],
            responses=_ERRORS)
def ontology_llm_calls(collection: CollectionId, ontology_id: OntologyId, session: CurrentSession) -> list[LLMCall]:
    """The LLM requests of the ontology's latest jobs and of this session's domain discoveries."""
    _ontology(session, collection, ontology_id)
    calls = [c.to_dict() for c in session_llm_calls(session, BUILD_PAGE)]
    calls += building.llm_calls(collection, ontology_id)
    return sorted((LLMCall(**c) for c in calls), key=lambda c: c.timestamp)


# ── Backups ──

BackupId = Annotated[str, Path(pattern=r"^\d{8}-\d{6}$")]


@router.get("/collections/{collection}/ontologies/{ontology_id}/backups/{backup_id}", response_class=Response,
            responses={**_ERRORS, 200: {"content": {"text/turtle": {}}, "description": "The backup (attachment)."}})
def download_backup(
    collection: CollectionId, ontology_id: OntologyId, backup_id: BackupId, session: CurrentSession,
) -> Response:
    _ontology(session, collection, ontology_id)
    try:
        ttl = building.backup_ttl(collection, ontology_id, backup_id)
    except building.BuildError as e:
        _raise(e)
    return Response(ttl.encode("utf-8"), media_type="text/turtle; charset=utf-8", headers={
        "Content-Disposition": f'attachment; filename="{ontology_id}-{backup_id}.ttl"'})


@router.post("/collections/{collection}/ontologies/{ontology_id}/backups/{backup_id}/restore", status_code=204,
             responses={**_ERRORS, 409: {"model": ErrorResponse}, 502: {"model": ErrorResponse}})
def restore_backup(
    collection: CollectionId, ontology_id: OntologyId, backup_id: BackupId, session: CurrentSession,
) -> None:
    """Replace the ontology's graph with the backup (its semantic index is left as is)."""
    _ontology(session, collection, ontology_id)
    try:
        building.restore_backup(collection, ontology_id, backup_id)
    except building.BuildError as e:
        _raise(e)


# ── Editing a copy by chat ──

_CHAT_ERRORS = {**_ERRORS, 400: {"model": ErrorResponse}, 409: {"model": ErrorResponse}}


def _chat(session: Session, collection: str, ontology_id: str) -> ontology_editing.Chat:
    """The session's chat about the ontology: only copies made to be edited have one."""
    ontology = _ontology(session, collection, ontology_id)
    copy = ontology_job_store().latest_job_for(collection, "edit", ontology_id)
    if ontology.origin != "edit" or copy is None:
        raise ApiError(409, "not_editable", "Only a copy made to be edited can be changed by chat.")
    if copy["status"] != "done":
        raise ApiError(409, "not_editable", "The copy isn't finished yet: wait for it to end.")
    return ontology_editing.chat(session.data, collection, ontology_id)


def _chat_view(chat: ontology_editing.Chat) -> EditChat:
    undoable = chat.undoable()
    return EditChat(
        turns=[
            EditTurnView(
                request=turn.request, answer=turn.answer, tool_log=list(turn.tool_log), undoable=i == undoable,
                changes=[EditChange(id=c.id, description=c.describe(), reason=c.reason, status=c.status,
                                    result=c.result) for c in turn.changes],
            )
            for i, turn in enumerate(chat.turns)
        ],
        running=chat.running, request=chat.request, log=list(chat.log), error=chat.error,
    )


def _chat_call(chat: ontology_editing.Chat, action: Callable[[], None]) -> EditChat:
    try:
        action()
    except building.BuildError as e:
        _raise(e)
    return _chat_view(chat)


@router.get("/collections/{collection}/ontologies/{ontology_id}/chat", response_model=EditChat,
            responses=_CHAT_ERRORS)
def get_chat(collection: CollectionId, ontology_id: OntologyId, session: CurrentSession) -> EditChat:
    """The conversation with the editing agent; poll it while an operation runs."""
    return _chat_view(_chat(session, collection, ontology_id))


@router.post("/collections/{collection}/ontologies/{ontology_id}/chat", response_model=EditChat, status_code=202,
             responses=_CHAT_ERRORS)
def ask_chat(collection: CollectionId, ontology_id: OntologyId, body: EditRequest,
             session: CurrentSession) -> EditChat:
    """Ask the agent for a review or a change: it answers and proposes changes (in the background)."""
    chat = _chat(session, collection, ontology_id)
    return _chat_call(chat, lambda: ontology_editing.ask(
        chat, body.request.strip(), settings=session_settings(session),
        record=session_llm_calls(session, BUILD_PAGE).append))


@router.post("/collections/{collection}/ontologies/{ontology_id}/chat/apply", response_model=EditChat,
             status_code=202, responses={**_CHAT_ERRORS, 502: {"model": ErrorResponse}})
def apply_chat_changes(collection: CollectionId, ontology_id: OntologyId, body: ApplyRequest,
                       session: CurrentSession) -> EditChat:
    """Back the ontology up, then apply the chosen proposals (in the background)."""
    chat = _chat(session, collection, ontology_id)
    return _chat_call(chat, lambda: ontology_editing.apply(chat, body.changes, settings=session_settings(session)))


@router.post("/collections/{collection}/ontologies/{ontology_id}/chat/undo", response_model=EditChat,
             status_code=202, responses=_CHAT_ERRORS)
def undo_chat_changes(collection: CollectionId, ontology_id: OntologyId, session: CurrentSession) -> EditChat:
    """Put the ontology back as it was before the last applied changes (in the background)."""
    chat = _chat(session, collection, ontology_id)
    return _chat_call(chat, lambda: ontology_editing.undo(chat, settings=session_settings(session)))


@router.post("/collections/{collection}/ontologies/{ontology_id}/chat/discard", response_model=EditChat,
             responses=_CHAT_ERRORS)
def discard_chat_changes(collection: CollectionId, ontology_id: OntologyId, session: CurrentSession) -> EditChat:
    """Drop the proposals waiting to be applied."""
    chat = _chat(session, collection, ontology_id)
    return _chat_call(chat, lambda: ontology_editing.discard(chat))


@router.delete("/collections/{collection}/ontologies/{ontology_id}/chat", status_code=204, responses=_CHAT_ERRORS)
def reset_chat(collection: CollectionId, ontology_id: OntologyId, session: CurrentSession) -> None:
    """Start the conversation over (the ontology is left as it is)."""
    chat = _chat(session, collection, ontology_id)
    _chat_call(chat, lambda: ontology_editing.reset(chat))
