"""Request and response bodies of the API (the front end's types are generated from them)."""
from __future__ import annotations

import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail


# ── Auth ──

class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=200)
    password: str = Field(min_length=1, max_length=1000)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(max_length=1000)
    new_password: str = Field(max_length=1000)
    confirm_password: str = Field(max_length=1000)


class Me(BaseModel):
    username: str
    is_admin: bool
    # Whether this is the open-access guest (dev mode, no account configured).
    is_guest: bool
    # To send back in the X-CogMaps-CSRF header on every state-changing request.
    csrf_token: str


# ── Settings ──

class ProviderInfo(BaseModel):
    id: str
    label: str
    models: list[str]
    # Its API key is set, or (Ollama) its server answers.
    ready: bool


class QdrantSettings(BaseModel):
    host: str
    port: int
    # Whether the caller may change them (admins only).
    editable: bool


class Settings(BaseModel):
    llm_provider: str
    llm_model: str
    llm_ready: bool
    providers: list[ProviderInfo]
    device: str
    devices: list[str]
    qdrant: QdrantSettings


class SettingsUpdate(BaseModel):
    """Only the fields sent are changed."""
    llm_provider: str | None = None
    llm_model: str | None = None
    device: str | None = None
    qdrant_host: str | None = Field(default=None, max_length=255)
    qdrant_port: int | None = None


# ── Status ──

class ServiceStatus(BaseModel):
    qdrant: bool
    oxigraph: bool


class Health(BaseModel):
    status: str


# ── Collections and what was built from them ──

class CollectionSummary(BaseModel):
    # The Qdrant name, used in URLs.
    id: str
    # What the user sees: the name without the owner's prefix.
    label: str
    is_public: bool
    # Whether the caller may delete from it: their own, or public ones for admins.
    can_modify: bool


class OntologyInfo(BaseModel):
    id: str
    # "" for the collection's default ontology.
    name: str


class CollectionDetail(CollectionSummary):
    # None when Qdrant couldn't say.
    chunk_count: int | None
    ontologies: list[OntologyInfo]
    # False when Oxigraph is unreachable: ``ontologies`` is then unknown, not empty.
    ontologies_known: bool


class DocumentDay(BaseModel):
    # None for chunks stored without an ingestion date (very old ingestions).
    date: datetime.date | None
    chunks: int


class DocumentInfo(BaseModel):
    filename: str
    # All its chunks, whatever day they were added.
    chunks: int
    # The days its chunks were added, oldest first: more than one if it was added again.
    days: list[DocumentDay]


class DocumentsDeleted(BaseModel):
    documents: int
    chunks: int


class DeletionReport(BaseModel):
    # What was done, step by step, for the user to read.
    steps: list[str]


class SeedSummary(BaseModel):
    id: str
    triples: int
    # Entities in its semantic index; None if it has none.
    indexed_entities: int | None


# ── Ask ──

class AskRequest(BaseModel):
    collection: str = Field(min_length=1, max_length=255)
    question: str = Field(min_length=1, max_length=4000)
    # Chunks found by similarity to the question, and new chunks the graph adds.
    num_similar: int = Field(default=5, ge=0, le=20)
    num_graph: int = Field(default=5, ge=0, le=20)


class Reference(BaseModel):
    # What the answer cites: [Chunk 1] is number 1.
    number: int
    filename: str
    chunk_number: int
    text: str
    # How it was found: "similarity", "graph", or both.
    found_by: list[str]
    # The graph methods that ranked it (spectral attention, semantic bridge…).
    methods: list[str]
    # Similarity to the question; None for chunks the graph alone found.
    score: float | None
    # False when the context limit left it out of what the language model read.
    in_context: bool


class AskContext(BaseModel):
    """The references found for a question; ask for its answer with ``id``."""
    id: str
    question: str
    collection: str
    references: list[Reference]


class AnswerDelta(BaseModel):
    """The next piece of the answer, to append to the previous ones."""
    type: Literal["delta"] = "delta"
    text: str


class AnswerDone(BaseModel):
    """The answer is complete: the whole of it, as written."""
    type: Literal["done"] = "done"
    id: str
    # Markdown, citing references as [Chunk N].
    answer: str
    # The model that wrote it.
    model: str


class AnswerFailed(BaseModel):
    """The answer could not be finished; the pieces already sent are not to be kept."""
    type: Literal["error"] = "error"
    error: ErrorDetail


# One event of the answer's stream: deltas, then ``done`` or ``error``.
AnswerEvent = Annotated[AnswerDelta | AnswerDone | AnswerFailed, Field(discriminator="type")]


class LLMCall(BaseModel):
    """One language model request and its EcoLogits impact estimate (None: not estimated)."""
    timestamp: str
    model: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    latency_s: float
    energy_kwh: float | None
    gwp_kgco2eq: float | None
    adpe_kgsbeq: float | None
    pe_mj: float | None
    wcf_l: float | None
