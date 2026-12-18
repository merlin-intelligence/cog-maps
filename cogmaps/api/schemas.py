"""Request and response bodies of the API (the front end's types are generated from them)."""
from __future__ import annotations

import datetime
from typing import Annotated, Any, Literal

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


# ── Graph explorer ──

class GraphRequest(BaseModel):
    collection: str = Field(min_length=1, max_length=255)
    prompt: str = Field(max_length=2000, description="A concept, question or assertion to explore.")


class GraphNode(BaseModel):
    # -1 for the prompt; otherwise the chunk's index in the similarity graph.
    id: int
    label: str
    kind: Literal["prompt", "chunk"]
    # Corpus text (or the prompt): plain text, never HTML.
    text: str
    color: str
    size: int | None = None
    filename: str | None = None
    chunk_number: int | str | None = None
    # Selection methods that picked this chunk (methods graph only).
    methods: list[str] = []


class GraphEdge(BaseModel):
    source: int
    target: int
    # Cosine similarity; null for a link from the prompt to a chunk it retrieved first.
    weight: float | None = None


class GraphData(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class RankedChunk(BaseModel):
    rank: int
    filename: str
    chunk_number: int | str | None
    text: str
    methods: list[str]
    # How many of the three selection methods picked it.
    score: int
    # Its most frequent nouns.
    themes: list[str]


class DocumentColor(BaseModel):
    filename: str
    color: str


GraphFileKind = Literal["graph_html", "methods_html", "eigenvalues_png", "analysis_txt", "data_xlsx"]


class GraphFile(BaseModel):
    kind: GraphFileKind
    filename: str


class GraphExploration(BaseModel):
    id: str
    collection: str
    prompt: str
    # Every retrieved chunk, coloured by document.
    graph: GraphData
    # Only the chunks a selection method picked, coloured by method.
    methods_graph: GraphData
    # Sorted eigenvalues of the graph's normalised Laplacian.
    eigenvalues: list[float]
    ranked_chunks: list[RankedChunk]
    documents: list[DocumentColor]
    method_colors: dict[str, str]
    files: list[GraphFile]


# ── Corpus analysis ──

class DocumentTypeCount(BaseModel):
    # The file extension, upper case: PDF, DOCX…
    type: str
    count: int


class LengthStats(BaseModel):
    # In characters.
    mean: float
    std: float
    min: float
    max: float


class AnalysedDocument(BaseModel):
    title: str
    type: str
    # In characters.
    length: int
    # Its topic cluster, and its place on the topic map (first two principal
    # components of the embeddings); null when it has no embedding.
    cluster: int | None
    x: float | None
    y: float | None


class TopicCluster(BaseModel):
    index: int
    # Its most characteristic terms (TF-IDF), joined.
    label: str
    terms: list[str]
    size: int


class TopicModel(BaseModel):
    k: int
    # Cosine silhouette of the clustering, from -1 to 1: higher is better separated.
    silhouette: float
    clusters: list[TopicCluster]


class DuplicatePair(BaseModel):
    a: str
    b: str
    # Cosine similarity of the two documents' embeddings.
    score: float


class CorpusAnalysis(BaseModel):
    collection: str
    # Documents in the collection, and how many were analysed (a sample above the cap).
    documents_total: int
    analysed: int
    # Analysed documents without an embedding: left out of topics and similarity.
    missing_vectors: int
    types: list[DocumentTypeCount]
    lengths: LengthStats
    documents: list[AnalysedDocument]
    # Null with fewer than 3 documents with an embedding.
    topics: TopicModel | None
    near_duplicate_threshold: float
    near_duplicates: list[DuplicatePair]
    has_wordcloud: bool


# ── Enrich corpus (ingestion) ──

CollectionName = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,62}$")]
JobStatus = Literal["pending", "running", "done", "failed"]


class IngestOptions(BaseModel):
    # Extensions (lower case, without the dot) the upload accepts.
    upload_extensions: list[str]
    # Cap on one upload, all files together.
    max_upload_mb: int
    ocr_available: bool
    # Admins only: create public collections.
    can_create_public: bool
    # Where documents are embedded (the user's settings).
    device: str


class IngestTarget(BaseModel):
    """An existing collection (``collection``, its id), or a new one (``name``)."""

    collection: str | None = Field(default=None, min_length=1, max_length=255)
    name: CollectionName | None = None
    # For a new collection: visible to everyone (admins only).
    public: bool = False


class ResumeRequest(BaseModel):
    collection: str = Field(min_length=1, max_length=255)


class IngestJob(BaseModel):
    id: str
    status: JobStatus
    collection: str
    # The collection's name as the user sees it.
    collection_label: str
    is_public: bool
    created_at: datetime.datetime
    updated_at: datetime.datetime
    # Files processed so far, out of ``progress_total`` (0 until the files are listed).
    progress_current: int
    progress_total: int


class JobLogLine(BaseModel):
    id: int
    message: str


class IngestJobProgress(BaseModel):
    job: IngestJob
    # Log lines after the ``after`` cursor sent, oldest first: pass the last id back.
    logs: list[JobLogLine]


class CollectionIngestState(BaseModel):
    collection: str
    # The collection's latest ingestion, finished or not.
    latest_job: IngestJob | None
    # Whether the caller's earlier ingestions into it can be resumed.
    resumable: bool


# ── Explore ontology ──

class OntologySummary(BaseModel):
    collection: str
    collection_label: str
    is_public: bool
    id: str
    # "" for the collection's default ontology.
    name: str


class SparqlRequest(BaseModel):
    query: str = Field(min_length=1, max_length=20_000)


class SparqlResult(BaseModel):
    # table: SELECT; boolean: ASK; graph: CONSTRUCT or DESCRIBE, as Turtle.
    kind: Literal["table", "boolean", "graph"]
    variables: list[str] = []
    # One {variable: {type, value, datatype?, xml:lang?}} per row, as SPARQL JSON results give them.
    rows: list[dict[str, dict[str, str]]] = []
    boolean: bool | None = None
    turtle: str = ""
    # Whether rows (or Turtle) were left out past the limit.
    truncated: bool = False
    max_rows: int


class SearchModel(BaseModel):
    """The session's model (picked in the header), as the ontology search agent would use it."""
    model: str
    # It can call tools, which the agent needs.
    supported: bool
    # Its provider's API key is configured.
    ready: bool
    # Why the agent can't use it; None when it can.
    problem: str | None


class OntologyQuestion(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class OntologyGraphNode(BaseModel):
    # The entity's URI.
    id: str
    label: str
    kind: Literal["class", "individual"]
    # Comment, definition, alternative labels, attribute values, source chunks.
    details: list[str]
    # Used by the agent for the answer.
    highlighted: bool


class OntologyGraphEdge(BaseModel):
    source: str
    target: str
    label: str
    # subclass: rdfs:subClassOf; relation: an object property; inferred: added by the reasoner.
    kind: Literal["subclass", "relation", "inferred"]


class OntologyGraphData(BaseModel):
    nodes: list[OntologyGraphNode]
    edges: list[OntologyGraphEdge]


class TurnChunk(BaseModel):
    id: str
    filename: str
    chunk_number: int
    text: str
    # Cited in the answer (else only read by the agent).
    cited: bool


class TurnSparqlQuery(BaseModel):
    query: str
    ok: bool
    # The start of its result, or the error.
    result: str


class TurnToolCall(BaseModel):
    # name(arg='value', …)
    call: str
    ok: bool


class OntologyTurn(BaseModel):
    """A question asked of an ontology, its answer, and what the agent used for it."""
    question: str
    # Markdown, citing chunks as [chunk <id>, doc <name>].
    answer: str
    model: str
    # The URIs of the ontology's entities the agent used.
    focus: list[str]
    # Those entities and their direct neighbours; the entities alone. None: none used, or graph_error.
    graph: OntologyGraphData | None
    focus_graph: OntologyGraphData | None
    graph_error: str | None
    chunks: list[TurnChunk]
    sparql_queries: list[TurnSparqlQuery]
    tool_calls: list[TurnToolCall]


class OntologyConversation(BaseModel):
    turns: list[OntologyTurn]
    # A question is being answered.
    running: bool


class SearchLog(BaseModel):
    """What the agent is doing."""
    type: Literal["log"] = "log"
    message: str


class SearchDone(BaseModel):
    """The answer, with what the agent used for it."""
    type: Literal["done"] = "done"
    turn: OntologyTurn


class SearchFailed(BaseModel):
    type: Literal["error"] = "error"
    error: ErrorDetail


# One event of a search's stream: logs, then ``done`` or ``error``.
SearchEvent = Annotated[SearchLog | SearchDone | SearchFailed, Field(discriminator="type")]


class SeedUrlRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
    # Default: derived from the URL by OLAF, then it must be new. An existing id replaces that seed.
    seed_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]{1,64}$")
    # Default: guessed from the Content-Type or the content.
    format: Literal["ttl", "xml", "nt", "n3", "jsonld"] | None = None


class SeedTask(BaseModel):
    id: str
    kind: Literal["load", "reindex"]
    seed_id: str | None
    # The file name or URL loaded ("" for a reindex).
    source: str
    status: Literal["running", "done", "failed"]
    started_at: datetime.datetime
    # OLAF's report once done, or why it failed.
    message: str


# ── Build ontology ──

OntologyOrigin = Literal["build", "merge", "edit"]
BuildJobKind = Literal["build", "merge", "edit", "reasoning"]
DomainMode = Literal["none", "llm", "manual"]


class BuildOntology(BaseModel):
    id: str
    # "" for the collection's default ontology.
    name: str
    # build: from documents; merge: two ontologies merged; edit: a copy edited by chat.
    origin: OntologyOrigin
    # Already in Oxigraph (a build that failed before its first concept has none).
    has_content: bool
    # A job is running on it.
    busy: bool


class DiscoveryModel(BaseModel):
    """The model domain discovery runs with: set on the server, not by the user."""
    model: str
    ready: bool


class BuildCollection(BaseModel):
    """What building an ontology of a collection starts from."""
    collection: str
    ontologies: list[BuildOntology]
    # The collection's documents, which a build reads.
    documents: list[str]
    # The seed ontologies loaded, which a build can reuse terms from.
    seeds: list[str]
    discovery: DiscoveryModel


class DomainBlueprint(BaseModel):
    inferred_domain: str
    epistemological_nature: str
    generated_at: str | None
    # Documents in the collection when it was discovered.
    source_document_count: int | None
    # Its text was edited by hand.
    edited: bool
    # The guidelines given to the agent (markdown).
    text: str


class DomainGuidance(BaseModel):
    """Optional text added to the building agent's prompt, to tailor it to the collection."""
    # Discovered by the LLM (then possibly edited), or None.
    blueprint: DomainBlueprint | None
    # Written by hand, or None.
    manual: str | None
    # Where hand-written guidelines can start from.
    template: str


class GuidanceText(BaseModel):
    text: str = Field(max_length=50_000)


class BuildJob(BaseModel):
    id: str
    kind: BuildJobKind
    status: JobStatus
    ontology_id: str
    # The model of its agent ("" for a copy).
    model: str
    created_at: datetime.datetime
    updated_at: datetime.datetime
    # Build: agent iterations; reasoning: steps (0 of 0 until known).
    progress_current: int
    progress_total: int
    # What it was launched with (seed_ids, domain_mode; reference/other; source; reasoning options).
    options: dict[str, Any]
    # What it did, once done: build {pending_chunks}; reasoning {changes, checks…}; merge {equivalent…}.
    result: dict[str, Any] | list[Any] | None


class BuildJobProgress(BaseModel):
    job: BuildJob
    # Log lines after the ``after`` cursor sent, oldest first: pass the last id back.
    logs: list[JobLogLine]


class OntologyBuildState(BaseModel):
    """One ontology on the Build page: its jobs, what a build defaults to, its backups."""
    ontology: BuildOntology
    # The latest job of each kind it has had.
    jobs: dict[str, BuildJob]
    # The latest build's choices, for the next one.
    domain_mode: DomainMode
    seed_ids: list[str]
    # Backups taken before reasoning runs and chat edits, latest first (ids are timestamps).
    backups: list[str]


class BuildRequest(BaseModel):
    """Build an existing ontology (extends it), or a new one named ``name``."""
    ontology_id: str | None = Field(default=None, max_length=255)
    name: str | None = Field(default=None, max_length=64)
    documents: list[str] = Field(min_length=1)
    domain_mode: DomainMode = "none"
    seed_ids: list[str] = []


class SourceOntology(BaseModel):
    """An ontology of a collection the caller can see: one to merge or copy."""
    collection: str = Field(min_length=1, max_length=255)
    id: str = Field(min_length=1, max_length=255)


class MergeRequest(BaseModel):
    """Merge ``other`` into ``reference`` as a new ontology named ``name`` (both left unchanged)."""
    name: str = Field(min_length=1, max_length=64)
    # Kept as it is: an entity of the other meaning the same thing is merged into its own.
    reference: SourceOntology
    other: SourceOntology
    # Correspondences the LLM is less sure of are only listed in the alignment, not applied.
    min_confidence: float = Field(default=0.7, ge=0.5, le=0.95)


class CopyRequest(BaseModel):
    """Copy ``source`` (left unchanged) into a new ontology named ``name``, to edit it by chat."""
    name: str = Field(min_length=1, max_length=64)
    source: SourceOntology


class ReasoningRequest(BaseModel):
    max_rounds: int = Field(default=3, ge=1, le=10)
    # Merge duplicate classes first.
    dedup: bool = True
    # Also connect classes and individuals linked to nothing.
    fix_orphans: bool = True
    # Declare disjoint sibling classes once consistent.
    enrich_disjointness: bool = True
    # Write in what the ontology entails, marked as inferred.
    infer: bool = True
    # Have the agent review each inference before it is written.
    review_inferences: bool = True


# ── Ontology editing (chat) ──

class EditChange(BaseModel):
    """A change the editing agent proposed, and what became of it."""
    id: int
    description: str
    reason: str
    status: Literal["proposed", "applied", "failed", "discarded", "undone"]
    # What applying it said (an error when it failed).
    result: str


class EditTurnView(BaseModel):
    request: str
    answer: str
    changes: list[EditChange]
    # The agent's reads: "tool(args) → result", one line each.
    tool_log: list[str]
    # Its applied changes can be undone (the last turn that applied some).
    undoable: bool


class EditChat(BaseModel):
    """The conversation with the editing agent about one ontology (kept per session)."""
    turns: list[EditTurnView]
    # The operation running: a request to the agent, applying changes, or undoing them.
    running: Literal["ask", "apply", "undo"] | None
    # The request being answered, until its turn arrives.
    request: str | None
    # The progress messages of the running (or last) operation.
    log: list[str]
    # Why the last operation failed.
    error: str | None


class EditRequest(BaseModel):
    request: str = Field(min_length=1, max_length=4000)


class ApplyRequest(BaseModel):
    # The ids of the last turn's proposed changes to apply; the others are discarded.
    changes: list[int] = Field(min_length=1)
