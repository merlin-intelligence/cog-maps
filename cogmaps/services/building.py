"""Building ontologies (the Build ontology page): domain guidance, builds, reasoning runs, backups.

The jobs themselves run on the ontology job runner (:mod:`cogmaps.services.ontology_jobs`);
this module checks what a launch needs, and reads what the page shows. Callers check
access rights first: the collection must be one the user may change.
"""
from __future__ import annotations

import os
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from cogmaps.config import api_key_for_model, domain_discovery_model, oxigraph_url
from cogmaps.ontology import cleanup
from cogmaps.ontology.olaf_config import (
    alignment_path_for,
    list_backups,
    ontology_id_for,
    ontology_name_of,
    sanitize_ontology_id,
    ttl_path_for,
)
from cogmaps.services import backend, ontology_jobs
from cogmaps.services.ontology_search import agent_model
from cogmaps.services.resources import ontology_job_store

if TYPE_CHECKING:
    from cogmaps.core.llm_impacts import LLMCallImpact
    from cogmaps.services.settings import UserSettings

DOMAIN_MODES = ("none", "llm", "manual")
# A backup's id: its file name, a timestamp (save_backup).
_BACKUP_ID = re.compile(r"^\d{8}-\d{6}$")

# Starting point of guidelines written by hand: the shape of the generated ones.
GUIDELINES_TEMPLATE = """When analyzing <your domain> text, systematically identify and extract:
1. **<First dimension> (`owl:Class` subClassOf <ParentClass>):**
   Candidate concepts: <Concept A>, <Concept B>, <Concept C>.
   Expected relations: <relationA>, <relationB>.
2. **<Second dimension> (`owl:Class` subClassOf <ParentClass>):**
   Candidate concepts: ...
3. **Key Institutions & Specific Named Individuals (`owl:NamedIndividual`):**
   Concrete named entities with unique identity, e.g. <entity categories>.
   Use `individual_create` with the URI of the `owl:Class` this entity is an instance of.

### Cross-Pillar Relationships & Interconnections:
- <theme linking two dimensions>
"""


class BuildError(Exception):
    """``reason``: busy, exists, invalid_input, not_found, model_unsupported, llm_unavailable,
    discovery_failed, restore_failed."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


# ── Ontologies ──

def origin(collection: str, ontology_id: str) -> str:
    """How the ontology was made: "merge" (two merged), "edit" (a copy to edit by chat) or "build"."""
    store = ontology_job_store()
    for kind in ("merge", "edit"):
        if store.latest_job_for(collection, kind, ontology_id):
            return kind
    return "build"


def ontologies(collection: str) -> list[dict[str, Any]]:
    """The collection's ontologies, its default one first: {id, name, origin, has_content, busy}."""
    graphs = set(backend.oxigraph_graphs())
    return [
        {"id": oid, "name": ontology_name_of(collection, oid), "origin": origin(collection, oid),
         "has_content": f"urn:olaf:{oid}" in graphs, "busy": busy(collection, oid)}
        for oid in ontology_jobs.collection_ontologies(collection, list(graphs))
    ]


def new_ontology_id(collection: str, name: str) -> str:
    """The id of a new ontology of the collection named ``name``; refused if the name gives none."""
    ontology_id = ontology_id_for(collection, name)
    if ontology_id == sanitize_ontology_id(collection):
        raise BuildError("invalid_input", "Name the new ontology: letters or digits.")
    return ontology_id


def seeds() -> list[str]:
    """The seed ontologies loaded in Oxigraph, which builds can reuse terms from."""
    return cleanup.seed_ids_from(backend.oxigraph_graphs())


# Ontologies a chat edit is changing (applying changes, or undoing them): no job may start meanwhile.
_writing: set[tuple[str, str]] = set()
_writing_lock = threading.Lock()


def busy(collection: str, ontology_id: str) -> bool:
    """A job runs on the ontology, or a chat edit is changing it."""
    return (collection, ontology_id) in _writing or ontology_jobs.ontology_busy(collection, ontology_id)


def check_free(collection: str, ontology_id: str) -> None:
    if busy(collection, ontology_id):
        raise BuildError("busy", "A job is already running on this ontology: wait for it to end.")


@contextmanager
def writing(collection: str, ontology_id: str) -> Iterator[None]:
    """Hold the ontology while a chat edit changes it: refused (busy) if a job or an edit runs."""
    with _writing_lock:
        check_free(collection, ontology_id)
        _writing.add((collection, ontology_id))
    try:
        yield
    finally:
        with _writing_lock:
            _writing.discard((collection, ontology_id))


def new_free_ontology_id(collection: str, name: str) -> str:
    """The id of a new ontology named ``name`` that doesn't exist yet: merges and copies don't extend."""
    ontology_id = new_ontology_id(collection, name)
    if any(o["id"] == ontology_id for o in ontologies(collection)):
        raise BuildError("exists", f"The collection already has an ontology named “{name.strip()}”: "
                                   "choose another name.")
    return ontology_id


def _agent_model(settings: UserSettings) -> str:
    chosen = agent_model(settings)
    if (problem := chosen.problem()) is not None:
        raise BuildError(problem.reason, str(problem))
    assert chosen.id is not None
    return chosen.id


# ── Domain guidance ──

def discovery_model() -> tuple[str, bool]:
    """The model domain discovery runs with (set by the server), and whether its key is set."""
    model = domain_discovery_model()
    return model, bool(api_key_for_model(model))


def guidance(collection: str) -> dict[str, Any]:
    """The collection's domain guidance: the discovered blueprint, the hand-written text."""
    from cogmaps.ontology.domain_discovery import load_blueprint, load_manual_guidelines
    from cogmaps.ontology.prompts import format_domain_guidelines

    blueprint = load_blueprint(collection)
    return {
        "blueprint": None if blueprint is None else {
            "inferred_domain": blueprint.inferred_domain,
            "epistemological_nature": blueprint.epistemological_nature,
            "generated_at": blueprint.generated_at,
            "source_document_count": blueprint.source_document_count,
            "edited": bool(blueprint.guidelines and blueprint.guidelines.strip()),
            "text": format_domain_guidelines(blueprint),
        },
        "manual": load_manual_guidelines(collection),
        "template": GUIDELINES_TEMPLATE,
    }


def save_blueprint_text(collection: str, text: str) -> None:
    """Replace the discovered guidelines' text with ``text`` (empty: back to the generated text)."""
    from cogmaps.ontology.domain_discovery import load_blueprint, save_blueprint

    blueprint = load_blueprint(collection)
    if blueprint is None:
        raise BuildError("not_found", "Nothing discovered yet: run the discovery first.")
    blueprint.guidelines = text.strip() or None
    save_blueprint(collection, blueprint)


def save_manual(collection: str, text: str) -> None:
    from cogmaps.ontology.domain_discovery import save_manual_guidelines

    save_manual_guidelines(collection, text.strip())


def discover(collection: str, settings: UserSettings, record: Callable[[LLMCallImpact], None]) -> None:
    """Profile the collection and have the discovery model write its domain blueprint (replaces it)."""
    from cogmaps.core.llm_impacts import record_llm_impacts
    from cogmaps.ontology.domain_discovery import discover_domain
    from cogmaps.qdrant.store import QdrantStore

    model, ready = discovery_model()
    if not ready:
        raise BuildError("llm_unavailable", f"No API key is configured for the discovery model, {model}.")
    try:
        with record_llm_impacts(record):
            discover_domain(QdrantStore(settings.qdrant_host, settings.qdrant_port), collection,
                            model=model, force=True)
    except Exception as e:  # noqa: BLE001 — the model or Qdrant: reported to the page
        raise BuildError("discovery_failed", f"The domain discovery failed: {e}") from e


# ── Jobs ──

def start_build(
    settings: UserSettings, collection: str, ontology_id: str, *,
    documents: list[str], domain_mode: str, seed_ids: list[str],
) -> str:
    """Build (or extend) the ontology from the chunks of ``documents``; returns the job id."""
    from cogmaps.ontology.domain_discovery import load_blueprint

    if origin(collection, ontology_id) != "build":
        raise BuildError("invalid_input", "This ontology was merged or copied: builds don't extend it.")
    if domain_mode not in DOMAIN_MODES:
        raise BuildError("invalid_input", f"Unknown domain guidance: {domain_mode}.")
    if not documents:
        raise BuildError("invalid_input", "Select at least one document.")
    known = set(backend.collection_filenames(settings.qdrant_host, settings.qdrant_port, collection))
    if unknown := [d for d in documents if d not in known]:
        raise BuildError("invalid_input", f"Not in this collection: {', '.join(unknown[:3])}.")
    if unknown := [s for s in seed_ids if s not in seeds()]:
        raise BuildError("invalid_input", f"Unknown seed ontologies: {', '.join(unknown[:3])}.")
    model = _agent_model(settings)
    # A build discovers the domain itself only when nothing was discovered yet.
    if domain_mode == "llm" and load_blueprint(collection) is None and not discovery_model()[1]:
        raise BuildError("llm_unavailable", f"No API key is configured for the discovery model, "
                                            f"{discovery_model()[0]}: pick another domain guidance.")
    check_free(collection, ontology_id)
    return ontology_jobs.launch_build(
        qdrant_host=settings.qdrant_host, qdrant_port=settings.qdrant_port,
        collection=collection, ontology_id=ontology_id, doc_filenames=documents, model=model,
        domain_mode=domain_mode, seed_ids=list(dict.fromkeys(seed_ids)),
    )


def start_reasoning(settings: UserSettings, collection: str, ontology_id: str, options: dict[str, Any]) -> str:
    """Check and repair the ontology with the reasoner and the reasoning agent; returns the job id."""
    if f"urn:olaf:{ontology_id}" not in backend.oxigraph_graphs():
        raise BuildError("invalid_input", "This ontology has no content yet: build it first.")
    model = _agent_model(settings)
    check_free(collection, ontology_id)
    return ontology_jobs.launch_reasoning(
        qdrant_host=settings.qdrant_host, qdrant_port=settings.qdrant_port,
        collection=collection, ontology_id=ontology_id, model=model, **options,
    )


def start_merge(
    settings: UserSettings, collection: str, ontology_id: str, *,
    reference: tuple[str, str], other: tuple[str, str], min_confidence: float,
) -> str:
    """Merge ``other`` into ``reference`` ((collection, id) each, sources unchanged) as the new
    ontology ``ontology_id``; returns the job id."""
    if reference == other:
        raise BuildError("invalid_input", "Pick two different ontologies to merge.")
    model = _agent_model(settings)
    check_free(collection, ontology_id)
    return ontology_jobs.launch_merge(
        qdrant_host=settings.qdrant_host, qdrant_port=settings.qdrant_port,
        collection=collection, ontology_id=ontology_id,
        reference=reference[1], reference_collection=reference[0],
        other=other[1], other_collection=other[0],
        model=model, min_confidence=min_confidence,
    )


def start_copy(settings: UserSettings, collection: str, ontology_id: str, *, source: tuple[str, str]) -> str:
    """Copy ``source`` ((collection, id), left unchanged) into the new ontology ``ontology_id``, to
    edit it by chat; returns the job id."""
    check_free(collection, ontology_id)
    return ontology_jobs.launch_copy(
        qdrant_host=settings.qdrant_host, qdrant_port=settings.qdrant_port,
        collection=collection, ontology_id=ontology_id, source=source[1], source_collection=source[0],
    )


def alignment(collection: str, ontology_id: str) -> str:
    """The SSSOM alignment a merge wrote: the correspondences it found between its two sources."""
    path = alignment_path_for(collection, ontology_id)
    if not os.path.exists(path):
        raise BuildError("not_found", "This ontology has no alignment: it was not merged.")
    with open(path, encoding="utf-8") as f:
        return f.read()


def latest_jobs(collection: str, ontology_id: str) -> dict[str, dict]:
    """The ontology's latest job of each kind (build, merge, edit, reasoning) it has had."""
    store = ontology_job_store()
    return {kind: job for kind in ontology_jobs.JOB_KINDS
            if (job := store.latest_job_for(collection, kind, ontology_id))}


def defaults(collection: str, ontology_id: str) -> dict[str, Any]:
    """What the next build of the ontology starts from: its latest build's choices."""
    from cogmaps.ontology.runner import build_domain_mode, build_seed_ids

    store = ontology_job_store()
    return {"domain_mode": build_domain_mode(store, collection, ontology_id),
            "seed_ids": build_seed_ids(store, collection, ontology_id)}


def llm_calls(collection: str, ontology_id: str) -> list[dict]:
    """The LLM requests of the ontology's latest jobs (as ``LLMCallImpact.to_dict()``).

    Read back through :class:`LLMCallImpact`: calls recorded before a field existed
    (``cached_tokens``) get its default.
    """
    from cogmaps.core.llm_impacts import LLMCallImpact

    store = ontology_job_store()
    return [
        LLMCallImpact.from_dict(call).to_dict()
        for job in latest_jobs(collection, ontology_id).values() for call in store.get_llm_calls(job["id"])
    ]


# ── Backups ──

def backups(collection: str, ontology_id: str) -> list[str]:
    """The ids of the ontology's backups (taken before reasoning runs and chat edits), latest first."""
    return [p.stem for p in list_backups(collection, ontology_id) if _BACKUP_ID.match(p.stem)]


def backup_ttl(collection: str, ontology_id: str, backup_id: str) -> str:
    path = next((p for p in list_backups(collection, ontology_id) if p.stem == backup_id), None)
    if not _BACKUP_ID.match(backup_id) or path is None:
        raise BuildError("not_found", "Backup not found.")
    return path.read_text(encoding="utf-8")


def restore_backup(collection: str, ontology_id: str, backup_id: str) -> None:
    """Replace the ontology's graph in Oxigraph with the backup (its semantic index is left as is)."""
    from cogmaps.ontology.olaf_config import restore_oxigraph_graph

    ttl = backup_ttl(collection, ontology_id, backup_id)
    with writing(collection, ontology_id):
        try:
            restore_oxigraph_graph(ontology_id, ttl, oxigraph_url())
        except Exception as e:  # noqa: BLE001 — Oxigraph: reported to the page
            raise BuildError("restore_failed", f"The restore failed: {e}") from e
        write_ttl_file(collection, ontology_id, ttl)
    ontology_changed()


def write_ttl_file(collection: str, ontology_id: str, ttl: str) -> None:
    """Keep the ontology's on-disk fallback copy in step with Oxigraph."""
    path = ttl_path_for(collection, ontology_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(ttl)


def ontology_changed() -> None:
    """Call once an ontology's graph changed outside a job: the cached reads are out of date."""
    from cogmaps.services import ontologies

    backend.clear_oxigraph_caches()
    ontologies.turtle.clear()
