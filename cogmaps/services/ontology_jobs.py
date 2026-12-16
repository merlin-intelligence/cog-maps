"""Ontology jobs (build, merge, copy-to-edit, reasoning): what can be launched, and launching it.

Each ``launch_*`` function records the job in the ontology job store and queues
it on the runner; it returns the job id. Callers check access rights first:
these functions trust the collection and ontologies they are given.
"""
from __future__ import annotations

import uuid

from cogmaps.config import model_provider
from cogmaps.ontology.olaf_config import collection_ontology_ids, sanitize_ontology_id
from cogmaps.ontology.runner import build_seed_ids
from cogmaps.services.resources import ontology_job_runner, ontology_job_store
from cogmaps.services.settings import LLMSettings

# Job types, with their display names.
JOB_KINDS = {"build": "ontology build", "merge": "merge", "edit": "copy", "reasoning": "reasoning"}


def api_key_env_for(model: str) -> str:
    """The environment variable holding the API key ``model`` needs."""
    return "MISTRAL_API_KEY" if model_provider(model) == "mistral" else "SCALEWAY_API_KEY"


def api_key_for(model: str, settings: LLMSettings) -> str:
    """The API key ``model`` needs, from the user's LLM settings (empty if not set)."""
    return settings.mistral_api_key if model_provider(model) == "mistral" else settings.scaleway_api_key


def collection_ontologies(qdrant_collection: str, graphs: list[str]) -> list[str]:
    """Ids of a collection's ontologies, its default one first.

    Includes those of builds not exported to Oxigraph yet (running, or failed
    before their first concept).
    """
    return list(dict.fromkeys([
        sanitize_ontology_id(qdrant_collection),
        *collection_ontology_ids(qdrant_collection, graphs),
        *ontology_job_store().ontology_ids_for(qdrant_collection),
    ]))


def ontology_sources(visible_collections: list[str], graphs: list[str]) -> dict[str, str]:
    """Ontology id → its collection, for every ontology of the given (visible) collections.

    These are the ontologies a merge or a copy-to-edit can start from.
    """
    return {oid: qname for qname in visible_collections for oid in collection_ontology_ids(qname, graphs)}


def _submit(qdrant_host: str, qdrant_port: int, **job) -> str:
    job_id = str(uuid.uuid4())
    ontology_job_store().create_job(job_id=job_id, **job)
    ontology_job_runner(qdrant_host, qdrant_port).submit(job_id)
    return job_id


def launch_build(
    *,
    qdrant_host: str,
    qdrant_port: int,
    collection: str,
    ontology_id: str,
    doc_filenames: list[str],
    model: str,
    domain_mode: str,
    seed_ids: list[str],
) -> str:
    """Build (or extend) ``ontology_id`` from the chunks of the given documents.

    ``domain_mode`` is ``"none"``, ``"llm"`` (discovered blueprint) or ``"manual"``.
    """
    return _submit(
        qdrant_host, qdrant_port,
        collection=collection,
        ontology_id=ontology_id,
        doc_filenames=doc_filenames,
        llm_provider=model_provider(model),
        llm_model=model,
        use_domain_discovery=domain_mode != "none",
        options={"seed_ids": seed_ids, "domain_mode": domain_mode},
    )


def launch_merge(
    *,
    qdrant_host: str,
    qdrant_port: int,
    collection: str,
    ontology_id: str,
    reference: str,
    reference_collection: str,
    other: str,
    other_collection: str,
    model: str,
    min_confidence: float,
) -> str:
    """Merge ``other`` into ``reference`` as the new ontology ``ontology_id`` (sources unchanged)."""
    store = ontology_job_store()
    return _submit(
        qdrant_host, qdrant_port,
        collection=collection,
        ontology_id=ontology_id,
        doc_filenames=[],
        llm_provider=model_provider(model),
        llm_model=model,
        job_type="merge",
        options={
            "reference": reference, "other": other,
            "reference_collection": reference_collection,
            "other_collection": other_collection,
            "min_confidence": min_confidence,
            # What the reasoning on the merged ontology works with.
            "seed_ids": list(dict.fromkeys(
                seed
                for oid, coll in ((reference, reference_collection), (other, other_collection))
                for seed in build_seed_ids(store, coll, oid)
            )),
        },
    )


def launch_copy(
    *,
    qdrant_host: str,
    qdrant_port: int,
    collection: str,
    ontology_id: str,
    source: str,
    source_collection: str,
) -> str:
    """Copy ``source`` into the new ontology ``ontology_id``, to edit it by chat."""
    return _submit(
        qdrant_host, qdrant_port,
        collection=collection,
        ontology_id=ontology_id,
        doc_filenames=[],
        llm_provider="",
        llm_model="",
        job_type="edit",
        options={
            "source": source, "source_collection": source_collection,
            "seed_ids": build_seed_ids(ontology_job_store(), source_collection, source),
        },
    )


def launch_reasoning(
    *,
    qdrant_host: str,
    qdrant_port: int,
    collection: str,
    ontology_id: str,
    model: str,
    max_rounds: int,
    fix_orphans: bool,
    dedup: bool,
    enrich_disjointness: bool,
    infer: bool,
    review_inferences: bool,
) -> str:
    """Check and repair ``ontology_id`` with the reasoner and the reasoning agent."""
    return _submit(
        qdrant_host, qdrant_port,
        collection=collection,
        ontology_id=ontology_id,
        doc_filenames=[],
        llm_provider=model_provider(model),
        llm_model=model,
        job_type="reasoning",
        options={
            "max_rounds": int(max_rounds), "fix_orphans": fix_orphans, "dedup": dedup,
            "enrich_disjointness": enrich_disjointness, "infer": infer,
            "review_inferences": infer and review_inferences,
        },
    )


def ontology_busy(collection: str, ontology_id: str) -> bool:
    """Whether a job is pending or running on this ontology."""
    latest = ontology_job_store().latest_job_for(collection, ontology_id=ontology_id)
    return latest is not None and latest["status"] in ("running", "pending")
