"""Deleting what was ingested or built: documents, collections, ontologies and seeds.

Framework-independent. Each deletion clears the caches that read what it
changed, even when it fails halfway: a partial deletion changed the data too.
Callers check access rights first; these functions only refuse what would
break the data (a job still running, a backend that can't be checked).
"""
from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass

from cogmaps.ontology import cleanup
from cogmaps.ontology.domain_discovery import delete_blueprint
from cogmaps.ontology.olaf_config import collection_ontology_ids, ontology_name_of
from cogmaps.qdrant.store import QdrantStore
from cogmaps.services import backend
from cogmaps.services.resources import job_store, ontology_job_store

logger = logging.getLogger(__name__)


class ManageError(Exception):
    """A deletion was refused or failed; the message is safe to show to the user.

    ``reason`` says why: ``busy`` (a job is running on it), ``oxigraph_unavailable``
    (its ontologies can't be listed) or ``failed`` (a step raised).
    """

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class OntologyRef:
    id: str
    # "" for the collection's default ontology.
    name: str


def collection_ontologies(collection: str) -> list[OntologyRef]:
    """The collection's ontologies in Oxigraph, the default one first (cached read)."""
    return [
        OntologyRef(id=oid, name=ontology_name_of(collection, oid))
        for oid in collection_ontology_ids(collection, backend.oxigraph_graphs())
    ]


def seed_ids() -> list[str]:
    """The seed ontologies loaded in Oxigraph (cached read)."""
    return cleanup.seed_ids_from(backend.oxigraph_graphs())


def delete_documents(
    store: QdrantStore, collection: str, *, filename: str | None = None, date: datetime.date | None = None,
) -> dict[str, int]:
    """Delete one document (``filename``), the documents added on ``date``, or one document's
    chunks added on ``date``. Returns ``{filename: chunk_count}`` of what was deleted (empty if
    nothing matched).
    """
    if filename is None and date is None:
        raise ValueError("Give a filename, a date, or both.")
    day = date.isoformat() if date else None
    inventory = store.document_inventory(collection)
    if filename is not None:
        inventory = {filename: inventory[filename]} if filename in inventory else {}
    deleted = {
        name: (days.get(day, 0) if day else sum(days.values()))
        for name, days in inventory.items()
    }
    deleted = {name: chunks for name, chunks in deleted.items() if chunks}
    if not deleted:
        return {}
    try:
        if filename is None:
            store.delete_for_date(collection, date)
        elif date is None:
            store.delete_document(collection, filename)
        else:
            store.delete_document_on_date(collection, filename, date)
    finally:
        backend.clear_collection_caches()
    return deleted


def _refuse_if_busy(collection: str, ontology_id: str | None = None) -> None:
    if ontology_id is None and job_store().has_active_job(collection):
        raise ManageError("busy", "Documents are being added to this collection. "
                                  "Wait for the ingestion to finish, then try again.")
    if ontology_job_store().has_active_job(collection, ontology_id):
        raise ManageError("busy", "An ontology job is running on this "
                                  + ("ontology" if ontology_id else "collection")
                                  + ". Wait for it to finish, then try again.")


def delete_ontology(collection: str, ontology_id: str, qdrant_host: str, qdrant_port: int) -> list[str]:
    """Delete one of the collection's ontologies and forget its jobs. Returns the steps done.

    The collection itself is never touched, nor the domain blueprint its ontologies share.
    """
    _refuse_if_busy(collection, ontology_id)
    try:
        steps = cleanup.delete_ontology(collection, ontology_id, qdrant_host, qdrant_port)
    except Exception as e:
        logger.exception("Deleting ontology %r of %r failed", ontology_id, collection)
        raise ManageError("failed", f"The ontology could not be fully deleted: {e}") from e
    finally:
        backend.clear_oxigraph_caches()
    # Otherwise /build ontology/ still lists it, from its jobs.
    if ontology_job_store().delete_jobs_for(collection, ontology_id):
        steps.append("Its build, merge and reasoning runs forgotten.")
    return steps


def delete_collection(store: QdrantStore, collection: str) -> list[str]:
    """Delete a collection with its ontologies, their jobs and its domain blueprint.

    An ontology is meaningless without the chunks it was extracted from, so they go
    first; if that fails the collection is kept, so the deletion can be retried
    (deleting it anyway would leave ontologies no page can reach any more). The
    reverse never happens: deleting an ontology never touches its collection.
    """
    _refuse_if_busy(collection)
    if not backend.oxigraph_reachable():
        raise ManageError("oxigraph_unavailable",
                          "Oxigraph is unreachable: the collection's ontologies can't be checked, "
                          "so it was not deleted. Try again once Oxigraph is back.")
    steps: list[str] = []
    try:
        steps += cleanup.delete_ontologies_for_collection(collection, store.host, store.port)
    except Exception as e:
        logger.exception("Deleting the ontologies of %r failed", collection)
        raise ManageError("failed", f"The collection's ontologies could not be deleted, so the "
                                    f"collection was kept: {e}") from e
    finally:
        backend.clear_oxigraph_caches()
    if ontology_job_store().delete_jobs_for(collection):
        steps.append("Its ontology runs forgotten.")
    # delete_ontologies_for_collection removes it too, but a blueprint can exist without
    # any ontology (a discovery run, no build yet).
    try:
        if delete_blueprint(collection):
            steps.append("Domain blueprint removed.")
    except OSError as e:
        logger.warning("Could not delete the domain blueprint of %r", collection, exc_info=True)
        steps.append(f"The domain blueprint could not be removed: {e}")
    try:
        store.delete_collection(collection)
    except Exception as e:
        logger.exception("Deleting collection %r failed", collection)
        raise ManageError("failed", f"The collection could not be deleted: {e}") from e
    finally:
        backend.clear_collection_caches()
    steps.append("Collection and its vectors deleted.")
    return steps


def delete_seed(seed_id: str, qdrant_host: str, qdrant_port: int) -> list[str]:
    """Delete a global seed ontology and its semantic index."""
    try:
        return cleanup.delete_seed(seed_id, qdrant_host, qdrant_port)
    except Exception as e:
        logger.exception("Deleting seed %r failed", seed_id)
        raise ManageError("failed", f"The seed could not be fully deleted: {e}") from e
    finally:
        backend.clear_oxigraph_caches()
