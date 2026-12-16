"""Deletes an ontology (or a global seed) and everything OLAF/cog-maps derived from it.

A collection can have several ontologies (see
:func:`cogmaps.ontology.olaf_config.ontology_id_for`), deleted one by one or all
at once.

Used by the Manage page (``pages/7_Manage.py``):
  - deleting an ontology never touches the Qdrant collection it was built from,
  - but deleting a Qdrant collection *does* cascade to delete its ontology —
    an ontology is meaningless without the source chunks it was extracted
    from, so leaving it behind would just be orphaned data.
  - seeds are global reference ontologies (shared across every ontology in
    the store, see OLAF's README) — deleting one is independent of any
    collection.

Runs OLAF's own CLI drop commands (``olaf drop <ontology_id>`` /
``olaf drop-seed <seed_id>``) through :mod:`cogmaps.ontology.olaf_cli`. Both
remove the Oxigraph graph and its semantic index (the ``olaf_index_{id}`` /
``olaf_index_seed_{id}`` Qdrant collection). The rest is cleaned up here
directly: the ``olaf_concepts_{id}`` collection an ontology built by an older
OLAF may still have, the locally cached Turtle export, the reasoning backups
and — when all of a collection's ontologies go — its cached domain blueprint (see
:mod:`cogmaps.ontology.domain_discovery`).
"""
from __future__ import annotations

import logging
import os
import shutil

from cogmaps.config import oxigraph_url as cfg_oxigraph_url
from cogmaps.ontology.domain_discovery import delete_blueprint
from cogmaps.ontology.olaf_cli import run_olaf, scratch_config_dir
from cogmaps.ontology.olaf_config import (
    LEGACY_CONCEPTS_PREFIX,
    alignment_path_for,
    backup_dir_for,
    collection_ontology_ids,
    ttl_path_for,
)
from cogmaps.ontology.oxigraph_client import is_reachable, list_graphs
from cogmaps.ontology.seeds import SEED_GRAPH_PREFIX
from cogmaps.qdrant.store import QdrantStore

logger = logging.getLogger(__name__)


def list_all_graphs() -> list[str]:
    """Named graph URIs in Oxigraph, or an empty list when Oxigraph is unreachable.

    Returns an empty list (rather than raising) so Qdrant-only views keep working
    when Oxigraph happens to be down.
    """
    url = cfg_oxigraph_url()
    if not is_reachable(url):
        return []
    try:
        return list_graphs(url)
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not list the Oxigraph graphs: %s", e)
        return []


def seed_ids_from(graphs) -> list[str]:
    """The seed ontology ids (``urn:olaf:seed:{id}``) among the named graphs ``graphs``, sorted."""
    return sorted(g[len(SEED_GRAPH_PREFIX):] for g in graphs if g.startswith(SEED_GRAPH_PREFIX))


def ontology_ids_for(collection: str) -> list[str]:
    """The collection's ontologies currently in Oxigraph, the default one first."""
    return collection_ontology_ids(collection, list_all_graphs())


def delete_ontology(collection: str, ontology_id: str, qdrant_host: str, qdrant_port: int) -> list[str]:
    """Drop one of the collection's ontologies: its Oxigraph graph + semantic index (and legacy
    concepts collection) + its chunk processing status + cached .ttl export + merge alignment + reasoning backups.

    The collection's domain blueprint is shared by all its ontologies: left in place.
    Returns human-readable status lines for each step actually performed.
    Raises ``RuntimeError`` if an ``olaf`` subprocess itself fails.
    """
    messages: list[str] = []

    with scratch_config_dir(
        qdrant_url=f"http://{qdrant_host}:{qdrant_port}", qdrant_collection=collection,
        ontology_id=ontology_id, ontology_name=collection,
    ) as config_dir:
        # --collection: also drops its progress through the chunks, so that an ontology
        # built again under the same name starts from every chunk.
        run_olaf(["drop", ontology_id, "--collection", collection], config_dir)
        messages.append(
            f"Ontology graph 'urn:olaf:{ontology_id}', its semantic index and its chunk processing status dropped."
        )

    store = QdrantStore(qdrant_host, qdrant_port)
    legacy_collection = f"{LEGACY_CONCEPTS_PREFIX}_{ontology_id}"
    if legacy_collection in store.list_collections():
        store.delete_collection(legacy_collection)
        messages.append(f"Legacy concepts collection '{legacy_collection}' deleted.")

    ttl_file = ttl_path_for(collection, ontology_id)
    if os.path.exists(ttl_file):
        os.remove(ttl_file)
        messages.append("Cached Turtle export removed.")

    alignment_file = alignment_path_for(collection, ontology_id)
    if os.path.exists(alignment_file):
        os.remove(alignment_file)
        messages.append("Merge alignment removed.")

    backup_dir = backup_dir_for(collection, ontology_id)
    if backup_dir.is_dir():
        shutil.rmtree(backup_dir)
        messages.append("Reasoning backups removed.")

    return messages


def delete_ontologies_for_collection(collection: str, qdrant_host: str, qdrant_port: int) -> list[str]:
    """Drop every ontology of the collection (see :func:`delete_ontology`) and its domain blueprint."""
    messages: list[str] = []
    for ontology_id in ontology_ids_for(collection):
        messages += delete_ontology(collection, ontology_id, qdrant_host, qdrant_port)
    if delete_blueprint(collection):
        messages.append("Domain blueprint removed.")
    return messages


def list_seed_ids() -> list[str]:
    """Global seed ontology ids currently loaded in Oxigraph (``urn:olaf:seed:{id}``).

    Seeds are shared across every ontology in the store — not scoped to any
    one Qdrant collection. Returns an empty list (rather than raising) when
    Oxigraph is unreachable, same reasoning as :func:`ontology_ids_for`.
    """
    return seed_ids_from(list_all_graphs())


def delete_seed(seed_id: str, qdrant_host: str, qdrant_port: int) -> list[str]:
    """Drop a global seed ontology graph and its semantic index via ``olaf drop-seed <seed_id>``."""
    with scratch_config_dir(qdrant_url=f"http://{qdrant_host}:{qdrant_port}") as config_dir:
        run_olaf(["drop-seed", seed_id], config_dir)
    return [f"Seed 'urn:olaf:seed:{seed_id}' and its semantic index dropped."]
