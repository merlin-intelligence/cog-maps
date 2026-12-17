"""Cached reads of the Qdrant and Oxigraph backends, shared by every page.

One cached function per backend read, so that code changing the data can clear
the cache every reader uses (``clear_collection_caches``, ``clear_oxigraph_caches``).
"""
from __future__ import annotations

from cogmaps.config import oxigraph_url
from cogmaps.ontology.cleanup import list_all_graphs
from cogmaps.ontology.oxigraph_client import is_reachable
from cogmaps.ontology.seeds import SeedInfo, list_seeds
from cogmaps.qdrant.store import QdrantStore
from cogmaps.services.cache import ttl_cache


@ttl_cache(ttl=10)
def qdrant_reachable(host: str, port: int) -> bool:
    """Qdrant reachability, cached so every page load doesn't open a fresh TCP probe."""
    return QdrantStore.is_reachable(host, port)


@ttl_cache(ttl=10)
def oxigraph_reachable() -> bool:
    """Oxigraph reachability, cached like :func:`qdrant_reachable`."""
    return is_reachable(oxigraph_url())


@ttl_cache(ttl=15)
def oxigraph_graphs() -> list[str]:
    """All non-empty named graphs in Oxigraph (empty when Oxigraph is unreachable)."""
    return list_all_graphs()


@ttl_cache(ttl=30)
def oxigraph_seeds(qdrant_host: str, qdrant_port: int) -> list[SeedInfo]:
    """The seed ontologies with their size and indexed entity count."""
    return list_seeds(QdrantStore(qdrant_host, qdrant_port).client)


def clear_oxigraph_caches() -> None:
    """Call after adding, changing or deleting an ontology or a seed graph."""
    oxigraph_graphs.clear()
    oxigraph_seeds.clear()


@ttl_cache(ttl=60, max_entries=32)
def collection_filenames(qdrant_host: str, qdrant_port: int, collection: str) -> list[str]:
    """Distinct filenames in a Qdrant collection, sorted."""
    return sorted(QdrantStore(qdrant_host, qdrant_port).existing_filenames(collection))


@ttl_cache(ttl=120, max_entries=4)
def collection_documents(qdrant_host: str, qdrant_port: int, collection: str, max_docs: int):
    """Documents reconstructed from a collection's chunks (heavy: few entries kept)."""
    return QdrantStore(qdrant_host, qdrant_port).all_documents(collection, max_documents=max_docs)


@ttl_cache(ttl=60, max_entries=16)
def collection_inventory(qdrant_host: str, qdrant_port: int, collection: str) -> dict[str, dict[str, int]]:
    """Every document of a collection with its chunk count per ingestion day (see ``document_inventory``)."""
    return QdrantStore(qdrant_host, qdrant_port).document_inventory(collection)


def clear_collection_caches() -> None:
    """Call after ingesting into, deleting from or deleting a Qdrant collection."""
    collection_filenames.clear()
    collection_documents.clear()
    collection_inventory.clear()
    # Imported here: services.corpus reads its documents through this module.
    from cogmaps.services import corpus

    corpus.analyse.clear()
    corpus.wordcloud_png.clear()
