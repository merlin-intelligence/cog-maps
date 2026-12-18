"""BFS-style graph exploration of a Qdrant collection from a query prompt."""
from __future__ import annotations

import logging
from collections import deque

from qdrant_client import QdrantClient, models

from cogmaps.config import NEIGHBORS_TO_FETCH

logger = logging.getLogger(__name__)


def explore_graph_with_initial_set(
    collection_name: str,
    query_vector: list[float],
    client: QdrantClient,
    max_chunks: int,
    neighbors_to_fetch: int = NEIGHBORS_TO_FETCH,
) -> tuple[list, set]:
    """Variant used by the graph explorer page: returns (retrieved_points, initial_point_ids)."""
    collected_ids: set = set()
    frontier: deque = deque()

    initial = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=neighbors_to_fetch,
        with_payload=False,
    )
    for point in initial.points:
        if point.id not in collected_ids:
            collected_ids.add(point.id)
            frontier.append(point.id)
    initial_point_ids = collected_ids.copy()

    while frontier and len(collected_ids) < max_chunks:
        current_id = frontier.popleft()
        try:
            neighbors = client.query_points(
                collection_name=collection_name,
                query=current_id,
                limit=neighbors_to_fetch,
                query_filter=models.Filter(
                    must_not=[models.HasIdCondition(has_id=list(collected_ids))]
                ),
            )
            for point in neighbors.points:
                if point.id not in collected_ids and len(collected_ids) < max_chunks:
                    collected_ids.add(point.id)
                    frontier.append(point.id)
        except Exception:
            logger.warning(
                "BFS expansion from point %s failed; continuing with a partial graph.",
                current_id, exc_info=True,
            )

    retrieved = client.retrieve(
        collection_name=collection_name,
        ids=list(collected_ids),
        with_vectors=True,
        with_payload=True,
    )
    return retrieved, initial_point_ids
