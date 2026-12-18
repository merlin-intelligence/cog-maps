"""Analysing a collection's corpus: what the Analyse corpus page shows.

Framework-independent. Documents are rebuilt from their chunks
(:func:`backend.collection_documents`, a sample above ``MAX_ANALYSIS_DOCUMENTS``);
the analysis returns data for a front end to chart, and the word cloud is an image.
Both are cached per collection, and dropped whenever a collection changes
(:func:`backend.clear_collection_caches`).
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field

from cogmaps.config import max_analysis_documents
from cogmaps.services import backend
from cogmaps.services.cache import ttl_cache

# scikit-learn, pandas, nltk and wordcloud are imported on first use, not with the
# web API: importing them takes long on a cold disk.

logger = logging.getLogger(__name__)

# Only pairs of documents at least this similar are reported: near-duplicates.
NEAR_DUPLICATE_THRESHOLD = 0.99


@dataclass(frozen=True)
class AnalysedDocument:
    title: str
    doc_type: str
    length: int
    # Its topic cluster and its place on the topic map; None without an embedding.
    cluster: int | None = None
    x: float | None = None
    y: float | None = None


@dataclass(frozen=True)
class TopicCluster:
    index: int
    label: str
    terms: list[str]
    size: int


@dataclass(frozen=True)
class Topics:
    k: int
    silhouette: float
    clusters: list[TopicCluster]


@dataclass(frozen=True)
class DuplicatePair:
    a: str
    b: str
    score: float


@dataclass
class CorpusReport:
    documents_total: int
    missing_vectors: int = 0
    types: list[tuple[str, int]] = field(default_factory=list)
    lengths: dict[str, float] = field(default_factory=dict)
    documents: list[AnalysedDocument] = field(default_factory=list)
    topics: Topics | None = None
    near_duplicates: list[DuplicatePair] = field(default_factory=list)
    has_wordcloud: bool = False

    @property
    def analysed(self) -> int:
        return len(self.documents)


class CorpusError(Exception):
    """Analysing failed; the message is safe to show to the user."""


def _corpus(host: str, port: int, collection: str):
    """The collection's documents, their table, the total in the collection, and the stopwords."""
    from cogmaps.core.corpus_analysis import documents_from_qdrant, load_stopwords, to_dataframe

    records, total = backend.collection_documents(host, port, collection, max_analysis_documents())
    docs = documents_from_qdrant(records)
    return docs, to_dataframe(docs), total, load_stopwords(("french", "english"))


@ttl_cache(ttl=120, max_entries=4, copy_result=False)
def analyse(host: str, port: int, collection: str) -> CorpusReport:
    """Inventory, sizes, topics and near-duplicates of ``collection``'s documents."""
    from cogmaps.core.corpus_analysis import (
        WordCloud,
        length_stats,
        similar_pairs,
        topic_model,
        type_counts,
    )

    try:
        docs, df, total, stopwords = _corpus(host, port, collection)
        if not docs:
            return CorpusReport(documents_total=total)
        model = topic_model(docs, df, stopwords)
        pairs = similar_pairs(docs, threshold=NEAR_DUPLICATE_THRESHOLD)
    except Exception as e:
        logger.exception("Corpus analysis failed for collection %r", collection)
        raise CorpusError(f"Analysing the collection failed: {e}") from e

    # topic_model() leaves out documents without an embedding: its labels and map
    # coordinates follow the others, in order.
    placed = iter(range(len(model.labels))) if model is not None else iter(())
    documents = []
    for doc, length in zip(docs, df["length"].tolist(), strict=True):
        cluster = x = y = None
        if model is not None and doc.vector is not None:
            i = next(placed)
            cluster, x, y = int(model.labels[i]), float(model.coords[i, 0]), float(model.coords[i, 1])
        documents.append(AnalysedDocument(doc.title, doc.doc_type, int(length), cluster, x, y))

    topics = None
    if model is not None:
        sizes = {int(k): int(n) for k, n in zip(*_unique_counts(model.labels), strict=True)}
        topics = Topics(
            k=model.best_k,
            silhouette=float(model.silhouette),
            clusters=[TopicCluster(i, model.cluster_label.get(i, f"cluster {i + 1}"),
                                   list(model.cluster_terms.get(i, [])), sizes.get(i, 0))
                      for i in range(model.best_k)],
        )

    return CorpusReport(
        documents_total=total,
        missing_vectors=sum(1 for d in docs if d.vector is None),
        types=[(str(row["Type"]), int(row["Count"])) for row in type_counts(df).to_dict("records")
               if row["Type"] != "Total"],
        lengths=length_stats(df),
        documents=documents,
        topics=topics,
        near_duplicates=[DuplicatePair(p.a, p.b, p.score) for p in pairs],
        has_wordcloud=WordCloud is not None and bool(" ".join(df["content"]).strip()),
    )


def _unique_counts(labels):
    import numpy as np

    return np.unique(labels, return_counts=True)


@ttl_cache(ttl=120, max_entries=4, copy_result=False)
def wordcloud_png(host: str, port: int, collection: str) -> bytes | None:
    """The word cloud of ``collection``'s documents as a PNG on a transparent background,
    or None when there is no text (or the wordcloud package is missing)."""
    from cogmaps.core.corpus_analysis import build_wordcloud

    try:
        _, df, _, stopwords = _corpus(host, port, collection)
        cloud = build_wordcloud(df, stopwords, background_color=None, mode="RGBA")
        if cloud is None:
            return None
        buffer = io.BytesIO()
        cloud.to_image().save(buffer, format="PNG", optimize=True)
        return buffer.getvalue()
    except Exception as e:
        logger.exception("Word cloud failed for collection %r", collection)
        raise CorpusError(f"Drawing the word cloud failed: {e}") from e
