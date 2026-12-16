"""Process-wide shared resources: models, job stores and job runners.

One instance per server process (per argument tuple), shared by every session
and user. Replaces ``st.cache_resource`` so that any front end (Streamlit
today, the FastAPI app tomorrow) and the job runners use the same instances.
"""
from __future__ import annotations

import functools
import os
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, ParamSpec, TypeVar

if TYPE_CHECKING:
    from cogmaps.core.embeddings import EmbeddingModel
    from cogmaps.jobs.runner import JobRunner
    from cogmaps.jobs.store import JobStore
    from cogmaps.ontology.runner import OntologyJobRunner
    from cogmaps.ontology.store import OntologyJobStore

P = ParamSpec("P")
R = TypeVar("R")

USER_DATA_DIR = "user_data"
JOBS_DB_PATH = os.path.join(USER_DATA_DIR, "jobs.db")


def singleton(func: Callable[P, R]) -> Callable[P, R]:
    """Build at most one instance per argument tuple, even under concurrent first calls.

    Unlike ``functools.cache``, the lock makes construction happen once: two
    threads asking for the embedder at the same time must not load the model
    twice (GPU memory), and opening the ontology job store twice would mark the
    other instance's running jobs as interrupted.
    """
    instances: dict[tuple, R] = {}
    lock = threading.Lock()

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        key = (args, tuple(sorted(kwargs.items())))
        with lock:
            if key not in instances:
                instances[key] = func(*args, **kwargs)
            return instances[key]

    wrapper.reset = instances.clear  # type: ignore[attr-defined]  # for tests only
    return wrapper


@singleton
def load_nlp():
    """The spaCy English model used by the graph explorer (downloaded on first use)."""
    import nltk
    import spacy
    from spacy.cli import download as spacy_download

    try:
        model = spacy.load("en_core_web_sm")
    except OSError:
        spacy_download("en_core_web_sm")
        model = spacy.load("en_core_web_sm")
    nltk.download("stopwords", quiet=True)
    return model


@singleton
def get_embedder(device: str) -> EmbeddingModel:
    """The embedding model for ``device``, shared by chat, graphs and ingestion jobs.

    Do not ``release()`` the returned instance: it lives as long as the process.
    ``EmbeddingModel`` serializes concurrent calls internally.
    """
    from cogmaps.core.embeddings import EmbeddingModel

    return EmbeddingModel(device=device)


@singleton
def job_store() -> JobStore:
    """The ingestion jobs store."""
    from cogmaps.jobs.store import JobStore

    os.makedirs(USER_DATA_DIR, exist_ok=True)
    return JobStore(JOBS_DB_PATH)


@singleton
def job_runner(qdrant_host: str, qdrant_port: int) -> JobRunner:
    """The ingestion job runner (one worker thread) for a Qdrant endpoint."""
    from cogmaps.jobs.runner import JobRunner

    return JobRunner(job_store(), qdrant_host, qdrant_port)


@singleton
def ontology_job_store() -> OntologyJobStore:
    """The ontology jobs store.

    Opening a store marks the jobs still running as interrupted: never open a
    second one in the same process while jobs run.
    """
    from cogmaps.ontology.store import OntologyJobStore

    os.makedirs(USER_DATA_DIR, exist_ok=True)
    return OntologyJobStore(JOBS_DB_PATH)


@singleton
def ontology_job_runner(qdrant_host: str, qdrant_port: int) -> OntologyJobRunner:
    """The ontology job runner for a Qdrant endpoint."""
    from cogmaps.ontology.runner import OntologyJobRunner

    return OntologyJobRunner(ontology_job_store(), qdrant_host, qdrant_port)
