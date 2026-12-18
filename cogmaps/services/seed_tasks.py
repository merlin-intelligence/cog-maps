"""Loading and reindexing seed ontologies in the background (admins, from the Manage page).

OLAF's ``load-seed`` and ``index-seed`` take minutes on a large ontology (FIBO):
too long for one HTTP request. Each runs in a thread; the page polls its task.
One at a time: they all write to Oxigraph and to the seeds' Qdrant indexes.
Tasks live in this process only (D4: a single worker) and are forgotten on restart.
"""
from __future__ import annotations

import datetime
import logging
import re
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace

from cogmaps.services import backend

logger = logging.getLogger(__name__)

# OLAF's own rule for seed ids (olaf.ontology.seed_graph).
SEED_ID_PATTERN = r"^[A-Za-z0-9_.-]{1,64}$"
_SEED_ID = re.compile(SEED_ID_PATTERN)
_KEPT_TASKS = 20

_lock = threading.Lock()
_tasks: dict[str, SeedTask] = {}


class SeedTaskError(Exception):
    """``reason`` is ``busy`` or ``invalid_input``."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class SeedTask:
    id: str
    # "load" or "reindex".
    kind: str
    # The seed's id, when known before OLAF derives it (a load without one).
    seed_id: str | None
    # What is being loaded: a file name or a URL ("" for a reindex).
    source: str
    status: str  # running, done, failed
    started_at: datetime.datetime
    # OLAF's report once done, or why it failed.
    message: str = ""


def get(task_id: str) -> SeedTask | None:
    with _lock:
        return _tasks.get(task_id)


def running() -> SeedTask | None:
    with _lock:
        return next((t for t in _tasks.values() if t.status == "running"), None)


def _start(kind: str, seed_id: str | None, source: str, work: Callable[[], str]) -> SeedTask:
    if seed_id is not None and not _SEED_ID.match(seed_id):
        raise SeedTaskError("invalid_input", "A seed id has letters, digits, '_', '-' or '.' (64 at most).")
    with _lock:
        if any(t.status == "running" for t in _tasks.values()):
            raise SeedTaskError("busy", "A seed is already being loaded or reindexed: wait for it to finish.")
        task = SeedTask(id=uuid.uuid4().hex, kind=kind, seed_id=seed_id, source=source, status="running",
                        started_at=datetime.datetime.now())
        _tasks[task.id] = task
        # Forget the oldest finished tasks.
        finished = [t for t in _tasks.values() if t.status != "running"]
        for old in sorted(finished, key=lambda t: t.started_at)[: max(len(_tasks) - _KEPT_TASKS, 0)]:
            del _tasks[old.id]

    def run() -> None:
        try:
            report = work()
        except Exception as e:  # noqa: BLE001 — reported on the task
            logger.exception("Seed %s failed", kind)
            outcome = replace(task, status="failed", message=str(e) or type(e).__name__)
        else:
            outcome = replace(task, status="done", message=report or "Done.")
        finally:
            backend.clear_oxigraph_caches()
        with _lock:
            _tasks[task.id] = outcome

    threading.Thread(target=run, daemon=True, name=f"seed-{kind}").start()
    return task


def load_from_file(data: bytes, filename: str, *, qdrant_url: str, seed_id: str | None, fmt: str | None) -> SeedTask:
    from cogmaps.ontology.seeds import load_seed_from_file

    return _start("load", seed_id, filename, lambda: load_seed_from_file(
        data, filename, qdrant_url=qdrant_url, seed_id=seed_id, fmt=fmt))


def load_from_url(url: str, *, qdrant_url: str, seed_id: str | None, fmt: str | None) -> SeedTask:
    from cogmaps.ontology.seeds import load_seed_from_url

    if not url.startswith(("http://", "https://")):
        raise SeedTaskError("invalid_input", "Enter an http(s) URL.")
    return _start("load", seed_id, url, lambda: load_seed_from_url(
        url, qdrant_url=qdrant_url, seed_id=seed_id, fmt=fmt))


def reindex(seed_id: str, *, qdrant_url: str) -> SeedTask:
    from cogmaps.ontology.seeds import index_seed

    return _start("reindex", seed_id, "", lambda: index_seed(seed_id, qdrant_url=qdrant_url))
