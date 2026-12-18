"""SQLite-backed persistence for background ingestion jobs."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime

from cogmaps.jobs.owner import current_owner, fail_orphaned_jobs

_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS jobs (
    id               TEXT PRIMARY KEY,
    status           TEXT NOT NULL DEFAULT 'pending',
    collection       TEXT NOT NULL,
    directories_file TEXT NOT NULL,
    device           TEXT NOT NULL,
    history_file     TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    progress_current INTEGER NOT NULL DEFAULT 0,
    progress_total   INTEGER NOT NULL DEFAULT 0,
    owner            TEXT
);

CREATE TABLE IF NOT EXISTS job_logs (
    rowid   INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id  TEXT    NOT NULL,
    message TEXT    NOT NULL
);
"""


class JobStore:
    """Thread-safe SQLite store for ingestion job state and logs."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init()

    def _init(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            # Databases created before owners were recorded lack the column.
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
            if "owner" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN owner TEXT")
            self._fail_orphans(conn)

    def _fail_orphans(self, conn) -> None:
        """Mark failed the pending or running jobs whose process stopped (a restart or a
        crash), so they don't hang forever; jobs another live process runs (the Streamlit
        app and the API share this database) are left alone. See :mod:`cogmaps.jobs.owner`."""
        fail_orphaned_jobs(conn, "jobs", "job_logs", datetime.now().isoformat())

    def _checked(self) -> None:
        """Fail the orphans before reading a job's status: its process may have stopped
        since this store opened."""
        with self._lock, self._conn() as conn:
            self._fail_orphans(conn)

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def create_job(
        self,
        job_id: str,
        collection: str,
        directories_file: str,
        device: str,
        history_file: str | None,
    ) -> None:
        now = datetime.now().isoformat()
        with self._lock, self._conn() as conn:
            conn.execute(
                """INSERT INTO jobs
                   (id, status, collection, directories_file, device, history_file, created_at, updated_at,
                    owner)
                   VALUES (?, 'pending', ?, ?, ?, ?, ?, ?, ?)""",
                (job_id, collection, directories_file, device, history_file, now, now, current_owner()),
            )

    def set_status(self, job_id: str, status: str) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, updated_at=? WHERE id=?",
                (status, datetime.now().isoformat(), job_id),
            )

    def set_progress(self, job_id: str, current: int, total: int) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "UPDATE jobs SET progress_current=?, progress_total=?, updated_at=? WHERE id=?",
                (current, total, datetime.now().isoformat(), job_id),
            )

    def append_log(self, job_id: str, message: str) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO job_logs (job_id, message) VALUES (?, ?)",
                (job_id, message),
            )

    def get_job(self, job_id: str) -> dict | None:
        self._checked()
        with self._conn() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return dict(row) if row else None

    def get_logs(self, job_id: str, after_rowid: int = 0) -> list[tuple[int, str]]:
        """Return new log entries since after_rowid, as (rowid, message) pairs."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT rowid, message FROM job_logs WHERE job_id=? AND rowid>? ORDER BY rowid",
                (job_id, after_rowid),
            ).fetchall()
            return [(r["rowid"], r["message"]) for r in rows]

    def has_active_job(self, collection: str) -> bool:
        """Whether an ingestion into ``collection`` is pending or running."""
        self._checked()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM jobs WHERE collection=? AND status IN ('pending', 'running') LIMIT 1",
                (collection,),
            ).fetchone()
            return row is not None

    def latest_job_for(self, collection: str) -> dict | None:
        self._checked()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM jobs WHERE collection=? ORDER BY created_at DESC LIMIT 1",
                (collection,),
            ).fetchone()
            return dict(row) if row else None
