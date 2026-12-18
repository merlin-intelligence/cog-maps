"""Unit tests for cogmaps.jobs.store.JobStore: job lifecycle, logs, and the
crash-recovery behavior (jobs whose process stopped marked 'failed').
"""
from __future__ import annotations

import sqlite3

from cogmaps.jobs.owner import INTERRUPTED_MESSAGE
from cogmaps.jobs.store import JobStore
from tests.unit.processes import DEAD_OWNER, live_process


def _store(tmp_path) -> JobStore:
    return JobStore(str(tmp_path / "jobs.db"))


def test_create_and_get_job_round_trips(tmp_path):
    store = _store(tmp_path)
    store.create_job(
        job_id="j1", collection="col", directories_file="/tmp/dirs.txt",
        device="cpu", history_file="/tmp/hist.txt",
    )
    job = store.get_job("j1")
    assert job is not None
    assert job["status"] == "pending"
    assert job["collection"] == "col"
    assert job["progress_current"] == 0
    assert job["progress_total"] == 0


def test_get_job_returns_none_for_unknown_id(tmp_path):
    store = _store(tmp_path)
    assert store.get_job("does-not-exist") is None


def test_set_status_updates_job(tmp_path):
    store = _store(tmp_path)
    store.create_job(job_id="j1", collection="col", directories_file="d", device="cpu", history_file=None)
    store.set_status("j1", "running")
    assert store.get_job("j1")["status"] == "running"
    store.set_status("j1", "done")
    assert store.get_job("j1")["status"] == "done"


def test_set_progress_updates_current_and_total(tmp_path):
    store = _store(tmp_path)
    store.create_job(job_id="j1", collection="col", directories_file="d", device="cpu", history_file=None)
    store.set_progress("j1", 3, 10)
    job = store.get_job("j1")
    assert job["progress_current"] == 3
    assert job["progress_total"] == 10


def test_append_log_and_get_logs_ordering_and_cursor(tmp_path):
    store = _store(tmp_path)
    store.create_job(job_id="j1", collection="col", directories_file="d", device="cpu", history_file=None)
    store.append_log("j1", "first")
    store.append_log("j1", "second")
    store.append_log("j1", "third")

    all_logs = store.get_logs("j1")
    assert [msg for _, msg in all_logs] == ["first", "second", "third"]

    # Cursor-based incremental read: only entries after the given rowid.
    first_rowid = all_logs[0][0]
    remaining = store.get_logs("j1", after_rowid=first_rowid)
    assert [msg for _, msg in remaining] == ["second", "third"]


def test_logs_are_scoped_to_their_job(tmp_path):
    store = _store(tmp_path)
    store.create_job(job_id="j1", collection="col", directories_file="d", device="cpu", history_file=None)
    store.create_job(job_id="j2", collection="col2", directories_file="d2", device="cpu", history_file=None)
    store.append_log("j1", "for j1")
    store.append_log("j2", "for j2")
    assert [msg for _, msg in store.get_logs("j1")] == ["for j1"]
    assert [msg for _, msg in store.get_logs("j2")] == ["for j2"]


def test_latest_job_for_collection_picks_most_recent(tmp_path):
    store = _store(tmp_path)
    store.create_job(job_id="older", collection="col", directories_file="d", device="cpu", history_file=None)
    store.create_job(job_id="newer", collection="col", directories_file="d", device="cpu", history_file=None)
    store.create_job(job_id="other-col", collection="other", directories_file="d", device="cpu", history_file=None)

    latest = store.latest_job_for("col")
    assert latest["id"] == "newer"


def test_latest_job_for_unknown_collection_is_none(tmp_path):
    store = _store(tmp_path)
    assert store.latest_job_for("nonexistent") is None


def _set_owner(db_path, job_id: str, owner: str | None) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE jobs SET owner=? WHERE id=?", (owner, job_id))
    conn.commit()
    conn.close()


def test_startup_marks_interrupted_jobs_failed(tmp_path):
    """A job left 'running' or 'pending' when its process died must be marked
    'failed' the next time a JobStore opens that DB — otherwise it would hang
    as 'running' forever with no worker ever processing it."""
    db_path = tmp_path / "jobs.db"
    store1 = JobStore(str(db_path))
    store1.create_job(job_id="was-running", collection="col", directories_file="d", device="cpu", history_file=None)
    store1.set_status("was-running", "running")
    store1.create_job(job_id="was-pending", collection="col", directories_file="d", device="cpu", history_file=None)
    store1.create_job(job_id="was-done", collection="col", directories_file="d", device="cpu", history_file=None)
    store1.set_status("was-done", "done")
    # Their process has since stopped; the last one predates owners being recorded.
    _set_owner(db_path, "was-running", DEAD_OWNER)
    _set_owner(db_path, "was-done", DEAD_OWNER)
    _set_owner(db_path, "was-pending", None)

    # Simulate a process restart: open a fresh JobStore against the same DB file.
    store2 = JobStore(str(db_path))
    assert store2.get_job("was-running")["status"] == "failed"
    assert store2.get_job("was-pending")["status"] == "failed"
    assert store2.get_job("was-done")["status"] == "done"  # untouched
    assert store2.get_logs("was-running")[-1][1] == INTERRUPTED_MESSAGE


def test_jobs_of_another_live_process_are_left_running(tmp_path):
    """The Streamlit app and the API share the database: opening it from one must
    not fail the jobs the other is running."""
    db_path = tmp_path / "jobs.db"
    store = JobStore(str(db_path))
    store.create_job(job_id="theirs", collection="col", directories_file="d", device="cpu", history_file=None)
    store.set_status("theirs", "running")
    with live_process() as owner:
        _set_owner(db_path, "theirs", owner)
        reopened = JobStore(str(db_path))
        assert reopened.get_job("theirs")["status"] == "running"
        assert reopened.has_active_job("col")
    # Once that process stops, the next read sees the job as interrupted.
    assert reopened.get_job("theirs")["status"] == "failed"
    assert not reopened.has_active_job("col")


def test_own_jobs_survive_reopening_the_store(tmp_path):
    db_path = tmp_path / "jobs.db"
    JobStore(str(db_path)).create_job(
        job_id="mine", collection="col", directories_file="d", device="cpu", history_file=None
    )
    assert JobStore(str(db_path)).get_job("mine")["status"] == "pending"


def test_existing_db_without_owner_column_is_migrated(tmp_path):
    db_path = tmp_path / "jobs.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """CREATE TABLE jobs (
            id TEXT PRIMARY KEY, status TEXT NOT NULL DEFAULT 'pending', collection TEXT NOT NULL,
            directories_file TEXT NOT NULL, device TEXT NOT NULL, history_file TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            progress_current INTEGER NOT NULL DEFAULT 0, progress_total INTEGER NOT NULL DEFAULT 0
        )"""
    )
    conn.execute("INSERT INTO jobs VALUES ('old', 'running', 'col', 'd', 'cpu', NULL, 't', 't', 0, 0)")
    conn.commit()
    conn.close()

    store = JobStore(str(db_path))
    assert store.get_job("old")["status"] == "failed"
    store.create_job(job_id="new", collection="col", directories_file="d", device="cpu", history_file=None)
    assert store.get_job("new")["owner"]


def test_has_active_job_only_counts_pending_and_running_jobs_of_the_collection(tmp_path):
    store = _store(tmp_path)
    assert not store.has_active_job("col")
    store.create_job(job_id="j1", collection="col", directories_file="d", device="cpu", history_file=None)
    assert store.has_active_job("col")
    assert not store.has_active_job("other")
    store.set_status("j1", "running")
    assert store.has_active_job("col")
    store.set_status("j1", "completed")
    assert not store.has_active_job("col")
