"""Tests of the Enrich corpus routes of the web API (starting and following ingestion jobs)."""
from __future__ import annotations

import io
import os

import pytest
from fastapi.testclient import TestClient

from cogmaps import config
from cogmaps.api import app as app_mod
from cogmaps.api import deps
from cogmaps.api.routers import collections as collections_router
from cogmaps.api.routers import ingest as ingest_router
from cogmaps.auth import users
from cogmaps.jobs.store import JobStore
from cogmaps.services import backend
from cogmaps.services import ingest as ingest_service
from cogmaps.services import settings as settings_service

CSRF = deps.CSRF_HEADER


class FakeStore:
    def list_collections(self):
        return ["alice_notes", "bob_secret", "public_shared"]


class FakeRunner:
    def __init__(self):
        self.submitted: list[str] = []

    def submit(self, job_id: str) -> None:
        self.submitted.append(job_id)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(users, "USER_DB_PATH", str(tmp_path / "users.json"))
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", ())
    config._legacy_secrets.cache_clear()
    users._failed_logins.clear()
    for var in ("COGMAPS_DEV", "APP_USERNAME", "APP_PASSWORD", "QDRANT_HOST", "QDRANT_PORT", "MAX_UPLOAD_MB"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COGMAPS_COOKIE_SECURE", "0")
    monkeypatch.setattr(settings_service, "detect_devices", lambda: ["cpu"])
    monkeypatch.setattr(settings_service, "installed_ollama_models", lambda host: [])
    users.save_user_db({"admins": ["root"], "users": {u: users.hash_password("pw") for u in ("alice", "bob", "root")}})
    monkeypatch.setattr(collections_router, "QdrantStore", lambda host, port: FakeStore())
    monkeypatch.setattr(backend, "qdrant_reachable", lambda host, port: True)

    store = JobStore(str(tmp_path / "jobs.db"))
    runner = FakeRunner()
    monkeypatch.setattr(ingest_service, "USER_DATA_DIR", str(tmp_path / "user_data"))
    monkeypatch.setattr(ingest_service, "job_store", lambda: store)
    monkeypatch.setattr(ingest_service, "job_runner", lambda host, port: runner)
    monkeypatch.setattr(ingest_router, "job_store", lambda: store)
    yield {"store": store, "runner": runner, "data": tmp_path / "user_data"}
    config._legacy_secrets.cache_clear()


def _client(tmp_path, username: str) -> TestClient:
    client = TestClient(app_mod.create_app(frontend_dist=tmp_path / "no-dist"))
    r = client.post("/api/auth/login", json={"username": username, "password": "pw"}, headers={CSRF: "1"})
    assert r.status_code == 200, r.text
    client.headers[CSRF] = r.json()["csrf_token"]
    return client


@pytest.fixture
def alice(env, tmp_path):
    return _client(tmp_path, "alice")


@pytest.fixture
def root(env, tmp_path):
    return _client(tmp_path, "root")


def _files(*names: str, size: int = 10):
    return [("files", (name, io.BytesIO(b"x" * size), "application/octet-stream")) for name in names]


def _directories(env, job_id: str) -> str:
    with open(env["store"].get_job(job_id)["directories_file"], encoding="utf-8") as f:
        return f.read()


def test_options_tell_users_what_they_may_do(alice, root):
    body = alice.get("/api/ingest/options").json()
    assert body["upload_extensions"] == ["pdf", "docx", "xlsx", "csv", "pptx", "txt", "md"]
    assert body["max_upload_mb"] == 500 and body["device"] == "cpu"
    assert not body["can_create_public"]
    assert root.get("/api/ingest/options").json()["can_create_public"]


def test_uploading_into_a_new_collection_queues_a_job(alice, env):
    r = alice.post("/api/ingest/uploads", data={"name": "reports"}, files=_files("a.pdf", "b.md"))
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["collection"] == "alice_reports" and job["collection_label"] == "reports"
    assert job["status"] == "pending" and not job["is_public"]
    assert env["runner"].submitted == [job["id"]]
    upload_dir = _directories(env, job["id"])
    assert sorted(os.listdir(upload_dir)) == ["a.pdf", "b.md"]
    assert upload_dir.startswith(str(env["data"] / "alice" / "uploads"))


def test_uploading_into_an_existing_collection(alice):
    r = alice.post("/api/ingest/uploads", data={"collection": "alice_notes"}, files=_files("a.pdf"))
    assert r.status_code == 202, r.text
    assert r.json()["collection_label"] == "notes"


def test_another_users_collection_is_not_found(alice):
    r = alice.post("/api/ingest/uploads", data={"collection": "bob_secret"}, files=_files("a.pdf"))
    assert r.status_code == 404


def test_only_admins_write_to_public_collections(alice, root):
    r = alice.post("/api/ingest/uploads", data={"collection": "public_shared"}, files=_files("a.pdf"))
    assert r.status_code == 403
    r = alice.post("/api/ingest/uploads", data={"name": "open", "public": "true"}, files=_files("a.pdf"))
    assert r.status_code == 403
    r = root.post("/api/ingest/uploads", data={"name": "open", "public": "true"}, files=_files("a.pdf"))
    assert r.status_code == 202 and r.json()["collection"] == "public_open" and r.json()["is_public"]


@pytest.mark.parametrize(("data", "files", "code"), [
    ({"name": "../escape"}, ["a.pdf"], "invalid_input"),
    ({}, ["a.pdf"], "invalid_input"),
    ({"name": "x", "collection": "alice_notes"}, ["a.pdf"], "invalid_input"),
    ({"name": "x"}, ["a.exe"], "unsupported_format"),
    ({"name": "x"}, [], "no_files"),
])
def test_invalid_uploads_are_refused(alice, env, data, files, code):
    r = alice.post("/api/ingest/uploads", data=data, files=_files(*files) or {"other": ("", b"")})
    assert r.status_code == 422 and r.json()["error"]["code"] == code
    assert env["runner"].submitted == []


def test_an_upload_over_the_limit_is_refused_before_it_is_read(alice, env, monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    r = alice.post("/api/ingest/uploads", data={"name": "big"}, files=_files("a.pdf", size=3 * 1024 * 1024))
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"
    assert not (env["data"] / "alice" / "uploads").exists()


def test_files_past_the_limit_are_not_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(ingest_service, "USER_DATA_DIR", str(tmp_path))
    with pytest.raises(ingest_service.IngestError) as e:
        ingest_service.save_upload_streams(
            "alice", "col", [("a.pdf", io.BytesIO(b"x" * 600)), ("b.pdf", io.BytesIO(b"x" * 600))], 1000,
        )
    assert e.value.reason == "too_large"
    assert os.listdir(tmp_path / "alice" / "uploads" / "col") == []


def test_one_ingestion_at_a_time_per_collection(alice, env):
    assert alice.post("/api/ingest/uploads", data={"name": "r"}, files=_files("a.pdf")).status_code == 202
    r = alice.post("/api/ingest/uploads", data={"name": "r"}, files=_files("b.pdf"))
    assert r.status_code == 409 and r.json()["error"]["code"] == "busy"
    assert len(env["runner"].submitted) == 1


def test_uploading_needs_the_csrf_token(alice):
    del alice.headers[CSRF]
    r = alice.post("/api/ingest/uploads", data={"name": "r"}, files=_files("a.pdf"))
    assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_failed"


def test_server_folders_cant_be_ingested(root):
    """Uploads only: ingesting server folders would let a user read back any file the app can read."""
    r = root.post("/api/ingest/paths", json={"name": "docs", "directories": ["/etc"]})
    assert r.status_code in (404, 405)


def test_following_a_job_returns_new_log_lines_only(alice, env):
    job_id = alice.post("/api/ingest/uploads", data={"name": "r"}, files=_files("a.pdf")).json()["id"]
    store = env["store"]
    store.set_status(job_id, "running")
    store.set_progress(job_id, 1, 4)
    store.append_log(job_id, "Reading a.pdf")
    store.append_log(job_id, "Embedding a.pdf")

    body = alice.get(f"/api/ingest/jobs/{job_id}").json()
    assert body["job"]["status"] == "running"
    assert (body["job"]["progress_current"], body["job"]["progress_total"]) == (1, 4)
    assert [line["message"] for line in body["logs"]] == ["Reading a.pdf", "Embedding a.pdf"]
    after = body["logs"][-1]["id"]
    store.append_log(job_id, "Done")
    body = alice.get(f"/api/ingest/jobs/{job_id}", params={"after": after}).json()
    assert [line["message"] for line in body["logs"]] == ["Done"]


def test_other_users_jobs_are_not_found(alice, env, tmp_path):
    job_id = alice.post("/api/ingest/uploads", data={"name": "r"}, files=_files("a.pdf")).json()["id"]
    bob = _client(tmp_path, "bob")
    assert bob.get(f"/api/ingest/jobs/{job_id}").status_code == 404
    assert alice.get("/api/ingest/jobs/unknown").status_code == 404


def test_resuming_reingests_the_history(alice, env):
    state = alice.get("/api/ingest/collections/alice_notes").json()
    assert state == {"collection": "alice_notes", "latest_job": None, "resumable": False}
    r = alice.post("/api/ingest/resume", json={"collection": "alice_notes"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "no_history"

    with open(ingest_service.history_file_path("alice", "alice_notes"), "w", encoding="utf-8") as f:
        f.write("/data/a\n/data/b\n")
    assert alice.get("/api/ingest/collections/alice_notes").json()["resumable"]
    r = alice.post("/api/ingest/resume", json={"collection": "alice_notes"})
    assert r.status_code == 202, r.text
    assert _directories(env, r.json()["id"]) == "/data/a\n/data/b\n"
    latest = alice.get("/api/ingest/collections/alice_notes").json()["latest_job"]
    assert latest["id"] == r.json()["id"]
