"""Tests of the collection routes of the web API (/manage/): listing, access rules, and
deleting documents, collections, ontologies and seeds. Qdrant, Oxigraph and OLAF are faked."""
from __future__ import annotations

import datetime

import pytest
from fastapi.testclient import TestClient

from cogmaps import config
from cogmaps.api import app as app_mod
from cogmaps.api import deps
from cogmaps.api.routers import collections as collections_router
from cogmaps.auth import users
from cogmaps.jobs.store import JobStore
from cogmaps.ontology import cleanup
from cogmaps.ontology.seeds import SeedInfo
from cogmaps.ontology.store import OntologyJobStore
from cogmaps.services import backend, manage

CSRF = deps.CSRF_HEADER
DAY = datetime.date(2026, 12, 1)


class FakeStore:
    """The QdrantStore methods the routes use, over an in-memory ``{collection: {(day, file): chunks}}``."""

    def __init__(self, data):
        self.data = data
        self.host, self.port = "localhost", 6333

    def list_collections(self):
        return sorted(self.data)

    def collection_stats(self, name):
        return sum(self.data[name].values()), 1024

    def document_inventory(self, collection):
        inventory = {}
        for (d, f), n in self.data[collection].items():
            inventory.setdefault(f, {})[d.isoformat()] = n
        return inventory

    def delete_for_date(self, collection, date):
        self.data[collection] = {k: v for k, v in self.data[collection].items() if k[0] != date}

    def delete_document(self, collection, filename):
        self.data[collection] = {k: v for k, v in self.data[collection].items() if k[1] != filename}

    def delete_document_on_date(self, collection, filename, date):
        self.data[collection].pop((date, filename), None)

    def delete_collection(self, name):
        del self.data[name]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(users, "USER_DB_PATH", str(tmp_path / "users.json"))
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", ())
    config._legacy_secrets.cache_clear()
    users._failed_logins.clear()
    for var in ("COGMAPS_DEV", "APP_USERNAME", "APP_PASSWORD", "QDRANT_HOST", "QDRANT_PORT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COGMAPS_COOKIE_SECURE", "0")
    users.save_user_db({
        "admins": ["root"],
        "users": {u: users.hash_password("pw") for u in ("alice", "bob", "root")},
    })

    data = {
        "alice_notes": {(DAY, "a.pdf"): 3, (DAY, "dir/b.md"): 2, (DAY + datetime.timedelta(days=1), "c.txt"): 4},
        "bob_secret": {(DAY, "s.pdf"): 1},
        "public_handbook": {(DAY, "h.pdf"): 5},
    }
    store = FakeStore(data)
    monkeypatch.setattr(collections_router, "QdrantStore", lambda host, port: store)
    monkeypatch.setattr(backend, "qdrant_reachable", lambda host, port: True)
    monkeypatch.setattr(backend, "collection_inventory",
                        lambda host, port, collection: store.document_inventory(collection))
    state = {"oxigraph": True, "graphs": ["urn:olaf:alice_notes", "urn:olaf:alice_notes__draft",
                                          "urn:olaf:bob_secret", "urn:olaf:seed:fibo"]}
    monkeypatch.setattr(backend, "oxigraph_reachable", lambda: state["oxigraph"])
    monkeypatch.setattr(backend, "oxigraph_graphs", lambda: list(state["graphs"]))
    monkeypatch.setattr(backend, "oxigraph_seeds", lambda host, port: [SeedInfo("fibo", 120, 40)])
    cleared = []
    monkeypatch.setattr(backend, "clear_oxigraph_caches", lambda: cleared.append("oxigraph"))
    monkeypatch.setattr(backend, "clear_collection_caches", lambda: cleared.append("collections"))

    jobs, ontology_jobs = JobStore(str(tmp_path / "jobs.db")), OntologyJobStore(str(tmp_path / "onto.db"))
    monkeypatch.setattr(manage, "job_store", lambda: jobs)
    monkeypatch.setattr(manage, "ontology_job_store", lambda: ontology_jobs)
    monkeypatch.setattr(manage, "delete_blueprint", lambda collection: False)

    calls = []

    def fake_delete_ontology(collection, ontology_id, host, port):
        calls.append(("ontology", collection, ontology_id))
        state["graphs"].remove(f"urn:olaf:{ontology_id}")
        return [f"dropped {ontology_id}"]

    def fake_delete_all(collection, host, port):
        calls.append(("ontologies", collection))
        return [f"dropped ontologies of {collection}"]

    def fake_delete_seed(seed_id, host, port):
        calls.append(("seed", seed_id))
        return [f"dropped seed {seed_id}"]

    monkeypatch.setattr(cleanup, "delete_ontology", fake_delete_ontology)
    monkeypatch.setattr(cleanup, "delete_ontologies_for_collection", fake_delete_all)
    monkeypatch.setattr(cleanup, "delete_seed", fake_delete_seed)
    yield {"data": data, "state": state, "calls": calls, "jobs": jobs, "ontology_jobs": ontology_jobs,
           "cleared": cleared}
    config._legacy_secrets.cache_clear()


@pytest.fixture
def client(env, tmp_path):
    return TestClient(app_mod.create_app(frontend_dist=tmp_path / "no-dist"))


def _login(client, username="alice"):
    r = client.post("/api/auth/login", json={"username": username, "password": "pw"}, headers={CSRF: "1"})
    assert r.status_code == 200, r.text
    client.headers[CSRF] = r.json()["csrf_token"]


# ── listing ───────────────────────────────────────────────────────────────

def test_lists_own_and_public_collections_only(client):
    _login(client, "alice")
    r = client.get("/api/collections")
    assert r.status_code == 200
    assert r.json() == [
        {"id": "public_handbook", "label": "handbook", "is_public": True, "can_modify": False},
        {"id": "alice_notes", "label": "notes", "is_public": False, "can_modify": True},
    ]


def test_admins_may_modify_public_collections(client):
    _login(client, "root")
    assert client.get("/api/collections").json() == [
        {"id": "public_handbook", "label": "handbook", "is_public": True, "can_modify": True},
    ]


def test_qdrant_down_is_a_503_not_an_empty_list(client, monkeypatch):
    _login(client)
    monkeypatch.setattr(backend, "qdrant_reachable", lambda host, port: False)
    r = client.get("/api/collections")
    assert r.status_code == 503 and r.json()["error"]["code"] == "qdrant_unavailable"


def test_collection_detail_lists_its_ontologies_default_first(client):
    _login(client)
    r = client.get("/api/collections/alice_notes")
    assert r.status_code == 200
    assert r.json() == {
        "id": "alice_notes", "label": "notes", "is_public": False, "can_modify": True,
        "chunk_count": 9, "ontologies_known": True,
        "ontologies": [{"id": "alice_notes", "name": ""}, {"id": "alice_notes__draft", "name": "draft"}],
    }


def test_ontologies_are_unknown_not_empty_when_oxigraph_is_down(client, env):
    _login(client)
    env["state"]["oxigraph"] = False
    body = client.get("/api/collections/alice_notes").json()
    assert body["ontologies_known"] is False and body["ontologies"] == []


@pytest.mark.parametrize("path", [
    "/api/collections/bob_secret",
    "/api/collections/bob_secret/documents",
    "/api/collections/alice_missing",
])
def test_other_users_and_missing_collections_are_404(client, path):
    _login(client, "alice")
    r = client.get(path)
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_documents_are_listed_by_name_with_the_days_they_were_added(client):
    _login(client)
    r = client.get("/api/collections/alice_notes/documents")
    assert r.status_code == 200
    assert r.json() == [
        {"filename": "a.pdf", "chunks": 3, "days": [{"date": "2026-12-01", "chunks": 3}]},
        {"filename": "c.txt", "chunks": 4, "days": [{"date": "2026-12-02", "chunks": 4}]},
        {"filename": "dir/b.md", "chunks": 2, "days": [{"date": "2026-12-01", "chunks": 2}]},
    ]


def test_a_document_added_on_several_days_lists_each_day(client, env):
    _login(client)
    env["data"]["alice_notes"][(DAY + datetime.timedelta(days=1), "a.pdf")] = 1
    [a_pdf] = [d for d in client.get("/api/collections/alice_notes/documents").json() if d["filename"] == "a.pdf"]
    assert a_pdf == {"filename": "a.pdf", "chunks": 4,
                     "days": [{"date": "2026-12-01", "chunks": 3}, {"date": "2026-12-02", "chunks": 1}]}


# ── deleting documents ────────────────────────────────────────────────────

def test_delete_a_whole_document_even_with_a_slash_in_its_name(client, env):
    _login(client)
    env["data"]["alice_notes"][(DAY + datetime.timedelta(days=1), "dir/b.md")] = 1
    r = client.delete("/api/collections/alice_notes/documents/dir%2Fb.md")
    assert r.status_code == 200 and r.json() == {"documents": 1, "chunks": 3}
    assert not [k for k in env["data"]["alice_notes"] if k[1] == "dir/b.md"]
    assert (DAY, "a.pdf") in env["data"]["alice_notes"]
    assert env["cleared"] == ["collections"]


def test_delete_only_what_of_a_document_was_added_on_a_day(client, env):
    _login(client)
    env["data"]["alice_notes"][(DAY + datetime.timedelta(days=1), "a.pdf")] = 1
    r = client.delete("/api/collections/alice_notes/documents/a.pdf", params={"date": "2026-12-01"})
    assert r.status_code == 200 and r.json() == {"documents": 1, "chunks": 3}
    assert [k for k in env["data"]["alice_notes"] if k[1] == "a.pdf"] == [
        (DAY + datetime.timedelta(days=1), "a.pdf"),
    ]


@pytest.mark.parametrize("params", [{}, {"date": "2026-12-02"}])
def test_delete_unknown_document_or_day_is_404(client, params):
    _login(client)
    assert client.delete("/api/collections/alice_notes/documents/nope.pdf", params=params).status_code == 404
    if params:
        r = client.delete("/api/collections/alice_notes/documents/a.pdf", params=params)
        assert r.status_code == 404


def test_delete_all_documents_of_a_day_keeps_other_days(client, env):
    _login(client)
    r = client.delete("/api/collections/alice_notes/documents", params={"date": "2026-12-01"})
    assert r.status_code == 200 and r.json() == {"documents": 2, "chunks": 5}
    assert list(env["data"]["alice_notes"]) == [(DAY + datetime.timedelta(days=1), "c.txt")]


def test_deleting_a_day_needs_a_valid_date(client):
    _login(client)
    assert client.delete("/api/collections/alice_notes/documents").status_code == 422
    assert client.delete("/api/collections/alice_notes/documents?date=yesterday").status_code == 422


def test_non_admins_cannot_delete_from_public_collections(client, env):
    _login(client, "alice")
    r = client.delete("/api/collections/public_handbook/documents", params={"date": "2026-12-01"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "admin_only"
    assert env["data"]["public_handbook"]


def test_deleting_needs_the_csrf_token(client, env):
    _login(client)
    del client.headers[CSRF]
    r = client.delete("/api/collections/alice_notes/documents", params={"date": "2026-12-01"})
    assert r.status_code == 403 and r.json()["error"]["code"] == "csrf_failed"
    assert len(env["data"]["alice_notes"]) == 3


# ── deleting collections and ontologies ──────────────────────────────────

def test_delete_collection_drops_its_ontologies_first(client, env):
    _login(client)
    r = client.delete("/api/collections/alice_notes")
    assert r.status_code == 200
    assert r.json()["steps"] == ["dropped ontologies of alice_notes", "Collection and its vectors deleted."]
    assert env["calls"] == [("ontologies", "alice_notes")]
    assert "alice_notes" not in env["data"]
    assert set(env["cleared"]) == {"oxigraph", "collections"}


def test_collection_is_kept_when_its_ontologies_cannot_be_deleted(client, env, monkeypatch):
    _login(client)

    def boom(collection, host, port):
        raise RuntimeError("olaf exited 1")

    monkeypatch.setattr(cleanup, "delete_ontologies_for_collection", boom)
    r = client.delete("/api/collections/alice_notes")
    assert r.status_code == 502 and r.json()["error"]["code"] == "deletion_failed"
    assert "olaf exited 1" in r.json()["error"]["message"]
    assert "alice_notes" in env["data"]


def test_collection_is_not_deleted_while_oxigraph_is_down(client, env):
    _login(client)
    env["state"]["oxigraph"] = False
    r = client.delete("/api/collections/alice_notes")
    assert r.status_code == 503 and r.json()["error"]["code"] == "oxigraph_unavailable"
    assert "alice_notes" in env["data"]


@pytest.mark.parametrize("busy_with", ["ingestion", "ontology"])
def test_collection_is_not_deleted_while_a_job_runs_on_it(client, env, busy_with):
    _login(client)
    if busy_with == "ingestion":
        env["jobs"].create_job(job_id="j", collection="alice_notes", directories_file="d", device="cpu",
                               history_file=None)
    else:
        env["ontology_jobs"].create_job(job_id="j", collection="alice_notes", ontology_id="alice_notes",
                                        doc_filenames=[], llm_provider="p", llm_model="m")
    r = client.delete("/api/collections/alice_notes")
    assert r.status_code == 409 and r.json()["error"]["code"] == "busy"
    assert "alice_notes" in env["data"] and env["calls"] == []


def test_delete_ontology_keeps_the_collection_and_forgets_its_jobs(client, env):
    _login(client)
    env["ontology_jobs"].create_job(job_id="j", collection="alice_notes", ontology_id="alice_notes__draft",
                                    doc_filenames=[], llm_provider="p", llm_model="m")
    env["ontology_jobs"].set_status("j", "completed")
    r = client.delete("/api/collections/alice_notes/ontologies/alice_notes__draft")
    assert r.status_code == 200
    assert r.json()["steps"] == ["dropped alice_notes__draft", "Its build, merge and reasoning runs forgotten."]
    assert "alice_notes" in env["data"]
    assert env["ontology_jobs"].get_job("j") is None


def test_delete_ontology_of_another_collection_is_404(client, env):
    _login(client)
    r = client.delete("/api/collections/alice_notes/ontologies/bob_secret")
    assert r.status_code == 404 and env["calls"] == []


def test_ontology_is_not_deleted_while_a_job_runs_on_it(client, env):
    _login(client)
    env["ontology_jobs"].create_job(job_id="j", collection="alice_notes", ontology_id="alice_notes__draft",
                                    doc_filenames=[], llm_provider="p", llm_model="m")
    r = client.delete("/api/collections/alice_notes/ontologies/alice_notes__draft")
    assert r.status_code == 409 and env["calls"] == []
    # Another ontology of the same collection isn't blocked.
    assert client.delete("/api/collections/alice_notes/ontologies/alice_notes").status_code == 200


# ── seeds ─────────────────────────────────────────────────────────────────

def test_seeds_are_listed_for_everyone(client):
    _login(client, "alice")
    assert client.get("/api/seeds").json() == [{"id": "fibo", "triples": 120, "indexed_entities": 40}]


def test_only_admins_delete_seeds(client, env):
    _login(client, "alice")
    assert client.delete("/api/seeds/fibo").status_code == 403
    assert env["calls"] == []


def test_admin_deletes_a_seed(client, env):
    _login(client, "root")
    r = client.delete("/api/seeds/fibo")
    assert r.status_code == 200 and r.json() == {"steps": ["dropped seed fibo"]}
    assert client.delete("/api/seeds/unknown").status_code == 404


def test_dev_guest_may_delete_seeds_and_change_public_collections(client, env, monkeypatch):
    users.save_user_db({"admins": [], "users": {}})
    monkeypatch.setenv("COGMAPS_DEV", "1")
    assert client.get("/api/me").json()["is_admin"] is True
    client.headers[CSRF] = client.get("/api/me").json()["csrf_token"]
    public = [c for c in client.get("/api/collections").json() if c["is_public"]]
    assert public and all(c["can_modify"] for c in public)
    assert client.delete("/api/seeds/fibo").status_code == 200
    assert env["calls"] == [("seed", "fibo")]
