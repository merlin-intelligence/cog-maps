"""Tests of the Graph Explorer routes of the web API. The exploration itself is faked."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from cogmaps import config
from cogmaps.api import app as app_mod
from cogmaps.api import deps
from cogmaps.api.routers import collections as collections_router
from cogmaps.api.routers import graphs as graphs_router
from cogmaps.auth import users
from cogmaps.services import backend
from cogmaps.services import graphs as graphs_service
from cogmaps.services import settings as settings_service

CSRF = deps.CSRF_HEADER


def _node(id, kind="chunk", **extra):
    return SimpleNamespace(id=id, label="PROMPT" if kind == "prompt" else str(id), kind=kind,
                           text=extra.pop("text", f"chunk {id}"), color="#c44a28", size=None if kind == "prompt" else 12,
                           filename=None if kind == "prompt" else "a.pdf", chunk_number=None if kind == "prompt" else id,
                           methods=extra.pop("methods", []))


def _artifacts():
    graph = SimpleNamespace(
        nodes=[_node(-1, "prompt", text="humility"), _node(0), _node(1, text="<script>x</script>")],
        edges=[SimpleNamespace(source=-1, target=0, weight=None), SimpleNamespace(source=0, target=1, weight=0.93)],
    )
    methods = SimpleNamespace(nodes=[_node(-1, "prompt"), _node(1, methods=["semantic_bridge"])], edges=[])
    return SimpleNamespace(
        graph=graph, methods_graph=methods, eigenvalues=[0.0, 0.0, 0.42],
        ranked_chunks=[{"filename": "a.pdf", "text": "chunk 1", "chunk_id": 1, "methods": ["semantic_bridge"],
                        "count": 1, "themes": ["humility"]}],
        document_colors={"a.pdf": "#4a7fa8"},
    )


class FakeStore:
    host, port = "localhost", 6333
    counts = {"alice_notes": 42, "alice_empty": 0}

    def list_collections(self):
        return ["alice_notes", "alice_empty", "bob_secret"]

    def collection_stats(self, name):
        return self.counts.get(name, 7), 384


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(users, "USER_DB_PATH", str(tmp_path / "users.json"))
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", ())
    config._legacy_secrets.cache_clear()
    users._failed_logins.clear()
    for var in ("COGMAPS_DEV", "APP_USERNAME", "APP_PASSWORD", "QDRANT_HOST", "QDRANT_PORT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COGMAPS_COOKIE_SECURE", "0")
    monkeypatch.setattr(settings_service, "detect_devices", lambda: ["cpu"])
    monkeypatch.setattr(settings_service, "installed_ollama_models", lambda host: [])
    users.save_user_db({"admins": [], "users": {u: users.hash_password("pw") for u in ("alice", "bob")}})
    monkeypatch.setattr(collections_router, "QdrantStore", lambda host, port: FakeStore())
    monkeypatch.setattr(backend, "qdrant_reachable", lambda host, port: True)

    calls = []

    def fake_explore(settings, collection, prompt, label):
        calls.append((collection, prompt, label))
        return graphs_service.Exploration(artifacts=_artifacts(), files={
            "graph_html": graphs_service.DownloadFile("humility.html", "text/html; charset=utf-8", b"<html>g</html>"),
            "analysis_txt": graphs_service.DownloadFile(f"analysis_{label}.txt", "text/plain; charset=utf-8",
                                                       "Ranking – é".encode()),
        })

    monkeypatch.setattr(graphs_service, "explore", fake_explore)
    yield calls
    config._legacy_secrets.cache_clear()


@pytest.fixture
def client(env, tmp_path):
    return TestClient(app_mod.create_app(frontend_dist=tmp_path / "no-dist"))


def _login(client, username="alice"):
    r = client.post("/api/auth/login", json={"username": username, "password": "pw"}, headers={CSRF: "1"})
    assert r.status_code == 200, r.text
    client.headers[CSRF] = r.json()["csrf_token"]


def _explore(client, **body):
    return client.post("/api/graphs", json={"collection": "alice_notes", "prompt": " What is humility? ", **body})


def test_exploring_returns_the_graphs_as_data(client, env):
    _login(client)
    r = _explore(client)
    assert r.status_code == 200, r.text
    result = r.json()
    assert env == [("alice_notes", "What is humility?", "notes")]
    assert result["prompt"] == "What is humility?" and result["collection"] == "alice_notes"
    assert [n["kind"] for n in result["graph"]["nodes"]] == ["prompt", "chunk", "chunk"]
    # Corpus text is data: passed on as it is, for the page to show as text.
    assert result["graph"]["nodes"][2]["text"] == "<script>x</script>"
    assert result["graph"]["edges"] == [{"source": -1, "target": 0, "weight": None},
                                        {"source": 0, "target": 1, "weight": 0.93}]
    assert result["methods_graph"]["nodes"][1]["methods"] == ["semantic_bridge"]
    assert result["eigenvalues"] == [0.0, 0.0, 0.42]
    assert result["ranked_chunks"] == [{"rank": 1, "filename": "a.pdf", "chunk_number": 1, "text": "chunk 1",
                                        "methods": ["semantic_bridge"], "score": 1, "themes": ["humility"]}]
    assert result["documents"] == [{"filename": "a.pdf", "color": "#4a7fa8"}]
    assert set(result["method_colors"]) == {"spectral_attention", "semantic_bridge", "supported_diversity"}
    assert result["files"] == [{"kind": "graph_html", "filename": "humility.html"},
                               {"kind": "analysis_txt", "filename": "analysis_notes.txt"}]


def test_files_download_as_attachments(client):
    _login(client)
    exploration_id = _explore(client).json()["id"]
    r = client.get(f"/api/graphs/{exploration_id}/files/analysis_txt")
    assert r.status_code == 200 and r.content == "Ranking – é".encode()
    assert r.headers["content-type"].startswith("text/plain")
    assert r.headers["content-disposition"] == "attachment; filename*=UTF-8''analysis_notes.txt"
    assert r.headers["x-content-type-options"] == "nosniff"
    # Not produced this time, or not a kind at all.
    assert client.get(f"/api/graphs/{exploration_id}/files/data_xlsx").status_code == 404
    assert client.get(f"/api/graphs/{exploration_id}/files/secrets").status_code == 422


def test_files_are_only_for_the_session_that_explored(client):
    _login(client)
    exploration_id = _explore(client).json()["id"]
    other = TestClient(client.app)
    _login(other, "bob")
    r = other.get(f"/api/graphs/{exploration_id}/files/graph_html")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_only_the_latest_explorations_keep_their_files(client):
    _login(client)
    first = _explore(client).json()["id"]
    for _ in range(graphs_router.MAX_KEPT_EXPLORATIONS):
        _explore(client)
    assert client.get(f"/api/graphs/{first}/files/graph_html").status_code == 404


def test_other_users_collections_are_404(client, env):
    _login(client)
    assert _explore(client, collection="bob_secret").status_code == 404 and env == []


def test_an_empty_collection_is_not_explored(client, env):
    _login(client)
    r = _explore(client, collection="alice_empty")
    assert r.status_code == 409 and r.json()["error"]["code"] == "empty_collection" and env == []


@pytest.mark.parametrize("prompt", ["   ", "x" * 2001])
def test_invalid_prompts(client, env, prompt):
    _login(client)
    r = _explore(client, prompt=prompt)
    assert r.status_code in (400, 422) and r.json()["error"]["code"] == "invalid_input" and env == []


def test_exploration_failures_are_reported(client, monkeypatch):
    _login(client)

    def failing(*args):
        raise graphs_service.GraphError("Building the graph failed: solver diverged")

    monkeypatch.setattr(graphs_service, "explore", failing)
    r = _explore(client)
    assert r.status_code == 502
    assert r.json()["error"] == {"code": "exploration_failed", "message": "Building the graph failed: solver diverged"}


def test_exploring_needs_the_csrf_token(client, env):
    _login(client)
    del client.headers[CSRF]
    assert _explore(client).status_code == 403 and env == []


def test_read_files_keeps_what_the_explorer_wrote(tmp_path):
    (tmp_path / "humility.html").write_text("<html/>")
    (tmp_path / "humility_eigenvalues.png").write_bytes(b"\x89PNG")
    artifacts = SimpleNamespace(
        graph_html=str(tmp_path / "humility.html"), methods_html="", excel_path=str(tmp_path / "missing.xlsx"),
        eigenvalue_png=str(tmp_path / "humility_eigenvalues.png"), summary_text="Ranking",
    )
    files = graphs_service._read_files(artifacts, "notes")
    assert sorted(files) == ["analysis_txt", "eigenvalues_png", "graph_html"]
    assert files["graph_html"].content == b"<html/>" and files["eigenvalues_png"].media_type == "image/png"
    assert files["analysis_txt"].filename == "analysis_notes.txt"
