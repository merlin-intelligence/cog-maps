"""Tests of the Analyse corpus routes of the web API and of cogmaps.services.corpus."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cogmaps import config
from cogmaps.api import app as app_mod
from cogmaps.api import deps
from cogmaps.api.routers import collections as collections_router
from cogmaps.auth import users
from cogmaps.services import backend
from cogmaps.services import corpus as corpus_service
from cogmaps.services import settings as settings_service

CSRF = deps.CSRF_HEADER


class FakeStore:
    host, port = "localhost", 6333

    def list_collections(self):
        return ["alice_notes", "bob_secret"]


REPORT = corpus_service.CorpusReport(
    documents_total=40,
    missing_vectors=1,
    types=[("DOCX", 1), ("PDF", 2)],
    lengths={"mean": 1200.0, "std": 300.5, "min": 800.0, "max": 1500.0},
    documents=[
        corpus_service.AnalysedDocument("report", "pdf", 1500, 0, 0.5, -0.2),
        corpus_service.AnalysedDocument("notes", "docx", 1300, 1, -0.4, 0.1),
        corpus_service.AnalysedDocument("scan", "pdf", 800),
    ],
    topics=corpus_service.Topics(k=2, silhouette=0.41, clusters=[
        corpus_service.TopicCluster(0, "climate, finance", ["climate", "finance"], 1),
        corpus_service.TopicCluster(1, "health", ["health"], 1),
    ]),
    near_duplicates=[corpus_service.DuplicatePair("report", "report v2", 0.995)],
    has_wordcloud=True,
)


@pytest.fixture
def client(tmp_path, monkeypatch):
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
    monkeypatch.setattr(corpus_service, "analyse", lambda host, port, collection: REPORT)
    monkeypatch.setattr(corpus_service, "wordcloud_png", lambda host, port, collection: b"\x89PNG-cloud")
    c = TestClient(app_mod.create_app(frontend_dist=tmp_path / "no-dist"))
    r = c.post("/api/auth/login", json={"username": "alice", "password": "pw"}, headers={CSRF: "1"})
    assert r.status_code == 200, r.text
    yield c
    config._legacy_secrets.cache_clear()


def test_analysis_returns_data_to_chart(client):
    r = client.get("/api/collections/alice_notes/analysis")
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["documents_total"], body["analysed"], body["missing_vectors"]) == (40, 3, 1)
    assert body["types"] == [{"type": "DOCX", "count": 1}, {"type": "PDF", "count": 2}]
    assert body["lengths"] == {"mean": 1200.0, "std": 300.5, "min": 800.0, "max": 1500.0}
    assert body["documents"][2] == {"title": "scan", "type": "pdf", "length": 800, "cluster": None, "x": None,
                                    "y": None}
    assert body["topics"]["k"] == 2 and body["topics"]["clusters"][0]["terms"] == ["climate", "finance"]
    assert body["near_duplicate_threshold"] == 0.99
    assert body["near_duplicates"] == [{"a": "report", "b": "report v2", "score": 0.995}]
    assert body["has_wordcloud"] is True


def test_wordcloud_is_a_png(client, monkeypatch):
    r = client.get("/api/collections/alice_notes/analysis/wordcloud")
    assert r.status_code == 200 and r.content == b"\x89PNG-cloud" and r.headers["content-type"] == "image/png"
    monkeypatch.setattr(corpus_service, "wordcloud_png", lambda *args: None)
    r = client.get("/api/collections/alice_notes/analysis/wordcloud")
    assert r.status_code == 404 and r.json()["error"]["code"] == "no_wordcloud"


def test_other_users_collections_are_404(client):
    assert client.get("/api/collections/bob_secret/analysis").status_code == 404
    assert client.get("/api/collections/bob_secret/analysis/wordcloud").status_code == 404


def test_analysis_failures_are_reported(client, monkeypatch):
    def failing(*args):
        raise corpus_service.CorpusError("Analysing the collection failed: out of memory")

    monkeypatch.setattr(corpus_service, "analyse", failing)
    r = client.get("/api/collections/alice_notes/analysis")
    assert r.status_code == 502
    assert r.json()["error"] == {"code": "analysis_failed", "message": "Analysing the collection failed: out of memory"}


# ── The analysis itself, on documents rebuilt from a fake collection ──

def _vector(*values):
    v = np.zeros(8, dtype=np.float32)
    v[: len(values)] = values
    return v / np.linalg.norm(v)


RECORDS = {
    "climate_a.pdf": {"text": "Climate finance funds adaptation projects in developing countries.",
                      "vector": _vector(1, 0.4, 0)},
    "climate_b.pdf": {"text": "Climate adaptation needs finance and resilient infrastructure.",
                      "vector": _vector(1, 0, 0.4)},
    "climate_b_copy.pdf": {"text": "Climate adaptation needs finance and resilient infrastructure.",
                           "vector": _vector(1, 0, 0.4)},
    "health_a.docx": {"text": "Health systems protect communities from heat waves and disease.",
                      "vector": _vector(0, 0, 0, 1, 0.4, 0)},
    "health_b.docx": {"text": "Public health services, hospitals and clinics in heat waves.",
                      "vector": _vector(0, 0, 0, 1, 0, 0.4)},
    "scan.pdf": {"text": "Scanned page without an embedding.", "vector": None},
}


@pytest.fixture
def records(monkeypatch):
    calls = []

    def fake_documents(host, port, collection, max_docs):
        calls.append(collection)
        return dict(RECORDS), 9

    fake_documents.clear = lambda: None  # like the cached original
    monkeypatch.setattr(backend, "collection_documents", fake_documents)
    corpus_service.analyse.clear()
    corpus_service.wordcloud_png.clear()
    yield calls
    corpus_service.analyse.clear()
    corpus_service.wordcloud_png.clear()


def test_analyse_builds_the_report(records):
    report = corpus_service.analyse("localhost", 6333, "alice_notes")
    assert report.documents_total == 9 and report.analysed == 6 and report.missing_vectors == 1
    assert dict(report.types) == {"DOCX": 2, "PDF": 4}
    assert report.lengths["max"] == max(len(r["text"]) for r in RECORDS.values())
    by_title = {d.title: d for d in report.documents}
    assert by_title["scan"].cluster is None and by_title["scan"].x is None
    assert by_title["climate_a"].cluster == by_title["climate_b"].cluster != by_title["health_a"].cluster
    assert report.topics is not None and sum(c.size for c in report.topics.clusters) == 5
    assert [(p.a, p.b) for p in report.near_duplicates] == [("climate_b", "climate_b_copy")]


def test_analyses_are_cached_until_the_collection_changes(records, monkeypatch):
    corpus_service.analyse("localhost", 6333, "alice_notes")
    corpus_service.analyse("localhost", 6333, "alice_notes")
    assert records == ["alice_notes"]
    backend.clear_collection_caches()
    corpus_service.analyse("localhost", 6333, "alice_notes")
    assert records == ["alice_notes", "alice_notes"]


def test_an_empty_collection_gives_an_empty_report(monkeypatch):
    monkeypatch.setattr(backend, "collection_documents", lambda *args: ({}, 0))
    corpus_service.analyse.clear()
    report = corpus_service.analyse("localhost", 6333, "empty")
    assert report.analysed == 0 and report.topics is None and not report.has_wordcloud
    corpus_service.analyse.clear()


def test_wordcloud_is_drawn_on_a_transparent_background(records):
    png = corpus_service.wordcloud_png("localhost", 6333, "alice_notes")
    import io

    from PIL import Image

    image = Image.open(io.BytesIO(png))
    assert image.mode == "RGBA" and image.getpixel((0, 0))[3] == 0
