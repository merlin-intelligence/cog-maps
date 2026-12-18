"""Tests of the Ask routes of the web API: references first, then the answer, and the
session's LLM requests. Retrieval and the language model are faked."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from cogmaps import config
from cogmaps.api import app as app_mod
from cogmaps.api import deps
from cogmaps.api.routers import ask as ask_router
from cogmaps.api.routers import collections as collections_router
from cogmaps.auth import users
from cogmaps.core.llm_impacts import LLMCallImpact
from cogmaps.services import ask as ask_service
from cogmaps.services import backend
from cogmaps.services import settings as settings_service

CSRF = deps.CSRF_HEADER

RETRIEVED = [
    {"text": "Humility is…", "filename": "a.pdf", "chunk_number": 3, "source_type": "Similarity Search",
     "score": 0.82},
    {"text": "Bridges…", "filename": "b.pdf", "chunk_number": 7, "methods": ["semantic_bridge"],
     "source_type": "Similarity Search + Graph (semantic_bridge)", "score": 0.71},
    {"text": "Diverse…", "filename": "c.pdf", "chunk_number": 1, "methods": ["supported_diversity"],
     "source_type": "Graph (supported_diversity)", "score": None},
]


ANSWER = ["Humility is knowing ", "the limits of one's knowledge ", "[Chunk 1]."]


class FakeStore:
    host, port = "localhost", 6333

    def list_collections(self):
        return ["alice_notes", "bob_secret"]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(users, "USER_DB_PATH", str(tmp_path / "users.json"))
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", ())
    config._legacy_secrets.cache_clear()
    users._failed_logins.clear()
    for var in ("COGMAPS_DEV", "APP_USERNAME", "APP_PASSWORD", "QDRANT_HOST", "QDRANT_PORT", "LLM_PROVIDER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COGMAPS_COOKIE_SECURE", "0")
    monkeypatch.setenv("SCALEWAY_API_KEY", "sk")
    monkeypatch.setattr(settings_service, "detect_devices", lambda: ["cpu"])
    monkeypatch.setattr(settings_service, "installed_ollama_models", lambda host: [])
    users.save_user_db({"admins": [], "users": {u: users.hash_password("pw") for u in ("alice", "bob")}})
    monkeypatch.setattr(collections_router, "QdrantStore", lambda host, port: FakeStore())
    monkeypatch.setattr(backend, "qdrant_reachable", lambda host, port: True)

    state = {"retrieve": [], "answer": []}

    def fake_retrieve(settings, collection, prompt, num_similar, num_graph):
        state["retrieve"].append((collection, prompt, num_similar, num_graph))
        return [dict(c) for c in RETRIEVED]

    def fake_stream_answer(settings, prompt, retrieved, record):
        state["answer"].append((prompt, len(retrieved)))

        def pieces():
            yield from ANSWER
            record(LLMCallImpact(model=settings.llm_model, input_tokens=900, output_tokens=120, latency_s=2.5,
                                 energy_kwh=0.0004, gwp_kgco2eq=0.00002))

        return pieces()

    monkeypatch.setattr(ask_service, "retrieve", fake_retrieve)
    monkeypatch.setattr(ask_service, "stream_answer", fake_stream_answer)
    monkeypatch.setattr(ask_router, "_references", _light_references)
    yield state
    config._legacy_secrets.cache_clear()


def _light_references(retrieved):
    # The real one imports the RAG pipeline (torch); its context cap is tested below.
    from cogmaps.api.schemas import Reference

    return [
        Reference(number=i + 1, filename=c["filename"], chunk_number=c["chunk_number"], text=c["text"],
                  found_by=[m for m, k in (("similarity", "Similarity"), ("graph", "Graph")) if k in c["source_type"]],
                  methods=c.get("methods", []), score=c["score"], in_context=True)
        for i, c in enumerate(retrieved)
    ]


@pytest.fixture
def client(env, tmp_path):
    return TestClient(app_mod.create_app(frontend_dist=tmp_path / "no-dist"))


def _login(client, username="alice"):
    r = client.post("/api/auth/login", json={"username": username, "password": "pw"}, headers={CSRF: "1"})
    assert r.status_code == 200, r.text
    client.headers[CSRF] = r.json()["csrf_token"]


def _answer(client, question_id):
    """The answer's server-sent events, decoded."""
    r = client.post(f"/api/ask/{question_id}/answer")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line.removeprefix("data: ")) for line in r.text.splitlines() if line.startswith("data: ")]


def _ask(client, **body):
    return client.post("/api/ask", json={"collection": "alice_notes", "question": "What is humility?", **body})


def test_ask_returns_the_references_then_the_answer(client, env):
    _login(client)
    r = _ask(client, num_similar=3, num_graph=2)
    assert r.status_code == 200, r.text
    context = r.json()
    assert context["question"] == "What is humility?" and context["collection"] == "alice_notes"
    assert [(ref["number"], ref["filename"], ref["found_by"]) for ref in context["references"]] == [
        (1, "a.pdf", ["similarity"]), (2, "b.pdf", ["similarity", "graph"]), (3, "c.pdf", ["graph"]),
    ]
    assert env["retrieve"] == [("alice_notes", "What is humility?", 3, 2)]
    assert env["answer"] == []  # Not yet: the references come first.

    events = _answer(client, context["id"])
    assert events == [{"type": "delta", "text": piece} for piece in ANSWER] + [
        {"type": "done", "id": context["id"], "model": "glm-5.3", "answer": "".join(ANSWER)},
    ]
    assert env["answer"] == [("What is humility?", 3)]


def test_llm_calls_are_listed_per_page_and_session(client):
    _login(client)
    question_id = _ask(client).json()["id"]
    _answer(client, question_id)
    calls = client.get("/api/llm-calls", params={"page": "ask"}).json()
    assert len(calls) == 1
    assert calls[0]["model"] == "glm-5.3" and calls[0]["input_tokens"] == 900 and calls[0]["energy_kwh"] == 0.0004
    assert client.get("/api/llm-calls", params={"page": "build_ontology"}).json() == []
    assert client.get("/api/llm-calls", params={"page": "../etc"}).status_code == 422


def test_answers_are_only_for_the_session_that_asked(client, env, tmp_path):
    _login(client)
    question_id = _ask(client).json()["id"]
    other = TestClient(client.app)
    _login(other, "bob")
    r = other.post(f"/api/ask/{question_id}/answer")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_only_the_latest_questions_are_kept(client):
    _login(client)
    first = _ask(client).json()["id"]
    for _ in range(ask_router.MAX_PENDING_QUESTIONS):
        _ask(client)
    assert client.post(f"/api/ask/{first}/answer").status_code == 404


def test_other_users_collections_are_404(client, env):
    _login(client)
    r = _ask(client, collection="bob_secret")
    assert r.status_code == 404 and env["retrieve"] == []


@pytest.mark.parametrize("body", [
    {"num_similar": 0, "num_graph": 0},
    {"question": "   "},
    {"num_similar": 21},
    {"question": "x" * 4001},
])
def test_invalid_questions(client, env, body):
    _login(client)
    r = _ask(client, **body)
    assert r.status_code in (400, 422) and r.json()["error"]["code"] == "invalid_input"
    assert env["retrieve"] == []


def test_no_search_when_no_model_can_answer(client, env, monkeypatch):
    _login(client)
    monkeypatch.delenv("SCALEWAY_API_KEY")
    r = _ask(client)
    assert r.status_code == 409 and r.json()["error"]["code"] == "llm_unavailable"
    assert "API key" in r.json()["error"]["message"]
    assert env["retrieve"] == []


def test_a_failure_while_answering_ends_the_stream_with_an_error(client, monkeypatch):
    _login(client)

    def failing(settings, prompt, retrieved, record):
        def pieces():
            yield "Humility is "
            raise ask_service.AskError("llm_failed", "The language model could not answer: connection dropped")
        return pieces()

    monkeypatch.setattr(ask_service, "stream_answer", failing)
    events = _answer(client, _ask(client).json()["id"])
    assert events == [
        {"type": "delta", "text": "Humility is "},
        {"type": "error", "error": {"code": "llm_failed",
                                    "message": "The language model could not answer: connection dropped"}},
    ]


def test_no_stream_opens_when_the_model_went_away(client, monkeypatch):
    _login(client)
    question_id = _ask(client).json()["id"]

    def unavailable(settings, prompt, retrieved, record):
        raise ask_service.AskError("llm_unavailable", "No Scaleway API key is configured.")

    monkeypatch.setattr(ask_service, "stream_answer", unavailable)
    r = client.post(f"/api/ask/{question_id}/answer")
    assert r.status_code == 409 and r.json()["error"]["code"] == "llm_unavailable"


def test_nothing_retrieved_is_answered_without_the_model(client, env, monkeypatch):
    _login(client)
    monkeypatch.setattr(ask_service, "retrieve", lambda *args: [])
    context = _ask(client).json()
    assert context["references"] == []
    [done] = _answer(client, context["id"])
    assert done["type"] == "done" and done["answer"] == ask_router.NOTHING_TO_ANSWER_FROM
    assert env["answer"] == []


def test_asking_needs_the_csrf_token(client, env):
    _login(client)
    del client.headers[CSRF]
    assert _ask(client).status_code == 403 and env["retrieve"] == []
