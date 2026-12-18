"""Tests of the Explore ontology routes (listing, Turtle, explorer, SPARQL) and of the seed tasks."""
from __future__ import annotations

import io
import threading
import time

import pytest
from fastapi.testclient import TestClient

from cogmaps import config
from cogmaps.api import app as app_mod
from cogmaps.api import deps
from cogmaps.api.routers import collections as collections_router
from cogmaps.auth import users
from cogmaps.ontology import oxigraph_client
from cogmaps.ontology import seeds as seeds_module
from cogmaps.services import backend, seed_tasks
from cogmaps.services import ontologies as ontology_service
from cogmaps.services import settings as settings_service

CSRF = deps.CSRF_HEADER
# Before any test replaces it.
_real_run_query = oxigraph_client.run_query

GRAPHS = [
    "urn:olaf:alice_notes", "urn:olaf:alice_notes__draft", "urn:olaf:bob_secret",
    "urn:olaf:public_shared", "urn:olaf:seed:fibo",
]
TTL = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
<http://x/Report> a owl:Class ; rdfs:label "Report" .
"""


class FakeStore:
    def list_collections(self):
        return ["alice_notes", "bob_secret", "public_shared"]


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
    users.save_user_db({"admins": ["root"], "users": {u: users.hash_password("pw") for u in ("alice", "root")}})
    monkeypatch.setattr(collections_router, "QdrantStore", lambda host, port: FakeStore())
    monkeypatch.setattr(backend, "qdrant_reachable", lambda host, port: True)
    monkeypatch.setattr(backend, "oxigraph_reachable", lambda: True)
    monkeypatch.setattr(backend, "oxigraph_graphs", lambda: list(GRAPHS))
    monkeypatch.setattr(backend, "clear_oxigraph_caches", lambda: None)
    ontology_service.turtle.clear()
    ontology_service.explorer_html.clear()
    queries: list[dict] = []

    def run_query(url, query, *, graph=None):
        queries.append({"query": query, "graph": graph})
        if query.startswith("CONSTRUCT"):
            return "turtle", TTL
        if query.startswith("ASK"):
            return "table", {"head": {}, "boolean": True}
        rows = [{"s": {"type": "uri", "value": f"http://x/{i}"}} for i in range(1500)]
        return "table", {"head": {"vars": ["s"]}, "results": {"bindings": rows}}

    monkeypatch.setattr(ontology_service, "run_query", run_query)
    monkeypatch.setattr(oxigraph_client, "run_query", run_query)
    seed_tasks._tasks.clear()
    yield {"queries": queries}
    seed_tasks._tasks.clear()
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


def test_lists_the_ontologies_of_visible_collections_only(alice):
    r = alice.get("/api/ontologies")
    assert r.status_code == 200, r.text
    assert [(o["collection"], o["id"], o["name"]) for o in r.json()] == [
        ("alice_notes", "alice_notes", ""),
        ("alice_notes", "alice_notes__draft", "draft"),
        ("public_shared", "public_shared", ""),
    ]
    assert r.json()[2]["is_public"] and r.json()[2]["collection_label"] == "shared"


def test_turtle_export_is_an_attachment(alice):
    r = alice.get("/api/ontologies/alice_notes/alice_notes__draft/turtle")
    assert r.status_code == 200 and r.text == TTL
    assert r.headers["content-type"].startswith("text/turtle")
    assert 'filename="alice_notes__draft.ttl"' in r.headers["content-disposition"]


@pytest.mark.parametrize("path", [
    "/api/ontologies/bob_secret/bob_secret/turtle",  # another user's collection
    "/api/ontologies/alice_notes/bob_secret/turtle",  # an ontology of another collection
    "/api/ontologies/alice_notes/alice_notes__missing/explorer",
])
def test_other_ontologies_are_not_found(alice, path):
    assert alice.get(path).status_code == 404


def test_the_explorer_page_is_sandboxed(alice):
    r = alice.get("/api/ontologies/alice_notes/alice_notes/explorer")
    assert r.status_code == 200, r.text
    assert r.headers["content-security-policy"].startswith("sandbox allow-scripts")
    assert "Report" in r.text
    assert "content-disposition" not in r.headers
    r = alice.get("/api/ontologies/alice_notes/alice_notes/explorer?download=true")
    assert r.headers["content-disposition"] == 'attachment; filename="alice_notes_explorer.html"'
    assert r.headers["content-security-policy"].startswith("sandbox")


def test_sparql_only_sees_the_ontology(alice, env):
    r = alice.post("/api/ontologies/alice_notes/alice_notes/sparql",
                   json={"query": "SELECT ?s FROM <urn:olaf:bob_secret> WHERE { ?s ?p ?o }"})
    assert r.status_code == 200, r.text
    assert env["queries"][-1]["graph"] == "urn:olaf:alice_notes"
    body = r.json()
    assert body["kind"] == "table" and body["variables"] == ["s"]
    assert len(body["rows"]) == 1000 and body["truncated"] and body["max_rows"] == 1000
    assert body["rows"][0] == {"s": {"type": "uri", "value": "http://x/0"}}

    r = alice.post("/api/ontologies/alice_notes/alice_notes/sparql", json={"query": "ASK { ?s ?p ?o }"})
    assert r.json()["kind"] == "boolean" and r.json()["boolean"] is True
    r = alice.post("/api/ontologies/alice_notes/alice_notes/sparql",
                   json={"query": "CONSTRUCT { ?s ?p ?o } WHERE { ?s ?p ?o }"})
    assert r.json()["kind"] == "graph" and r.json()["turtle"] == TTL


@pytest.mark.parametrize("query", [
    "SELECT * WHERE { SERVICE <http://internal/sparql> { ?s ?p ?o } }",
    "select * where {\n  service <http://internal/sparql> { ?s ?p ?o } }",
])
def test_federated_queries_are_refused(alice, env, query):
    r = alice.post("/api/ontologies/alice_notes/alice_notes/sparql", json={"query": query})
    assert r.status_code == 422 and r.json()["error"]["code"] == "query_refused"
    assert env["queries"] == []


def test_service_in_a_string_iri_or_comment_is_not_a_keyword(alice, env):
    query = ('SELECT ?s WHERE { ?s ?p "customer service" . ?s ?q <http://x/SERVICE> } '
             "# no SERVICE here")
    r = alice.post("/api/ontologies/alice_notes/alice_notes/sparql", json={"query": query})
    assert r.status_code == 200, r.text


def test_updates_are_refused(alice, monkeypatch):
    # The real client: its read-only guard answers before any request is sent.
    monkeypatch.setattr(ontology_service, "run_query", _real_run_query)
    r = alice.post("/api/ontologies/alice_notes/alice_notes/sparql",
                   json={"query": "DELETE WHERE { ?s ?p ?o }"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "query_refused"


def test_run_query_sends_the_graph(monkeypatch):
    sent = {}

    class Answer:
        status_code = 200
        headers = {"Content-Type": "application/sparql-results+json"}

        def json(self):
            return {"head": {}, "boolean": False}

    def post(url, *, params=None, data=None, headers=None, timeout=None):
        sent["params"] = params
        return Answer()

    monkeypatch.setattr(oxigraph_client.requests, "post", post)
    _real_run_query("http://oxigraph", "ASK {}", graph="urn:a")
    assert sent["params"] == [("default-graph-uri", "urn:a"), ("named-graph-uri", "urn:a")]
    with pytest.raises(ValueError):
        _real_run_query("http://oxigraph", "ASK {}", graph="")


# ── Seeds ──

def _wait(client: TestClient, task_id: str) -> dict:
    for _ in range(200):
        task = client.get(f"/api/seed-tasks/{task_id}").json()
        if task["status"] != "running":
            return task
        time.sleep(0.02)
    raise AssertionError("The task did not finish.")


def test_only_admins_load_seeds(alice):
    assert alice.post("/api/seeds/url", json={"url": "https://example.org/fibo.ttl"}).status_code == 403
    assert alice.get("/api/seed-tasks").status_code == 403


def test_loading_a_seed_runs_in_the_background(root, monkeypatch):
    release = threading.Event()
    calls = []

    def load(url, *, qdrant_url, seed_id=None, fmt=None):
        calls.append((url, qdrant_url, seed_id, fmt))
        release.wait(5)
        return "Loaded 12 triples."

    monkeypatch.setattr(seeds_module, "load_seed_from_url", load)
    r = root.post("/api/seeds/url", json={"url": "https://example.org/fibo.ttl", "seed_id": "fibo", "format": "ttl"})
    assert r.status_code == 202, r.text
    task = r.json()
    assert task["status"] == "running" and task["source"] == "https://example.org/fibo.ttl"
    assert root.get("/api/seed-tasks").json()["id"] == task["id"]
    # One at a time, and no deletion meanwhile.
    r = root.post("/api/seeds/url", json={"url": "https://example.org/other.ttl"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "busy"
    assert root.delete("/api/seeds/fibo").status_code == 409

    release.set()
    done = _wait(root, task["id"])
    assert done["status"] == "done" and done["message"] == "Loaded 12 triples."
    assert calls == [("https://example.org/fibo.ttl", "http://localhost:6333", "fibo", "ttl")]
    assert root.get("/api/seed-tasks").json() is None


def test_a_failed_load_says_why(root, monkeypatch):
    def load(data, filename, *, qdrant_url, seed_id=None, fmt=None):
        assert (data, filename, seed_id) == (b"@prefix x: <y> .", "schema.ttl", None)
        raise RuntimeError("olaf load-seed: parse error line 1")

    monkeypatch.setattr(seeds_module, "load_seed_from_file", load)
    r = root.post("/api/seeds/file", files={"file": ("schema.ttl", io.BytesIO(b"@prefix x: <y> ."))})
    assert r.status_code == 202, r.text
    failed = _wait(root, r.json()["id"])
    assert failed["status"] == "failed" and "parse error" in failed["message"]


@pytest.mark.parametrize(("request_kwargs", "code"), [
    ({"files": {"file": ("notes.pdf", io.BytesIO(b"x"))}}, "unsupported_format"),
    ({"files": {"file": ("a.ttl", io.BytesIO(b"x"))}, "data": {"seed_id": "bad id!"}}, "invalid_input"),
    ({"files": {"file": ("a.ttl", io.BytesIO(b"x"))}, "data": {"format": "pdf"}}, "invalid_input"),
])
def test_invalid_seed_files_are_refused(root, request_kwargs, code):
    r = root.post("/api/seeds/file", **request_kwargs)
    assert r.status_code == 422 and r.json()["error"]["code"] == code


def test_reindexing_needs_a_loaded_seed(root, monkeypatch):
    monkeypatch.setattr(seeds_module, "index_seed", lambda seed_id, *, qdrant_url: f"Indexed {seed_id}.")
    assert root.post("/api/seeds/unknown/reindex").status_code == 404
    r = root.post("/api/seeds/fibo/reindex")
    assert r.status_code == 202 and r.json()["kind"] == "reindex"
    assert _wait(root, r.json()["id"])["message"] == "Indexed fibo."


# ── Asking questions ──

ONTOLOGY_TTL = """@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix : <http://olaf.local/ontology#> .
:Vehicle a owl:Class ; rdfs:label "Vehicle" .
:Car a owl:Class ; rdfs:label "Car" ; rdfs:subClassOf :Vehicle .
:Wheel a owl:Class ; rdfs:label "Wheel" .
"""
READ_CHUNK = "11111111-1111-1111-1111-111111111111"
CITED_CHUNK = "22222222-2222-2222-2222-222222222222"


def _events(response) -> list[dict]:
    import json

    return [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith("data:")]


@pytest.fixture
def agent(env, monkeypatch):
    """A fake search agent: logs, reads a chunk, touches :Car, and cites another chunk."""
    from cogmaps.ontology import search_agent
    from cogmaps.qdrant import store as qdrant_store

    monkeypatch.setenv("SCALEWAY_API_KEY", "sk-test")
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.setattr(oxigraph_client, "export_graph_ttl", lambda url, graph: ONTOLOGY_TTL)
    calls: list[dict] = []
    release = threading.Event()
    release.set()

    async def ask_collection(conversation, question, *, qdrant_url, collection, model, api_key, log):
        calls.append({"question": question, "collection": collection, "model": model, "api_key": api_key,
                      "history": len(conversation.turns)})
        log("concept_search(query='car')")
        assert release.wait(5)
        if question == "fail":
            raise RuntimeError("the model is down")
        trace = search_agent.SearchTrace()
        trace.record("concept_get", {"uri": "http://olaf.local/ontology#Car"},
                     '{"uri": "http://olaf.local/ontology#Car"}', True)
        trace.record("chunk_read", {"chunk_id": READ_CHUNK},
                     f'{{"id": "{READ_CHUNK}", "doc_id": "cars.pdf", "chunk_index": 3, "text": "Cars roll."}}', True)
        trace.record("sparql_query", {"query": "SELECT * WHERE { ?s ?p ?o }"}, "boom", False)
        turn = search_agent.SearchTurn(question, f"Cars are vehicles [chunk {CITED_CHUNK}, doc specs.pdf].", trace)
        conversation.turns.append(turn)
        return turn

    class Point:
        id = CITED_CHUNK
        payload = {"filename": "specs.pdf", "chunk_number": 7, "text": "A car is a vehicle."}

    class Client:
        def retrieve(self, collection, ids, **kwargs):
            assert collection == "alice_notes" and ids == [CITED_CHUNK]
            return [Point()]

    class Store:
        def __init__(self, host, port):
            self.client = Client()

    monkeypatch.setattr(search_agent, "ask_collection", ask_collection)
    monkeypatch.setattr(qdrant_store, "QdrantStore", Store)
    return {"calls": calls, "release": release}


CONVERSATION = "/api/ontologies/alice_notes/alice_notes/conversation"


def test_the_agent_uses_the_header_model(alice, agent):
    assert alice.get("/api/ontology-search/model").json() == {
        "model": "glm-5.3", "supported": True, "ready": True, "problem": None}
    alice.patch("/api/settings", json={"llm_provider": "scaleway", "llm_model": "qwen3.8-27b"})
    alice.post(CONVERSATION, json={"question": "What is a car?"})
    assert agent["calls"][-1]["model"] == "qwen3.8-27b"

    # Tool calling doesn't work with this one through Chat Completions.
    alice.patch("/api/settings", json={"llm_model": "gpt-oss-120b"})
    model = alice.get("/api/ontology-search/model").json()
    assert model["supported"] is False and "pick another model in the header" in model["problem"]
    r = alice.post(CONVERSATION, json={"question": "Hi"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "model_unsupported"
    assert len(agent["calls"]) == 1


def test_asks_an_ontology_and_keeps_the_conversation(alice, agent):
    r = alice.post(CONVERSATION, json={"question": "What is a car?"})
    assert r.status_code == 200, r.text
    events = _events(r)
    assert [e["type"] for e in events] == ["log", "log", "done"]
    assert events[0]["message"] == "concept_search(query='car')"
    turn = events[-1]["turn"]
    assert agent["calls"][0] == {"question": "What is a car?", "collection": "alice_notes", "model": "glm-5.3",
                                 "api_key": "sk-test", "history": 0}
    assert turn["focus"] == ["http://olaf.local/ontology#Car"]
    # With its neighbour Vehicle; without, Car alone.
    assert {n["label"]: n["highlighted"] for n in turn["graph"]["nodes"]} == {"Car": True, "Vehicle": False}
    assert turn["graph"]["edges"] == [{"source": "http://olaf.local/ontology#Car",
                                       "target": "http://olaf.local/ontology#Vehicle",
                                       "label": "subClassOf", "kind": "subclass"}]
    assert [n["label"] for n in turn["focus_graph"]["nodes"]] == ["Car"]
    # The cited chunk first, fetched from Qdrant; then the one only read.
    assert [(c["id"], c["filename"], c["chunk_number"], c["cited"]) for c in turn["chunks"]] == [
        (CITED_CHUNK, "specs.pdf", 7, True), (READ_CHUNK, "cars.pdf", 3, False)]
    assert turn["sparql_queries"] == [{"query": "SELECT * WHERE { ?s ?p ?o }", "ok": False, "result": "boom"}]
    assert turn["tool_calls"][0] == {"call": "concept_get(uri='http://olaf.local/ontology#Car')", "ok": True}

    # A follow-up sees the first turn; the conversation lists both.
    alice.post(CONVERSATION, json={"question": "And a wheel?"})
    assert agent["calls"][1]["history"] == 1
    conversation = alice.get(CONVERSATION).json()
    assert [t["question"] for t in conversation["turns"]] == ["What is a car?", "And a wheel?"]
    assert conversation["running"] is False

    assert alice.delete(CONVERSATION).status_code == 204
    assert alice.get(CONVERSATION).json()["turns"] == []
    alice.post(CONVERSATION, json={"question": "Again?"})
    assert agent["calls"][2]["history"] == 0


def test_a_failed_search_is_an_error_event(alice, agent):
    events = _events(alice.post(CONVERSATION, json={"question": "fail"}))
    assert events[-1] == {"type": "error", "error": {"code": "search_failed",
                                                      "message": "The search failed: the model is down"}}
    assert alice.get(CONVERSATION).json() == {"turns": [], "running": False}


def test_search_refusals(alice, agent, monkeypatch):
    r = alice.post(CONVERSATION, json={"question": "   "})
    assert r.status_code == 400
    # Another user's collection, an unknown ontology.
    assert alice.post("/api/ontologies/bob_secret/bob_secret/conversation",
                      json={"question": "Hi"}).status_code == 404
    assert alice.get("/api/ontologies/alice_notes/nope/conversation").status_code == 404
    monkeypatch.delenv("SCALEWAY_API_KEY")
    r = alice.post(CONVERSATION, json={"question": "Hi"})
    assert r.status_code == 409 and r.json()["error"]["code"] == "llm_unavailable"
    assert agent["calls"] == []


def test_one_question_at_a_time(alice, agent, tmp_path):
    agent["release"].clear()
    first = threading.Thread(
        target=lambda: alice.post(CONVERSATION, json={"question": "slow"}))
    first.start()
    try:
        for _ in range(100):
            if alice.get(CONVERSATION).json()["running"]:
                break
            time.sleep(0.05)
        r = alice.post(CONVERSATION, json={"question": "Another"})
        assert r.status_code == 409 and r.json()["error"]["code"] == "busy"
        assert alice.delete(CONVERSATION).status_code == 409
    finally:
        agent["release"].set()
        first.join(10)
    assert [t["question"] for t in alice.get(CONVERSATION).json()["turns"]] == ["slow"]
