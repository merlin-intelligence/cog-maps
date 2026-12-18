"""Tests of the Build ontology routes: ontologies, domain guidance, builds, reasoning, jobs, backups."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cogmaps import config
from cogmaps.api import app as app_mod
from cogmaps.api import deps
from cogmaps.api.routers import building as building_router
from cogmaps.api.routers import collections as collections_router
from cogmaps.auth import users
from cogmaps.ontology import olaf_config
from cogmaps.ontology.store import OntologyJobStore
from cogmaps.services import backend, building, ontology_editing, ontology_jobs
from cogmaps.services import settings as settings_service

CSRF = deps.CSRF_HEADER
DOCUMENTS = ["a.pdf", "b.pdf"]


class FakeStore:
    def list_collections(self):
        return ["alice_notes", "bob_secret", "public_shared"]


class FakeRunner:
    def __init__(self):
        self.submitted: list[str] = []

    def submit(self, job_id):
        self.submitted.append(job_id)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(users, "USER_DB_PATH", str(tmp_path / "users.json"))
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", ())
    config._legacy_secrets.cache_clear()
    users._failed_logins.clear()
    for var in ("COGMAPS_DEV", "APP_USERNAME", "APP_PASSWORD", "QDRANT_HOST", "QDRANT_PORT", "MISTRAL_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COGMAPS_COOKIE_SECURE", "0")
    monkeypatch.setenv("SCALEWAY_API_KEY", "sk-test")
    monkeypatch.setenv("DOMAIN_PROFILES_DIR", str(tmp_path / "profiles"))
    monkeypatch.setattr(olaf_config, "USER_DATA_DIR", tmp_path / "user_data")
    monkeypatch.setattr(settings_service, "detect_devices", lambda: ["cpu"])
    monkeypatch.setattr(settings_service, "installed_ollama_models", lambda host: [])
    users.save_user_db({"admins": ["root"], "users": {u: users.hash_password("pw") for u in ("alice", "root")}})
    monkeypatch.setattr(collections_router, "QdrantStore", lambda host, port: FakeStore())
    monkeypatch.setattr(backend, "qdrant_reachable", lambda host, port: True)
    monkeypatch.setattr(backend, "oxigraph_reachable", lambda: True)
    graphs = ["urn:olaf:alice_notes", "urn:olaf:seed:fibo"]
    monkeypatch.setattr(backend, "oxigraph_graphs", lambda: list(graphs))
    monkeypatch.setattr(backend, "clear_oxigraph_caches", lambda: None)
    monkeypatch.setattr(backend, "collection_filenames", lambda host, port, collection: list(DOCUMENTS))
    store = OntologyJobStore(str(tmp_path / "jobs.db"))
    runner = FakeRunner()
    for module in (building, ontology_jobs, building_router, ontology_editing):
        monkeypatch.setattr(module, "ontology_job_store", lambda: store)
    monkeypatch.setattr(ontology_jobs, "ontology_job_runner", lambda host, port: runner)
    yield {"store": store, "runner": runner, "graphs": graphs}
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


def test_build_collection(alice):
    r = alice.get("/api/build/collections/alice_notes")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ontologies"] == [{"id": "alice_notes", "name": "", "origin": "build", "has_content": True,
                                   "busy": False}]
    assert body["documents"] == DOCUMENTS and body["seeds"] == ["fibo"]
    assert body["discovery"]["ready"] is True


def test_only_collections_the_user_may_change(alice):
    # Read-only for non-admins, or someone else's.
    assert alice.get("/api/build/collections/public_shared").status_code == 403
    assert alice.get("/api/build/collections/bob_secret").status_code in (403, 404)
    assert alice.get("/api/build/collections/alice_notes/ontologies/bob_secret").status_code == 404


def test_builds_a_new_ontology_then_follows_it(alice, env):
    r = alice.post("/api/build/collections/alice_notes/builds", json={
        "name": "v2", "documents": ["a.pdf"], "domain_mode": "none", "seed_ids": ["fibo"]})
    assert r.status_code == 202, r.text
    job = r.json()
    assert (job["kind"], job["status"], job["ontology_id"], job["model"]) == (
        "build", "pending", "alice_notes__v2", "glm-5.3")
    assert job["options"] == {"seed_ids": ["fibo"], "domain_mode": "none"}
    assert env["runner"].submitted == [job["id"]]

    # Listed, busy, with its latest build's choices as the next one's defaults.
    ontologies = alice.get("/api/build/collections/alice_notes").json()["ontologies"]
    assert {o["id"]: o["busy"] for o in ontologies} == {"alice_notes": False, "alice_notes__v2": True}
    state = alice.get("/api/build/collections/alice_notes/ontologies/alice_notes__v2").json()
    assert state["jobs"]["build"]["id"] == job["id"] and state["seed_ids"] == ["fibo"]

    # One job at a time on an ontology.
    r = alice.post("/api/build/collections/alice_notes/builds", json={
        "ontology_id": "alice_notes__v2", "documents": ["a.pdf"]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "busy"

    store = env["store"]
    store.set_status(job["id"], "running")
    store.append_log(job["id"], "Iteration 1")
    store.append_log(job["id"], "Iteration 2")
    progress = alice.get(f"/api/build/jobs/{job['id']}").json()
    assert [line["message"] for line in progress["logs"]] == ["Iteration 1", "Iteration 2"]
    after = progress["logs"][0]["id"]
    progress = alice.get(f"/api/build/jobs/{job['id']}?after={after}").json()
    assert [line["message"] for line in progress["logs"]] == ["Iteration 2"]
    store.set_result(job["id"], {"pending_chunks": 3})
    store.set_status(job["id"], "done")
    assert alice.get(f"/api/build/jobs/{job['id']}").json()["job"]["result"] == {"pending_chunks": 3}


@pytest.mark.parametrize(("body", "code"), [
    ({"name": "", "documents": ["a.pdf"]}, "invalid_input"),
    ({"documents": ["a.pdf"]}, "invalid_input"),
    ({"name": "v2", "documents": ["z.pdf"]}, "invalid_input"),
    ({"name": "v2", "documents": ["a.pdf"], "seed_ids": ["nope"]}, "invalid_input"),
    ({"ontology_id": "alice_notes__gone", "documents": ["a.pdf"]}, "not_found"),
])
def test_invalid_builds(alice, env, body, code):
    r = alice.post("/api/build/collections/alice_notes/builds", json=body)
    assert r.json()["error"]["code"] == code, r.text
    assert env["runner"].submitted == []


def test_builds_use_the_header_model(alice, env):
    alice.patch("/api/settings", json={"llm_model": "gpt-oss-120b"})
    r = alice.post("/api/build/collections/alice_notes/builds", json={"name": "v2", "documents": ["a.pdf"]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "model_unsupported"
    alice.patch("/api/settings", json={"llm_model": "qwen3.8-27b"})
    r = alice.post("/api/build/collections/alice_notes/builds", json={"name": "v2", "documents": ["a.pdf"]})
    assert r.json()["model"] == "qwen3.8-27b"


def test_merged_or_copied_ontologies_are_not_built(alice, env):
    env["store"].create_job(job_id="m1", collection="alice_notes", ontology_id="alice_notes__merged",
                            doc_filenames=[], llm_provider="scaleway", llm_model="glm-5.3", job_type="merge",
                            options={})
    env["store"].set_status("m1", "done")
    r = alice.post("/api/build/collections/alice_notes/builds", json={
        "ontology_id": "alice_notes__merged", "documents": ["a.pdf"]})
    assert r.status_code == 400 and "builds don't extend it" in r.json()["error"]["message"]


def test_reasoning(alice, env):
    r = alice.post("/api/build/collections/alice_notes/ontologies/alice_notes/reasoning",
                   json={"max_rounds": 2, "infer": False})
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["kind"] == "reasoning" and job["options"] == {
        "max_rounds": 2, "fix_orphans": True, "dedup": True, "enrich_disjointness": True, "infer": False,
        "review_inferences": False}
    r = alice.post("/api/build/collections/alice_notes/ontologies/alice_notes/reasoning", json={})
    assert r.status_code == 409


def test_reasoning_needs_content(alice, env):
    env["graphs"].remove("urn:olaf:alice_notes")
    r = alice.post("/api/build/collections/alice_notes/ontologies/alice_notes/reasoning", json={})
    assert r.status_code == 400


def test_domain_guidance(alice, monkeypatch):
    from cogmaps.ontology import domain_discovery

    guidance = alice.get("/api/build/collections/alice_notes/guidance").json()
    assert guidance["blueprint"] is None and guidance["manual"] is None
    assert guidance["template"].startswith("When analyzing")
    assert alice.put("/api/build/collections/alice_notes/guidance/blueprint", json={"text": "x"}).status_code == 404

    r = alice.put("/api/build/collections/alice_notes/guidance/manual", json={"text": "  Look for laws.  "})
    assert r.json()["manual"] == "Look for laws."

    def discover(store, collection, *, model, force):
        assert (collection, force) == ("alice_notes", True)
        blueprint = domain_discovery.DomainBlueprint(inferred_domain="Climate finance", generated_at="2026-12-18T10:00:00",
                                                     source_document_count=2)
        domain_discovery.save_blueprint(collection, blueprint)
        return blueprint

    monkeypatch.setattr(domain_discovery, "discover_domain", discover)
    r = alice.post("/api/build/collections/alice_notes/guidance/discover")
    assert r.status_code == 200, r.text
    blueprint = r.json()["blueprint"]
    assert blueprint["inferred_domain"] == "Climate finance" and blueprint["edited"] is False
    assert blueprint["text"].startswith("When analyzing Climate finance")

    r = alice.put("/api/build/collections/alice_notes/guidance/blueprint", json={"text": "My own text."})
    assert r.json()["blueprint"]["edited"] is True and r.json()["blueprint"]["text"] == "My own text."
    r = alice.put("/api/build/collections/alice_notes/guidance/blueprint", json={"text": " "})
    assert r.json()["blueprint"]["edited"] is False


def test_a_failed_discovery(alice, monkeypatch):
    from cogmaps.ontology import domain_discovery

    def discover(store, collection, *, model, force):
        raise RuntimeError("the model is down")

    monkeypatch.setattr(domain_discovery, "discover_domain", discover)
    r = alice.post("/api/build/collections/alice_notes/guidance/discover")
    assert r.status_code == 502 and "the model is down" in r.json()["error"]["message"]


def test_backups(alice, env, monkeypatch):
    restored = []
    monkeypatch.setattr(olaf_config, "restore_oxigraph_graph", lambda oid, ttl, url: restored.append((oid, ttl)))
    olaf_config.save_backup("alice_notes", "alice_notes", "@prefix : <x> .")
    [backup] = alice.get("/api/build/collections/alice_notes/ontologies/alice_notes").json()["backups"]
    base = f"/api/build/collections/alice_notes/ontologies/alice_notes/backups/{backup}"
    r = alice.get(base)
    assert r.text == "@prefix : <x> ." and "attachment" in r.headers["content-disposition"]
    assert alice.get("/api/build/collections/alice_notes/ontologies/alice_notes/backups/20200101-000000"
                     ).status_code == 404
    assert alice.get("/api/build/collections/alice_notes/ontologies/alice_notes/backups/..%2Fx").status_code in (
        404, 422)
    assert alice.post(f"{base}/restore").status_code == 204
    assert restored == [("alice_notes", "@prefix : <x> .")]
    with open(olaf_config.ttl_path_for("alice_notes", "alice_notes")) as f:
        assert f.read() == "@prefix : <x> ."


def test_llm_calls(alice, env):
    call = {"timestamp": "2026-12-18T10:00:00", "model": "glm-5.3", "input_tokens": 10, "cached_tokens": 0, "output_tokens": 5,
            "latency_s": 1.0, "energy_kwh": None, "gwp_kgco2eq": None, "adpe_kgsbeq": None, "pe_mj": None,
            "wcf_l": None}
    job = alice.post("/api/build/collections/alice_notes/ontologies/alice_notes/reasoning", json={}).json()
    env["store"].append_llm_call(job["id"], call)
    # Recorded before cached_tokens existed.
    old = {k: v for k, v in call.items() if k != "cached_tokens"} | {"timestamp": "2026-10-22T17:59:28"}
    env["store"].append_llm_call(job["id"], old)
    calls = alice.get("/api/build/collections/alice_notes/ontologies/alice_notes/llm-calls").json()
    assert [(c["timestamp"], c["cached_tokens"]) for c in calls] == [
        ("2026-10-22T17:59:28", 0), ("2026-12-18T10:00:00", 0)]


# ── Merging and copying ──

def test_merges_two_visible_ontologies_into_a_new_one(alice, env):
    env["graphs"].append("urn:olaf:public_shared")
    body = {"name": "Merged", "reference": {"collection": "alice_notes", "id": "alice_notes"},
            "other": {"collection": "public_shared", "id": "public_shared"}, "min_confidence": 0.8}
    r = alice.post("/api/build/collections/alice_notes/merges", json=body)
    assert r.status_code == 202, r.text
    job = r.json()
    assert (job["kind"], job["ontology_id"], job["model"]) == ("merge", "alice_notes__merged", "glm-5.3")
    assert job["options"]["reference"] == "alice_notes" and job["options"]["other_collection"] == "public_shared"
    assert job["options"]["min_confidence"] == 0.8
    ontologies = alice.get("/api/build/collections/alice_notes").json()["ontologies"]
    assert {o["id"]: o["origin"] for o in ontologies}["alice_notes__merged"] == "merge"

    # A merge never extends an ontology.
    r = alice.post("/api/build/collections/alice_notes/merges", json=body)
    assert r.status_code == 409 and r.json()["error"]["code"] == "exists"
    r = alice.post("/api/build/collections/alice_notes/merges", json={**body, "name": "x", "other": body["reference"]})
    assert r.status_code == 400
    # Only ontologies the user can see.
    for other in ({"collection": "alice_notes", "id": "alice_notes__nope"},
                  {"collection": "bob_secret", "id": "bob_secret"}):
        r = alice.post("/api/build/collections/alice_notes/merges", json={**body, "name": "y", "other": other})
        assert r.status_code in (403, 404), r.text


def test_copies_an_ontology_to_edit_it(alice, env):
    r = alice.post("/api/build/collections/alice_notes/copies",
                   json={"name": "Reviewed", "source": {"collection": "alice_notes", "id": "alice_notes"}})
    assert r.status_code == 202, r.text
    job = r.json()
    assert (job["kind"], job["ontology_id"], job["options"]["source"]) == (
        "edit", "alice_notes__reviewed", "alice_notes")
    state = alice.get("/api/build/collections/alice_notes/ontologies/alice_notes__reviewed").json()
    assert state["ontology"]["origin"] == "edit" and state["jobs"]["edit"]["id"] == job["id"]


def test_alignment_of_a_merge(alice, env):
    base = "/api/build/collections/alice_notes/ontologies/alice_notes/alignment"
    assert alice.get(base).status_code == 404
    path = olaf_config.alignment_path_for("alice_notes", "alice_notes")
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("subject_id\tpredicate_id\n")
    r = alice.get(base)
    assert r.status_code == 200 and r.text.startswith("subject_id") and "attachment" in r.headers["content-disposition"]


# ── Editing a copy by chat ──

@pytest.fixture
def copy(alice, env):
    """A finished copy to edit, alice_notes__reviewed."""
    job = alice.post("/api/build/collections/alice_notes/copies",
                     json={"name": "Reviewed", "source": {"collection": "alice_notes", "id": "alice_notes"}}).json()
    env["graphs"].append("urn:olaf:alice_notes__reviewed")
    return job


def _settled(client, base):
    import time
    for _ in range(200):
        chat = client.get(base).json()
        if chat["running"] is None:
            return chat
        time.sleep(0.05)
    raise AssertionError("the chat operation never ended")


@pytest.fixture
def fake_agent(monkeypatch):
    """The editing agent and OLAF, faked: each request proposes one change."""
    from contextlib import asynccontextmanager

    from cogmaps.ontology import editing_agent, runner
    from cogmaps.qdrant import store as qdrant_store
    from cogmaps.services import resources

    calls = {"restored": []}

    @asynccontextmanager
    async def olaf_for(**_kw):
        yield None

    async def ask(session, conversation, request, **_kw):
        conversation.settle()
        turn = editing_agent.EditTurn(request=request, answer=f"About {request}.", tool_log=["concept_get(…)"])
        turn.changes.append(conversation.new_change("concept_update", {"uri": "x#Car"}, "Clearer."))
        conversation.turns.append(turn)
        return turn

    async def apply_changes(session, conversation, turn, selected, log):
        for c in turn.pending:
            c.status = "applied" if c.id in selected else "discarded"
        return [c for c in turn.changes if c.status == "applied"]

    async def final_export(session, ontology_id, *, export_cb, log):
        export_cb("@prefix : <x#> . :Car a :Thing .")

    monkeypatch.setattr(editing_agent, "olaf_for", olaf_for)
    monkeypatch.setattr(editing_agent, "ask", ask)
    monkeypatch.setattr(editing_agent, "apply_changes", apply_changes)
    monkeypatch.setattr(editing_agent, "ChunkSources", lambda *a: None)
    monkeypatch.setattr(editing_agent, "restore_and_reindex", lambda **kw: calls["restored"].append(kw["ttl"]))
    monkeypatch.setattr(runner, "final_export", final_export)
    monkeypatch.setattr(qdrant_store, "QdrantStore", lambda host, port: type("S", (), {"client": None})())
    monkeypatch.setattr(resources, "get_embedder", lambda device: type("E", (), {"encode_query": None})())
    monkeypatch.setattr(olaf_config, "export_oxigraph_ontology_ttl", lambda oid, url: "@prefix : <x#> . :Car a :X .")
    monkeypatch.setattr(olaf_config, "has_ontology_content", lambda ttl: True)
    return calls


def test_chat_only_on_a_finished_copy(alice, env, copy):
    assert alice.get("/api/build/collections/alice_notes/ontologies/alice_notes/chat").status_code == 409
    base = "/api/build/collections/alice_notes/ontologies/alice_notes__reviewed/chat"
    assert alice.get(base).json()["error"]["code"] == "not_editable"
    env["store"].set_status(copy["id"], "done")
    assert alice.get(base).json() == {"turns": [], "running": None, "request": None, "log": [], "error": None}


def test_chat_proposes_applies_and_undoes(alice, env, copy, fake_agent):
    env["store"].set_status(copy["id"], "done")
    base = "/api/build/collections/alice_notes/ontologies/alice_notes__reviewed/chat"

    r = alice.post(base, json={"request": "merge Car and Vehicle"})
    assert r.status_code == 202, r.text
    chat = _settled(alice, base)
    assert chat["error"] is None
    [turn] = chat["turns"]
    assert turn["answer"] == "About merge Car and Vehicle." and turn["undoable"] is False
    assert [(c["id"], c["status"], c["reason"]) for c in turn["changes"]] == [(1, "proposed", "Clearer.")]

    assert alice.post(f"{base}/apply", json={"changes": [9]}).status_code == 400
    assert alice.post(f"{base}/apply", json={"changes": [1]}).status_code == 202
    chat = _settled(alice, base)
    assert chat["error"] is None, chat["log"]
    [turn] = chat["turns"]
    assert turn["changes"][0]["status"] == "applied" and turn["undoable"] is True
    # Backed up first; the fallback copy follows the export.
    assert len(alice.get("/api/build/collections/alice_notes/ontologies/alice_notes__reviewed").json()["backups"]) == 1
    with open(olaf_config.ttl_path_for("alice_notes", "alice_notes__reviewed")) as f:
        assert f.read() == "@prefix : <x#> . :Car a :Thing ."
    assert any("[chat edit]" in message for _, message in env["store"].get_logs(copy["id"]))

    assert alice.post(f"{base}/undo").status_code == 202
    chat = _settled(alice, base)
    assert chat["turns"][0]["changes"][0]["status"] == "undone" and chat["turns"][0]["undoable"] is False
    assert fake_agent["restored"] == ["@prefix : <x#> . :Car a :X ."]
    assert alice.post(f"{base}/undo").status_code == 400

    assert alice.delete(base).status_code == 204
    assert alice.get(base).json()["turns"] == []


def test_chat_waits_for_a_job_on_the_ontology(alice, env, copy, fake_agent):
    env["store"].set_status(copy["id"], "done")
    base = "/api/build/collections/alice_notes/ontologies/alice_notes__reviewed/chat"
    alice.post(base, json={"request": "review"})
    _settled(alice, base)
    alice.post("/api/build/collections/alice_notes/ontologies/alice_notes__reviewed/reasoning", json={})
    r = alice.post(f"{base}/apply", json={"changes": [1]})
    assert r.status_code == 409 and r.json()["error"]["code"] == "busy"
