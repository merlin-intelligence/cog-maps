"""Unit tests for cogmaps.services.ingest and cogmaps.services.ontology_jobs:
safe paths, and the job records the launch functions create.

The job stores and runners are faked: these check what gets queued, not the jobs themselves.
"""
from __future__ import annotations

import os

import pytest

from cogmaps.services import ingest, ontology_jobs
from cogmaps.services.settings import LLMSettings


class _FakeStore:
    def __init__(self, latest=None):
        self.created: list[dict] = []
        self.latest = latest

    def create_job(self, **job):
        self.created.append(job)

    def latest_job_for(self, collection, job_type=None, ontology_id=None):
        return self.latest

    def ontology_ids_for(self, collection):
        return [f"{collection}__pending"]


class _FakeRunner:
    def __init__(self):
        self.submitted: list[str] = []

    def submit(self, job_id):
        self.submitted.append(job_id)


# ── ingest: safe paths ────────────────────────────────────────────────────

@pytest.mark.parametrize("name, expected", [
    ("notes", "notes"),
    ("../../etc", ".._.._etc"),
    ("a\\b/c", "a_b_c"),
    ("..", "collection"),
    ("  ", "collection"),
])
def test_safe_path_component(name, expected):
    assert ingest.safe_path_component(name) == expected


@pytest.mark.parametrize("name, expected", [
    ("report.pdf", "report.pdf"),
    ("../../../etc/cron.d/x", "x"),
    ("C:\\Users\\me\\evil.docx", "evil.docx"),
])
def test_safe_upload_filename(name, expected):
    assert ingest.safe_upload_filename(name) == expected


def test_safe_upload_filename_names_empty_or_dot_names():
    assert ingest.safe_upload_filename("..").startswith("unnamed_")
    assert ingest.safe_upload_filename("").startswith("unnamed_")


def test_parse_gdrive_folder_id():
    url = "https://drive.google.com/drive/folders/1AbC-d_E?usp=sharing"
    assert ingest.parse_gdrive_folder_id(url) == "1AbC-d_E"
    assert ingest.parse_gdrive_folder_id(" 1AbC ") == "1AbC"


@pytest.fixture
def in_tmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_save_uploads_stays_inside_the_user_folder(in_tmp):
    upload_dir = ingest.save_uploads("bob", "../../notes", [("../../evil.txt", b"x"), ("ok.md", b"y")])
    root = os.path.realpath(in_tmp / "user_data" / "bob")
    assert os.path.realpath(upload_dir).startswith(root + os.sep)
    assert sorted(os.listdir(upload_dir)) == ["evil.txt", "ok.md"]


def test_download_dir_for_stays_inside_downloaded_corpus(in_tmp):
    path = ingest.download_dir_for("bob", "../x")
    root = os.path.realpath(in_tmp / "downloaded_corpus" / "bob")
    assert os.path.realpath(path).startswith(root + os.sep)


def test_submit_ingestion_job_records_and_queues_it(in_tmp, monkeypatch):
    store, runner = _FakeStore(), _FakeRunner()
    monkeypatch.setattr(ingest, "job_store", lambda: store)
    seen = {}

    def fake_runner(host, port):
        seen["endpoint"] = (host, port)
        return runner

    monkeypatch.setattr(ingest, "job_runner", fake_runner)
    job_id = ingest.submit_ingestion_job(
        username="bob", qdrant_collection="bob_notes", directories=b"/data/a\n",
        device="cpu", qdrant_host="qh", qdrant_port=1234,
    )
    assert runner.submitted == [job_id]
    assert seen["endpoint"] == ("qh", 1234)
    [job] = store.created
    assert job["job_id"] == job_id
    assert job["collection"] == "bob_notes"
    assert job["device"] == "cpu"
    assert job["history_file"] == os.path.join("user_data", "bob", "history_bob_notes.txt")
    with open(job["directories_file"], "rb") as f:
        assert f.read() == b"/data/a\n"


# ── ontology jobs ─────────────────────────────────────────────────────────

@pytest.fixture
def fake_ontology_jobs(monkeypatch):
    store, runner = _FakeStore(), _FakeRunner()
    monkeypatch.setattr(ontology_jobs, "ontology_job_store", lambda: store)
    monkeypatch.setattr(ontology_jobs, "ontology_job_runner", lambda host, port: runner)
    monkeypatch.setattr(ontology_jobs, "build_seed_ids",
                        lambda _store, coll, oid: {"o1": ["fibo", "schema"], "o2": ["schema", "skos"]}.get(oid, []))
    return store, runner


def test_api_key_for_picks_the_provider_key():
    settings = LLMSettings(provider="scaleway", model="m", scaleway_api_key="sk", mistral_api_key="mk")
    assert ontology_jobs.api_key_for("mistral/mistral-large", settings) == "mk"
    assert ontology_jobs.api_key_for("qwen3", settings) == "sk"
    assert ontology_jobs.api_key_env_for("mistral/x") == "MISTRAL_API_KEY"
    assert ontology_jobs.api_key_env_for("qwen3") == "SCALEWAY_API_KEY"


def test_launch_build(fake_ontology_jobs):
    store, runner = fake_ontology_jobs
    job_id = ontology_jobs.launch_build(
        qdrant_host="h", qdrant_port=1, collection="c", ontology_id="o",
        doc_filenames=["a.pdf"], model="mistral/mistral-large", domain_mode="llm", seed_ids=["fibo"],
    )
    assert runner.submitted == [job_id]
    assert store.created == [{
        "job_id": job_id, "collection": "c", "ontology_id": "o", "doc_filenames": ["a.pdf"],
        "llm_provider": "mistral", "llm_model": "mistral/mistral-large", "use_domain_discovery": True,
        "options": {"seed_ids": ["fibo"], "domain_mode": "llm"},
    }]


def test_launch_build_without_domain_discovery(fake_ontology_jobs):
    store, _ = fake_ontology_jobs
    ontology_jobs.launch_build(
        qdrant_host="h", qdrant_port=1, collection="c", ontology_id="o",
        doc_filenames=[], model="qwen3", domain_mode="none", seed_ids=[],
    )
    assert store.created[0]["use_domain_discovery"] is False
    assert store.created[0]["llm_provider"] == "scaleway"


def test_launch_merge_unions_both_sources_seeds_in_order(fake_ontology_jobs):
    store, _ = fake_ontology_jobs
    ontology_jobs.launch_merge(
        qdrant_host="h", qdrant_port=1, collection="c", ontology_id="merged",
        reference="o1", reference_collection="c1", other="o2", other_collection="c2",
        model="qwen3", min_confidence=0.7,
    )
    [job] = store.created
    assert job["job_type"] == "merge"
    assert job["options"] == {
        "reference": "o1", "other": "o2", "reference_collection": "c1", "other_collection": "c2",
        "min_confidence": 0.7, "seed_ids": ["fibo", "schema", "skos"],
    }


def test_launch_copy(fake_ontology_jobs):
    store, _ = fake_ontology_jobs
    ontology_jobs.launch_copy(
        qdrant_host="h", qdrant_port=1, collection="c", ontology_id="copy",
        source="o1", source_collection="c1",
    )
    [job] = store.created
    assert job["job_type"] == "edit"
    assert job["llm_model"] == ""
    assert job["options"] == {"source": "o1", "source_collection": "c1", "seed_ids": ["fibo", "schema"]}


def test_launch_reasoning_review_needs_infer(fake_ontology_jobs):
    store, _ = fake_ontology_jobs
    ontology_jobs.launch_reasoning(
        qdrant_host="h", qdrant_port=1, collection="c", ontology_id="o", model="qwen3",
        max_rounds=3, fix_orphans=True, dedup=False, enrich_disjointness=True,
        infer=False, review_inferences=True,
    )
    [job] = store.created
    assert job["job_type"] == "reasoning"
    assert job["options"] == {
        "max_rounds": 3, "fix_orphans": True, "dedup": False,
        "enrich_disjointness": True, "infer": False, "review_inferences": False,
    }


@pytest.mark.parametrize("latest, busy", [
    (None, False),
    ({"status": "running"}, True),
    ({"status": "pending"}, True),
    ({"status": "done"}, False),
    ({"status": "failed"}, False),
])
def test_ontology_busy(monkeypatch, latest, busy):
    monkeypatch.setattr(ontology_jobs, "ontology_job_store", lambda: _FakeStore(latest))
    assert ontology_jobs.ontology_busy("c", "o") is busy


def test_collection_ontologies_default_first_then_graphs_then_pending(fake_ontology_jobs, monkeypatch):
    monkeypatch.setattr(ontology_jobs, "sanitize_ontology_id", lambda c: f"{c}_default")
    monkeypatch.setattr(ontology_jobs, "collection_ontology_ids",
                        lambda c, graphs: [f"{c}_default", f"{c}__v2"])
    assert ontology_jobs.collection_ontologies("c", []) == ["c_default", "c__v2", "c__pending"]


def test_ontology_sources_maps_each_ontology_to_its_collection(monkeypatch):
    monkeypatch.setattr(ontology_jobs, "collection_ontology_ids",
                        lambda c, graphs: {"c1": ["o1", "o2"], "c2": ["o3"]}[c])
    assert ontology_jobs.ontology_sources(["c1", "c2"], []) == {"o1": "c1", "o2": "c1", "o3": "c2"}
