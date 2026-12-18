"""Unit tests for the framework-independent plumbing: the TTL cache, process
singletons, and secrets resolution (environment first, legacy secrets.toml second)."""
from __future__ import annotations

import threading
import time

import pytest

from cogmaps import config
from cogmaps.services import cache as cache_mod
from cogmaps.services.cache import ttl_cache
from cogmaps.services.resources import singleton

# ── ttl_cache ─────────────────────────────────────────────────────────────


def test_ttl_cache_caches_per_arguments():
    calls = []

    @ttl_cache(ttl=60)
    def f(x, y=0):
        calls.append((x, y))
        return [x + y]

    assert f(1) == [1]
    assert f(1) == [1]
    assert f(1, y=2) == [3]
    assert calls == [(1, 0), (1, 2)]


def test_ttl_cache_expires(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(cache_mod.time, "monotonic", lambda: now[0])
    calls = []

    @ttl_cache(ttl=10)
    def f():
        calls.append(1)
        return len(calls)

    assert f() == 1
    now[0] += 9
    assert f() == 1
    now[0] += 2
    assert f() == 2


def test_ttl_cache_evicts_least_recently_used():
    calls = []

    @ttl_cache(max_entries=2)
    def f(x):
        calls.append(x)
        return x

    f(1), f(2), f(1), f(3)  # 2 is the least recently used when 3 arrives
    f(1)
    f(2)
    assert calls == [1, 2, 3, 2]


def test_ttl_cache_returns_copies_so_callers_cannot_corrupt_it():
    @ttl_cache(ttl=60)
    def f():
        return {"items": [1, 2]}

    f()["items"].append(3)
    assert f() == {"items": [1, 2]}


def test_ttl_cache_clear():
    calls = []

    @ttl_cache(ttl=60)
    def f():
        calls.append(1)
        return 0

    f()
    f.clear()
    f()
    assert len(calls) == 2


def test_ttl_cache_does_not_cache_exceptions():
    attempts = []

    @ttl_cache(ttl=60)
    def f():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("backend down")
        return "ok"

    with pytest.raises(RuntimeError):
        f()
    assert f() == "ok"


# ── singleton ─────────────────────────────────────────────────────────────

def test_singleton_builds_once_per_arguments_even_under_concurrency():
    built = []

    @singleton
    def resource(name):
        time.sleep(0.05)  # widen the race window
        built.append(name)
        return object()

    results = []
    threads = [threading.Thread(target=lambda: results.append(resource("a"))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert built == ["a"]
    assert all(r is results[0] for r in results)
    assert resource("b") is not results[0]


# ── config.secret ─────────────────────────────────────────────────────────

@pytest.fixture
def legacy_secrets(tmp_path, monkeypatch):
    """Point the legacy secrets.toml lookup at a temp file; yield a writer for it."""
    path = tmp_path / "secrets.toml"
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", (path,))
    config._legacy_secrets.cache_clear()

    def write(content: str) -> None:
        path.write_text(content)
        config._legacy_secrets.cache_clear()

    yield write
    config._legacy_secrets.cache_clear()


def test_secret_reads_the_environment(monkeypatch, legacy_secrets):
    monkeypatch.setenv("SCALEWAY_API_KEY", "  from-env  ")
    assert config.scaleway_api_key() == "from-env"


def test_secret_falls_back_to_legacy_secrets_toml(monkeypatch, legacy_secrets):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    legacy_secrets('MISTRAL_API_KEY = " from-toml "\n')
    assert config.mistral_api_key() == "from-toml"


def test_environment_takes_precedence_over_legacy_secrets(monkeypatch, legacy_secrets):
    legacy_secrets('SHAREPOINT_CLIENT_ID = "toml-id"\nSHAREPOINT_CLIENT_SECRET = "toml-secret"\n')
    monkeypatch.setenv("SHAREPOINT_CLIENT_ID", "env-id")
    monkeypatch.delenv("SHAREPOINT_CLIENT_SECRET", raising=False)
    assert config.sharepoint_credentials() == ("env-id", "toml-secret")


def test_secret_is_empty_when_unset(monkeypatch, legacy_secrets):
    monkeypatch.delenv("SCALEWAY_API_KEY", raising=False)
    assert config.scaleway_api_key() == ""


def test_secret_ignores_tables_and_a_corrupted_file(monkeypatch, legacy_secrets):
    monkeypatch.delenv("USERS", raising=False)
    legacy_secrets('[USERS]\nalice = "pw"\n')
    assert config.secret("USERS") == ""
    assert config.legacy_secret_table("USERS") == {"alice": "pw"}
    legacy_secrets("not = [valid toml")
    assert config.legacy_secret_table("USERS") == {}
