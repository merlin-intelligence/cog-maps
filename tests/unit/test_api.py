"""Tests of the web API (cogmaps.api): sessions, sign-in, CSRF, access rules,
settings, and the front-end fallback. Backends are faked: no Qdrant, Ollama or torch."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cogmaps import config
from cogmaps.api import app as app_mod
from cogmaps.api import deps
from cogmaps.api.routers import settings as settings_router
from cogmaps.api.sessions import SESSION_COOKIE, SessionStore
from cogmaps.auth import users
from cogmaps.services import backend
from cogmaps.services import settings as settings_service

CSRF = deps.CSRF_HEADER


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    monkeypatch.setattr(users, "USER_DB_PATH", str(tmp_path / "users.json"))
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", ())
    config._legacy_secrets.cache_clear()
    users._failed_logins.clear()
    for var in ("COGMAPS_DEV", "APP_USERNAME", "APP_PASSWORD", "LLM_PROVIDER", "QDRANT_HOST", "QDRANT_PORT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("COGMAPS_COOKIE_SECURE", "0")  # the test client speaks plain HTTP
    monkeypatch.setenv("SCALEWAY_API_KEY", "sk")
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.setattr(settings_service, "detect_devices", lambda: ["cuda", "cpu"])
    monkeypatch.setattr(settings_router, "detect_devices", lambda: ["cuda", "cpu"])
    monkeypatch.setattr(settings_service, "installed_ollama_models", lambda host: [])
    monkeypatch.setattr(backend, "qdrant_reachable", lambda host, port: host == "localhost")
    monkeypatch.setattr(backend, "oxigraph_reachable", lambda: False)
    yield
    config._legacy_secrets.cache_clear()


@pytest.fixture
def dist(tmp_path):
    d = tmp_path / "dist"
    (d / "assets").mkdir(parents=True)
    (d / "index.html").write_text("<!doctype html><div id=root></div>")
    (d / "assets" / "app-123.js").write_text("console.log(1)")
    (d / "favicon.svg").write_text("<svg/>")
    return d


@pytest.fixture
def client(dist):
    return TestClient(app_mod.create_app(frontend_dist=dist))


def _accounts(admins=(), **passwords):
    users.save_user_db({
        "admins": list(admins),
        "users": {u: users.hash_password(p) for u, p in passwords.items()},
    })


def _login(client, username="alice", password="pw"):
    r = client.post("/api/auth/login", json={"username": username, "password": password},
                    headers={CSRF: "1"})
    assert r.status_code == 200, r.text
    return r.json()["csrf_token"]


# ── sign-in ───────────────────────────────────────────────────────────────

def test_requests_without_a_session_get_401(client):
    _accounts(alice="pw")
    r = client.get("/api/me")
    assert r.status_code == 401
    assert r.json() == {"error": {"code": "not_authenticated", "message": "Sign in to continue."}}


def test_login_sets_an_httponly_session_cookie_and_returns_me(client):
    _accounts(admins=["alice"], alice="pw")
    r = client.post("/api/auth/login", json={"username": "alice", "password": "pw"}, headers={CSRF: "1"})
    assert r.status_code == 200
    body = r.json()
    assert body["username"] == "alice" and body["is_admin"] is True and body["is_guest"] is False
    assert body["csrf_token"]
    cookie = r.headers["set-cookie"]
    assert cookie.startswith(f"{SESSION_COOKIE}=")
    assert "HttpOnly" in cookie and "SameSite=lax" in cookie
    assert client.get("/api/me").json()["username"] == "alice"


def test_session_cookie_is_secure_by_default(client, monkeypatch):
    monkeypatch.delenv("COGMAPS_COOKIE_SECURE")
    _accounts(alice="pw")
    r = client.post("/api/auth/login", json={"username": "alice", "password": "pw"}, headers={CSRF: "1"})
    assert "Secure" in r.headers["set-cookie"]


def test_login_requires_the_csrf_header(client):
    _accounts(alice="pw")
    r = client.post("/api/auth/login", json={"username": "alice", "password": "pw"})
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "csrf_failed"


def test_wrong_password_is_401_without_saying_which_part_is_wrong(client):
    _accounts(alice="pw")
    for username in ("alice", "nobody"):
        r = client.post("/api/auth/login", json={"username": username, "password": "x"}, headers={CSRF: "1"})
        assert r.status_code == 401
        assert r.json()["error"] == {"code": "invalid_credentials", "message": "Wrong username or password."}


def test_login_lockout_is_429_with_retry_after(client):
    _accounts(alice="pw")
    for _ in range(users.MAX_LOGIN_ATTEMPTS):
        client.post("/api/auth/login", json={"username": "alice", "password": "x"}, headers={CSRF: "1"})
    r = client.post("/api/auth/login", json={"username": "alice", "password": "pw"}, headers={CSRF: "1"})
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) > 0


def test_login_rotates_the_session_id(client):
    _accounts(alice="pw")
    _login(client)
    first = client.cookies[SESSION_COOKIE]
    _login(client)
    second = client.cookies[SESSION_COOKIE]
    assert first != second
    # Send the old id alone: set() next to the server's cookie would send both,
    # in an order that depends on the Python version.
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE, first)
    assert client.get("/api/me").status_code == 401


def test_empty_credentials_are_rejected_as_invalid_input(client):
    _accounts(alice="pw")
    r = client.post("/api/auth/login", json={"username": "", "password": "pw"}, headers={CSRF: "1"})
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_input"


def test_logout_ends_the_session(client):
    _accounts(alice="pw")
    token = _login(client)
    old = client.cookies[SESSION_COOKIE]
    assert client.post("/api/auth/logout", headers={CSRF: token}).status_code == 204
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE, old)
    assert client.get("/api/me").status_code == 401


def test_corrupted_user_db_fails_closed(client):
    with open(users.USER_DB_PATH, "w") as f:
        f.write("not json")
    r = client.get("/api/me")
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "auth_unavailable"


# ── open access (no account configured) ──────────────────────────────────

def test_no_account_refuses_everyone_outside_dev_mode(client):
    _accounts()
    r = client.get("/api/me")
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "no_accounts"


def test_no_account_in_dev_mode_opens_a_guest_session(client, monkeypatch):
    monkeypatch.setenv("COGMAPS_DEV", "1")
    _accounts()
    r = client.get("/api/me")
    assert r.status_code == 200
    assert r.json()["username"] == users.GUEST_USER and r.json()["is_guest"] is True
    assert client.get("/api/me").json()["csrf_token"] == r.json()["csrf_token"]  # same session


def test_dev_guest_is_admin_of_its_local_install(client, monkeypatch):
    monkeypatch.setenv("COGMAPS_DEV", "1")
    _accounts()
    assert client.get("/api/me").json()["is_admin"] is True
    assert client.get("/api/settings").json()["qdrant"]["editable"] is True


def test_guest_is_never_admin_outside_dev_mode():
    guest = SessionStore().create(users.GUEST_USER)
    assert deps.is_admin(guest) is False


def test_guest_session_ends_once_accounts_exist(client, monkeypatch):
    monkeypatch.setenv("COGMAPS_DEV", "1")
    _accounts()
    assert client.get("/api/me").status_code == 200
    _accounts(alice="pw")
    assert client.get("/api/me").status_code == 401


# ── CSRF on authenticated requests ───────────────────────────────────────

def test_state_changing_requests_need_the_session_csrf_token(client):
    _accounts(alice="pw")
    token = _login(client)
    assert client.patch("/api/settings", json={"device": "cpu"}).status_code == 403
    assert client.patch("/api/settings", json={"device": "cpu"}, headers={CSRF: "wrong"}).status_code == 403
    assert client.patch("/api/settings", json={"device": "cpu"}, headers={CSRF: token}).status_code == 200


# ── session expiry ───────────────────────────────────────────────────────

def test_session_store_expires_idle_sessions(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr("cogmaps.api.sessions.time.time", lambda: now[0])
    store = SessionStore(idle_timeout=60)
    session = store.create("alice")
    now[0] += 59
    assert store.get(session.id) is session  # activity refreshes the timeout
    now[0] += 59
    assert store.get(session.id) is session
    now[0] += 61
    assert store.get(session.id) is None


def test_delete_user_sessions_keeps_the_given_one():
    store = SessionStore()
    a1, a2, b = store.create("alice"), store.create("alice"), store.create("bob")
    assert store.delete_user_sessions("alice", except_id=a1.id) == 1
    assert store.get(a1.id) and store.get(b.id) and store.get(a2.id) is None


# ── password change ──────────────────────────────────────────────────────

def test_password_change_signs_out_the_users_other_sessions(dist):
    _accounts(alice="pw")
    app = app_mod.create_app(frontend_dist=dist)
    laptop, phone = TestClient(app), TestClient(app)
    token = _login(laptop)
    _login(phone)
    r = laptop.post("/api/me/password", headers={CSRF: token}, json={
        "current_password": "pw", "new_password": "new", "confirm_password": "new"})
    assert r.status_code == 204
    assert laptop.get("/api/me").status_code == 200
    assert phone.get("/api/me").status_code == 401
    assert users.verify_password("new", users.load_user_db()["users"]["alice"])


def test_password_change_refusal_is_a_readable_400(client):
    _accounts(alice="pw")
    token = _login(client)
    r = client.post("/api/me/password", headers={CSRF: token}, json={
        "current_password": "wrong", "new_password": "new", "confirm_password": "new"})
    assert r.status_code == 400
    assert r.json()["error"] == {"code": "password_rejected", "message": "Incorrect current password."}


# ── settings ─────────────────────────────────────────────────────────────

def test_settings_defaults(client):
    _accounts(alice="pw")
    _login(client)
    s = client.get("/api/settings").json()
    assert s["llm_provider"] == "scaleway"
    assert s["llm_model"] == config.SCALEWAY_MODELS[0]
    assert s["llm_ready"] is True
    assert s["device"] == "cuda" and s["devices"] == ["cuda", "cpu"]
    assert s["qdrant"] == {"host": "localhost", "port": 6333, "editable": False}
    ready = {p["id"]: p["ready"] for p in s["providers"]}
    assert ready == {"scaleway": True, "mistral": False, "ollama": False}
    assert "sk" not in str(s), "API keys must never be sent to the browser"


def test_switching_provider_picks_its_first_model(client):
    _accounts(alice="pw")
    token = _login(client)
    s = client.patch("/api/settings", json={"llm_provider": "mistral"}, headers={CSRF: token}).json()
    assert (s["llm_provider"], s["llm_model"], s["llm_ready"]) == ("mistral", config.MISTRAL_MODELS[0], False)
    assert client.get("/api/settings").json()["llm_provider"] == "mistral"  # kept in the session


@pytest.mark.parametrize("change", [
    {"llm_provider": "openai"},
    {"llm_model": "not-a-model"},
    {"device": "tpu"},
])
def test_invalid_settings_are_a_400(client, change):
    _accounts(alice="pw")
    token = _login(client)
    r = client.patch("/api/settings", json=change, headers={CSRF: token})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_settings"


def test_only_admins_can_change_the_qdrant_endpoint(client):
    _accounts(admins=["root"], alice="pw", root="pw")
    token = _login(client, "alice")
    r = client.patch("/api/settings", json={"qdrant_host": "169.254.169.254"}, headers={CSRF: token})
    assert r.status_code == 400
    token = _login(client, "root")
    r = client.patch("/api/settings", json={"qdrant_host": "qdrant.internal", "qdrant_port": 6334},
                     headers={CSRF: token})
    assert r.json()["qdrant"] == {"host": "qdrant.internal", "port": 6334, "editable": True}
    bad = client.patch("/api/settings", json={"qdrant_host": "http://x/y"}, headers={CSRF: token})
    assert bad.status_code == 400


def test_settings_are_per_session(client, dist):
    _accounts(alice="pw")
    token = _login(client)
    client.patch("/api/settings", json={"device": "cpu"}, headers={CSRF: token})
    other = TestClient(client.app)
    _login(other)
    assert other.get("/api/settings").json()["device"] == "cuda"


def test_status_uses_the_sessions_qdrant_endpoint(client):
    _accounts(alice="pw")
    _login(client)
    assert client.get("/api/status").json() == {"qdrant": True, "oxigraph": False}


# ── collection access rules ──────────────────────────────────────────────

def test_ensure_collection_access():
    from cogmaps.api.errors import ApiError
    from cogmaps.api.sessions import Session

    _accounts(admins=["root"], bob="x", bob_admin="y", root="z")

    def session(user):
        return Session(id="s", username=user, csrf_token="t", created_at=0, last_seen=0)

    deps.ensure_collection_access(session("bob"), "bob_notes")
    deps.ensure_collection_access(session("bob"), "public_docs")
    deps.ensure_collection_access(session("root"), "public_docs", write=True)
    with pytest.raises(ApiError) as e:
        deps.ensure_collection_access(session("bob"), "bob_admin_secrets")
    assert e.value.status_code == 404
    with pytest.raises(ApiError) as e:
        deps.ensure_collection_access(session("bob"), "public_docs", write=True)
    assert e.value.status_code == 403


# ── front end and headers ────────────────────────────────────────────────

def test_spa_fallback_serves_index_for_client_routes(client):
    r = client.get("/ask/some-thread")
    assert r.status_code == 200 and "<div id=root>" in r.text
    assert r.headers["cache-control"] == "no-cache"
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-frame-options"] == "SAMEORIGIN"


def test_static_files_are_served(client):
    assert client.get("/assets/app-123.js").text == "console.log(1)"
    assert client.get("/favicon.svg").text == "<svg/>"


def test_path_traversal_outside_dist_falls_back_to_index(client):
    r = client.get("/..%2F..%2Fusers.json")
    assert "<div id=root>" in r.text


def test_unknown_api_routes_are_json_404(client):
    r = client.get("/api/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


def test_api_responses_are_not_cached(client):
    assert client.get("/api/health").headers["cache-control"] == "no-store"


def test_missing_frontend_build_is_explained(tmp_path):
    client = TestClient(app_mod.create_app(frontend_dist=tmp_path / "nothing"))
    r = client.get("/")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "frontend_not_built"
