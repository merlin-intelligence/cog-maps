"""Unit tests for cogmaps.auth.users: hashing, fail-closed DB loading, rate limiting,
login, password change and the per-user collection ownership resolution.

This logic (fail-open auth, weak hashing, prefix-collision ownership) is
security-critical, and shared by every front end.
"""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from cogmaps import config
from cogmaps.auth import users


@pytest.fixture(autouse=True)
def _isolated_user_db(tmp_path, monkeypatch):
    """Point USER_DB_PATH at a throwaway file, with no legacy secrets, and reset rate limits."""
    db_path = tmp_path / "users.json"
    monkeypatch.setattr(users, "USER_DB_PATH", str(db_path))
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", ())
    config._legacy_secrets.cache_clear()
    for var in ("APP_USERNAME", "APP_PASSWORD"):
        monkeypatch.delenv(var, raising=False)
    users._failed_logins.clear()
    yield db_path
    config._legacy_secrets.cache_clear()


# ── hash_password / verify_password ──────────────────────────────────────

def test_hash_password_is_salted():
    h1 = users.hash_password("correct horse battery staple")
    h2 = users.hash_password("correct horse battery staple")
    assert h1 != h2, "two hashes of the same password must differ (random salt)"
    assert h1.startswith("pbkdf2$")


def test_verify_password_accepts_correct_and_rejects_wrong():
    hashed = users.hash_password("hunter2")
    assert users.verify_password("hunter2", hashed)
    assert not users.verify_password("wrong", hashed)


def test_verify_password_backward_compatible_with_legacy_sha256():
    legacy_hash = hashlib.sha256(b"oldscheme").hexdigest()
    assert users.verify_password("oldscheme", legacy_hash)
    assert not users.verify_password("wrong", legacy_hash)


def test_verify_password_rejects_malformed_pbkdf2_string():
    assert not users.verify_password("anything", "pbkdf2$not$enough$fields$here")


# ── load_user_db / save_user_db ──────────────────────────────────────────

def test_load_user_db_bootstraps_empty_db_when_file_absent(tmp_path):
    db = users.load_user_db()
    assert db == {"admins": [], "users": {}}
    assert (tmp_path / "users.json").exists()


def test_load_user_db_bootstraps_from_legacy_users_table(tmp_path, monkeypatch):
    secrets_file = tmp_path / "secrets.toml"
    secrets_file.write_text('[USERS]\nalice = "pw-a"\n')
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", (secrets_file,))
    config._legacy_secrets.cache_clear()
    db = users.load_user_db()
    assert list(db["users"]) == ["alice"]
    assert users.verify_password("pw-a", db["users"]["alice"])


def test_load_user_db_bootstraps_from_app_username_env(monkeypatch):
    monkeypatch.setenv("APP_USERNAME", "admin")
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    db = users.load_user_db()
    assert users.verify_password("s3cret", db["users"]["admin"])


def test_load_user_db_migrates_v1_flat_format():
    with open(users.USER_DB_PATH, "w") as f:
        json.dump({"alice": "somehash"}, f)
    db = users.load_user_db()
    assert db == {"admins": [], "users": {"alice": "somehash"}}


def test_load_user_db_raises_on_corrupted_file_instead_of_returning_empty():
    """The critical fail-open bug: a corrupted DB must never be treated as
    'no users configured' (which would let everyone in unauthenticated)."""
    with open(users.USER_DB_PATH, "w") as f:
        f.write("{not valid json at all")
    with pytest.raises(users.UserDBError):
        users.load_user_db()
    with pytest.raises(users.UserDBError):
        users.accounts_configured()


def test_save_user_db_is_atomic_no_leftover_tmp_file():
    users.save_user_db({"admins": [], "users": {"bob": "x"}})
    assert not os.path.exists(users.USER_DB_PATH + ".tmp")
    with open(users.USER_DB_PATH) as f:
        assert json.load(f) == {"admins": [], "users": {"bob": "x"}}


def test_accounts_configured():
    users.save_user_db({"admins": [], "users": {}})
    assert users.accounts_configured() is False
    users.save_user_db({"admins": [], "users": {"bob": "x"}})
    assert users.accounts_configured() is True


# ── is_admin fails closed on a corrupted DB ──────────────────────────────

def test_is_admin_false_when_db_corrupted():
    with open(users.USER_DB_PATH, "w") as f:
        f.write("not json")
    assert users.is_admin("alice") is False


def test_is_admin_true_for_listed_admin():
    users.save_user_db({"admins": ["alice"], "users": {"alice": "x", "bob": "y"}})
    assert users.is_admin("alice") is True
    assert users.is_admin("bob") is False


# ── rate limiting ─────────────────────────────────────────────────────────

def test_rate_limiting_locks_out_after_max_attempts():
    for _ in range(users.MAX_LOGIN_ATTEMPTS):
        assert users.lockout_remaining("alice") == 0.0
        users.record_failed_login("alice")
    assert users.lockout_remaining("alice") > 0.0


def test_rate_limiting_is_per_user():
    for _ in range(users.MAX_LOGIN_ATTEMPTS):
        users.record_failed_login("alice")
    assert users.lockout_remaining("alice") > 0.0
    assert users.lockout_remaining("bob") == 0.0


def test_clear_failed_logins_resets_lockout():
    for _ in range(users.MAX_LOGIN_ATTEMPTS):
        users.record_failed_login("alice")
    users.clear_failed_logins("alice")
    assert users.lockout_remaining("alice") == 0.0


# ── authenticate ──────────────────────────────────────────────────────────

def test_authenticate_success_strips_input_and_clears_failures():
    users.save_user_db({"admins": [], "users": {"alice": users.hash_password("pw")}})
    users.record_failed_login("alice")
    result = users.authenticate("  alice ", " pw ")
    assert result.status is users.LoginStatus.OK
    assert result.username == "alice"
    assert "alice" not in users._failed_logins


def test_authenticate_wrong_password_and_unknown_user_are_invalid():
    users.save_user_db({"admins": [], "users": {"alice": users.hash_password("pw")}})
    assert users.authenticate("alice", "nope").status is users.LoginStatus.INVALID
    assert users.authenticate("mallory", "pw").status is users.LoginStatus.INVALID


def test_authenticate_locks_out_even_with_the_right_password():
    users.save_user_db({"admins": [], "users": {"alice": users.hash_password("pw")}})
    for _ in range(users.MAX_LOGIN_ATTEMPTS):
        users.authenticate("alice", "wrong")
    result = users.authenticate("alice", "pw")
    assert result.status is users.LoginStatus.LOCKED_OUT
    assert result.retry_after > 0


def test_authenticate_upgrades_legacy_hash():
    legacy = hashlib.sha256(b"pw").hexdigest()
    users.save_user_db({"admins": [], "users": {"alice": legacy}})
    assert users.authenticate("alice", "pw").status is users.LoginStatus.OK
    stored = users.load_user_db()["users"]["alice"]
    assert stored.startswith("pbkdf2$")
    assert users.verify_password("pw", stored)


def test_authenticate_raises_on_corrupted_db():
    with open(users.USER_DB_PATH, "w") as f:
        f.write("not json")
    with pytest.raises(users.UserDBError):
        users.authenticate("alice", "pw")


# ── change_password ───────────────────────────────────────────────────────

def test_change_password_success():
    users.save_user_db({"admins": [], "users": {"alice": users.hash_password("old")}})
    users.change_password("alice", "old", "new", "new")
    assert users.verify_password("new", users.load_user_db()["users"]["alice"])


@pytest.mark.parametrize("current, new, confirm, message", [
    ("", "new", "new", "Fill all fields."),
    ("old", "new", "other", "New passwords don't match."),
    ("wrong", "new", "new", "Incorrect current password."),
])
def test_change_password_refusals(current, new, confirm, message):
    users.save_user_db({"admins": [], "users": {"alice": users.hash_password("old")}})
    with pytest.raises(users.PasswordChangeError, match=message):
        users.change_password("alice", current, new, confirm)
    assert users.verify_password("old", users.load_user_db()["users"]["alice"])


# ── collection ownership: bob / bob_admin prefix collision ──────────────

def test_owning_user_resolves_prefix_collision_to_longest_match():
    usernames = ["bob", "bob_admin", "alice"]
    assert users.owning_user("bob_admin_secrets", usernames) == "bob_admin"
    assert users.owning_user("bob_reports", usernames) == "bob"
    assert users.owning_user("alice_notes", usernames) == "alice"
    assert users.owning_user("nobody_x", usernames) is None


def test_owns_collection_bob_cannot_claim_bob_admins_collection():
    users.save_user_db({"admins": [], "users": {"bob": "x", "bob_admin": "y"}})
    assert users.owns_collection("bob", "bob_reports") is True
    assert users.owns_collection("bob", "bob_admin_secrets") is False


def test_list_visible_collections_excludes_other_users_and_includes_public():
    users.save_user_db({"admins": [], "users": {"bob": "x", "bob_admin": "y"}})
    all_qdrant = ["bob_reports", "bob_admin_secrets", "public_shared", "alice_private"]
    visible = users.list_visible_collections("bob", all_qdrant)
    assert ("reports", "bob_reports") in visible
    assert ("[public] shared", "public_shared") in visible
    assert not any(q == "bob_admin_secrets" for _, q in visible)
    assert not any(q == "alice_private" for _, q in visible)


def test_guest_mode_no_users_configured_can_see_own_collections():
    """With no users configured (open-access mode), the session user is
    "guest", which is never a registered user. owning_user must still
    resolve "guest_..." collections to "guest", or a user's own collections
    become invisible to them right after ingesting."""
    users.save_user_db({"admins": [], "users": {}})
    all_qdrant = ["guest_my_collection", "public_shared"]
    visible = users.list_visible_collections(users.GUEST_USER, all_qdrant)
    assert ("my_collection", "guest_my_collection") in visible
    assert users.owns_collection(users.GUEST_USER, "guest_my_collection") is True
    assert users.display_name_from(users.GUEST_USER, "guest_my_collection") == "my_collection"


def test_display_name_from_returns_none_for_foreign_collection():
    users.save_user_db({"admins": [], "users": {"bob": "x", "bob_admin": "y"}})
    assert users.display_name_from("bob", "bob_reports") == "reports"
    assert users.display_name_from("bob", "bob_admin_secrets") is None


def test_collection_names():
    assert users.private_collection_name("bob", "notes") == "bob_notes"
    assert users.public_collection_name("notes") == "public_notes"
