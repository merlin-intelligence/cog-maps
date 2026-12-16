"""Unit tests for cogmaps.ui.auth, the Streamlit layer over cogmaps.auth.users.

The account logic itself is tested in test_auth_users.py; these check that the
session-bound helpers pass the signed-in user through, and that logout clears
the session. The login form's rendering needs a real Streamlit script run.
"""
from __future__ import annotations

import pytest
import streamlit as st

from cogmaps import config
from cogmaps.auth import users
from cogmaps.ui import auth


@pytest.fixture(autouse=True)
def _isolated_user_db(tmp_path, monkeypatch):
    monkeypatch.setattr(users, "USER_DB_PATH", str(tmp_path / "users.json"))
    monkeypatch.setattr(config, "_LEGACY_SECRETS_PATHS", ())
    config._legacy_secrets.cache_clear()
    monkeypatch.setattr(st, "session_state", {})
    users._failed_logins.clear()
    yield
    config._legacy_secrets.cache_clear()


def test_current_user_defaults_to_guest():
    assert auth.current_user() == users.GUEST_USER


def test_is_admin_uses_the_session_user():
    users.save_user_db({"admins": ["alice"], "users": {"alice": "x", "bob": "y"}})
    st.session_state["authenticated_user"] = "alice"
    assert auth.is_admin() is True
    st.session_state["authenticated_user"] = "bob"
    assert auth.is_admin() is False


def test_collection_helpers_use_the_session_user():
    users.save_user_db({"admins": [], "users": {"bob": "x", "bob_admin": "y"}})
    st.session_state["authenticated_user"] = "bob"
    assert auth.qdrant_collection_for("notes") == "bob_notes"
    assert auth.public_qdrant_name_for("notes") == "public_notes"
    assert auth.owns_collection("bob_reports") is True
    assert auth.owns_collection("bob_admin_secrets") is False
    assert auth.display_name_from("bob_reports") == "reports"
    assert auth.list_visible_collections(["bob_reports", "alice_x", "public_p"]) == [
        ("[public] p", "public_p"), ("reports", "bob_reports"),
    ]


def test_logout_clears_session_state():
    st.session_state["password_correct"] = True
    st.session_state["authenticated_user"] = "bob"
    st.session_state["last_activity"] = 123.0
    st.session_state["gdrive_client"] = object()
    auth.logout()
    assert "password_correct" not in st.session_state
    assert "authenticated_user" not in st.session_state
    assert "last_activity" not in st.session_state
    assert "gdrive_client" not in st.session_state
