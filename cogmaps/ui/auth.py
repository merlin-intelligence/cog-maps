"""Streamlit front for :mod:`cogmaps.auth.users`: login form and session-bound helpers.

The account logic lives in :mod:`cogmaps.auth.users`; this module only reads
the signed-in user from ``st.session_state`` and passes it in.
"""
from __future__ import annotations

import time

import streamlit as st

from cogmaps.auth import users
from cogmaps.auth.users import (  # noqa: F401  (re-exported for the pages)
    PUBLIC_PREFIX,
    SESSION_TIMEOUT_SECONDS,
    LoginStatus,
    UserDBError,
    hash_password,
    load_user_db,
    save_user_db,
    verify_password,
)


def logout() -> None:
    """Clear the authenticated session, forcing a fresh login on next render."""
    st.session_state.pop("password_correct", None)
    st.session_state.pop("authenticated_user", None)
    st.session_state.pop("last_activity", None)
    st.session_state.pop("gdrive_client", None)


def check_password() -> bool:
    """Render the login UI and return True iff the user is authenticated."""
    try:
        accounts = users.accounts_configured()
    except UserDBError as e:
        st.error(f"🔒 Authentication unavailable: {e}. Contact an administrator.")
        return False
    if not accounts:
        return True

    if not st.session_state.get("password_correct", False):
        _, mid, _ = st.columns([1, 1.2, 1])
        with mid:
            st.markdown("""
                <div style="text-align: center; margin-top: 5rem; margin-bottom: 2rem;">
                    <h1 style="font-family:'Playfair Display',serif; font-weight:900;
                               font-size:3rem; color:#2a1f18; margin-bottom:0;">eigenmind</h1>
                    <div style="font-family:'DM Mono',monospace; letter-spacing:0.2em;
                                color:#c44a28; font-size:0.8rem; text-transform:uppercase;">
                        accelerate clarity
                    </div>
                </div>
            """, unsafe_allow_html=True)
            with st.container(border=True):
                with st.form("login_form", clear_on_submit=False):
                    user = st.text_input("identity", key="login_username", placeholder="username")
                    pwd = st.text_input("credential", type="password",
                                        key="login_password", placeholder="password")
                    submitted = st.form_submit_button("sign in", use_container_width=True)
                if submitted:
                    try:
                        result = users.authenticate(user, pwd)
                    except UserDBError as e:
                        st.error(f"🔒 Authentication unavailable: {e}. Contact an administrator.")
                        return False
                    if result.status is LoginStatus.LOCKED_OUT:
                        st.error(
                            f"🔒 Too many failed attempts. Try again in "
                            f"{int(result.retry_after) // 60 + 1} min."
                        )
                    elif result.status is LoginStatus.OK:
                        st.session_state["password_correct"] = True
                        st.session_state["authenticated_user"] = result.username
                        st.session_state.pop("login_password", None)
                        st.session_state.pop("login_username", None)
                        st.rerun()
                    else:
                        st.session_state["password_correct"] = False
                        st.error("😕 Authentication failed. Access denied.")
                st.markdown("""
                    <div style="margin-top: 2rem; font-family:'DM Mono',monospace;
                                font-size:0.6rem; color:#8a6a50; text-align:center; opacity:0.6;">
                        SECURE ACCESS POINT · PX-V EIGENMIND v2.1 (Multi-User)
                    </div>
                """, unsafe_allow_html=True)
        return False

    # Already authenticated for this session — enforce an inactivity timeout.
    now = time.time()
    last_seen = st.session_state.get("last_activity", now)
    if now - last_seen > SESSION_TIMEOUT_SECONDS:
        logout()
        st.warning("🔒 Session expired after inactivity — please sign in again.")
        st.rerun()
    st.session_state["last_activity"] = now
    return True


def current_user() -> str:
    return st.session_state.get("authenticated_user", users.GUEST_USER)


def is_admin() -> bool:
    """Return True if the current user has admin privileges."""
    return users.is_admin(current_user())


def get_user_token_path() -> str:
    """Per-user file used to cache OAuth tokens."""
    return users.user_token_path(current_user())


def qdrant_collection_for(display_name: str) -> str:
    """Namespace a display name with the current user (private collection)."""
    return users.private_collection_name(current_user(), display_name)


def public_qdrant_name_for(display_name: str) -> str:
    """Return the Qdrant collection name for a public collection."""
    return users.public_collection_name(display_name)


def owns_collection(qdrant_name: str) -> bool:
    """Return True if the current user owns this private (non-public) collection."""
    return users.owns_collection(current_user(), qdrant_name)


def display_name_from(qdrant_name: str) -> str | None:
    """Return the display name if this collection belongs to the current user, else None."""
    return users.display_name_from(current_user(), qdrant_name)


def list_visible_collections(all_qdrant: list[str]) -> list[tuple[str, str]]:
    """Return (display_label, qdrant_name) for collections visible to the current user."""
    return users.list_visible_collections(current_user(), all_qdrant)
