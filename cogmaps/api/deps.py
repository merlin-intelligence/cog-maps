"""Request dependencies: who is calling, CSRF protection, and access rules.

Every authenticated route depends on :data:`CurrentSession`, which also checks
the CSRF token on state-changing requests. Access to admin features and to
collections is checked here, server-side, never only by the front end.
"""
from __future__ import annotations

import hmac
from typing import Annotated

from fastapi import Depends, Request, Response

from cogmaps.api.errors import ApiError
from cogmaps.api.sessions import SESSION_COOKIE, Session, SessionStore
from cogmaps.auth import users
from cogmaps.config import cookie_secure, dev_mode
from cogmaps.services.settings import UserSettings, default_user_settings

CSRF_HEADER = "X-CogMaps-CSRF"
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def session_store(request: Request) -> SessionStore:
    return request.app.state.sessions


def set_session_cookie(response: Response, session: Session) -> None:
    # No max-age: a browser-session cookie. The server enforces the inactivity timeout.
    response.set_cookie(
        SESSION_COOKIE, session.id, httponly=True, secure=cookie_secure(), samesite="lax", path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/", secure=cookie_secure(), httponly=True, samesite="lax")


def accounts_configured_or_503() -> bool:
    """Whether sign-in is required; an unreadable user DB denies access (fail closed)."""
    try:
        return users.accounts_configured()
    except users.UserDBError as e:
        raise ApiError(503, "auth_unavailable",
                       "Authentication is unavailable: the user database can't be read. "
                       "Contact an administrator.") from e


def require_csrf_header(request: Request) -> None:
    """For requests made before sign-in: the header must be present.

    A cross-site form can't set a custom header, and a cross-site script can't
    either without a CORS preflight this API never grants.
    """
    if request.method not in _SAFE_METHODS and not request.headers.get(CSRF_HEADER):
        raise ApiError(403, "csrf_failed", "Missing CSRF header.")


def _check_csrf(request: Request, session: Session) -> None:
    if request.method in _SAFE_METHODS:
        return
    sent = request.headers.get(CSRF_HEADER, "")
    if not hmac.compare_digest(sent, session.csrf_token):
        raise ApiError(403, "csrf_failed", "Invalid CSRF token. Reload the page and try again.")


def current_session(request: Request, response: Response) -> Session:
    """The caller's session, or 401. Checks the CSRF token on state-changing requests.

    Open access (no account configured) is only allowed in dev mode, where a
    guest session is opened on the fly; otherwise the app refuses everyone.
    """
    store = session_store(request)
    session = store.get(request.cookies.get(SESSION_COOKIE))
    if session is not None and session.username == users.GUEST_USER and accounts_configured_or_503():
        # Accounts were created since this open-access session began: it no longer counts.
        store.delete(session.id)
        session = None
    if session is None:
        if accounts_configured_or_503():
            raise ApiError(401, "not_authenticated", "Sign in to continue.")
        if not dev_mode():
            raise ApiError(503, "no_accounts",
                           "No account is configured. An administrator must create one "
                           "(see the installation guide) before anyone can sign in.")
        session = store.create(users.GUEST_USER)
        set_session_cookie(response, session)
        # A brand-new session has no token the caller could have sent: only reads go through.
        if request.method not in _SAFE_METHODS:
            raise ApiError(403, "csrf_failed", "Invalid CSRF token. Reload the page and try again.")
        return session
    _check_csrf(request, session)
    return session


CurrentSession = Annotated[Session, Depends(current_session)]


def is_admin(session: Session) -> bool:
    """Whether the caller has admin rights: an admin account, or the dev-mode guest.

    Without any account in dev mode, the app is one person's local install: the guest
    owns everything there, seeds included. Outside dev mode there is no guest at all.
    """
    if session.username == users.GUEST_USER:
        return dev_mode() and not accounts_configured_or_503()
    return users.is_admin(session.username)


def require_admin(session: CurrentSession) -> Session:
    if not is_admin(session):
        raise ApiError(403, "admin_only", "This action is restricted to administrators.")
    return session


AdminSession = Annotated[Session, Depends(require_admin)]


def ensure_collection_access(session: Session, qdrant_name: str, *, write: bool = False) -> None:
    """Raise 404 unless the caller may read (or, with ``write``, change) this collection.

    Readable: public collections and the caller's own. Writable: the caller's
    own, and public ones for admins. A collection the caller can't see answers
    404, not 403, so its existence isn't revealed.
    """
    if qdrant_name.startswith(users.PUBLIC_PREFIX):
        if write and not is_admin(session):
            raise ApiError(403, "admin_only", "Only administrators can change public collections.")
        return
    if not users.owns_collection(session.username, qdrant_name):
        raise ApiError(404, "not_found", "Collection not found.")


def session_settings(session: Session) -> UserSettings:
    """The session's settings (LLM, device, Qdrant endpoint), defaults until the user changes them."""
    settings = session.data.get("settings")
    if settings is None:
        settings = default_user_settings()
        session.data["settings"] = settings
    return settings
