"""Sign in, sign out, the current user, and password change."""
from __future__ import annotations

import math

from fastapi import APIRouter, Depends, Request, Response, status

from cogmaps.api.deps import (
    CurrentSession,
    accounts_configured_or_503,
    clear_session_cookie,
    require_csrf_header,
    session_store,
    set_session_cookie,
)
from cogmaps.api.errors import ApiError
from cogmaps.api.schemas import ErrorResponse, LoginRequest, Me, PasswordChangeRequest
from cogmaps.api.sessions import SESSION_COOKIE, Session
from cogmaps.auth import users

router = APIRouter(tags=["auth"], responses={
    401: {"model": ErrorResponse}, 403: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
})


def _me(session: Session) -> Me:
    return Me(
        username=session.username,
        is_admin=users.is_admin(session.username),
        is_guest=session.username == users.GUEST_USER,
        csrf_token=session.csrf_token,
    )


@router.post(
    "/auth/login", response_model=Me, dependencies=[Depends(require_csrf_header)],
    responses={429: {"model": ErrorResponse}},
)
def login(body: LoginRequest, request: Request, response: Response) -> Me:
    if not accounts_configured_or_503():
        raise ApiError(409, "no_accounts", "No account is configured: there is nothing to sign in to.")
    try:
        result = users.authenticate(body.username, body.password)
    except users.UserDBError as e:
        raise ApiError(503, "auth_unavailable", "Authentication is unavailable. Contact an administrator.") from e
    if result.status is users.LoginStatus.LOCKED_OUT:
        minutes = int(result.retry_after) // 60 + 1
        raise ApiError(429, "locked_out", f"Too many failed attempts. Try again in {minutes} min.",
                       headers={"Retry-After": str(math.ceil(result.retry_after))})
    if result.status is not users.LoginStatus.OK:
        raise ApiError(401, "invalid_credentials", "Wrong username or password.")

    store = session_store(request)
    # A fresh session id on every sign-in: never carry over one set before it.
    if old := request.cookies.get(SESSION_COOKIE):
        store.delete(old)
    session = store.create(result.username)
    set_session_cookie(response, session)
    return _me(session)


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(session: CurrentSession, request: Request, response: Response) -> None:
    session_store(request).delete(session.id)
    clear_session_cookie(response)


@router.get("/me", response_model=Me)
def me(session: CurrentSession) -> Me:
    return _me(session)


@router.post("/me/password", status_code=status.HTTP_204_NO_CONTENT,
             responses={400: {"model": ErrorResponse}})
def change_password(
    body: PasswordChangeRequest, session: CurrentSession, request: Request,
) -> None:
    if session.username == users.GUEST_USER:
        raise ApiError(400, "guest", "The guest account has no password.")
    try:
        users.change_password(session.username, body.current_password, body.new_password,
                              body.confirm_password)
    except users.PasswordChangeError as e:
        raise ApiError(400, "password_rejected", str(e)) from e
    except users.UserDBError as e:
        raise ApiError(503, "auth_unavailable", "The password could not be changed. "
                       "Contact an administrator.") from e
    # Anyone else signed in with the old password is signed out.
    session_store(request).delete_user_sessions(session.username, except_id=session.id)

