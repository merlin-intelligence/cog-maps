"""Server-side sessions for the web app.

The browser only holds an opaque, random session id in an ``HttpOnly`` cookie;
who the user is, their CSRF token and their settings stay on the server. Kept
in memory: the app runs as a single process (see the migration plan, D4), and
losing sessions on restart only means signing in again.
"""
from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from cogmaps.auth.users import SESSION_TIMEOUT_SECONDS

SESSION_COOKIE = "cogmaps_session"


@dataclass
class Session:
    id: str
    username: str
    csrf_token: str
    created_at: float
    last_seen: float
    # Per-session state: the user's settings, later conversations...
    data: dict[str, Any] = field(default_factory=dict)


class SessionStore:
    """Thread-safe in-memory sessions with an inactivity timeout."""

    def __init__(self, idle_timeout: float = SESSION_TIMEOUT_SECONDS) -> None:
        self._idle_timeout = idle_timeout
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self, username: str) -> Session:
        """Open a new session (always a fresh id: never reuse one from before sign-in)."""
        now = time.time()
        session = Session(
            id=secrets.token_urlsafe(32),
            username=username,
            csrf_token=secrets.token_urlsafe(32),
            created_at=now,
            last_seen=now,
        )
        with self._lock:
            self._purge_expired(now)
            self._sessions[session.id] = session
        return session

    def get(self, session_id: str | None) -> Session | None:
        """The live session with this id, its activity refreshed; None if unknown or expired."""
        if not session_id:
            return None
        now = time.time()
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if now - session.last_seen > self._idle_timeout:
                del self._sessions[session_id]
                return None
            session.last_seen = now
            return session

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def delete_user_sessions(self, username: str, *, except_id: str | None = None) -> int:
        """End every session of ``username`` (but ``except_id``), e.g. after a password change."""
        with self._lock:
            ids = [sid for sid, s in self._sessions.items() if s.username == username and sid != except_id]
            for sid in ids:
                del self._sessions[sid]
        return len(ids)

    def _purge_expired(self, now: float) -> None:
        expired = [sid for sid, s in self._sessions.items() if now - s.last_seen > self._idle_timeout]
        for sid in expired:
            del self._sessions[sid]
