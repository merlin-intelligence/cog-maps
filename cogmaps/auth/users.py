"""Multi-user accounts backed by a JSON DB on disk, independent of any front end.

Every function that depends on "who is asking" takes the username as an
argument: front ends (Streamlit today, the API tomorrow) resolve it from their
own session and pass it in.
"""
from __future__ import annotations

import enum
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass

from cogmaps.config import legacy_secret_table, secret

USER_DB_PATH = "user_data/users.json"
PUBLIC_PREFIX = "public_"
# Username of the session when no account is configured (open-access mode).
GUEST_USER = "guest"

_PBKDF2_ITERATIONS = 260_000

# In-memory login rate limiting (per process — resets on restart, which is
# acceptable since it only needs to slow down online brute-forcing, not
# survive a redeploy). Keyed by the *attempted* username.
MAX_LOGIN_ATTEMPTS = 5
LOGIN_WINDOW_SECONDS = 300
_failed_logins: dict[str, list[float]] = {}
_failed_logins_lock = threading.Lock()

# Sessions with no activity for this long must sign in again.
SESSION_TIMEOUT_SECONDS = 8 * 3600


class UserDBError(RuntimeError):
    """Raised when the user DB file exists but cannot be read/parsed.

    Callers must fail closed (deny access) on this — never treat a corrupted
    or unreadable DB as "no users configured, so let everyone in".
    """


# ── Password hashing ──────────────────────────────────────────────────────

def hash_password(password: str) -> str:
    """Salted PBKDF2-HMAC-SHA256 hash, stored as ``pbkdf2$<iterations>$<salt>$<hash>``."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), _PBKDF2_ITERATIONS)
    return f"pbkdf2${_PBKDF2_ITERATIONS}${salt}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Check ``password`` against a stored hash, salted (current) or legacy plain SHA-256."""
    if stored.startswith("pbkdf2$"):
        try:
            _, iterations_s, salt, expected_hex = stored.split("$")
            dk = hashlib.pbkdf2_hmac(
                "sha256", password.encode(), bytes.fromhex(salt), int(iterations_s)
            )
            return hmac.compare_digest(dk.hex(), expected_hex)
        except (ValueError, TypeError):
            return False
    # Unsalted SHA-256 hash format, still accepted for backward compatibility.
    legacy_hex = hashlib.sha256(password.encode()).hexdigest()
    return hmac.compare_digest(legacy_hex, stored)


# ── Login rate limiting ───────────────────────────────────────────────────

def lockout_remaining(user: str) -> float:
    """Return remaining lockout seconds for ``user`` (0 if not locked out)."""
    now = time.monotonic()
    with _failed_logins_lock:
        attempts = [t for t in _failed_logins.get(user, []) if now - t < LOGIN_WINDOW_SECONDS]
        _failed_logins[user] = attempts
        if len(attempts) < MAX_LOGIN_ATTEMPTS:
            return 0.0
        return max(0.0, LOGIN_WINDOW_SECONDS - (now - attempts[0]))


def record_failed_login(user: str) -> None:
    with _failed_logins_lock:
        _failed_logins.setdefault(user, []).append(time.monotonic())


def clear_failed_logins(user: str) -> None:
    with _failed_logins_lock:
        _failed_logins.pop(user, None)


# ── User DB ───────────────────────────────────────────────────────────────

def _is_v2(db: dict) -> bool:
    return "users" in db and isinstance(db.get("users"), dict)


def _bootstrap_users() -> dict[str, str]:
    """Initial accounts for a fresh DB: a ``[USERS]`` table, else APP_USERNAME/APP_PASSWORD."""
    table = legacy_secret_table("USERS")
    if table:
        return {str(u).strip(): hash_password(str(p)) for u, p in table.items()}
    username, password = secret("APP_USERNAME"), secret("APP_PASSWORD")
    if username and password:
        return {username: hash_password(password)}
    return {}


def load_user_db() -> dict:
    """Load the user DB. Returns v2 format: {"admins": [...], "users": {username: hash}}.

    Raises ``UserDBError`` if the file exists but is unreadable or corrupted.
    """
    if not os.path.exists(USER_DB_PATH):
        os.makedirs(os.path.dirname(USER_DB_PATH) or ".", exist_ok=True)
        initial: dict = {"admins": [], "users": _bootstrap_users()}
        save_user_db(initial)
        return initial
    try:
        with open(USER_DB_PATH) as f:
            db = json.load(f)
    except Exception as e:
        raise UserDBError(f"could not read {USER_DB_PATH}: {e}") from e
    if _is_v2(db):
        return db
    # Migrate v1 flat {user: hash} to v2
    return {"admins": [], "users": db}


def save_user_db(db: dict) -> None:
    """Write the user DB atomically (temp file + rename) to avoid partial writes."""
    tmp_path = f"{USER_DB_PATH}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(db, f, indent=2)
    os.replace(tmp_path, USER_DB_PATH)


def accounts_configured() -> bool:
    """Whether any account exists, i.e. whether sign-in is required.

    Raises ``UserDBError`` when the DB is unreadable: callers must deny access.
    """
    return bool(load_user_db()["users"])


# ── Authentication ────────────────────────────────────────────────────────

class LoginStatus(enum.Enum):
    OK = "ok"
    INVALID = "invalid"
    LOCKED_OUT = "locked_out"


@dataclass(frozen=True)
class LoginResult:
    status: LoginStatus
    username: str = ""
    # Seconds until the next attempt is allowed, when ``status`` is LOCKED_OUT.
    retry_after: float = 0.0


def authenticate(username: str, password: str) -> LoginResult:
    """Check credentials, applying the rate limit; upgrades legacy hashes on success.

    Raises ``UserDBError`` when the DB is unreadable: callers must deny access.
    """
    username = (username or "").strip()
    password = (password or "").strip()
    remaining = lockout_remaining(username)
    if remaining > 0:
        return LoginResult(LoginStatus.LOCKED_OUT, retry_after=remaining)
    db = load_user_db()
    users = db["users"]
    if username in users and verify_password(password, users[username]):
        clear_failed_logins(username)
        if not users[username].startswith("pbkdf2$"):
            db["users"][username] = hash_password(password)
            save_user_db(db)
        return LoginResult(LoginStatus.OK, username=username)
    record_failed_login(username)
    return LoginResult(LoginStatus.INVALID)


class PasswordChangeError(ValueError):
    """The password change was refused; the message is safe to show to the user."""


def change_password(username: str, current: str, new: str, confirm: str) -> None:
    """Replace ``username``'s password after checking the current one.

    Raises ``PasswordChangeError`` (user-facing message) or ``UserDBError``.
    """
    if not current or not new or not confirm:
        raise PasswordChangeError("Fill all fields.")
    if new != confirm:
        raise PasswordChangeError("New passwords don't match.")
    db = load_user_db()
    if not verify_password(current, db["users"].get(username, "")):
        raise PasswordChangeError("Incorrect current password.")
    db["users"][username] = hash_password(new)
    save_user_db(db)


def is_admin(username: str) -> bool:
    """Return True if ``username`` has admin privileges (False if the DB is unreadable)."""
    try:
        db = load_user_db()
    except UserDBError:
        return False
    return username in db.get("admins", [])


# ── Per-user paths and collection ownership ──────────────────────────────

def user_token_path(username: str) -> str:
    """Per-user file used to cache Google Drive OAuth tokens."""
    user_dir = os.path.join("user_data", username)
    os.makedirs(user_dir, exist_ok=True)
    return os.path.join(user_dir, "gdrive_token.json")


def private_collection_name(username: str, display_name: str) -> str:
    """Qdrant name of ``username``'s private collection ``display_name``."""
    return f"{username}_{display_name}"


def public_collection_name(display_name: str) -> str:
    """Qdrant name of the public collection ``display_name``."""
    return f"{PUBLIC_PREFIX}{display_name}"


def _all_usernames(current: str) -> list[str]:
    """Registered usernames, plus ``current``.

    ``current`` is always included even when not in ``users.json`` — e.g. the
    "no users configured" open-access mode, where the session user is
    ``"guest"`` but ``"guest"`` is never a registered user. This ensures
    ``owning_user`` can match that user's own collections (candidates starting
    with ``"guest_"``), keeping their private collections visible to them.
    """
    try:
        db = load_user_db()
    except UserDBError:
        usernames = []
    else:
        usernames = list(db.get("users", {}).keys())
    if current not in usernames:
        usernames.append(current)
    return usernames


def owning_user(qdrant_name: str, usernames: list[str]) -> str | None:
    """Resolve which user owns a private collection.

    Plain ``startswith(f"{user}_")`` is ambiguous when one username is itself
    a prefix of another (e.g. users "bob" and "bob_admin": collection
    "bob_admin_secrets" starts with both "bob_" and "bob_admin_"). Picking the
    *longest* matching username resolves it unambiguously — "bob_admin_secrets"
    belongs to "bob_admin", never to "bob".
    """
    candidates = [u for u in usernames if u and qdrant_name.startswith(f"{u}_")]
    return max(candidates, key=len) if candidates else None


def owns_collection(username: str, qdrant_name: str) -> bool:
    """Return True if ``username`` owns this private (non-public) collection."""
    return owning_user(qdrant_name, _all_usernames(username)) == username


def display_name_from(username: str, qdrant_name: str) -> str | None:
    """Return the display name if this collection belongs to ``username``, else None."""
    owner = owning_user(qdrant_name, _all_usernames(username))
    if owner is None or owner != username:
        return None
    return qdrant_name[len(owner) + 1:]


def list_visible_collections(username: str, all_qdrant: list[str]) -> list[tuple[str, str]]:
    """Return (display_label, qdrant_name) for collections visible to ``username``.

    Includes the user's own private collections and all public collections.
    Public collections are labeled with a '[public] ' prefix in the display label.
    """
    usernames = _all_usernames(username)
    result: list[tuple[str, str]] = []
    for name in all_qdrant:
        if name.startswith(PUBLIC_PREFIX):
            result.append((f"[public] {name[len(PUBLIC_PREFIX):]}", name))
            continue
        owner = owning_user(name, usernames)
        if owner == username:
            result.append((name[len(owner) + 1:], name))
    return sorted(result)
