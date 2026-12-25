"""Dashboard sign-in, for a frontend hosted apart from the backend (a static site has no server to hold the API key).

Two kinds of account:
  admin   the server's ADMIN_USERNAME / ADMIN_PASSWORD. Signs in like anyone, and alone manages the users below.
  users   db.DashboardUser, made by the admin (app/routes/users.py). Only an active user can sign in.

POST /auth/login trades a username and password for two signed tokens:
  access token    ACCESS_TOKEN_HOURS (4): sent on every call as `Authorization: Bearer <token>` (EventSource cannot send
                  headers, so the live stream passes it as ?token=)
  refresh token   SESSION_DAYS (30): only for POST /auth/refresh, which gives a new pair when the access token runs
                  out, so the browser never asks for the password again while the account stays active
A token names its account and a version: a user's session_version (+1 = signed out everywhere: password changed, switched off),
or for the admin a fingerprint of ADMIN_USERNAME / ADMIN_PASSWORD (changing them signs the admin out). Everything is
signed with a key made from BACKEND_API_KEY: changing it signs everyone out. X-API-Key (the frontend's own server,
Vite's proxy) counts as the admin and needs none of this.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

from fastapi import Request
from sqlalchemy import select

from . import config, db

PREFIX = "s2"
ADMIN_SUB = "admin"
WINDOW_SECONDS = 15 * 60
MAX_FAILURES_PER_CLIENT = 10
MAX_FAILURES_ALL = 50  # across every address: rotating addresses does not buy more guesses
PBKDF2_ITERATIONS = 200_000
USER_CACHE_SECONDS = 30.0  # a user's state is re-read at most this often; the admin's changes clear it at once


@dataclass(frozen=True)
class Principal:
    kind: str  # key | admin | user
    username: str
    name: str = ""
    user_id: Optional[str] = None

    @property
    def is_admin(self) -> bool:
        return self.kind in ("key", "admin")

    def describe(self) -> dict:
        return {"username": self.username, "name": self.name, "role": "admin" if self.is_admin else "user", "via": "key" if self.kind == "key" else "sign-in"}


KEY_PRINCIPAL = Principal(kind="key", username="api-key", name="API key")


# --- passwords ---------------------------------------------------------------------------------------------------


def hash_password(password: str, iterations: Optional[int] = None) -> str:
    n = iterations or PBKDF2_ITERATIONS
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, n)
    return f"pbkdf2_sha256${n}${salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        algo, n, salt, digest = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        got = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(n))
        return hmac.compare_digest(got.hex(), digest)
    except (ValueError, TypeError):
        return False


def _same(a: str, b: str) -> bool:
    # Digests of equal length: the comparison does not give away the length.
    return hmac.compare_digest(hashlib.sha256(a.encode()).digest(), hashlib.sha256(b.encode()).digest())


def admin_ok(username: str, password: str) -> bool:
    expected = config.admin_password()
    return bool(expected) and _same(username.strip().lower(), config.admin_username()) and _same(password, expected)


# --- tokens ------------------------------------------------------------------------------------------------------

ACCESS = "a2"
REFRESH = "r2"


def _secret() -> Optional[bytes]:
    key = config.api_key()
    return hashlib.sha256(f"dashboard-session|{key}".encode()).digest() if key else None


def _sign(secret: bytes, body: str) -> str:
    return hmac.new(secret, body.encode(), hashlib.sha256).hexdigest()


def _admin_version() -> str:
    return hashlib.sha256(f"{config.admin_username()}|{config.admin_password()}".encode()).hexdigest()[:16]


def issue(kind: str, sub: str, version: str, now: Optional[float] = None) -> Tuple[str, int]:
    """One token (ACCESS or REFRESH) for an account (ADMIN_SUB or a user's id) and its expiry (epoch seconds)."""
    secret = _secret()
    if secret is None:
        raise RuntimeError("BACKEND_API_KEY is not set")
    life = config.access_token_hours() * 3600 if kind == ACCESS else config.session_days() * 86400
    expires = int((now if now is not None else time.time()) + life)
    body = f"{kind}.{sub}.{version}.{expires}"
    return f"{body}.{_sign(secret, body)}", expires


def issue_pair(sub: str, version: str, now: Optional[float] = None) -> dict:
    access, access_exp = issue(ACCESS, sub, version, now)
    refresh, refresh_exp = issue(REFRESH, sub, version, now)
    return {"token_type": "bearer", "access_token": access, "access_expires_at": access_exp, "refresh_token": refresh, "refresh_expires_at": refresh_exp}


def admin_pair(now: Optional[float] = None) -> dict:
    return issue_pair(ADMIN_SUB, _admin_version(), now)


def read_token(token: Optional[str], kind: str = ACCESS, now: Optional[float] = None) -> Optional[Tuple[str, str]]:
    """(account, version) when the token is genuine, of this kind and not expired; the account's state is checked after."""
    secret = _secret()
    if secret is None or not token:
        return None
    parts = token.split(".")
    if len(parts) != 5 or parts[0] != kind or not parts[3].isdigit():
        return None
    if not hmac.compare_digest(_sign(secret, ".".join(parts[:4])), parts[4]):
        return None
    if int(parts[3]) <= (now if now is not None else time.time()):
        return None
    return parts[1], parts[2]


# --- users' state, cached briefly --------------------------------------------------------------------------------

_cache: Dict[str, Tuple[float, Optional[dict]]] = {}


def forget(user_id: Optional[str] = None) -> None:
    """The admin changed a user (or all): read them again on their next call."""
    if user_id is None:
        _cache.clear()
    else:
        _cache.pop(user_id, None)


async def _user_state(user_id: str) -> Optional[dict]:
    hit = _cache.get(user_id)
    if hit and hit[0] > time.monotonic():
        return hit[1]
    async with db.sessions()() as s:
        u = await s.get(db.DashboardUser, user_id)
        state = None if u is None else {"active": bool(u.active), "version": str(u.session_version or 1), "username": u.username, "name": u.name or ""}
    _cache[user_id] = (time.monotonic() + USER_CACHE_SECONDS, state)
    return state


async def principal_for(token: Optional[str], kind: str = ACCESS) -> Optional[Principal]:
    """Who a token signs in, while that account may still sign in. A refresh re-reads the user from the database."""
    got = read_token(token, kind)
    if got is None:
        return None
    sub, version = got
    if kind == REFRESH:
        forget(sub)
    if sub == ADMIN_SUB:
        if not config.admin_password() or not hmac.compare_digest(version, _admin_version()):
            return None
        return Principal(kind="admin", username=config.admin_username(), name="Admin")
    state = await _user_state(sub)
    if state is None or not state["active"] or not hmac.compare_digest(version, state["version"]):
        return None
    return Principal(kind="user", username=state["username"], name=state["name"], user_id=sub)


async def user_version(user_id: str) -> str:
    state = await _user_state(user_id)
    return state["version"] if state else "0"


_dummy: Optional[str] = None


def dummy_hash() -> str:
    """A hash no password matches: checked for an unknown username, so it takes as long as a real one."""
    global _dummy
    if _dummy is None:
        _dummy = hash_password(os.urandom(16).hex())
    return _dummy


async def find_user(username: str) -> Optional[db.DashboardUser]:
    async with db.sessions()() as s:
        return (await s.execute(select(db.DashboardUser).where(db.DashboardUser.username == username.strip().lower()))).scalars().first()


async def password_matches(password: str, stored: str) -> bool:
    # PBKDF2 is slow on purpose: off the event loop, so a sign-in never stalls the live prices.
    return await asyncio.to_thread(check_password, password, stored)


# --- wrong-password guard ----------------------------------------------------------------------------------------


def client_address(request: Request) -> str:
    # Behind Render's proxy the caller is the last address its proxy appended; a caller can put anything before it.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded.strip():
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


class LoginGuard:
    """Wrong passwords per address (and in all) within the last 15 minutes; past the limit, sign-in waits."""

    def __init__(self) -> None:
        self._failures: Dict[str, Deque[float]] = {}
        self._all: Deque[float] = deque()

    def _trim(self, q: Deque[float], now: float) -> None:
        while q and q[0] <= now - WINDOW_SECONDS:
            q.popleft()

    def blocked(self, address: str, now: Optional[float] = None) -> bool:
        now = now if now is not None else time.time()
        self._trim(self._all, now)
        q = self._failures.get(address)
        if q is not None:
            self._trim(q, now)
            if not q:
                self._failures.pop(address, None)
        return len(self._all) >= MAX_FAILURES_ALL or (q is not None and len(q) >= MAX_FAILURES_PER_CLIENT)

    def failed(self, address: str, now: Optional[float] = None) -> None:
        now = now if now is not None else time.time()
        self._failures.setdefault(address, deque()).append(now)
        self._all.append(now)

    def succeeded(self, address: str) -> None:
        self._failures.pop(address, None)

    def reset(self) -> None:
        self._failures.clear()
        self._all.clear()


guard = LoginGuard()
