"""
Dashboard sign-in (app/sessions.py), for a frontend hosted as a static site that cannot hold the API key.

  POST /auth/login     {"username", "password"} -> access + refresh tokens and the account; open
  POST /auth/refresh   {"refresh_token"} -> a new pair while the account may still sign in; open
  GET  /auth/me        who the token (or X-API-Key) signs in: username, name, role (admin | user), and for an account
                       its details (active, created, last sign-in, password changed) for the Profile page
  PUT  /auth/me        the signed-in account changes itself: {"current_password", "new_password"?, "name"?,
                       "username"? (the admin only)} -> a fresh pair (a new password signs every other browser out)

The admin account is made the first time anyone signs in, from ADMIN_USERNAME / ADMIN_PASSWORD (sessions.ensure_admin);
after that it lives in the database and the admin changes its password here.
"""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from .. import config, db, sessions
from ..security import require_api_key

router = APIRouter(prefix="/auth", tags=["auth"])

FAIL_DELAY_SECONDS = 0.4  # slows guessing; the tests set it to 0
WRONG = "Wrong username or password. Check them and try again."
TAKEN = "That username is taken. Choose another one."


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=40)
    password: str = Field(min_length=1, max_length=200)


class RefreshIn(BaseModel):
    refresh_token: str = Field(min_length=1, max_length=500)


class AccountIn(BaseModel):
    current_password: str = Field(min_length=1, max_length=200)
    new_password: Optional[str] = Field(default=None, min_length=8, max_length=200)
    name: Optional[str] = Field(default=None, max_length=100)
    username: Optional[str] = Field(default=None, pattern=sessions.USERNAME_PATTERN)


def _closed() -> None:
    if not config.api_key():
        raise HTTPException(503, "The API is closed: BACKEND_API_KEY is not set on the server. Set it in the backend's environment and restart.")


def _blocked(address: str) -> None:
    if sessions.guard.blocked(address):
        raise HTTPException(429, "Too many wrong passwords. Wait 15 minutes, then try again.")


async def _failed(address: str, status: int, detail: str) -> HTTPException:
    sessions.guard.failed(address)
    if FAIL_DELAY_SECONDS:
        await asyncio.sleep(FAIL_DELAY_SECONDS)
    return HTTPException(status, detail)


@router.post("/login")
async def login(body: LoginIn, request: Request) -> dict:
    _closed()
    address = sessions.client_address(request)
    _blocked(address)
    username = body.username.strip().lower()

    admin = await sessions.ensure_admin()
    if admin is None and username == config.admin_username():
        raise HTTPException(503, "The admin account is not set up yet: set ADMIN_USERNAME and ADMIN_PASSWORD in the backend's environment (used once, to make it) and restart it.")

    user = await sessions.find_user(username)
    if user is None:
        await sessions.password_matches(body.password, await asyncio.to_thread(sessions.dummy_hash))  # same time as a real user: names do not leak
        raise await _failed(address, 401, WRONG)
    if not await sessions.password_matches(body.password, user.password_hash):
        raise await _failed(address, 401, WRONG)
    # The password is right: only now say that the account is switched off.
    if not user.active:
        raise HTTPException(403, "This account is switched off. Ask the admin to switch it on.")
    sessions.guard.succeeded(address)
    async with db.sessions()() as s:
        u = await s.get(db.DashboardUser, user.id)
        if u is not None:
            u.last_login_at = db.now()
            await s.commit()
    pair = sessions.issue_pair(user.id, str(user.session_version or 1))
    return {**pair, "user": sessions.principal_of(user).describe()}


@router.post("/refresh")
async def refresh(body: RefreshIn) -> dict:
    _closed()
    principal = await sessions.principal_for(body.refresh_token, kind=sessions.REFRESH)
    if principal is None or not principal.user_id:
        raise HTTPException(401, "Your sign-in has ended. Sign in again.")
    pair = sessions.issue_pair(principal.user_id, await sessions.user_version(principal.user_id))
    return {**pair, "user": principal.describe()}


def _when(d) -> Optional[str]:
    return db.aware(d).isoformat() if d else None


@router.get("/me", dependencies=[Depends(require_api_key)])
async def me(request: Request) -> dict:
    """The account, and for a signed-in one its details for the Profile page (never the password)."""
    principal: sessions.Principal = request.state.principal
    out = principal.describe()
    if principal.user_id:
        async with db.sessions()() as s:
            u = await s.get(db.DashboardUser, principal.user_id)
        if u is not None:
            out["account"] = {
                "active": bool(u.active),
                "created_at": _when(u.created_at),
                "last_login_at": _when(u.last_login_at),
                "password_changed_at": _when(u.password_changed_at),
            }
    return out


@router.put("/me", dependencies=[Depends(require_api_key)])
async def update_me(body: AccountIn, request: Request) -> dict:
    principal: sessions.Principal = request.state.principal
    if not principal.user_id:
        raise HTTPException(400, "The API key is not an account: sign in with a username and password to change one.")
    address = sessions.client_address(request)
    _blocked(address)
    if body.username is not None and principal.kind != sessions.ADMIN:
        raise HTTPException(403, "Only the admin can change a username. Ask the admin.")
    async with db.sessions()() as s:
        current = await s.get(db.DashboardUser, principal.user_id)
    if current is None:
        raise HTTPException(401, "Your sign-in has ended. Sign in again.")
    if not await sessions.password_matches(body.current_password, current.password_hash):
        raise await _failed(address, 400, "Your current password is wrong. Check it and try again.")
    sessions.guard.succeeded(address)

    hashed = await asyncio.to_thread(sessions.hash_password, body.new_password) if body.new_password else None
    async with db.sessions()() as s:
        u = await s.get(db.DashboardUser, principal.user_id)
        if u is None:
            raise HTTPException(401, "Your sign-in has ended. Sign in again.")
        if body.username is not None:
            username = body.username.strip().lower()
            if username != u.username:
                found = (await s.execute(select(db.DashboardUser).where(db.DashboardUser.username == username))).scalars().first()
                if found is not None:
                    raise HTTPException(409, TAKEN)
                u.username = username
        if body.name is not None:
            u.name = body.name.strip()
        if hashed:
            u.password_hash = hashed
            u.password_changed_at = db.now()
            u.session_version = (u.session_version or 1) + 1  # every other browser is signed out
        try:
            await s.commit()
        except IntegrityError:
            raise HTTPException(409, TAKEN)
        sessions.forget(u.id)
        pair = sessions.issue_pair(u.id, str(u.session_version or 1))
        return {**pair, "user": sessions.principal_of(u).describe(), "signed_out_elsewhere": bool(hashed)}
