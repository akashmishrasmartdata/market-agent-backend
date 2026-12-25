"""
Dashboard sign-in (app/sessions.py), for a frontend hosted as a static site that cannot hold the API key.

  POST /auth/login     {"username", "password"} -> access + refresh tokens and the account; open
  POST /auth/refresh   {"refresh_token"} -> a new pair while the account may still sign in; open
  GET  /auth/me        who the token (or X-API-Key) signs in: username, name, role (admin | user)
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from .. import config, db, sessions
from ..security import require_api_key
from ..sessions import Principal

router = APIRouter(prefix="/auth", tags=["auth"])

FAIL_DELAY_SECONDS = 0.4  # slows guessing; the tests set it to 0
WRONG = "Wrong username or password. Check them and try again."


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=40)
    password: str = Field(min_length=1, max_length=200)


class RefreshIn(BaseModel):
    refresh_token: str = Field(min_length=1, max_length=500)


def _closed() -> None:
    if not config.api_key():
        raise HTTPException(503, "The API is closed: BACKEND_API_KEY is not set on the server. Set it in the backend's environment and restart.")


@router.post("/login")
async def login(body: LoginIn, request: Request) -> dict:
    _closed()
    address = sessions.client_address(request)
    if sessions.guard.blocked(address):
        raise HTTPException(429, "Too many wrong passwords. Wait 15 minutes, then try again.")
    username = body.username.strip().lower()

    async def wrong() -> HTTPException:
        sessions.guard.failed(address)
        if FAIL_DELAY_SECONDS:
            await asyncio.sleep(FAIL_DELAY_SECONDS)
        return HTTPException(401, WRONG)

    if username == config.admin_username():
        if not config.admin_password():
            raise HTTPException(503, "The admin sign-in is not set up: set ADMIN_PASSWORD (and ADMIN_USERNAME) in the backend's environment and restart it.")
        if not sessions.admin_ok(username, body.password):
            raise await wrong()
        sessions.guard.succeeded(address)
        return {**sessions.admin_pair(), "user": Principal(kind="admin", username=username, name="Admin").describe()}

    user = await sessions.find_user(username)
    if user is None:
        await sessions.password_matches(body.password, await asyncio.to_thread(sessions.dummy_hash))  # same time as a real user: names do not leak
        raise await wrong()
    if not await sessions.password_matches(body.password, user.password_hash):
        raise await wrong()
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
    return {**pair, "user": Principal(kind="user", username=user.username, name=user.name or "", user_id=user.id).describe()}


@router.post("/refresh")
async def refresh(body: RefreshIn) -> dict:
    _closed()
    principal = await sessions.principal_for(body.refresh_token, kind=sessions.REFRESH)
    if principal is None:
        raise HTTPException(401, "Your sign-in has ended. Sign in again.")
    if principal.kind == "admin":
        pair = sessions.admin_pair()
    else:
        state = await sessions.user_version(principal.user_id or "")
        pair = sessions.issue_pair(principal.user_id or "", state)
    return {**pair, "user": principal.describe()}


@router.get("/me", dependencies=[Depends(require_api_key)])
async def me(request: Request) -> dict:
    return request.state.principal.describe()
