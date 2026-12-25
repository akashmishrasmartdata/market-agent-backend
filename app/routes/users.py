"""
The dashboard's users (db.DashboardUser), managed by the admin only (ADMIN_USERNAME / ADMIN_PASSWORD, or X-API-Key).
Only an active user can sign in; switching a user off, changing their password or deleting them signs them out of
every browser at once.

  GET    /v1/admin/users          every user (never the password)
  POST   /v1/admin/users          {"username", "name", "password", "active"}
  PUT    /v1/admin/users/{id}     any of username, name, password, active
  DELETE /v1/admin/users/{id}
"""

from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from .. import config, db, sessions
from ..security import require_admin

router = APIRouter(prefix="/v1/admin/users", dependencies=[Depends(require_admin)], tags=["users"])

USERNAME = r"^[A-Za-z0-9._-]{3,40}$"
TAKEN = "That username is taken. Choose another one."


class UserIn(BaseModel):
    username: str = Field(pattern=USERNAME, description="3-40 letters, digits, dot, dash or underscore")
    name: str = Field(default="", max_length=100)
    password: str = Field(min_length=8, max_length=200)
    active: bool = True


class UserUpdate(BaseModel):
    username: Optional[str] = Field(default=None, pattern=USERNAME)
    name: Optional[str] = Field(default=None, max_length=100)
    password: Optional[str] = Field(default=None, min_length=8, max_length=200)
    active: Optional[bool] = None


def _out(u: db.DashboardUser) -> dict:
    when = lambda d: db.aware(d).isoformat() if d else None  # noqa: E731
    return {
        "id": u.id,
        "username": u.username,
        "name": u.name or "",
        "active": bool(u.active),
        "last_login_at": when(u.last_login_at),
        "created_at": when(u.created_at),
        "updated_at": when(u.updated_at),
    }


def _check_name(username: str) -> str:
    name = username.strip().lower()
    if name == config.admin_username():
        raise HTTPException(409, "That username is the admin's. Choose another one.")
    return name


async def _taken(s, username: str, but: Optional[str] = None) -> bool:
    found = (await s.execute(select(db.DashboardUser).where(db.DashboardUser.username == username))).scalars().first()
    return found is not None and found.id != but


@router.get("")
async def list_users() -> dict:
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.DashboardUser).order_by(db.DashboardUser.created_at))).scalars().all()
    return {"users": [_out(u) for u in rows]}


@router.post("", status_code=201)
async def create_user(body: UserIn) -> dict:
    username = _check_name(body.username)
    hashed = await asyncio.to_thread(sessions.hash_password, body.password)
    async with db.sessions()() as s:
        if await _taken(s, username):
            raise HTTPException(409, TAKEN)
        u = db.DashboardUser(username=username, name=body.name.strip(), password_hash=hashed, active=body.active, session_version=1)
        s.add(u)
        try:
            await s.commit()
        except IntegrityError:
            raise HTTPException(409, TAKEN)
        return _out(u)


@router.put("/{user_id}")
async def update_user(user_id: str, body: UserUpdate) -> dict:
    changes = body.model_dump(exclude_unset=True)
    if any(changes.get(k) is None and k in changes for k in ("username", "password", "active")):
        raise HTTPException(422, "Leave a field out to keep it; it cannot be empty.")
    hashed = await asyncio.to_thread(sessions.hash_password, changes["password"]) if changes.get("password") else None
    async with db.sessions()() as s:
        u = await s.get(db.DashboardUser, user_id)
        if u is None:
            raise HTTPException(404, "That user no longer exists. Reload the list.")
        sign_out = False
        if "username" in changes:
            username = _check_name(changes["username"])
            if username != u.username:
                if await _taken(s, username, but=u.id):
                    raise HTTPException(409, TAKEN)
                u.username = username
        if "name" in changes:
            u.name = (changes["name"] or "").strip()
        if hashed:
            u.password_hash = hashed
            sign_out = True
        if "active" in changes and bool(changes["active"]) != bool(u.active):
            u.active = bool(changes["active"])
            sign_out = sign_out or not u.active
        if sign_out:
            u.session_version = (u.session_version or 1) + 1
        try:
            await s.commit()
        except IntegrityError:
            raise HTTPException(409, TAKEN)
        sessions.forget(u.id)
        return _out(u)


@router.delete("/{user_id}", status_code=204)
async def delete_user(user_id: str) -> Response:
    async with db.sessions()() as s:
        u = await s.get(db.DashboardUser, user_id)
        if u is None:
            raise HTTPException(404, "That user no longer exists. Reload the list.")
        await s.delete(u)
        await s.commit()
    sessions.forget(user_id)
    return Response(status_code=204)
