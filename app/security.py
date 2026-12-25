"""Every /v1 route needs the backend's API key in the X-API-Key header (BACKEND_API_KEY), or a dashboard access token
(app/sessions.py) as `Authorization: Bearer <token>` or ?token= (the live stream). /health, /auth/login and
/auth/refresh are open. The key and the admin's sign-in count as the admin; /v1/admin needs the admin."""

from __future__ import annotations

import hmac
from typing import Optional

from fastapi import Header, HTTPException, Request

from . import config, sessions
from .sessions import Principal


async def current_principal(request: Request, x_api_key: Optional[str], authorization: Optional[str]) -> Principal:
    expected = config.api_key()
    if not expected:
        raise HTTPException(503, "The API is closed: BACKEND_API_KEY is not set on the server. Set it in the backend's environment and restart.")
    if x_api_key and hmac.compare_digest(x_api_key.encode(), expected.encode()):
        principal = sessions.KEY_PRINCIPAL
    else:
        token = None
        if authorization and authorization[:7].lower() == "bearer ":
            token = authorization[7:].strip()
        if not token:
            token = request.query_params.get("token")
        found = await sessions.principal_for(token) if token else None
        if found is None:
            raise HTTPException(401, "Wrong or missing API key: send the backend's key in the X-API-Key header, or sign in again.")
        principal = found
    request.state.principal = principal
    return principal


async def require_api_key(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    await current_principal(request, x_api_key, authorization)


async def require_admin(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> Principal:
    principal = await current_principal(request, x_api_key, authorization)
    if not principal.is_admin:
        raise HTTPException(403, "Only the admin can manage users.")
    return principal
