"""Every /v1 route needs the backend's API key in the X-API-Key header (BACKEND_API_KEY). /health is open."""

from __future__ import annotations

import hmac
from typing import Optional

from fastapi import Header, HTTPException

from . import config


async def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = config.api_key()
    if not expected:
        raise HTTPException(503, "The API is closed: BACKEND_API_KEY is not set on the server. Set it in the backend's environment and restart.")
    if not x_api_key or not hmac.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Wrong or missing API key: send the backend's key in the X-API-Key header.")
