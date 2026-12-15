"""
Keeps a free Render web service awake: Render spins it down after 15 minutes without inbound requests, and the traders,
schedules and alerts stop with it. Every KEEP_AWAKE_MINUTES (default 10) the backend calls its own /ping through its
public address (RENDER_EXTERNAL_URL, which Render sets, or KEEP_AWAKE_URL), so the request comes in through Render
like any visitor's and counts as traffic. A call to localhost would not count.

It cannot wake a service that is already asleep (nothing runs then); it only keeps a running one from falling asleep.
Off where no address is known (the laptop, the tests) or with KEEP_AWAKE=off.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Callable, Optional

import httpx

logger = logging.getLogger("market_agent.keep_awake")


class KeepAwake:
    def __init__(self, base_url: str, every_seconds: float, client: Optional[Callable[[], httpx.AsyncClient]] = None) -> None:
        self.url = base_url.rstrip("/") + "/ping"
        self.every = every_seconds
        self._client = client or (lambda: httpx.AsyncClient(timeout=30, follow_redirects=True, headers={"User-Agent": "market-agent-keep-awake"}))
        self._task: Optional[asyncio.Task] = None
        self.last_at: Optional[datetime] = None
        self.last_ok: Optional[bool] = None
        self.last_error: Optional[str] = None
        self.failures = 0  # in a row

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="keep-awake")
            logger.info("keep-awake: calling %s every %d s", self.url, int(self.every))

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _run(self) -> None:
        async with self._client() as client:
            while True:
                await asyncio.sleep(self.every)
                await self.ping(client)

    async def ping(self, client: httpx.AsyncClient) -> bool:
        self.last_at = datetime.now(timezone.utc)
        try:
            r = await client.get(self.url)
            r.raise_for_status()
        except Exception as exc:  # noqa: BLE001 - a failed call is only noted; the next one tries again
            self.last_ok, self.last_error = False, f"{type(exc).__name__}: {str(exc)[:160]}"
            self.failures += 1
            if self.failures == 1 or self.failures % 6 == 0:
                logger.warning("keep-awake: %s did not answer (%s); trying again in %d s", self.url, self.last_error, int(self.every))
            return False
        if self.failures:
            logger.info("keep-awake: %s answers again after %d failed calls", self.url, self.failures)
        self.last_ok, self.last_error, self.failures = True, None, 0
        return True

    def describe(self) -> dict:
        return {
            "on": self._task is not None,
            "url": self.url,
            "every_minutes": round(self.every / 60, 1),
            "last_at": self.last_at.isoformat() if self.last_at else None,
            "last_ok": self.last_ok,
            "last_error": self.last_error,
        }
