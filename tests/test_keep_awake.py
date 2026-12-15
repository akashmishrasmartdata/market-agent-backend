"""Keeping a free Render service awake (app/keep_awake.py) and the open /ping."""

from __future__ import annotations

import asyncio

import httpx

from app.keep_awake import KeepAwake


def test_ping_is_open_and_health_says_keep_awake_is_off_without_an_address(client):
    assert client.get("/ping").json() == {"ok": True}
    assert client.get("/health").json()["keep_awake"] == {"on": False}


def test_it_calls_its_own_public_ping_again_and_again_and_notes_failures():
    calls = []
    answers = [200, 503]  # then 200 every time

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(answers.pop(0) if answers else 200, json={"ok": True})

    async def go():
        k = KeepAwake("https://market-agent.onrender.com/", 0.02, client=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as c:
            assert await k.ping(c) is True
            assert await k.ping(c) is False
            failed = k.describe()
            assert await k.ping(c) is True
        k.start()
        await asyncio.sleep(0.15)
        running = k.describe()
        await k.stop()
        return failed, running, k.describe()

    failed, running, stopped = asyncio.run(go())
    assert calls[0] == "https://market-agent.onrender.com/ping" and len(calls) >= 4
    assert failed["last_ok"] is False and "503" in failed["last_error"]
    assert running["on"] is True and running["last_ok"] is True and running["last_error"] is None
    assert stopped["on"] is False
