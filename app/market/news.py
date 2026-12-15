"""
Recent headlines for an instrument from RSS: a Google News search (India edition) plus any extra feeds in
NEWS_EXTRA_FEEDS (kept only when the headline names the company). Titles, source, time and link only; the article
text is not fetched. Free RSS suits a proof of concept; check each feed's terms before commercial use.
"""

from __future__ import annotations

import asyncio
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Protocol
from urllib.parse import quote_plus

import httpx

from .. import config

MAX_FEED_BYTES = 3_000_000


class News(Protocol):
    async def headlines(self, query: str, days: int, limit: int, must_contain: Optional[List[str]] = None) -> List[dict]: ...


# Quote and listing pages ("X (X.NS) stock price, news, quote and history") come up in news searches but carry no
# news: they only dilute the sentiment, so they are dropped.
LISTING_PAGE = re.compile(r"stock price, news, quote|charts?, data (?:&|and) news|live share/stock market news", re.I)


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower()).strip()


def parse_rss(xml_text: str, days: int, now: Optional[datetime] = None) -> List[dict]:
    now = now or datetime.now(timezone.utc)
    oldest = now - timedelta(days=days)
    root = ET.fromstring(xml_text)
    items = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if not title or LISTING_PAGE.search(title):
            continue
        source_el = item.find("source")
        source = (source_el.text or "").strip() if source_el is not None else ""
        # Google News titles end in " - <Source>": keep the headline alone.
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3].strip()
        when = None
        raw = item.findtext("pubDate")
        if raw:
            try:
                when = parsedate_to_datetime(raw)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
            except (TypeError, ValueError):
                when = None
        if when is not None and when < oldest:
            continue
        items.append({"title": title, "source": source, "published": when.isoformat() if when else None, "link": (item.findtext("link") or "").strip()})
    return items


class RssNews:
    def __init__(self, client: Optional[httpx.AsyncClient] = None) -> None:
        self._client = client
        self._cache: Dict[str, tuple] = {}

    async def _get(self, url: str) -> str:
        client = self._client or httpx.AsyncClient(timeout=20, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0 (market-agent)"})
        try:
            async with client.stream("GET", url) as r:
                r.raise_for_status()
                chunks, size = [], 0
                async for chunk in r.aiter_bytes():
                    size += len(chunk)
                    if size > MAX_FEED_BYTES:
                        break
                    chunks.append(chunk)
                return b"".join(chunks).decode("utf-8", errors="replace")
        finally:
            if self._client is None:
                await client.aclose()

    async def _feed(self, url: str, days: int) -> List[dict]:
        hit = self._cache.get(url)
        if hit and time.time() - hit[0] < config.NEWS_CACHE_SECONDS:
            return hit[1]
        try:
            items = parse_rss(await self._get(url), days)
        except (httpx.HTTPError, ET.ParseError):
            items = []
        self._cache[url] = (time.time(), items)
        return items

    async def headlines(self, query: str, days: int, limit: int, must_contain: Optional[List[str]] = None) -> List[dict]:
        urls = [config.NEWS_RSS_SEARCH.format(query=quote_plus(query), days=days)]
        feeds = await asyncio.gather(*(self._feed(u, days) for u in urls), *(self._feed(u, days) for u in config.NEWS_EXTRA_FEEDS))
        words = [w.lower() for w in (must_contain or []) if w]
        seen, out = set(), []
        for i, items in enumerate(feeds):
            for it in items:
                # Extra feeds are general market news: keep only headlines naming the instrument.
                if i >= len(urls) and words and not any(w in it["title"].lower() for w in words):
                    continue
                key = _norm(it["title"])
                if key in seen:
                    continue
                seen.add(key)
                out.append(it)
        out.sort(key=lambda it: it["published"] or "", reverse=True)
        return out[:limit]
