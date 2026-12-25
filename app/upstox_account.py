"""
The owner's real Upstox account: the daily sign-in, what the account holds, and orders placed by hand.

Upstox has two kinds of token:
  Analytics Token  read-only market data for a year (UPSTOX_ACCESS_TOKEN): the dashboard's prices. It cannot see the
                   account or place an order.
  access token     from Upstox's OAuth sign-in: the account (funds, holdings, positions, orders, trades) and orders.
                   Upstox ends every one at 3:30 IST, so the owner signs in again each day ("Connect Upstox").

The sign-in:
  POST /v1/account/upstox/connect   (admin) the address of Upstox's sign-in page, with a signed `state`
  Upstox's page                     the owner signs in (PIN / OTP); Upstox sends the browser to
  GET  /v1/account/upstox/callback  ?code&state: the state is checked, the code swapped for the access token, and the
                                    browser sent back to the dashboard (FRONTEND_URL)/account

The token is kept in the database sealed (an HMAC-SHA256 counter-mode keystream with an HMAC tag, key made from
BACKEND_API_KEY: changing that key drops the sign-in) and in memory, because the order path asks for it synchronously
(governance.live_status). It is never sent to the browser.

Seeing the account needs only the sign-in. An order also needs LIVE_TRADING_ENABLED=1 on the server and the dashboard
switched to the Real account (governance.account_mode); closing a position or cancelling an order needs only the server
switch and the sign-in, so a real position can always be closed. Every order, cancel and switch is in the audit trail.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import secrets
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

import httpx

from . import config

logger = logging.getLogger("market_agent.upstox_account")
IST = ZoneInfo("Asia/Kolkata")
KEY = "upstox:session"
STATE_SECONDS = 600
REAL_PHRASE = "REAL ACCOUNT"

_session: Optional[Dict[str, Any]] = None  # {token, user_id, user_name, email, broker, exchanges, products, connected_at, expires_at}
TRANSPORT: Optional[httpx.AsyncBaseTransport] = None  # tests: a fake Upstox for every call made from here and the routes


class AccountError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# --- the token: sealed in the database, kept in memory ------------------------------------------------------------------


def _key(purpose: str) -> bytes:
    return hashlib.sha256(f"upstox-{purpose}|{config.api_key()}".encode()).digest()


def _stream(nonce: bytes, n: int) -> bytes:
    k = _key("seal")
    blocks = (n + 31) // 32
    return b"".join(hmac.new(k, nonce + i.to_bytes(4, "big"), hashlib.sha256).digest() for i in range(blocks))[:n]


def seal(plain: str) -> str:
    data = plain.encode()
    nonce = secrets.token_bytes(16)
    ct = bytes(a ^ b for a, b in zip(data, _stream(nonce, len(data))))
    tag = hmac.new(_key("tag"), nonce + ct, hashlib.sha256).digest()
    return "s1." + base64.urlsafe_b64encode(nonce + ct + tag).decode().rstrip("=")


def unseal(sealed: str) -> Optional[str]:
    """The token back, or None when it was sealed with another key or changed."""
    try:
        if not sealed.startswith("s1."):
            return None
        raw = base64.urlsafe_b64decode(sealed[3:] + "=" * (-len(sealed[3:]) % 4))
        nonce, ct, tag = raw[:16], raw[16:-32], raw[-32:]
        if len(nonce) < 16 or len(tag) < 32 or not hmac.compare_digest(tag, hmac.new(_key("tag"), nonce + ct, hashlib.sha256).digest()):
            return None
        return bytes(a ^ b for a, b in zip(ct, _stream(nonce, len(ct)))).decode()
    except (ValueError, UnicodeDecodeError):
        return None


def expiry_after(t: float) -> float:
    """When an access token issued at `t` ends: the next 3:30 in India (Upstox's rule)."""
    d = datetime.fromtimestamp(t, IST)
    cut = d.replace(hour=3, minute=30, second=0, microsecond=0)
    if d >= cut:
        cut += timedelta(days=1)
    return cut.timestamp()


def _valid(s: Optional[dict], now: Optional[float] = None) -> bool:
    return bool(s and s.get("token") and float(s.get("expires_at") or 0) > (now or time.time()) + 30)


def trading_token() -> str:
    """The access token for the account and for orders: today's sign-in, else UPSTOX_TRADING_TOKEN (read only when
    LIVE_TRADING_ENABLED is on). Empty = not connected."""
    if _valid(_session):
        return str(_session["token"])  # type: ignore[index]
    return config.UPSTOX_TRADING_TOKEN


def connected() -> bool:
    return bool(trading_token())


def session_info(now: Optional[float] = None) -> Optional[dict]:
    """Today's sign-in without the token (None when there is none or it has ended)."""
    s = _session
    if not _valid(s, now):
        if config.UPSTOX_TRADING_TOKEN:
            return {"source": "server", "user_id": None, "user_name": None, "email": None, "expires_at": None, "connected_at": None}
        return None
    return {"source": "sign-in", **{k: s.get(k) for k in ("user_id", "user_name", "email", "broker", "exchanges", "products")},  # type: ignore[union-attr]
            "connected_at": _iso(s.get("connected_at")), "expires_at": _iso(s.get("expires_at"))}  # type: ignore[union-attr]


def _iso(t: Any) -> Optional[str]:
    return datetime.fromtimestamp(float(t), IST).isoformat() if t else None


def _cache():
    from .trading import store

    return store.Cache()


async def load() -> None:
    """At start-up: today's sign-in back from the database (if it has not ended)."""
    global _session
    try:
        v = await _cache().get(KEY)
    except Exception:  # noqa: BLE001 - no sign-in is the safe default
        logger.exception("could not read the Upstox sign-in")
        return
    if not v or not v.get("sealed"):
        return
    token = unseal(str(v["sealed"]))
    if token is None:
        logger.warning("the stored Upstox sign-in could not be opened (BACKEND_API_KEY changed?): connect Upstox again")
        return
    s = {**{k: x for k, x in v.items() if k != "sealed"}, "token": token}
    if _valid(s):
        _session = s
        logger.info("Upstox connected for %s until %s", s.get("user_id"), _iso(s.get("expires_at")))


async def save(payload: dict, now: Optional[float] = None) -> dict:
    """Keeps a new sign-in (Upstox's token answer) and returns it without the token."""
    global _session
    now = now or time.time()
    token = str(payload.get("access_token") or "")
    if not token:
        raise AccountError("Upstox gave no access token")
    s = {"token": token, "user_id": payload.get("user_id"), "user_name": payload.get("user_name"), "email": payload.get("email"),
         "broker": payload.get("broker"), "exchanges": payload.get("exchanges") or [], "products": payload.get("products") or [],
         "connected_at": now, "expires_at": expiry_after(now)}
    await _cache().put(KEY, {**{k: v for k, v in s.items() if k != "token"}, "sealed": seal(token)})
    _session = s
    return session_info(now) or {}


async def disconnect() -> None:
    """Signs out at Upstox (best effort) and forgets the token here."""
    global _session
    s, _session = _session, None
    await _cache().put(KEY, {})
    if _valid(s):
        try:
            async with httpx.AsyncClient(timeout=8.0, transport=TRANSPORT) as c:
                await c.delete(f"{config.UPSTOX_API_BASE}/v2/logout", headers={"Authorization": f"Bearer {s['token']}", "Accept": "application/json"})  # type: ignore[index]
        except httpx.HTTPError:
            pass


def forget_in_memory() -> None:
    """Tests: drop the in-memory sign-in."""
    global _session
    _session = None


# --- the sign-in (OAuth) --------------------------------------------------------------------------------------------


def make_state(sub: str, now: Optional[float] = None) -> str:
    exp = int((now or time.time()) + STATE_SECONDS)
    body = f"u1.{base64.urlsafe_b64encode(sub.encode()).decode().rstrip('=')}.{exp}.{secrets.token_urlsafe(8)}"
    sig = base64.urlsafe_b64encode(hmac.new(_key("state"), body.encode(), hashlib.sha256).digest()).decode().rstrip("=")
    return f"{body}.{sig}"


def check_state(state: str, now: Optional[float] = None) -> Optional[str]:
    """Who started the sign-in, or None for a state this server did not make, or one older than 10 minutes."""
    parts = (state or "").split(".")
    if len(parts) != 5 or parts[0] != "u1":
        return None
    body, sig = ".".join(parts[:4]), parts[4]
    good = base64.urlsafe_b64encode(hmac.new(_key("state"), body.encode(), hashlib.sha256).digest()).decode().rstrip("=")
    if not hmac.compare_digest(sig, good):
        return None
    try:
        if int(parts[2]) < (now or time.time()):
            return None
        return base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)).decode()
    except (ValueError, UnicodeDecodeError):
        return None


def setup_problems() -> List[str]:
    """What is missing before "Connect Upstox" can work."""
    out = []
    if not config.upstox_api_key():
        out.append("UPSTOX_API_KEY is not set on the server (the API key of your app in the Upstox developer console)")
    if not config.upstox_api_secret():
        out.append("UPSTOX_API_SECRET is not set on the server (the API secret of the same app)")
    if not config.upstox_redirect_uri():
        out.append("UPSTOX_REDIRECT_URI is not set (this server's address + /v1/account/upstox/callback)")
    if not config.api_key():
        out.append("BACKEND_API_KEY is not set on the server")
    return out


def login_url(sub: str) -> str:
    problems = setup_problems()
    if problems:
        raise AccountError("Upstox sign-in is not set up: " + "; ".join(problems), 503)
    q = {"response_type": "code", "client_id": config.upstox_api_key(), "redirect_uri": config.upstox_redirect_uri(), "state": make_state(sub)}
    return f"{config.UPSTOX_LOGIN_URL}?{urlencode(q)}"


async def exchange(code: str, transport: Optional[httpx.AsyncBaseTransport] = None) -> dict:
    """Swaps the sign-in code for the access token (POST /v2/login/authorization/token) and keeps it."""
    data = {"code": code, "client_id": config.upstox_api_key(), "client_secret": config.upstox_api_secret(),
            "redirect_uri": config.upstox_redirect_uri(), "grant_type": "authorization_code"}
    try:
        async with httpx.AsyncClient(timeout=15.0, transport=transport or TRANSPORT) as c:
            r = await c.post(f"{config.UPSTOX_API_BASE}/v2/login/authorization/token", data=data, headers={"Accept": "application/json"})
    except httpx.HTTPError as exc:
        raise AccountError(f"Upstox could not be reached for the sign-in ({type(exc).__name__}). Try again.", 502) from exc
    if r.status_code >= 400:
        raise AccountError(f"Upstox refused the sign-in: {_upstox_message(r)}", 400)
    return await save(r.json())


def _upstox_message(r: httpx.Response) -> str:
    try:
        errs = r.json().get("errors") or []
        if errs:
            return str(errs[0].get("message") or errs[0].get("errorCode") or r.status_code)
    except ValueError:
        pass
    return f"HTTP {r.status_code}"


# --- reading the account ------------------------------------------------------------------------------------------------


def _f(x: Any) -> Optional[float]:
    try:
        return None if x is None or x == "" else float(x)
    except (TypeError, ValueError):
        return None


def _i(x: Any) -> int:
    try:
        return int(float(x or 0))
    except (TypeError, ValueError):
        return 0


_DAY_FORMATS = ("%d-%m-%Y", "%d/%m/%Y", "%d-%b-%Y", "%d %b %Y", "%d%b%Y", "%d-%b-%y", "%d %b %y", "%Y/%m/%d", "%d-%B-%Y", "%d %B %Y")


def parse_day(x: Any) -> Optional[date]:
    """A day as Upstox writes it in its reports (2026-08-14, 14-08-2026, 14-AUG-2026, 2026-08-14T00:00:00 …); None if not a day."""
    if x is None or x == "":
        return None
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    s = str(x).strip()
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        pass
    for fmt in _DAY_FORMATS:
        try:
            return datetime.strptime(s.title() if "%b" in fmt or "%B" in fmt else s, fmt).date()
        except ValueError:
            continue
    return None


def fy_chunks(start: date, end: date) -> List[tuple]:
    """The range cut at India's financial years (1 April – 31 March), as Upstox's P&L statement wants them:
    [(from, to, "2526"), …] where "2526" is the year 2025-26."""
    out, d = [], start
    while d <= end:
        y = d.year if d.month >= 4 else d.year - 1
        e = min(end, date(y + 1, 3, 31))
        out.append((d, e, f"{y % 100:02d}{(y + 1) % 100:02d}"))
        d = e + timedelta(days=1)
    return out


HIST_PAGE = 500  # trades asked for per page of the trade list
HIST_MAX_PAGES = 60  # 30,000 trades per segment and range at most
PNL_HEADERS = {"Api-Version": "2.0"}  # Upstox's P&L statement calls name the API version
CHARGE_KEYS = ("total", "brokerage", "gst", "stt", "stamp_duty", "transaction", "clearing", "others", "sebi_turnover", "demat_transaction")


def _iso_day(x: Any) -> Optional[str]:
    d = parse_day(x)
    return d.isoformat() if d else (str(x) if x not in (None, "") else None)


def _trade_row(t: dict, segment: str) -> dict:
    """One fill from Upstox's trade list (the contract's strike, expiry and CE / PE kept for options)."""
    return {"day": _iso_day(t.get("trade_date")), "symbol": t.get("symbol") or t.get("scrip_name"), "scrip_name": t.get("scrip_name"),
            "isin": t.get("isin"), "exchange": t.get("exchange"), "side": str(t.get("transaction_type") or "").lower(),
            "qty": _i(t.get("quantity")), "price": _f(t.get("price")), "amount": _f(t.get("amount")), "trade_id": t.get("trade_id"),
            "segment": t.get("segment") or segment, "asked_segment": segment, "option_type": t.get("option_type") or None,
            "strike": _f(t.get("strike_price")) or None, "expiry": _iso_day(t.get("expiry")), "instrument_key": t.get("instrument_token") or None}


def _report_row(r: dict, segment: str) -> dict:
    """One line of Upstox's P&L statement: a quantity bought and sold, with each side's day and average."""
    buy, sell = _f(r.get("buy_amount")), _f(r.get("sell_amount"))
    return {"name": r.get("scrip_name"), "isin": r.get("isin"), "type": r.get("trade_type"), "segment": segment, "qty": _f(r.get("quantity")),
            "buy_date": _iso_day(r.get("buy_date")), "buy_avg": _f(r.get("buy_average")), "buy_amount": buy,
            "sell_date": _iso_day(r.get("sell_date")), "sell_avg": _f(r.get("sell_average")), "sell_amount": sell,
            "pnl": round(sell - buy, 2) if buy is not None and sell is not None else None}


class Account:
    """Reads the account with the access token (works with real orders off: it never writes)."""

    def __init__(self, token: Optional[str] = None, transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self.token = token or trading_token()
        if not self.token:
            raise AccountError("Upstox is not connected: press Connect Upstox and sign in (the sign-in ends every day at 3:30 IST).", 409)
        self.transport = transport or TRANSPORT

    async def get(self, path: str, params: Optional[dict] = None) -> Any:
        return (await self.get_body(path, params)).get("data")

    async def get_body(self, path: str, params: Optional[dict] = None, extra_headers: Optional[dict] = None) -> dict:
        """Upstox's whole answer (data plus its page counts)."""
        headers = {"Authorization": f"Bearer {self.token}", "Accept": "application/json", **(extra_headers or {})}
        try:
            async with httpx.AsyncClient(base_url=config.UPSTOX_API_BASE, headers=headers, timeout=20.0, transport=self.transport) as c:
                r = await c.get(path, params=params)
        except httpx.HTTPError as exc:
            raise AccountError(f"Upstox could not be reached ({type(exc).__name__}). Try again in a minute.", 502) from exc
        if r.status_code == 401:
            raise AccountError("Upstox says the sign-in is no longer valid: press Connect Upstox and sign in again.", 409)
        if r.status_code == 423 or "UDAPI100072" in r.text:
            raise AccountError("Upstox does not show funds between midnight and 5:30 IST (its daily maintenance). Try after 5:30.", 503)
        if r.status_code == 429:
            raise AccountError("Upstox is getting too many requests right now. Try again in a minute.", 503)
        if r.status_code >= 400:
            raise AccountError(f"Upstox answered: {_upstox_message(r)}", 502)
        try:
            body = r.json()
        except ValueError as exc:
            raise AccountError("Upstox sent an answer that is not JSON. Try again in a minute.", 502) from exc
        return body if isinstance(body, dict) else {"data": body}

    async def profile(self) -> dict:
        d = await self.get("/v2/user/profile") or {}
        return {k: d.get(k) for k in ("user_id", "user_name", "email", "broker", "user_type", "is_active", "exchanges", "products", "order_types")}

    async def funds(self) -> dict:
        d = await self.get("/v2/user/get-funds-and-margin") or {}

        def seg(x: Optional[dict]) -> Optional[dict]:
            if not x:
                return None
            return {"available": _f(x.get("available_margin")), "used": _f(x.get("used_margin")), "payin": _f(x.get("payin_amount")),
                    "span": _f(x.get("span_margin")), "exposure": _f(x.get("exposure_margin")), "adhoc": _f(x.get("adhoc_margin")),
                    "notional_cash": _f(x.get("notional_cash"))}

        return {"equity": seg(d.get("equity")), "commodity": seg(d.get("commodity"))}

    async def holdings(self) -> List[dict]:
        rows = await self.get("/v2/portfolio/long-term-holdings") or []
        out = []
        for h in rows:
            qty, avg, ltp = _i(h.get("quantity")), _f(h.get("average_price")), _f(h.get("last_price"))
            out.append({"symbol": h.get("trading_symbol") or h.get("tradingsymbol"), "name": h.get("company_name"), "isin": h.get("isin"),
                        "exchange": h.get("exchange"), "instrument_key": h.get("instrument_token"), "product": h.get("product"),
                        "qty": qty, "t1_qty": _i(h.get("t1_quantity")), "avg": avg, "ltp": ltp, "close": _f(h.get("close_price")),
                        "pnl": _f(h.get("pnl")), "day_change": _f(h.get("day_change")), "day_change_pct": _f(h.get("day_change_percentage")),
                        "invested": round(qty * avg, 2) if avg is not None else None, "value": round(qty * ltp, 2) if ltp is not None else None})
        return out

    async def positions(self) -> List[dict]:
        rows = await self.get("/v2/portfolio/short-term-positions") or []
        return [{"symbol": p.get("trading_symbol") or p.get("tradingsymbol"), "exchange": p.get("exchange"), "instrument_key": p.get("instrument_token"),
                 "product": p.get("product"), "qty": _i(p.get("quantity")), "avg": _f(p.get("average_price")), "ltp": _f(p.get("last_price")),
                 "pnl": _f(p.get("pnl")), "realised": _f(p.get("realised")), "unrealised": _f(p.get("unrealised")),
                 "buy_qty": _i(p.get("day_buy_quantity")) + _i(p.get("overnight_buy_quantity")), "sell_qty": _i(p.get("day_sell_quantity")) + _i(p.get("overnight_sell_quantity")),
                 "buy_price": _f(p.get("buy_price")), "sell_price": _f(p.get("sell_price")), "value": _f(p.get("value")), "multiplier": _f(p.get("multiplier")) or 1}
                for p in rows]

    async def orders(self) -> List[dict]:
        rows = await self.get("/v2/order/retrieve-all") or []
        out = [{"order_id": o.get("order_id"), "symbol": o.get("trading_symbol") or o.get("tradingsymbol"), "exchange": o.get("exchange"),
                "instrument_key": o.get("instrument_token"), "side": str(o.get("transaction_type") or "").lower(), "qty": _i(o.get("quantity")),
                "filled": _i(o.get("filled_quantity")), "pending": _i(o.get("pending_quantity")), "order_type": o.get("order_type"),
                "product": o.get("product"), "price": _f(o.get("price")), "trigger": _f(o.get("trigger_price")), "avg": _f(o.get("average_price")),
                "status": o.get("status"), "message": o.get("status_message"), "placed_at": o.get("order_timestamp"), "tag": o.get("tag"),
                "validity": o.get("validity"), "is_amo": bool(o.get("is_amo"))} for o in rows]
        return sorted(out, key=lambda o: str(o.get("placed_at") or ""), reverse=True)

    async def trades(self) -> List[dict]:
        rows = await self.get("/v2/order/trades/get-trades-for-day") or []
        out = [{"trade_id": t.get("trade_id"), "order_id": t.get("order_id"), "symbol": t.get("trading_symbol") or t.get("tradingsymbol"),
                "exchange": t.get("exchange"), "side": str(t.get("transaction_type") or "").lower(), "qty": _i(t.get("quantity")),
                "price": _f(t.get("average_price")), "product": t.get("product"), "at": t.get("exchange_timestamp") or t.get("order_timestamp")} for t in rows]
        return sorted(out, key=lambda t: str(t.get("at") or ""), reverse=True)

    async def history(self, start: date, end: date, segment: str = "EQ") -> List[dict]:
        """Earlier days' trades (Upstox keeps the last 3 financial years)."""
        return (await self.trades_between(start, end, segment))["rows"]

    async def trades_between(self, start: date, end: date, segment: str = "EQ", max_pages: int = HIST_MAX_PAGES) -> dict:
        """Every trade of one segment between two days, page by page (Upstox's trade list): {"rows", "truncated"}.
        Asked one financial year at a time, so a long range never goes over what one call may ask for."""
        out: List[dict] = []
        truncated = False
        for a, b, _fy in fy_chunks(start, end):
            for page in range(1, max_pages + 1):
                params = {"segment": segment, "start_date": a.isoformat(), "end_date": b.isoformat(), "page_number": page, "page_size": HIST_PAGE}
                body = await self.get_body("/v2/charges/historical-trades", params)
                rows = body.get("data") or []
                out += [_trade_row(t, segment) for t in rows if isinstance(t, dict)]
                total_pages = _i(((body.get("meta_data") or {}).get("page") or {}).get("total_pages"))
                if (total_pages and page >= total_pages) or (not total_pages and len(rows) < HIST_PAGE) or not rows:
                    break
            else:
                truncated = True
        return {"rows": sorted(out, key=lambda t: (str(t.get("day") or ""), str(t.get("trade_id") or "")), reverse=True), "truncated": truncated}

    async def pnl_report(self, start: date, end: date, segment: str = "EQ") -> List[dict]:
        """Upstox's own P&L statement (each closed buy-sell pair with its dates and averages), one financial year at a time."""
        out: List[dict] = []
        for a, b, fy in fy_chunks(start, end):
            params = {"segment": segment, "financial_year": fy, "from_date": a.strftime("%d-%m-%Y"), "to_date": b.strftime("%d-%m-%Y")}
            meta = (await self.get_body("/v2/trade/profit-loss/metadata", params, PNL_HEADERS)).get("data") or {}
            count, size = _i(meta.get("trades_count")), _i(meta.get("page_size_limit")) or 1000
            if not count:
                continue
            for page in range(1, min(50, -(-count // size)) + 1):
                rows = (await self.get_body("/v2/trade/profit-loss/data", {**params, "page_number": page, "page_size": size}, PNL_HEADERS)).get("data") or []
                out += [_report_row(r, segment) for r in rows if isinstance(r, dict)]
                if len(rows) < size:
                    break
        return out

    async def charges(self, start: date, end: date, segment: str = "EQ") -> Dict[str, float]:
        """What the trades cost (brokerage, taxes, exchange charges), as totals for the range."""
        total = {k: 0.0 for k in CHARGE_KEYS}
        for a, b, fy in fy_chunks(start, end):
            params = {"segment": segment, "financial_year": fy, "from_date": a.strftime("%d-%m-%Y"), "to_date": b.strftime("%d-%m-%Y")}
            d = (await self.get_body("/v2/trade/profit-loss/charges", params, PNL_HEADERS)).get("data") or {}
            br = d.get("charges_breakdown") or {}
            taxes, other = br.get("taxes") or {}, br.get("charges") or {}
            got = {"total": br.get("total"), "brokerage": br.get("brokerage"), **{k: taxes.get(k) for k in ("gst", "stt", "stamp_duty")},
                   **{k: other.get(k) for k in ("transaction", "clearing", "others", "sebi_turnover", "demat_transaction")}}
            for k, v in got.items():
                total[k] += _f(v) or 0.0
        return {k: round(v, 2) for k, v in total.items()}

    async def summary(self) -> dict:
        """Funds, holdings and positions together; a part that fails says why and the rest still shows."""
        parts = {"funds": self.funds(), "holdings": self.holdings(), "positions": self.positions()}
        got = await asyncio.gather(*parts.values(), return_exceptions=True)
        out: Dict[str, Any] = {"errors": {}}
        for name, v in zip(parts, got):
            if isinstance(v, AccountError):
                out[name], out["errors"][name] = None, str(v)
            elif isinstance(v, BaseException):
                out[name], out["errors"][name] = None, f"{type(v).__name__}"
            else:
                out[name] = v
        h, p = out.get("holdings") or [], out.get("positions") or []
        out["totals"] = {
            "invested": round(sum(x["invested"] or 0 for x in h), 2), "holdings_value": round(sum(x["value"] or 0 for x in h), 2),
            "holdings_pnl": round(sum(x["pnl"] or 0 for x in h), 2), "day_change": round(sum((x["day_change"] or 0) * x["qty"] for x in h), 2),
            "positions_pnl": round(sum(x["pnl"] or 0 for x in p), 2), "open_positions": sum(1 for x in p if x["qty"]),
        }
        return out
