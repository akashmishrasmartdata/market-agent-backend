"""
The NIFTY options trial (the owner's request of 23 Dec 2026): the fifteen NIFTY options strategies of the owner's
research, the 9:20 straddle twice (25% and 40% stops), so sixteen configurations, each in its own paper book, traded
live in market hours on Upstox's quotes, one lot a leg. Paper only: nothing here can send an order (it never imports
the broker); the auto trader and its validated-strategy gate never read these books; every strategy starts switched off
and only its owner switches it on (manual activation of an isolated research book).

How a trade is simulated:
- Signals: each strategy's own rules (opt_strats.py) on NIFTY's front-month futures: its finished 1-minute bars (grouped
  into 5 and 15 minutes from 09:15), its daily bars, and its last trade, looked at every POLL_S seconds.
- The contract: from the live option chain (strike by the rule: at the money, by delta, or a distance from it), the
  expiry by the rule, the lot size from Upstox's contract list; one lot a leg.
- Fills: a buy walks the offers and a sell the bids of the contract's 5-level order book at that moment. One lot a leg
  is the exchange's smallest order (NSE F&O quantities are lot multiples), so an order fills whole or not at all. No
  entry is made on a quote older than STALE_S seconds, or when the futures' last trade or finished bars are not fresh.
- A structure's legs are checked together on one snapshot first (no leg is sent unless every leg can fill), then sent
  one by one, hedges first, each on a fresh read of its own book. A leg that cannot fill then leaves the legs already
  filled unhedged for a moment: they are closed at once at their next executable price, and that round trip is a
  trade of the book with its cost (an entry not completed).
- Exits: always at the order book's next executable price, never at the stop's own price; with no bid / offer for a
  leg, no price is made up: its exit waits and is tried again at every look. A stop the last trades did not show (a
  gap between looks, a restart, a failed read) is caught on the 1-minute bars since the last full look, and the leg
  is closed at its next executable price.
- Charges: brokerage per order and the statutory charges (costs.py, options); the P&L is the option premiums' own.
- Margin: a structure with a sold leg is checked on Upstox's own margin calculator (UpstoxMarketData.margin, POST
  /v2/charges/margin: it computes, it places nothing): every leg together at its planned price, intraday product, its
  final_margin (SPAN + exposure with the hedge counted) is what the trade blocks (margin_basis "upstox"; each leg's own
  figures and required_margin kept in upstox_margin). A bought option alone blocks its premium (margin_basis
  "premium"). When the calculator cannot be read (no answer, refused, an answer without a final margin), the trial's
  own estimate is used and the trade says so (margin_basis "estimated": a defined-risk structure its largest loss at
  expiry; a sold option without a hedge MARGIN_PCT of the futures' value of the lot, a straddle's second leg at its
  premium). A trade the book's capital (CAPITAL plus its realised P&L) cannot carry is refused.
- One position a book at a time, at most the rule's trades a day; anything still open at the rule's exit time (15:15)
  is closed, and nothing is held after FLAT_MIN.
- The exchange's calendar (Upstox's market timings) decides whether a day trades.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
import time
import uuid
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote as urlquote
from zoneinfo import ZoneInfo

import numpy as np

from . import costs
from .indicators import Frame
from .scanner import Quote, quote_from_upstox

logger = logging.getLogger("trading.opt_trial")
IST = ZoneInfo("Asia/Kolkata")

VERSION = "2026-12-24-v1"  # the engine's version: a book of another is archived (kept), never reset
UNDERLYING = "NIFTY"
SPOT_KEY = "NSE_INDEX|Nifty 50"
VIX_KEY = "NSE_INDEX|India VIX"
CAPITAL = 500_000.0  # each book's paper capital (a short straddle's margin fits)
LOTS = 1  # lots a leg
POLL_S = 5.0  # how often the market is looked at in market hours
MONITOR_S = POLL_S  # while entries are made, the open positions are looked at again (exits) this often, beside them
STALE_S = 30.0  # an entry is never made on a contract whose last trade is older than this
MANUAL_EXIT = "manual exit (the owner)"  # the owner's Exit button: not a rules exit, and marked so on the trade
GAP_S = 20.0  # a look this long after the last full one: the bars in between are checked for a stop the looks missed
BARS_FRESH_S = 150.0  # the last finished 1-minute bar at most this old for a bar rule to act
OPEN_MIN, CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 30
EXIT_MIN = 15 * 60 + 15  # the published square-off
FLAT_MIN = 15 * 60 + 20  # nothing is held after it
MARGIN_PCT = 0.09  # NSE's SPAN + exposure for a NIFTY option sold without a hedge, about (the estimate when Upstox's calculator is not read)
UPSTOX_PRODUCT = "I"  # the margin asked for intraday orders: every trial trade is out by FLAT_MIN
MARGIN_TIMEOUT_S = 6.0  # Upstox's margin calculator: an answer later than this, and the entry goes on with the estimate
MARGIN_OFF_S = 6 * 3600.0  # Upstox refused this server's token for its calculator: asked again after this long
UPSTOX_HOW = "Upstox's margin calculator: SPAN + exposure for all the legs together (the hedge counted), intraday"
PREMIUM_HOW = "the premium paid (what a bought option blocks)"
HISTORY_DAYS = 10  # calendar days of 1-minute bars (indicator warm-up)
DAILY_DAYS = 200  # calendar days of the futures' daily bars
TICK = 0.05
KEEP_EVENTS = 200
KEEP_REJECTED = 30  # a day's refused entries kept for the daily summary (the last 10 days)

BOOK_KEY = "optrial:book:"  # + sid -> the book
SWITCH_KEY = "optrial:switch"  # -> {sid: {"on": bool, "at": epoch}}
ARCHIVE_KEY = "optrial:archive:"  # + sid:ms -> an archived book
LEASE_KEY = "optrial:lease"  # -> {owner, until}: one server instance runs the books (a deploy overlaps two for a while)
LEASE_S = 30.0
LEASE_BUSY = "another server instance runs the books (a deploy in progress?)"
LEASE_LOST = "this server instance no longer runs the books (another instance holds the lease now)"
IV_KEY = "intel:iv:" + UNDERLYING  # the options recorder's daily at-the-money IV ({date: IV}), for the ORB's IV rank
EVENT_KINDS = ["rbi_policy", "budget"]  # the events calendar's kinds that make an ORB event day

PAPER = "Paper only: no order is ever sent; the auto trader never trades these books."


# --- time and bars --------------------------------------------------------------------------------------------------


def ist(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, IST)


def minute_of(ts: float) -> int:
    d = ist(ts)
    return d.hour * 60 + d.minute


def day_of(ts: float) -> str:
    return ist(ts).date().isoformat()


def hhmm(m: int) -> str:
    return "%02d:%02d" % divmod(int(m), 60)


def finished(rows: List[list], now: float, minutes: int = 1) -> List[list]:
    """Bars that have ended by `now` (the newest one still forming is left out)."""
    return [r for r in rows if r[0] + minutes * 60 <= now + 0.5]


def in_session(rows: List[list]) -> List[list]:
    return [r for r in rows if OPEN_MIN <= minute_of(r[0]) < CLOSE_MIN]


def group(rows: List[list], minutes: int) -> List[list]:
    """Finished in-session 1-minute bars -> `minutes`-minute bars aligned to 09:15. A group counts once its last minute is
    in, or a later bar has started (a minute the exchange did not print)."""
    out: List[list] = []
    cur: Optional[list] = None
    key = None
    last_min = -1
    for r in rows:
        t = int(r[0])
        m = minute_of(t)
        k = ((t + 19800) // 86400, (m - OPEN_MIN) // minutes)
        if k != key:
            if cur is not None:
                out.append(cur)
            key, cur = k, [t - (m - OPEN_MIN) % minutes * 60, r[1], r[2], r[3], r[4], r[5]]
        else:
            cur[2], cur[3], cur[4], cur[5] = max(cur[2], r[2]), min(cur[3], r[3]), r[4], cur[5] + r[5]
        last_min = m
    if cur is not None:
        start = (key[1] * minutes) + OPEN_MIN
        if last_min >= min(start + minutes, CLOSE_MIN) - 1:
            out.append(cur)
    return out


def frame(rows: List[list], minutes: int, name: str = "") -> Frame:
    return Frame(rows, minutes, name)


# --- the market, as the trial sees it (UpstoxFeed in production; a fake in tests) -------------------------------------


def _first():
    """The Upstox priority reserve (app/market/upstox.py): the trial's few bar and option chain requests never wait
    behind a reload of every stock's bars."""
    from ..market.upstox import priority

    return priority()


class UpstoxFeed:
    """What the trial reads from the server's market data (app/market/upstox.py) and option chains (options.py)."""

    def __init__(self, market, options) -> None:
        self.market, self.options = market, options
        self._daily: Dict[str, Tuple[str, List[list]]] = {}

    async def future(self) -> Optional[dict]:
        with _first():
            return await self.market.index_future(UNDERLYING)

    async def quotes(self, keys: List[str]) -> Dict[str, Quote]:
        raw = await self.market.full_quotes(keys)
        out = {}
        for k, e in (raw or {}).items():
            q = quote_from_upstox(k, e)
            if q is not None:
                out[k] = q
        return out

    async def bars(self, key: str, name: str) -> List[list]:
        with _first():
            return await self.market.key_bars(key, "1m", HISTORY_DAYS, name=name, today_ttl=2.0)

    async def daily(self, key: str, today: date) -> List[list]:
        """The futures contract's finished daily bars (before today), once a day."""
        hit = self._daily.get(key)
        if hit and hit[0] == today.isoformat():
            return hit[1]
        from ..market.upstox import bars_from

        frm = today - timedelta(days=DAILY_DAYS)
        with _first():
            data = await self.market._get(f"/v3/historical-candle/{urlquote(key, safe='')}/days/1/{today.isoformat()}/{frm.isoformat()}")
        rows = bars_from((data or {}).get("candles") or [])
        out = [rows[t] for t in sorted(rows) if ist(t).date() < today]
        self._daily[key] = (today.isoformat(), out)
        return out

    async def today_bars(self, key: str) -> List[list]:
        """Today's 1-minute bars of any contract (an option leg's), from Upstox's intraday candles."""
        from ..market.upstox import bars_from

        with _first():
            data = await self.market._get(f"/v3/historical-candle/intraday/{urlquote(key, safe='')}/minutes/1")
        rows = bars_from((data or {}).get("candles") or [])
        return [rows[t] for t in sorted(rows)]

    async def timings(self, day: date) -> Tuple[Optional[tuple], bool]:
        """(the session, or None when closed; whether Upstox's calendar said so: False when it could not be read and
        regular hours were assumed)."""
        with _first():
            span = await self.market.timings(day)
        return span, day in getattr(self.market, "_timings", {})

    async def expiries(self) -> List[dict]:
        with _first():
            return (await self.options.expiries(UNDERLYING))["expiries"]

    async def margin(self, legs: List[dict]) -> dict:
        """Upstox's margin calculator for these legs together ({key, qty, side, price}); nothing is placed."""
        with _first():
            return await self.market.margin(legs, product=UPSTOX_PRODUCT)

    async def chain(self, expiry: str) -> dict:
        with _first():
            return await self.options.chain(UNDERLYING, expiry)


# --- what a strategy sees ---------------------------------------------------------------------------------------------


class Ctx:
    """The market at one look: the futures' last trade, finished bars (1, 5, 15 minutes; daily before today), the
    spot, India VIX, the session's minute and the IV history (for a rank)."""

    def __init__(self, now: float, fut: dict, ltp: float, ltp_time: float, rows1: List[list], daily: List[list],
                 spot: Optional[float] = None, vix: Optional[float] = None, vix_prev: Optional[float] = None,
                 iv_hist: Optional[List[float]] = None, atm_iv: Optional[float] = None, event_today: Optional[str] = None,
                 spot_prev: Optional[float] = None) -> None:
        self.now, self.fut, self.ltp, self.ltp_time = now, fut, ltp, ltp_time
        self.event_today, self.spot_prev = event_today, spot_prev
        self.day = day_of(now)
        self.date = ist(now).date()
        self.minute = minute_of(now)
        self.spot, self.vix, self.vix_prev, self.iv_hist, self.atm_iv = spot, vix, vix_prev, iv_hist or [], atm_iv
        rows1 = in_session(finished(rows1, now))
        self.rows1 = rows1
        self.f1 = frame(rows1, 1, fut.get("contract", ""))
        self.f5 = frame(group(rows1, 5), 5)
        self.f15 = frame(group(rows1, 15), 15)
        self.d1 = frame(daily, 1440)
        today_rows = [r for r in rows1 if day_of(r[0]) == self.day]
        self.today = today_rows
        self.day_open = float(today_rows[0][1]) if today_rows else None
        self.bars_age = (now - (rows1[-1][0] + 60)) if rows1 else None
        self.bars_fresh = self.bars_age is not None and self.bars_age <= BARS_FRESH_S and bool(today_rows)
        self.fresh = (now - ltp_time) <= STALE_S if ltp_time else False

    def today_frame(self, minutes: int) -> Frame:
        f = self.f5 if minutes == 5 else self.f15 if minutes == 15 else self.f1
        return f

    def new_bar(self, st: dict, minutes: int) -> Optional[int]:
        """The index of the latest finished `minutes` bar when it has not been looked at yet (st remembers), else None;
        a bar that ended more than BARS_FRESH_S ago (a late or failed read) is passed over, never acted on."""
        f = self.f5 if minutes == 5 else self.f15 if minutes == 15 else self.f1
        if not f.n or ist(float(f.t[-1])).date() != self.date:
            return None
        t = int(f.t[-1])
        k = f"seen{minutes}"
        if st.get(k) == t:
            return None
        st[k] = t
        if not self.bars_fresh or self.now - (t + minutes * 60) > BARS_FRESH_S:
            return None
        return f.n - 1


# --- fills, charges, margin -------------------------------------------------------------------------------------------


def walk(levels: List[tuple], qty: float) -> Optional[float]:
    """The average price of `qty` taken from these (price, quantity) levels, best first; None if they hold less."""
    left, cost = float(qty), 0.0
    for px, q in levels:
        if px <= 0 or q <= 0:
            continue
        take = min(left, float(q))
        cost += take * float(px)
        left -= take
        if left <= 1e-9:
            return cost / qty
    return None


def exit_price(q: Optional[Quote], side: str, qty: float) -> Tuple[Optional[float], str]:
    """What closing `qty` gets now on the order book: a bought leg sells into the bids, a sold leg buys back from the
    offers. None, with why, when the book cannot take it (no quote, no bid / offer, or less than qty): no price is
    ever made up."""
    if q is None:
        return None, "no quote"
    levels = q.bids if side == "buy" else q.asks
    px = walk(levels, qty)
    if px is not None:
        return px, ""
    if not any(p > 0 and x > 0 for p, x in levels):
        return None, "no bid" if side == "buy" else "no offer"
    return None, f"its book holds less than {qty:g}"


def order_charges(side: str, value: float) -> Dict[str, float]:
    return costs.charges("options", side, max(0.0, float(value)))


def payoff_at(legs: List[dict], s: float) -> float:
    """The legs' P&L at expiry with NIFTY at s (premiums included)."""
    total = 0.0
    for l in legs:
        intrinsic = max(0.0, s - l["strike"]) if l["type"] == "CE" else max(0.0, l["strike"] - s)
        sign = 1.0 if l["side"] == "buy" else -1.0
        total += sign * (intrinsic - l["entry"]) * l["qty"]
    return total


def risk_of(legs: List[dict], fut_px: float) -> dict:
    """The structure's largest loss and gain at expiry (None = unlimited), on a grid of NIFTY prices."""
    strikes = sorted({l["strike"] for l in legs})
    lo, hi = min(strikes[0], fut_px) * 0.5, max(strikes[-1], fut_px) * 1.5
    grid = sorted(set(strikes + [lo, hi] + list(np.linspace(lo, hi, 61))))
    vals = [payoff_at(legs, s) for s in grid]
    # beyond the grid the payoff goes on in a straight line: unlimited when it slopes the wrong way at an end
    net = {t: sum((1 if l["side"] == "buy" else -1) * l["qty"] for l in legs if l["type"] == t) for t in ("CE", "PE")}
    unlimited_loss = net["CE"] < 0 or net["PE"] < 0
    unlimited_gain = net["CE"] > 0 or net["PE"] > 0
    return {"max_loss": None if unlimited_loss else max(0.0, -min(vals)), "max_gain": None if unlimited_gain else max(vals)}


def margin_for(legs: List[dict], fut_px: float) -> Tuple[float, str]:
    """The capital a position blocks (an approximation of what a broker asks; see the module's notes)."""
    sold = [l for l in legs if l["side"] == "sell"]
    debit = sum(l["entry"] * l["qty"] for l in legs if l["side"] == "buy") - sum(l["entry"] * l["qty"] for l in sold)
    if not sold:
        return max(0.0, debit), "estimated: the premium paid"
    r = risk_of(legs, fut_px)
    if r["max_loss"] is not None:
        return max(r["max_loss"], 0.0), "estimated: the structure's largest loss at expiry"
    naked = {}
    for t in ("CE", "PE"):
        net = sum((1 if l["side"] == "buy" else -1) * l["qty"] for l in legs if l["type"] == t)
        if net < 0:
            naked[t] = -net
    qty = max(naked.values())
    m = MARGIN_PCT * fut_px * qty
    if len(naked) == 2:  # a straddle / strangle: the second side at its premium (NSE's offset), about
        prem = {t: sum(l["entry"] * l["qty"] for l in sold if l["type"] == t) for t in naked}
        m += min(prem.values())
    return m, f"estimated: about NSE's margin for an option sold without a hedge ({MARGIN_PCT:.0%} of the futures' value of the lot)"


def parse_upstox_margin(data: Optional[dict], n_legs: int) -> Optional[dict]:
    """Upstox's margin answer ({margins: one per leg, required_margin, final_margin}) -> {final, required, legs, product};
    None without a positive final margin. Each leg's figures only when there is one a leg, in the order sent."""
    def num(x: Any) -> Optional[float]:
        return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) else None

    data = data or {}
    final = num(data.get("final_margin"))
    if final is None or final <= 0:
        return None
    req = num(data.get("required_margin"))
    rows = data.get("margins") if isinstance(data.get("margins"), list) else []
    legs = []
    if len(rows) == n_legs:
        for m in rows:
            m = m if isinstance(m, dict) else {}
            legs.append({k: round(num(m.get(f)) or 0.0, 2) for k, f in (("span", "span_margin"), ("exposure", "exposure_margin"),
                         ("premium", "net_buy_premium"), ("additional", "additional_margin"), ("total", "total_margin"))})
    return {"final": round(final, 2), "required": None if req is None else round(req, 2), "legs": legs, "product": UPSTOX_PRODUCT}


# --- the contract -------------------------------------------------------------------------------------------------------


def pick_expiry(expiries: List[dict], today: date, rule: str) -> Optional[dict]:
    """nearest: the nearest expiry (today's on an expiry day); next_on_expiry_day: the nearest, the next one on its own
    day; min_dte:N: the nearest at least N days away; today: the one expiring today (None on any other day)."""
    ex = sorted((e for e in expiries if date.fromisoformat(e["date"]) >= today), key=lambda e: e["date"])
    if not ex:
        return None
    if rule == "nearest":
        return ex[0]
    if rule == "today":
        return ex[0] if date.fromisoformat(ex[0]["date"]) == today else None
    if rule == "next_on_expiry_day":
        return ex[1] if date.fromisoformat(ex[0]["date"]) == today and len(ex) > 1 else ex[0]
    if rule.startswith("min_dte:"):
        n = int(rule.split(":")[1])
        return next((e for e in ex if (date.fromisoformat(e["date"]) - today).days >= n), None)
    raise ValueError(f"unknown expiry rule {rule}")


def strike_step(rows: List[dict]) -> float:
    ks = sorted(r["strike"] for r in rows)
    steps = [b - a for a, b in zip(ks, ks[1:]) if b > a]
    return float(min(steps)) if steps else 50.0


def resolve_legs(specs: List[dict], chain: dict) -> Tuple[List[dict], str]:
    """Leg specs ({type, side, strike: {atm: 0} | {delta: x} | {from_atm: n} | {strike: k} | {from_leg: [i, n]}}) ->
    the chain's contracts. '' or why not."""
    rows = chain.get("rows") or []
    if not rows:
        return [], "the option chain is empty"
    atm = (chain.get("summary") or {}).get("atm_strike")
    by = {r["strike"]: r for r in rows}
    step = strike_step(rows)
    ks = sorted(by)
    out: List[dict] = []
    for s in specs:
        t, how = s["type"], s["strike"]
        side = "ce" if t == "CE" else "pe"
        if "strike" in how:
            k = how["strike"]
        elif "atm" in how:
            k = atm
        elif "from_atm" in how:
            k = atm + how["from_atm"] * step if atm is not None else None
        elif "from_leg" in how:
            i, n = how["from_leg"]
            k = out[i]["strike"] + n * step if i < len(out) else None
        elif "delta" in how:
            near = [r for r in rows if atm is not None and abs(r["strike"] - atm) <= 6 * step and (r.get(side) or {}).get("delta")]
            if not near:
                return [], f"no {t} with a delta near the money"
            k = min(near, key=lambda r: (abs(abs(r[side]["delta"]) - how["delta"]), abs(r["strike"] - atm)))["strike"]
        else:
            return [], f"unknown strike rule {how}"
        if k is None or k not in by:
            return [], f"no {t} at strike {k}"
        leg = by[k].get(side) or {}
        if not leg.get("key"):
            return [], f"the {t} {k:g} has no instrument key"
        out.append({"type": t, "side": s["side"], "strike": float(k), "key": leg["key"], "delta": leg.get("delta"), "iv": leg.get("iv"),
                    "chain_bid": leg.get("bid"), "chain_ask": leg.get("ask"), "chain_ltp": leg.get("ltp")})
    _ = ks
    return out, ""


def symbol_of(leg: dict, expiry: str) -> str:
    d = date.fromisoformat(expiry)
    return f"NIFTY {d.strftime('%d %b %y').upper()} {leg['strike']:g} {leg['type']}"


# --- books ---------------------------------------------------------------------------------------------------------


SKIP_STATUS = (  # an entry not made, by the reason enter() gives (the research's evaluation status; data only)
    ("insufficient capital", "INSUFFICIENT_MARGIN"), ("hold less than", "LOW_LIQUIDITY"), ("(stale)", "STALE_DATA"),
    ("no quote", "MISSING_DATA"), ("could not be read", "MISSING_DATA"), ("lot size is unknown", "MISSING_DATA"),
    ("not a NIFTY expiry day", "CONTRACT_UNAVAILABLE"), ("no expiry matches", "CONTRACT_UNAVAILABLE"), ("no contract", "CONTRACT_UNAVAILABLE"),
    ("would not take in a credit", "RULE_NOT_MET"), ("no entry at or after", "OUTSIDE_ENTRY_WINDOW"),
)


def skip_status(why: str) -> str:
    w = why or ""
    for text, status in SKIP_STATUS:
        if text in w:
            return status
    return "ENTRY_REFUSED"


# Each strategy's own last entry minute (Phase 3.2): a strategy decides on a look inside its own window (its decide() in
# opt_strats.py), and its entry then waits (the chain, the quotes, Upstox's margin calculator, each leg's own read)
# before it is filled; the fill is refused once that window has passed meanwhile. The minute is the strategy's own, read
# from it (never changed here): the straddles' entry_min + 5 and the iron condor's / iron fly's ENTRY + 5 (after it
# "the entry time was missed"), the EMA + VWAP scalp's LAST, the experimental rules' and the debit spreads' `last`
# (window(c, start, last), its last minute included). Three strategies keep their window as numbers inside decide():
LITERAL_LAST_ENTRY = {
    "opt-pdh-pdl": 14 * 60 + 30,  # PdhPdl.decide: window(c, m(9, 16), m(14, 30)); its rules: "Entries": "09:16-14:30; ..."
    "opt-swing-structure": 14 * 60 + 30,  # SwingStructure.decide: window(c, m(9, 45), m(14, 30)); its rules: "Entry": "09:45-14:30, ..."
    "opt-orb-30": 13 * 60 + 30,  # Orb30.decide: no signal once c.minute > m(13, 30); its rules: "Entry": "... until 13:30; ..."
}
WINDOW_ATTRS = (("entry_min", 5), ("ENTRY", 5), ("LAST", 0), ("last", 0))  # (the strategy's own attribute, minutes after it)


def last_entry_min(s) -> Optional[int]:
    """The strategy's own last entry minute (an entry in that minute is inside its window), or None for a strategy that
    has none (a test's harness): then the trial's own window alone applies (no entry at or after min(its exit, FLAT_MIN))."""
    sid = getattr(s, "sid", None)
    if sid in LITERAL_LAST_ENTRY:
        return LITERAL_LAST_ENTRY[sid]
    for attr, after in WINDOW_ATTRS:
        v = getattr(s, attr, None)
        if isinstance(v, int) and not isinstance(v, bool):
            return v + after
    return None


def no_signal_status(before: dict, st: dict) -> Tuple[str, str]:
    """No signal at this look, and what the strategy's own state says (a day skipped by its filter, done for the day);
    the strategies give no per-condition result, so none is made up."""
    if st.get("skipped") and st.get("skipped") != before.get("skipped"):
        return "DAY_FILTERED", str(st["skipped"])[:200]
    if st.get("done"):
        return "DONE_FOR_DAY", str(st.get("skipped") or "the strategy is done for the day")[:200]
    return "NO_SIGNAL", "no entry condition met at this look (the strategy reports no per-condition result)"


def state_digest(st: dict) -> dict:
    """The strategy's own state (its levels and flags), small and JSON-safe, for the record."""
    out: Dict[str, Any] = {}
    for k, v in st.items():
        if k.startswith("_") or k in ("last_skip",):
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v if not isinstance(v, str) else v[:120]
        elif isinstance(v, dict):
            out[k] = {kk: vv for kk, vv in list(v.items())[:8] if isinstance(vv, (int, float, str, bool)) or vv is None}
    return out


def new_book(sid: str, name: str, now: float, rules_version: int) -> dict:
    # uid: this book's own short id (a label only), so a book reset on the same day never reuses an earlier book's trade ids
    return {"sid": sid, "name": name, "version": VERSION, "rules_version": rules_version, "started_at": now, "started_day": day_of(now),
            "capital": CAPITAL, "realized": 0.0, "charges": 0.0, "slippage": 0.0, "position": None, "trades": [], "state": {},
            "events": [], "marks": {}, "uid": uuid.uuid4().hex[:6]}


def trade_id(sid: str, b: dict, day: str, n: int) -> str:
    """A trade's id: the strategy, the day, its number that day in this book, and the book's uid. A book made before
    the uid existed keeps its old ids (sid:day:n) unchanged."""
    return f"{sid}:{day}:{n}" + (f":{b['uid']}" if b.get("uid") else "")


def event(book: dict, now: float, kind: str, text: str) -> None:
    book["events"] = (book.get("events") or [])[-(KEEP_EVENTS - 1):] + [{"at": now, "kind": kind, "text": text}]


def leg_value(leg: dict, q: Optional[Quote]) -> Optional[float]:
    """What the open leg would get to close now (its lot, on the order book), or None."""
    px, _ = exit_price(q, leg["side"], leg["qty"])
    return px


def open_pnl(pos: dict, quotes: Dict[str, Quote]) -> Tuple[Optional[float], Dict[str, float], bool]:
    """The position's P&L now, its charges so far taken off: closed legs at their exits, open ones at what closing
    would get now (else their last such mark). None when an open leg was never priced; live: every open leg priced now."""
    total, marks, live = 0.0, {}, True
    for l in pos["legs"]:
        if l.get("exit") is not None:
            px = l["exit"]
        else:
            px = leg_value(l, quotes.get(l["key"]))
            if px is None:
                live = False
                px = l.get("mark")
            if px is None:
                return None, marks, False
            marks[l["key"]] = px
        sign = 1.0 if l["side"] == "buy" else -1.0
        total += sign * (px - l["entry"]) * l["qty"]
    return total - sum(l.get("charges", 0.0) for l in pos["legs"]), marks, live


def summary(book: dict, quotes: Optional[Dict[str, Quote]] = None) -> dict:
    """The book's record: every number the dashboard shows (trades are whole positions)."""
    tr = book.get("trades") or []
    nets = [t["net"] for t in tr]
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x <= 0]
    eq, peak, dd = CAPITAL, CAPITAL, 0.0
    for x in nets:
        eq += x
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    unreal = None
    pos = book.get("position")
    if pos is not None:
        unreal = open_pnl(pos, quotes or {})[0]
        if unreal is None:
            unreal = pos.get("last_pnl")
    holds = [t["held_min"] for t in tr if t.get("held_min") is not None]
    by_day: Dict[str, dict] = {}
    for t in tr:
        d = by_day.setdefault(t["day"], {"day": t["day"], "trades": 0, "wins": 0, "net": 0.0, "charges": 0.0})
        d["trades"] += 1
        d["wins"] += 1 if t["net"] > 0 else 0
        d["net"] = round(d["net"] + t["net"], 2)
        d["charges"] = round(d["charges"] + t["charges"], 2)
    cum, daily = 0.0, []
    for d in sorted(by_day):
        cum += by_day[d]["net"]
        daily.append({**by_day[d], "cumulative": round(cum, 2)})
    gross_w, gross_l = sum(wins), -sum(losses)
    realized = round(sum(nets), 2)
    return {
        "sid": book["sid"], "name": book.get("name"), "started_day": book.get("started_day"), "version": book.get("version"),
        "rules_version": book.get("rules_version"), "capital": CAPITAL, "trades": len(tr), "wins": len(wins), "losses": len(losses),
        "win_rate": round(100 * len(wins) / len(tr), 1) if tr else None,
        "profit_factor": round(gross_w / gross_l, 2) if gross_l > 0 else None, "no_losses": bool(wins) and gross_l == 0,
        "gross": round(sum(t["gross"] for t in tr), 2), "charges": round(sum(t["charges"] for t in tr), 2),
        "brokerage": round(sum(t.get("brokerage", 0.0) for t in tr), 2), "statutory": round(sum(t["charges"] - t.get("brokerage", 0.0) for t in tr), 2),
        "realized": realized,
        "unrealized": None if unreal is None else round(unreal, 2), "net": round(realized + (unreal or 0.0), 2),
        "value": round(CAPITAL + realized + (unreal or 0.0), 2), "max_drawdown": round(dd, 2),
        "max_drawdown_pct": round(100 * dd / CAPITAL, 2), "avg_hold_min": round(sum(holds) / len(holds), 1) if holds else None,
        "last_exit_reason": tr[-1]["exit_reason"] if tr else None, "daily": daily, "open": pos is not None,
        "incomplete_entries": sum(1 for t in tr if t.get("incomplete")),
    }


def position_out(pos: Optional[dict], quotes: Optional[Dict[str, Quote]] = None) -> Optional[dict]:
    if pos is None:
        return None
    pnl, marks, _ = open_pnl(pos, quotes or {})
    legs = []
    for l in pos["legs"]:
        q = (quotes or {}).get(l["key"])
        legs.append({k: l.get(k) for k in ("symbol", "type", "side", "strike", "qty", "entry", "entry_bid", "entry_ask", "entry_at", "exit", "exit_reason",
                                            "exit_at", "charges", "brokerage", "delta", "stop", "closing", "mark_at")}
                    | {"now": marks.get(l["key"], l.get("mark")), "ltp": q.ltp if q else l.get("ltp")})
    return {k: pos.get(k) for k in ("id", "opened_at", "day", "why", "expiry", "lot_size", "lots", "under_entry", "under_stop", "under_target",
                                     "plan", "margin", "margin_how", "margin_basis", "upstox_margin", "exit_min", "max_hold_min", "target_rs",
                                     "stop_rs", "seen_at", "incomplete", "manual_exit")} | {
        "legs": legs, "pnl": None if pnl is None else round(pnl, 2), "exit_time": hhmm(pos.get("exit_min") or EXIT_MIN)}


# --- the trial ---------------------------------------------------------------------------------------------------------




class OptionsTrial:
    """Runs every switched-on book in market hours: its strategy's entries (POLL_S seconds apart), its exits, its marks.
    The open positions' exits are checked first at each look and again every MONITOR_S beside the entries, however
    long an entry waits (_entries, _monitor). One server instance at a time (LEASE_KEY): while a deploy overlaps two,
    the newer waits for the older to stop; the lease is renewed while a look runs, and the books are written only
    while this instance still holds it (save, fenced). The order of an execution (Phase 3.2): the paper fill, the
    fenced write of its book (the exits' books before any entry waits), and only then its records to trade
    intelligence (_hold, _publish); a write refused drops them (_drop_held). An entry is checked again immediately
    before each leg's fill: the lease, the trial's window, the strategy's own window (last_entry_min), the data's age."""

    # where its books, switches, archived books and lease are kept (ShadowTrial keeps its own)
    BOOK_KEY, SWITCH_KEY, ARCHIVE_KEY, LEASE_KEY = BOOK_KEY, SWITCH_KEY, ARCHIVE_KEY, LEASE_KEY
    HYPOTHETICAL = False  # a paper trial (ShadowTrial: hypothetical outcomes only)

    def __init__(self, feed, cache, strategies: Optional[Dict[str, Any]] = None, events=None, intel=None) -> None:
        from . import opt_strats

        self.feed, self.cache, self.events = feed, cache, events
        self.strats = strategies if strategies is not None else opt_strats.ALL
        self.books: Dict[str, dict] = {}
        self.switch: Dict[str, dict] = {}
        self.loaded = False
        self.me = uuid.uuid4().hex
        self._task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._t_now: float = 0.0  # the current tick's `now` and its monotonic start (clock)
        self._t_mono: Optional[float] = None
        self._decided_at: Optional[float] = None
        self._fut: Optional[dict] = None
        self._last_fq: Optional[Quote] = None
        self._rows: List[list] = []
        self._rows_at = 0.0
        self._daily: List[list] = []
        self._inputs_day: Optional[str] = None
        self._lease_until = 0.0
        self.iv_hist: List[float] = []
        self.event_today: Optional[str] = None
        self.quotes: Dict[str, Quote] = {}
        self.status: dict = {"running": False, "loops": 0, "last_at": None, "last_error": None, "errors": 0, "calendar": None,
                             "future": None, "fut_age_s": None, "bars_age_s": None, "note": None, "lease": None, "margin": None}
        self._margin_off_until, self._margin_off_why = 0.0, ""
        # trade intelligence (app/tradeintel/recorder.py): the signals, trades, legs and marks, written in the background
        # by the recorder; a note never waits for the database and its failure never stops the trial
        self.intel = intel
        # an execution's records (a trade opened or closed, a signal's trade, a position unresolved, the owner's exit
        # asked) are held per book and handed to the recorder only once a write of that book went in (Phase 3.2: the
        # paper fill, the fenced book write, then the records): {sid: [(note, args)]}
        self._outbox: Dict[str, List[Tuple[str, tuple]]] = {}
        self.status["executions_not_committed"] = 0  # execution records dropped: their book's write was refused (the lease passed)
        self._last_skip: Optional[Tuple[str, bool]] = None
        self._dirty: set = set()
        self._saved_at = 0.0
        # the lease's epoch while this instance holds it (None: it does not), the epoch its books in memory were read
        # under, and whether they come from a lease it held (then nothing is written once it lost it, until they are read again)
        self._epoch: Optional[int] = None
        self._books_epoch: Optional[int] = None
        self._ran_books = False
        self._epoch_seq = 0  # the epochs of a cache without them (not MongoDB): this instance's own count
        self._scan_epoch: Optional[int] = None  # the epoch of the look under way (enter() checks it after its waits)
        self._ctx: Optional[Ctx] = None  # the latest look of the look under way (the entries use it)
        self._exits_mono: Optional[float] = None  # when the open positions' exits were last checked (monotonic), this look
        self._book_locks: Dict[str, asyncio.Lock] = {}  # one a book: the exits monitor and the entries never step a book at once
        self._locks_loop: Any = None

    # persistence
    async def load(self) -> None:
        if self.loaded:
            return
        self._drop_held("the books were read again before these executions were written")
        self.switch = await self.cache.get(self.SWITCH_KEY) or {}
        self.books = {}
        for sid in self.strats:
            b = await self.cache.get(self.BOOK_KEY + sid)
            if b:
                self.books[sid] = b
        self.loaded = True
        self._ran_books = False  # read as they are stored now

    async def save(self, force: bool = False, epoch: Optional[int] = None, only: Optional[set] = None) -> bool:
        """Writes the books changed (only: of these books), and every minute (or forced) the open positions' marks.
        Fenced: while this instance holds the lease, a book is written only as long as it still does (a conditional
        write against the lease's owner and epoch; store.Cache.put_fenced on MongoDB). A look passes its own lease's
        epoch: once the lease passed to another instance, nothing more of it is written. An instance that never held
        the lease (one that only reads and switches the books, or before its first look) writes as before. False: not
        written (the lease is not this instance's any more). The executions held for a book (_hold) go to the recorder
        once a write of that book went in; a write refused drops them (_drop_held)."""
        if epoch is None:
            epoch = self._epoch
            if epoch is None and self._ran_books:
                self._drop_held(LEASE_LOST)
                return False  # its books are of a lease it lost: they are read again before anything is written
        elif epoch != self._epoch:
            self._drop_held(LEASE_LOST)
            return False
        now = time.time()
        sids = [sid for sid in list(self._dirty) if only is None or sid in only]
        for sid in sids:
            if sid in self.books and not await self._put_book(sid, epoch):
                return False
        self._dirty.difference_update(sids)
        self._dirty.update(sid for sid in sids if self._outbox.get(sid))  # an execution made while its book was written: written next
        if only is None and (force or now - self._saved_at > 60):
            for sid, b in list(self.books.items()):
                if b.get("position") is not None and not await self._put_book(sid, epoch):  # its marks
                    return False
            self._saved_at = now
        return True

    def _fenced_cache(self) -> bool:
        return all(hasattr(self.cache, m) for m in ("take_lease_fenced", "put_fenced", "raise_fence"))

    async def _put_book(self, sid: str, epoch: Optional[int]) -> bool:
        key, b = self.BOOK_KEY + sid, self.books[sid]
        held = list(self._outbox.get(sid) or ())  # the book's executions so far: this write carries them (taken before it waits)
        if epoch is None:
            await self.cache.put(key, b)
            self._publish(sid, held)
            return True
        if self._fenced_cache():
            ok = await self.cache.put_fenced(key, b, self.LEASE_KEY, self.me, epoch)
        else:  # a cache without conditional writes (not MongoDB): the lease is read just before
            ok = ((await self.cache.get(self.LEASE_KEY)) or {}).get("owner") == self.me
            if ok:
                await self.cache.put(key, b)
        if not ok:
            self._lose(LEASE_LOST)
        else:
            self._publish(sid, held)
        return ok

    def is_on(self, sid: str) -> bool:
        return bool((self.switch.get(sid) or {}).get("on"))

    async def set_on(self, sid: str, on: bool, now: Optional[float] = None) -> dict:
        """The owner's switch: on starts its book (a book of other rules or another engine is archived first, kept); off
        stops new entries (an open position still leaves on its own rules)."""
        now = now or time.time()
        await self._owner_books()
        async with self._lock:
            s = self.strats[sid]
            self.switch = await self.cache.get(self.SWITCH_KEY) or self.switch
            self.switch[sid] = {"on": bool(on), "at": now}
            await self.cache.put(self.SWITCH_KEY, self.switch)
            b = self.books.get(sid)
            if on and (b is None or self.stale(b, s)):
                if b is not None:
                    if b.get("position") is not None:
                        return {"id": sid, "on": True, "why": "its book holds a position of the earlier rules: a new book starts once it is closed"}
                    await self.archive(b, self.stale(b, s) or "")
                self.books[sid] = new_book(sid, s.name, now, s.version)
                self._dirty.add(sid)
            await self.save()
            return {"id": sid, "on": bool(on)}

    def stale(self, book: dict, s) -> Optional[str]:
        if book.get("version") != VERSION:
            return "the trial's engine changed"
        if book.get("rules_version") != s.version:
            return f"the strategy's rules changed (version {book.get('rules_version')} -> {s.version})"
        return None

    async def archive(self, book: dict, why: str) -> str:
        now = time.time()
        key = f"{self.ARCHIVE_KEY}{book['sid']}:{int(now * 1000)}"
        await self.cache.put(key, {**book, "archived_at": now, "archived_why": why})
        return key

    async def request_exit(self, sid: str, now: Optional[float] = None) -> dict:
        """The owner's manual exit (paper only: no order is ever sent). Every open leg closes at the next look, at its
        order book's executable price, like any exit: a leg with no bid / offer waits (no price is made up). The trade
        is marked manual, so it is never read as the strategy's own exit. The strategy stays switched on."""
        now = now or time.time()
        await self._owner_books()
        async with self._lock:
            b = self.books.get(sid)
            pos = (b or {}).get("position")
            if pos is None:
                raise ValueError("it holds no open position")
            if not pos.get("manual_exit"):
                pos["manual_exit"] = now
                event(b, now, "exit", "manual exit asked by the owner: every open leg closes at the next look, at its bid / offer")
                self._hold(sid, "note_event", sid, pos["id"], pos.get("day"), "manual_exit_asked", "the owner asked for a manual exit", now)
                self._dirty.add(sid)
                await self.save()
            return {"id": sid, "position": pos["id"], "asked_at": pos["manual_exit"]}

    async def reset(self, sid: str) -> Optional[str]:
        """A new book from CAPITAL; the old one is archived (kept). Refused while it holds a position."""
        await self._owner_books()
        async with self._lock:
            b = self.books.get(sid)
            if b is not None and b.get("position") is not None:
                raise ValueError("its book holds a position: reset it once the position is closed")
            key = await self.archive(b, "reset by the owner") if b is not None else None
            self.books[sid] = new_book(sid, self.strats[sid].name, time.time(), self.strats[sid].version)
            self._dirty.add(sid)
            await self.save()
            return key

    async def archived(self, sid: str) -> List[dict]:
        rows = await self.cache.prefix(f"{self.ARCHIVE_KEY}{sid}:")
        return [{"key": k, "archived_at": b.get("archived_at"), "why": b.get("archived_why"), **summary(b)}
                for k, b in sorted(rows.items(), key=lambda kv: -(kv[1].get("archived_at") or 0))]

    # the loop
    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())
            self.status["running"] = True

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        self.status["running"] = False
        if self.loaded and self._epoch is not None:  # fenced: nothing is written if the lease passed to another instance
            await self.save(force=True)  # its executions held so far go to the recorder once written
        self._drop_held("stopped before their books were written")
        try:
            if hasattr(self.cache, "release_lease"):
                await self.cache.release_lease(self.LEASE_KEY, self.me)
            else:
                lease = await self.cache.get(self.LEASE_KEY) or {}
                if lease.get("owner") == self.me:
                    await self.cache.put(self.LEASE_KEY, {"owner": None, "until": 0, "at": time.time()})
            self._lease_until = 0.0
        except Exception:  # noqa: BLE001 - shutting down
            pass
        self._epoch = None

    async def _loop(self) -> None:
        await self.load()
        while True:
            wait = POLL_S
            try:
                wait = await self.tick(time.time())
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the trial never stops on one failure
                self.status["errors"] += 1
                self.status["last_error"] = f"{type(exc).__name__}: {exc}"[:300]
                logger.warning("options trial: %s", exc)
            await asyncio.sleep(self.next_wait(wait))

    def next_wait(self, wait: float) -> float:
        """While a position is open, the next look comes at most MONITOR_S after its exits were last checked: a look
        whose entries took long never stretches the time between two checks of the exits."""
        if self._exits_mono is None or not any(b.get("position") for b in self.books.values()):
            return wait
        return min(wait, max(0.0, MONITOR_S - (time.monotonic() - self._exits_mono)))

    async def session(self, now: float) -> Tuple[Optional[Tuple[int, int]], bool]:
        """Today's NSE session in minutes (None: closed) and whether the exchange's calendar (Upstox) confirmed it. Read
        once a day; a calendar that could not be read is read again every 5 minutes, and no entry is made until it is."""
        d = ist(now).date()
        cal = self.status.get("calendar") or {}
        if cal.get("day") != d.isoformat() or (not cal.get("confirmed") and now - (cal.get("read_at") or 0) >= 300):
            span, confirmed = await self.feed.timings(d)
            if span:
                a, b = (ist(x.timestamp()) for x in span)
                cal = {"day": d.isoformat(), "open": True, "from": a.hour * 60 + a.minute, "to": b.hour * 60 + b.minute, "confirmed": confirmed}
            else:
                cal = {"day": d.isoformat(), "open": False, "confirmed": confirmed}
            cal["read_at"] = now
            cal["text"] = (f"NSE open {hhmm(cal['from'])}-{hhmm(cal['to'])} IST" if cal["open"] else "NSE closed") + (
                " (Upstox's market calendar)" if confirmed else " (the calendar could not be read: regular hours assumed, no entries until it is)")
            self.status["calendar"] = cal
        return ((cal["from"], cal["to"]) if cal.get("open") else None), bool(cal.get("confirmed"))

    async def lease(self, now: float) -> bool:
        """This instance runs the books (True), or another one does (its lease is still running). The lease is taken in
        one atomic step on MongoDB (store.Cache.take_lease_fenced), so two instances can never both hold it, and its
        epoch goes up each time it passes to another instance. A lease newly taken reads the books again: the other
        instance may have traded since this one loaded them. On MongoDB every book is fenced at the new epoch first, so
        a write of the earlier holder either lands before and is read, or is refused (store.Cache.put_fenced). While a
        look runs, the lease is renewed in the background (_heartbeat)."""
        if self._epoch is not None and now < self._lease_until - LEASE_S / 2:
            return True
        until = now + LEASE_S
        if self._fenced_cache():
            ep = await self.cache.take_lease_fenced(self.LEASE_KEY, self.me, now, until)
            if ep is None:
                self._lose(LEASE_BUSY)
                return False
            fresh = ep != self._books_epoch  # another instance held it meanwhile (or none had it): its books are read again
            if fresh:
                await self.cache.raise_fence([self.BOOK_KEY + sid for sid in self.strats], ep)
        elif hasattr(self.cache, "take_lease"):
            prev = await self.cache.get(self.LEASE_KEY) or {}
            if not await self.cache.take_lease(self.LEASE_KEY, self.me, now, until):
                self._lose(LEASE_BUSY)
                return False
            fresh = prev.get("owner") != self.me or self._epoch is None
            ep = self._next_epoch() if fresh else self._epoch
        else:  # a cache without atomic updates (not MongoDB): read, then write
            l = await self.cache.get(self.LEASE_KEY) or {}
            if l.get("owner") not in (None, self.me) and (l.get("until") or 0) > now:
                self._lose(LEASE_BUSY)
                return False
            fresh = l.get("owner") != self.me or self._epoch is None
            ep = self._next_epoch() if fresh else self._epoch
            await self.cache.put(self.LEASE_KEY, {"owner": self.me, "until": until, "at": now})
        if fresh:
            self.loaded = False
            await self.load()
            self._books_epoch = ep
        self._epoch, self._lease_until, self._ran_books = ep, until, True
        self.status["lease"] = "this instance"
        return True

    def _next_epoch(self) -> int:
        self._epoch_seq += 1
        return self._epoch_seq

    def _lose(self, why: str) -> None:
        """This instance does not hold the lease (any more): no entry, exit or write of it from now on; books it ran
        are read again before they are shown, used or written."""
        if self._epoch is not None:
            self.loaded = False
            self.status["lease_lost_at"] = time.time()
            logger.warning("options trial: this instance lost the lease (%s): no more entries or writes", why)
            self._drop_held(why)  # its executions not written by now never will be: never handed to the recorder
        self._epoch = None
        self._lease_until = 0.0
        self.status["lease"] = why

    def _holds(self, epoch: Optional[int]) -> bool:
        """This instance still holds the lease of this epoch, as far as it knows (its renewals; _confirm_lease asks)."""
        return epoch is not None and epoch == self._epoch and self.clock() < self._lease_until

    async def _renew(self, epoch: int) -> None:
        """Renews this instance's lease of this epoch; a lease that passed to another instance is lost (_lose)."""
        now = self.clock()
        until = now + LEASE_S
        if self._fenced_cache():
            ok = await self.cache.take_lease_fenced(self.LEASE_KEY, self.me, now, until) == epoch
        else:
            ok = ((await self.cache.get(self.LEASE_KEY)) or {}).get("owner") == self.me
            if ok and hasattr(self.cache, "take_lease"):
                ok = await self.cache.take_lease(self.LEASE_KEY, self.me, now, until)
            elif ok:
                await self.cache.put(self.LEASE_KEY, {"owner": self.me, "until": until, "at": now})
        if self._epoch != epoch:
            return
        if ok:
            self._lease_until = until
        else:
            self._lose(LEASE_LOST)

    async def _heartbeat(self, epoch: int) -> None:
        """The lease renewed every POLL_S while a look runs: a long look (16 entries, each waiting for Upstox's margin)
        never outlives it, and a lease another instance took is seen within POLL_S."""
        while self._epoch == epoch:
            await asyncio.sleep(POLL_S)
            if self._epoch != epoch:
                return
            try:
                await self._renew(epoch)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - tried again; once the lease runs out, no entry or write is made
                self.status["last_error"] = f"lease heartbeat: {exc}"[:300]

    async def _confirm_lease(self, on_error: bool = False) -> bool:
        """Before an entry's fills (and each leg's): the look's lease is still this instance's, on the cache itself (a
        look outside tick(), a test's direct call, has none to check). on_error: the answer when the lease cannot be
        read (before any leg is filled: not confirmed, no entry; between two legs a read that failed is not a lease
        known lost: the books' write is fenced anyway)."""
        epoch = self._scan_epoch
        if epoch is None:
            return True
        if not self._holds(epoch):
            return False
        try:
            l = await self.cache.get(self.LEASE_KEY) or {}
        except Exception as exc:  # noqa: BLE001 - not confirmed: no entry at this look (tried again at the next)
            self.status["last_error"] = f"lease: {exc}"[:300]
            return on_error
        if l.get("owner") != self.me:
            self._lose(LEASE_LOST)
            return False
        return True

    async def _owner_books(self) -> None:
        """Before an owner's action (switch, reset, manual exit): an instance whose lease passed to another one reads
        the books again first, and the action is written as on any instance that does not run the books."""
        if self._epoch is not None:
            try:
                l = await self.cache.get(self.LEASE_KEY) or {}
            except Exception:  # noqa: BLE001 - its write is fenced anyway
                l = {"owner": self.me}
            if l.get("owner") != self.me:
                self._lose(LEASE_LOST)
        if self._epoch is None and self._ran_books:
            self.loaded = False  # books of a lease this instance no longer holds (lost, or let go at stop()): read again
        await self.load()

    def inputs(self) -> dict:
        """What a strategy's own data needs are checked against (Strategy.blocked)."""
        return {"iv_days": len(self.iv_hist)}

    async def daily_inputs(self, now: float) -> None:
        """Once a day: the at-the-money IV history (the ORB's IV rank) and whether today is an event day (Budget, RBI)."""
        d = day_of(now)
        if self._inputs_day == d:
            return
        try:
            iv = await self.cache.get(IV_KEY) or {}
            self.iv_hist = [float(v) for k, v in sorted(iv.items()) if k < d and v]
        except Exception as exc:  # noqa: BLE001
            self.status["last_error"] = f"IV history: {exc}"[:300]
        self.event_today = None
        if self.events is not None:
            try:
                day = ist(now).date()
                ev = await self.events.list(day, day, kinds=EVENT_KINDS)
                self.event_today = ", ".join(e.get("title") or e.get("kind_label") or e.get("kind") for e in ev) or None
            except Exception as exc:  # noqa: BLE001 - read again tomorrow; the ORB then trades as on a normal day
                self.status["last_error"] = f"events calendar: {exc}"[:300]
        self._inputs_day = d

    async def tick(self, now: float) -> float:
        """One look at the market (market hours only); returns how long to wait before the next."""
        self._exits_mono = None
        await self.load()
        self.switch = await self.cache.get(self.SWITCH_KEY) or self.switch  # a switch made on another instance
        live = [sid for sid in self.strats if self.is_on(sid) or (self.books.get(sid) or {}).get("position")]
        if not live:
            self.status["note"] = "no strategy of the options trial is switched on"
            return 30.0
        span, confirmed = await self.session(now)
        m = minute_of(now)
        if span is None:
            self.status["note"] = f"NSE is closed on {day_of(now)} (the exchange's calendar)"
            return 300.0
        if not (span[0] <= m < span[1]):
            if m >= span[1]:
                await self.unresolved_after_close(now, span)
            self.status["note"] = f"outside market hours ({hhmm(span[0])}-{hhmm(span[1])} IST)"
            return 30.0
        if not await self.lease(now):
            self.status["note"] = self.status["lease"]
            return 10.0
        epoch = self._epoch
        heartbeat = asyncio.create_task(self._heartbeat(epoch))  # the lease renewed while this look runs
        try:
            return await self._scan(now, live, confirmed, epoch)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _scan(self, now: float, live: List[str], confirmed: bool, epoch: Optional[int]) -> float:
        """The look of every book, while this instance holds the lease of `epoch`."""
        for sid in live:
            if sid not in self.books:  # switched on on another instance
                b = await self.cache.get(self.BOOK_KEY + sid)
                if b:
                    self.books[sid] = b
        await self.daily_inputs(now)
        t_look = time.monotonic()
        self._t_now, self._t_mono = now, t_look
        async with self._lock:
            self._scan_epoch = epoch
            try:
                ctx = await self.look(now, live)
                if ctx is None:
                    for sid in live:
                        if not (self.books.get(sid) or {}).get("position"):
                            self._eval(sid, None, now, "MISSING_DATA", self.status.get("note") or "no market data for this look")
                    return POLL_S
                ctx.calendar_ok = confirmed
                self._ctx = ctx
                # 1. exits first: every open position (its stops, target, trail, time exit, square-off) before any entry
                holding = [sid for sid in live if (self.books.get(sid) or {}).get("position")]
                for sid in holding:
                    await self._step_book(sid, ctx)
                self._exits_mono = t_look
                # ... and the books they changed written at once (fenced), before any entry waits: a crash or a lease
                # lost during the entries never leaves an exit made in memory only (and its records go to the recorder
                # only now that it is written)
                if any(sid in self._dirty for sid in holding):
                    try:
                        saved = await self.save(epoch=epoch, only=set(holding))
                    except Exception as exc:  # noqa: BLE001 - written again at the end of the look
                        saved = True
                        self.status["last_error"] = f"save after the exits: {exc}"[:300]
                    if not saved:  # refused: the lease passed to another instance
                        self.status["note"] = self.status.get("lease")
                        return POLL_S
                # 2. then the entries, while the open positions are looked at again beside them every MONITOR_S (_monitor):
                #    an entry's chain, quote and margin reads (Upstox's margin answer alone can take MARGIN_TIMEOUT_S)
                #    never delay an exit
                await self._entries(live, holding, confirmed, epoch)
                ctx = self._ctx
                if self._epoch != epoch:  # the lease passed to another instance during the look: nothing more of it
                    self._drop_held(LEASE_LOST)
                    self.status["note"] = self.status.get("lease")
                    return POLL_S
                if not await self.save(epoch=epoch):  # refused: the lease passed to another instance meanwhile
                    self.status["note"] = self.status.get("lease")
                    return POLL_S
                # the open positions' marks once their books are written: a trade's marks never reach the recorder
                # before the trade itself (its note_trade_open is handed over with its book's write)
                for sid in live:
                    pos = (self.books.get(sid) or {}).get("position")
                    if pos is not None:
                        self._note("note_mark", sid, pos, open_pnl(pos, self.quotes)[0], self.quotes, ctx.ltp, now)
            finally:
                self._scan_epoch = None
        took = round(time.monotonic() - t_look, 2)  # measured only (status): how long a look of every book took
        self.status["look_s"] = took
        self.status["look_s_max_today"] = max(took, self.status.get("look_s_max_today") or 0.0) if self.status.get("look_day") == ctx.day else took
        self.status["look_day"] = ctx.day
        self.status.update({"loops": self.status["loops"] + 1, "last_at": now, "note": None})
        return POLL_S

    # --- trade intelligence ---------------------------------------------------------------------------------------------

    def _note(self, name: str, *args) -> Any:
        """Hands a record to the recorder (app/tradeintel/recorder.py): it is queued in memory and written in the
        background, so the trial never waits for it, and a failure there never stops a book."""
        if self.intel is None:
            return None
        try:
            return getattr(self.intel, name)(*args)
        except Exception as exc:  # noqa: BLE001
            self.status["intel"] = f"{name}: {type(exc).__name__}: {exc}"[:240]
            return None

    def _hold(self, sid: str, name: str, *args) -> None:
        """An execution's record (note_trade_open, note_trade_close, note_unresolved, note_signal_result naming a
        trade, note_event of the owner's exit): held for its book, handed to the recorder (_note) only once a write of
        that book went in (_put_book), so trade intelligence never shows an execution the paper book does not. Its
        arguments are copied now (the position and the quotes as they are at the execution: the recorder would have
        read them now)."""
        if self.intel is None:
            return
        try:
            self._outbox.setdefault(sid, []).append((name, tuple(copy.deepcopy(a) if isinstance(a, (dict, list)) else a for a in args)))
        except Exception as exc:  # noqa: BLE001 - recording never stops a book
            self.status["intel"] = f"{name}: {type(exc).__name__}: {exc}"[:240]
        if self._ran_books and self._epoch is None:  # made after this instance lost the lease: its book is never written
            self._drop_held(LEASE_LOST)

    def _publish(self, sid: str, held: List[Tuple[str, tuple]]) -> None:
        """The book's write went in: its executions held before that write go to the recorder, in their order (those
        dropped meanwhile stay dropped: a later write's records are rebuilt from the books)."""
        if not held:
            return
        box = self._outbox.get(sid) or []
        ids = {id(x) for x in box}
        sent = [x for x in held if id(x) in ids]
        if sent:
            gone = {id(x) for x in sent}
            rest = [x for x in box if id(x) not in gone]
            if rest:
                self._outbox[sid] = rest
            else:
                self._outbox.pop(sid, None)
        for name, args in sent:
            self._note(name, *args)

    def _drop_held(self, why: str) -> None:
        """Executions whose books were not written (the write refused: another instance holds the lease now; the books
        read again; stopped): never handed to the recorder, so never counted as trades. The books' next holder reads
        them as stored, and the recorder's reconciliation follows the books. Counted (status), and a warning logged."""
        if not self._outbox:
            return
        n = sum(len(v) for v in self._outbox.values())
        books = sorted(self._outbox)
        names = [f"{sid}: {name}" for sid in books for name, _ in self._outbox[sid]]
        self._outbox = {}
        self.status["executions_not_committed"] = int(self.status.get("executions_not_committed") or 0) + n
        self.status["executions_not_committed_last"] = {"at": time.time(), "why": str(why)[:200], "records": names[:20]}
        logger.warning("options trial: %d execution record(s) of %s not handed to trade intelligence: their books were not written (%s)",
                       n, ", ".join(books), why)

    def clock(self) -> float:
        """The time on this look's clock: the tick's `now` plus the time since it began (a test drives `now`)."""
        if self._t_mono is None:
            return time.time()
        return self._t_now + (time.monotonic() - self._t_mono)

    async def _step_one(self, sid: str, ctx: Ctx) -> None:
        b = self.books.get(sid)
        if b is None:
            return
        try:
            await self.step(sid, b, ctx)
        except Exception as exc:  # noqa: BLE001 - one book's failure leaves the others
            event(b, ctx.now, "error", f"{type(exc).__name__}: {exc}"[:200])
            self._dirty.add(sid)
            logger.warning("options trial %s: %s", sid, exc)
            self._eval(sid, ctx, ctx.now, "SYSTEM_ERROR", f"{type(exc).__name__}: {exc}"[:200])

    def _book_lock(self, sid: str) -> asyncio.Lock:
        """The book's own lock (one set per event loop: an asyncio lock belongs to the loop it first waited on)."""
        loop = asyncio.get_running_loop()
        if self._locks_loop is not loop:
            self._book_locks, self._locks_loop = {}, loop
        return self._book_locks.setdefault(sid, asyncio.Lock())

    async def _step_book(self, sid: str, ctx: Ctx) -> None:
        async with self._book_lock(sid):
            await self._step_one(sid, ctx)

    async def _entries(self, live: List[str], holding: List[str], confirmed: bool, epoch: Optional[int]) -> None:
        """The entries of the books without a position, one by one, each on the latest look; beside them the open
        positions' exits are checked every MONITOR_S (_monitor_loop), however long an entry waits."""
        todo = [sid for sid in live if sid not in holding]  # a book is looked at once a look: one that held a position does not enter in it
        if not todo:
            return
        stop = asyncio.Event()
        monitor = asyncio.create_task(self._monitor_loop(live, confirmed, epoch, stop))
        try:
            for sid in todo:
                if not self._holds(epoch):
                    break  # the lease is not this instance's any more: no further entry
                await self._step_book(sid, self._ctx)
        except asyncio.CancelledError:
            monitor.cancel()
            raise
        finally:
            stop.set()
            await asyncio.gather(monitor, return_exceptions=True)

    async def _monitor_loop(self, live: List[str], confirmed: bool, epoch: Optional[int], stop: asyncio.Event) -> None:
        """Beside the entries: every MONITOR_S a fresh look and the open positions' exits (_monitor), until the
        entries are done (stop) or the lease is not this instance's any more."""
        last = self._exits_mono if self._exits_mono is not None else time.monotonic()
        while True:
            wait = MONITOR_S - (time.monotonic() - last)
            if wait > 0:
                try:
                    await asyncio.wait_for(stop.wait(), wait)
                    return
                except asyncio.TimeoutError:
                    pass
            if stop.is_set() or not self._holds(epoch):
                return
            last = time.monotonic()
            if any((self.books.get(x) or {}).get("position") for x in live):
                try:
                    await self._monitor(live, confirmed, epoch)
                except Exception as exc:  # noqa: BLE001 - never stops the monitor: the next round looks again
                    self.status["last_error"] = f"monitor: {type(exc).__name__}: {exc}"[:300]

    async def _monitor(self, live: List[str], confirmed: bool, epoch: Optional[int] = None) -> Optional[Ctx]:
        """A fresh look at the market for the open positions only (their exits), beside the entries. It steps only a
        book holding a position, under the book's lock: a book whose entry is under way belongs to the entries (its
        position is picked up at the next round). It never enters. The exits it makes are written at once (fenced)."""
        started = time.monotonic()
        now = self.clock()
        try:
            ctx = await self.look(now, live)
        except Exception as exc:  # noqa: BLE001 - the next look tries again
            self.status["last_error"] = f"monitor look: {exc}"[:300]
            return None
        if ctx is None:
            return None
        ctx.calendar_ok = confirmed
        self._ctx = ctx  # the entries after it use this fresher look
        stepped = set()
        for sid in live:
            if epoch is not None and not self._holds(epoch):
                break
            if not (self.books.get(sid) or {}).get("position"):
                continue
            lock = self._book_lock(sid)
            if lock.locked():
                continue  # an entry (or another step) of this book is under way
            async with lock:
                if (self.books.get(sid) or {}).get("position"):
                    await self._step_one(sid, ctx)
                    stepped.add(sid)
        self._exits_mono = started
        self.status["monitors"] = int(self.status.get("monitors") or 0) + 1
        # written at once: the books it stepped, and those whose entry made beside it is done (its book's lock free) and
        # whose records wait for the book's write (_hold): an entry is durable, and recorded, before later entries wait
        due = stepped | {sid for sid in self._outbox if not self._book_lock(sid).locked()}
        if epoch is not None and due & self._dirty:
            try:
                await self.save(epoch=epoch, only=due)
            except Exception as exc:  # noqa: BLE001 - written again at the end of the look
                self.status["last_error"] = f"monitor save: {exc}"[:300]
        return ctx

    async def unresolved_after_close(self, now: float, span: Tuple[int, int]) -> None:
        """A position still open after the close (its legs could not be priced to close: no bid / offer, no quote): said
        once a day as UNRESOLVED_EXIT, never closed at a made-up price; it closes at the first executable price of the
        next session (or settles at its expiry), and its trade record says so."""
        d = day_of(now)
        open_ = [sid for sid, b in self.books.items() if b.get("position") and (b["position"].get("unresolved") or {}).get("day") != d]
        if not open_ or not await self.lease(now):
            return
        async with self._lock:
            for sid in open_:
                b = self.books.get(sid) or {}
                pos = b.get("position")
                if not pos:
                    continue
                legs = [l for l in pos.get("legs") or [] if l.get("exit") is None]
                why = "; ".join(sorted({str(l.get("closing")) for l in legs if l.get("closing")})) or "no exit rule had fired"
                pos["unresolved"] = {"status": "UNRESOLVED_EXIT", "day": d, "since": now, "legs": [l.get("symbol") for l in legs], "why": why}
                event(b, now, "unresolved", f"UNRESOLVED_EXIT: still open after the close ({hhmm(span[1])}): {', '.join(l.get('symbol') or '?' for l in legs)} "
                      f"({why}); no exit price is made up: it closes at the next session's first executable price (or settles at expiry)")
                self._dirty.add(sid)
                self._hold(sid, "note_unresolved", sid, pos, now, self.book_id(sid))
            await self.save()

    def _eval(self, sid: str, ctx: Optional[Ctx], now: float, status: str, reason: str, detail: Optional[dict] = None) -> None:
        """One evaluation of a strategy at a look, for the research (Trade Intelligence): what it decided and why. Data
        only: nothing here changes what the strategy does."""
        self._note("note_evaluation", sid, self.book_id(sid), status, reason, now, detail)

    def book_id(self, sid: str) -> Optional[str]:
        b = self.books.get(sid)
        return (f"{sid}:{b.get('started_day')}" + (f":{b['uid']}" if b.get("uid") else "")) if b else None

    async def look(self, now: float, live: List[str]) -> Optional[Ctx]:
        if self._fut is None or self._fut.get("expires_ms", 0) <= now * 1000:
            old = (self._fut or {}).get("key")
            self._fut = await self.feed.future()
            if not self._fut:
                self.status["note"] = "NIFTY's futures contract could not be found"
                return None
            if self._fut.get("key") != old:  # a new front month: its own bars, never the expired contract's
                self._rows, self._rows_at, self._daily = [], 0.0, []
        fut = self._fut
        legs = [l["key"] for sid in live for l in ((self.books.get(sid) or {}).get("position") or {}).get("legs", []) if l.get("exit") is None]
        keys = [fut["key"], SPOT_KEY, VIX_KEY] + legs
        # 1-minute bars: read again at the first look of each new minute (a bar has just finished) and every 15 s
        new_minute = int(now // 60) != int(self._rows_at // 60) and now % 60 >= 2
        bars_due = not self._rows or new_minute or now - self._rows_at >= 15
        rows = self._rows  # the bars before this look's read (a futures quote missing: its last close stands in)
        if rows:
            # the quotes (the open legs' among them), the bars and the daily bars read together: the exits wait for the
            # slowest of them, not for all of them one after another
            q, _, _ = await asyncio.gather(self._read_quotes(keys, now), self._read_bars(fut, now) if bars_due else asyncio.sleep(0),
                                           self._read_daily(fut, now))
        else:
            q = await self._read_quotes(keys, now)
        self.quotes = q
        fq = q.get(fut["key"])
        if fq is not None:
            self._last_fq = fq
        else:  # no entry (the futures are not fresh); open positions are still checked on their own quotes
            fq = self._last_fq if self._last_fq is not None and self._last_fq.key == fut["key"] else None
            if fq is None and not rows:
                self.status["note"] = "no quote for NIFTY's futures"
                return None
            if fq is None:
                fq = Quote(fut["key"], float(rows[-1][4]), 0.0, 0.0, 0.0, 0.0, 0.0, None, 0.0, 0.0, [], [], 0.0)
        if not rows:  # the first bars of the contract: read after its quote (as always)
            await self._read_bars(fut, now)
            await self._read_daily(fut, now)
        vix = q.get(VIX_KEY)
        spot = q.get(SPOT_KEY)
        ctx = Ctx(now, fut, fq.ltp, fq.time, self._rows, self._daily, spot=spot.ltp if spot else None, vix=vix.ltp if vix else None,
                  vix_prev=vix.prev_close if vix else None, iv_hist=self.iv_hist, event_today=self.event_today,
                  spot_prev=spot.prev_close if spot else None)
        self.status.update({"future": fut.get("contract"), "fut_age_s": round(now - fq.time, 1) if fq.time else None,
                            "bars_age_s": None if ctx.bars_age is None else round(ctx.bars_age, 1)})
        return ctx

    async def _read_quotes(self, keys: List[str], now: float) -> Dict[str, Quote]:
        try:
            return await self.feed.quotes(keys)
        except Exception as exc:  # noqa: BLE001 - the open positions are still looked at (time exits, stops on the bars); no entry
            self.status["last_error"] = f"quotes: {exc}"[:300]
            self.status["quotes_failed_at"] = now
            return {}

    async def _read_bars(self, fut: dict, now: float) -> None:
        try:
            self._rows = await self.feed.bars(fut["key"], fut.get("contract", ""))
            self._rows_at = now
        except Exception as exc:  # noqa: BLE001 - the tick rules can still run; bar rules wait (bars_fresh)
            self.status["last_error"] = f"bars: {exc}"[:300]

    async def _read_daily(self, fut: dict, now: float) -> None:
        try:
            self._daily = await self.feed.daily(fut["key"], ist(now).date())
        except Exception as exc:  # noqa: BLE001
            self.status["last_error"] = f"daily bars: {exc}"[:300]

    async def step(self, sid: str, b: dict, ctx: Ctx) -> None:
        s = self.strats[sid]
        st = b["state"].setdefault(ctx.day, {"trades": 0})
        for d in sorted(k for k in b["state"] if k < ctx.day)[:-4]:
            b["state"].pop(d, None)  # the last few days' state is kept
        pos = b.get("position")
        if pos is not None:
            await self.manage(sid, b, s, pos, ctx)
            self._eval(sid, ctx, ctx.now, "POSITION_ALREADY_OPEN", "a position is open (its exits were checked)")
            return
        if not self.is_on(sid):
            self._eval(sid, ctx, ctx.now, "STRATEGY_OFF", "switched off")
            return
        outdated = self.stale(b, s)
        if outdated:
            self._eval(sid, ctx, ctx.now, "BOOK_OUTDATED", outdated)
            return
        blocked = s.blocked(self.inputs())
        if blocked:  # the strategy's own rule needs data that is not there yet: it never trades without it
            if st.get("blocked") != blocked:
                st["blocked"] = blocked
                event(b, ctx.now, "blocked", f"no entry: {blocked}")
                self._dirty.add(sid)
            self._eval(sid, ctx, ctx.now, "MISSING_DATA", blocked)
            return
        if st["trades"] >= s.max_trades:
            self._eval(sid, ctx, ctx.now, "MAX_TRADES_REACHED", f"{st['trades']} of {s.max_trades} trades today")
            return
        if ctx.minute >= min(s.exit_min, FLAT_MIN):
            self._eval(sid, ctx, ctx.now, "OUTSIDE_ENTRY_WINDOW", f"no entry at or after {hhmm(min(s.exit_min, FLAT_MIN))}")
            return
        if not getattr(ctx, "calendar_ok", True):
            self._eval(sid, ctx, ctx.now, "MISSING_DATA", "the exchange's calendar for today is not confirmed")
            return
        if not ctx.fresh:
            if not st.get("stale_said"):
                event(b, ctx.now, "wait", f"no entry: NIFTY futures' last trade is {ctx.now - ctx.ltp_time:.0f}s old")
                st["stale_said"] = True
                self._dirty.add(sid)
            self._eval(sid, ctx, ctx.now, "STALE_DATA", f"NIFTY futures' last trade is {ctx.now - ctx.ltp_time:.0f}s old" if ctx.ltp_time else "no futures trade time")
            return
        st.pop("stale_said", None)
        before = copy.deepcopy(st)
        sig = s.decide(ctx, st)
        decided_at = self.clock()
        if st.pop("_dirty", None):
            self._dirty.add(sid)
        if not sig:
            self._eval(sid, ctx, ctx.now, *no_signal_status(before, st), {"state": state_digest(st)})
            return
        key = self._note("note_signal", sid, s, sig, ctx.now, before, ctx.ltp)
        self._eval(sid, ctx, ctx.now, "SIGNAL_GENERATED", str(sig.get("why") or "")[:200], {"signal_key": key})
        self._last_skip = None
        self._decided_at = round(decided_at, 3)  # measured, for the records only (the rules use the look's time)
        pos = await self.enter(sid, b, s, sig, ctx, st)
        why, final = self._last_skip or ("not entered", True)
        if pos is not None:
            self._eval(sid, ctx, ctx.now, "TRADE_EXECUTED", pos["id"], {"signal_key": key})
        else:
            self._eval(sid, ctx, ctx.now, skip_status(why), why, {"signal_key": key, "final": final})
        if pos is not None:  # the signal's trade: handed over with its book's write (_hold), after its note_trade_open
            self._hold(sid, "note_signal_result", key, pos["id"], None, final, ctx.now)
        else:
            self._note("note_signal_result", key, None, why, final, ctx.now)
        if pos is None and st.pop("_retry", None):
            # not made for a passing reason (a stale quote, a thin book, a read that failed): the strategy's state goes
            # back to before this look, so the same signal is tried again on the next (its own rules bound how long)
            before["last_skip"] = st.get("last_skip")
            b["state"][ctx.day] = before

    def _check_leg(self, l: dict, lq: Optional[Quote], qty: float, now: float, expiry: str) -> Tuple[Optional[float], str]:
        """The price this leg would fill at now (its lot on the order book), or None and why not."""
        sym = symbol_of(l, expiry)
        if lq is None:
            return None, f"no quote for {sym}"
        if not lq.time or now - lq.time > STALE_S:
            return None, f"{sym}: its last trade is {now - (lq.time or 0):.0f}s old (stale)"
        px = walk(lq.asks if l["side"] == "buy" else lq.bids, qty)
        if px is None:
            return None, f"{sym}: the order book's 5 levels hold less than {qty:g} to {l['side']}"
        return px, ""

    @staticmethod
    def _margin(legs: List[dict], fut_px: float, up: Optional[dict], up_why: Optional[str]) -> Tuple[float, str, str]:
        """(what the trade blocks, how, its basis: "upstox" | "premium" | "estimated")."""
        if up:
            return up["final"], UPSTOX_HOW, "upstox"
        m, how = margin_for(legs, fut_px)
        if not any(l["side"] == "sell" for l in legs):
            return m, PREMIUM_HOW, "premium"
        return m, f"{how} ({up_why})" if up_why else how, "estimated"

    async def _upstox_margin(self, legs: List[dict], now: float) -> Tuple[Optional[dict], Optional[str]]:
        """Upstox's margin for a structure with a sold leg (its calculator, every leg together), or (None, why not);
        (None, None) for a bought option alone or a feed without the calculator."""
        ask = getattr(self.feed, "margin", None)
        if ask is None or not any(l["side"] == "sell" for l in legs):
            return None, None
        t_ask: Optional[float] = None
        if now < self._margin_off_until:
            why = self._margin_off_why
        else:
            t_ask = time.monotonic()
            try:
                data = await asyncio.wait_for(ask([{"key": l["key"], "qty": l["qty"], "side": l["side"], "price": l["entry"]} for l in legs]), MARGIN_TIMEOUT_S)
            except asyncio.TimeoutError:
                why = f"Upstox's margin calculator did not answer within {MARGIN_TIMEOUT_S:.0f} s"
            except Exception as exc:  # noqa: BLE001 - the entry goes on with the estimate, said so on the trade
                why = f"Upstox's margin calculator could not be read: {exc}"[:240]
                if getattr(exc, "status", None) in (401, 403):
                    self._margin_off_until, self._margin_off_why = now + MARGIN_OFF_S, f"Upstox's margin calculator refused this server's token: {exc}"[:240]
                    why = self._margin_off_why
            else:
                up = parse_upstox_margin(data, len(legs))
                if up:
                    self.status["margin"] = {"source": "upstox", "at": now, "why": None, "wait_s": round(time.monotonic() - t_ask, 2)}
                    return up, None
                why = "Upstox's margin answer had no final margin"
        self.status["margin"] = {"source": "estimated", "at": now, "why": why,
                                 "wait_s": round(time.monotonic() - t_ask, 2) if t_ask is not None else 0.0}
        return None, why

    async def margin_check(self, now: Optional[float] = None) -> dict:
        """Asks Upstox's margin calculator once for a sample structure: an at-the-money iron fly, wings 5 strikes out,
        one lot, the nearest expiry. Whether this server's token reads it and what it answers; nothing is placed or saved."""
        now = now or time.time()
        today = datetime.fromtimestamp(now, IST).date()
        exp = pick_expiry(await self.feed.expiries(), today, "nearest")
        if exp is None:
            return {"ok": False, "why": "no NIFTY expiry is listed"}
        chain = await self.feed.chain(exp["date"])
        specs = [{"type": "CE", "side": "sell", "strike": {"atm": 0}}, {"type": "PE", "side": "sell", "strike": {"atm": 0}},
                 {"type": "CE", "side": "buy", "strike": {"from_atm": 5}}, {"type": "PE", "side": "buy", "strike": {"from_atm": -5}}]
        legs, why = resolve_legs(specs, chain)
        lot = int(chain.get("lot_size") or exp.get("lot_size") or 0)
        if not legs or lot <= 0:
            return {"ok": False, "why": why or "the lot size is unknown"}
        for l in legs:
            l.update({"symbol": symbol_of(l, exp["date"]), "qty": lot * LOTS, "entry": float(l.get("chain_ltp") or 0.0)})
        fut = (self._last_fq.ltp if self._last_fq else None) or (chain.get("summary") or {}).get("spot")  # the futures' last trade, else the spot
        est = margin_for(legs, float(fut))[0] if fut else None
        out = {"expiry": exp["date"], "legs": [{"symbol": l["symbol"], "side": l["side"], "qty": l["qty"], "price": l["entry"]} for l in legs],
               "estimate": None if est is None else round(est, 2), "paper_only": True, "real_orders": False}
        ask = getattr(self.feed, "margin", None)
        if ask is None:
            return {**out, "ok": False, "why": "this server's market data has no margin calculator"}
        try:
            data = await asyncio.wait_for(ask([{"key": l["key"], "qty": l["qty"], "side": l["side"], "price": l["entry"]} for l in legs]), MARGIN_TIMEOUT_S * 2)
        except Exception as exc:  # noqa: BLE001 - reported as it is
            return {**out, "ok": False, "why": f"{type(exc).__name__}: {exc}"[:300], "status": getattr(exc, "status", None)}
        up = parse_upstox_margin(data, len(legs))
        if up and now >= self._margin_off_until:
            self.status["margin"] = {"source": "upstox", "at": now, "why": None}
        return {**out, "ok": up is not None, "upstox": up, "why": None if up else "Upstox's answer had no final margin",
                "answer_keys": sorted((data or {}).keys()) if isinstance(data, dict) else None}

    async def enter(self, sid: str, b: dict, s, sig: dict, ctx: Ctx, st: dict) -> Optional[dict]:
        now = ctx.now
        self._dirty.add(sid)
        rule = sig.get("expiry", "nearest")
        try:
            exps = await self.feed.expiries()
            exp = pick_expiry(exps, ctx.date, rule)
            if exp is None:
                return self._skip(b, st, now, "today is not a NIFTY expiry day (the exchange's expiry list)" if rule == "today" else f"no expiry matches the rule ({rule})")
            chain = await self.feed.chain(exp["date"])
        except Exception as exc:  # noqa: BLE001
            return self._skip(b, st, now, f"the option chain could not be read ({exc})", final=False)
        if sig.get("pick") is not None:
            specs, why = sig["pick"](chain, ctx)
            if not specs:
                return self._skip(b, st, now, why or "no contract met the rule")
        else:
            specs = sig["legs"]
        legs, why = resolve_legs(specs, chain)
        if not legs:
            return self._skip(b, st, now, why)
        lot = int(chain.get("lot_size") or exp.get("lot_size") or 0)
        if lot <= 0:
            return self._skip(b, st, now, "the lot size is unknown")
        qty = lot * LOTS
        # 1. every leg checked on one snapshot: no leg is sent unless all of them can fill now
        try:
            q = await self.feed.quotes([l["key"] for l in legs])
        except Exception as exc:  # noqa: BLE001
            return self._skip(b, st, now, f"the contracts' quotes could not be read ({exc})", final=False)
        for l in legs:
            px, why = self._check_leg(l, q.get(l["key"]), qty, self.clock(), exp["date"])  # its age on the clock now (after the chain's read)
            if px is None:
                return self._skip(b, st, now, why, final=False)
            l.update({"symbol": symbol_of(l, exp["date"]), "qty": qty, "entry": round(px, 2)})
        up, up_why = await self._upstox_margin(legs, now)
        # after the waits (the expiries and the chain, the quotes, Upstox's margin): step()'s own entry checks again on
        # the clock now, and this instance still runs the books; every leg is read again below and filled on that read
        late = self._late(s, ctx)
        if late is None and not await self._confirm_lease():
            late = (LEASE_LOST, False)
        if late is not None:
            return self._skip(b, st, now, late[0], final=late[1])
        margin, how, basis = self._margin(legs, ctx.ltp, up, up_why)
        entry_charges = sum(order_charges(l["side"], l["entry"] * qty)["total"] for l in legs)
        free = CAPITAL + sum(t["net"] for t in b.get("trades") or [])
        if margin + entry_charges > free:
            return self._skip(b, st, now, f"insufficient capital: needs about Rs {margin + entry_charges:,.0f} ({how}), the book has Rs {free:,.0f}")
        credit = -sum((1 if l["side"] == "buy" else -1) * l["entry"] * l["qty"] for l in legs)
        tg, sp = sig.get("target"), sig.get("stop")
        if ((tg and tg["of"] == "credit") or (sp and sp["of"] == "credit")) and credit <= 0:
            return self._skip(b, st, now, f"the structure would not take in a credit (Rs {credit:,.0f} at these prices)")
        # 2. sent one by one, hedges first, each filled on a fresh read of its own book; immediately before each fill,
        #    after that read: this instance still runs the books, and on the clock now the trial's window, the strategy's
        #    own window and the futures' last trade still allow the entry (_late), and the leg's quote is fresh. Failed
        #    before the first leg: no entry (the window: final; stale data or the lease: tried again); after a leg: the
        #    legs filled are closed at once (an entry not completed, below)
        filled: List[dict] = []
        failed, fail_final = None, False
        for l in sorted(legs, key=lambda x: 0 if x["side"] == "buy" else 1):
            try:
                lq = (await self.feed.quotes([l["key"]])).get(l["key"])
            except Exception as exc:  # noqa: BLE001
                lq, failed = None, f"{l['symbol']}: its quote could not be read ({exc})"
            if failed is None and not await self._confirm_lease(on_error=bool(filled)):
                failed = LEASE_LOST
            if failed is None:  # from here to the fill nothing is awaited: these checks hold at the fill
                late = self._late(s, ctx)
                if late is not None:
                    failed, fail_final = late
            if failed is None:
                px, why = self._check_leg(l, lq, qty, self.clock(), exp["date"])  # its age on the clock now
                if px is None:
                    failed = why
            if failed is not None:
                break
            ch = order_charges(l["side"], px * qty)
            mid = (lq.bid + lq.ask) / 2 if lq.bid and lq.ask else lq.ltp
            l.update({"entry": round(px, 2), "entry_mid": round(mid, 2), "ltp": lq.ltp, "charges": ch["total"], "brokerage": ch["brokerage"],
                      "entry_bid": lq.bid, "entry_ask": lq.ask, "entry_at": now, "filled_at": round(self.clock(), 3), "quote_at": lq.time})
            self.quotes[l["key"]] = lq
            filled.append(l)
        if failed is not None and not filled:
            return self._skip(b, st, now, failed, final=fail_final)
        risk = risk_of(filled, ctx.ltp)
        credit = -sum((1 if l["side"] == "buy" else -1) * l["entry"] * l["qty"] for l in filled)
        target_rs = stop_rs = None
        if failed is None:
            if basis != "upstox":  # Upstox's figure stands as asked (for the planned prices); the others at the fills
                margin, how, basis = self._margin(filled, ctx.ltp, None, up_why)
            if tg:
                base = {"max_gain": risk["max_gain"], "credit": credit, "debit": -credit}.get(tg["of"])
                target_rs = None if base is None else tg["pct"] * base
            if sp:
                base = {"max_loss": risk["max_loss"], "credit": credit, "debit": -credit}.get(sp["of"])
                stop_rs = None if base is None else sp["pct"] * base
        st["trades"] += 1
        n = st["trades"]
        pos = {"id": trade_id(sid, b, ctx.day, n), "opened_at": now, "decided_at": self._decided_at, "day": ctx.day, "why": sig.get("why", ""), "expiry": exp["date"], "lot_size": lot, "lots": LOTS,
               "legs": filled, "under_entry": ctx.ltp, "under_stop": sig.get("under_stop"), "under_target": sig.get("under_target"), "dir": sig.get("dir", 1),
               "leg_stop_pct": sig.get("leg_stop_pct"), "prem_stop_pct": sig.get("prem_stop_pct"), "trail_pct": sig.get("trail_pct"),
               "target_rs": None if target_rs is None else round(target_rs, 2), "stop_rs": None if stop_rs is None else round(stop_rs, 2),
               "max_hold_min": sig.get("max_hold_min"), "exit_min": min(s.exit_min, FLAT_MIN), "margin": round(margin, 2), "margin_how": how,
               "margin_basis": basis, "upstox_margin": up, "plan": sig.get("plan", ""), "best": 0.0, "credit": round(credit, 2), "max_loss": risk["max_loss"],
               "max_gain": risk["max_gain"], "meta": sig.get("meta") or {}, "seen_at": now, "planned_legs": len(legs)}
        for l in filled:
            if pos["leg_stop_pct"] and l["side"] == "sell":
                l["stop"] = round(l["entry"] * (1 + pos["leg_stop_pct"]), 2)
        b["position"] = pos
        self._hold(sid, "note_trade_open", sid, s, pos, now, self.book_id(sid), VERSION)
        b["charges"] = round(b.get("charges", 0.0) + sum(l["charges"] for l in filled), 2)
        b["slippage"] = round(b.get("slippage", 0.0) + sum(abs(l["entry"] - l["entry_mid"]) * l["qty"] for l in filled), 2)
        st.pop("last_skip", None)
        event(b, now, "entry", f"{pos['why']}: " + ", ".join(f"{l['side'].upper()} {l['symbol']} x{l['qty']} @ {l['entry']:.2f}" for l in filled))
        if failed is not None:
            # the structure could not be completed: the legs already filled are closed at once (never left unhedged)
            pos["incomplete"] = f"entry not completed: {failed}"
            self._reject(b, now, pos["incomplete"])
            try:
                self.quotes.update(await self.feed.quotes([l["key"] for l in filled]))
            except Exception as exc:  # noqa: BLE001 - closed at the next look's quotes
                event(b, now, "wait", f"the filled legs' quotes could not be read ({exc}): closed at the next look")
            await self.close_legs(sid, b, pos, filled, f"{pos['incomplete']}; the filled legs closed at their next executable price", now,
                                  decided_at=self.clock())
        return pos

    def _late(self, s, ctx: Ctx) -> Optional[Tuple[str, bool]]:
        """step()'s entry checks again on the clock now, after an entry's waits and before each leg's fill: (why not,
        final) or None. The entry window (the same rule: no entry at or after min(its exit time, FLAT_MIN), on the
        look's day), the strategy's own window (its last entry minute, last_entry_min: final, like a signal it skipped)
        and the futures' last trade at most STALE_S old. The calendar is the day's (ctx.calendar_ok, checked by step on
        the same day)."""
        t = self.clock()
        end = min(s.exit_min, FLAT_MIN)
        if day_of(t) != ctx.day or minute_of(t) >= end:
            return f"no entry at or after {hhmm(end)} (the clock passed it while the entry waited)", True
        last = last_entry_min(s)
        if last is not None and minute_of(t) > last:
            return (f"no entry at or after {hhmm(last + 1)}: the strategy's own entry window (to {hhmm(last)}) passed while the entry "
                    f"waited (decided {ist(ctx.now).strftime('%H:%M:%S')}, now {ist(t).strftime('%H:%M:%S')})"), True
        if not ctx.ltp_time or t - ctx.ltp_time > STALE_S:
            return f"NIFTY futures' last trade is {t - (ctx.ltp_time or 0):.0f}s old (stale)", False
        return None

    def _reject(self, b: dict, now: float, why: str) -> None:
        day = day_of(now)
        rej = b.setdefault("rejected", {})
        rows = rej.setdefault(day, [])
        if len(rows) < KEEP_REJECTED:
            rows.append({"at": now, "why": why})
        for d in sorted(rej)[:-10]:
            rej.pop(d, None)

    def _skip(self, b: dict, st: dict, now: float, why: str, final: bool = True) -> None:
        """An entry not made. final: the signal is spent (the strategy's state keeps it); otherwise the same signal is
        tried again on the next look (step puts the state back)."""
        if final:
            st["skips"] = int(st.get("skips", 0)) + 1
            st["skipped"] = why
        else:
            st["_retry"] = True
        self._last_skip = (why, final)
        key = why[:60]
        if st.get("last_skip") != key:
            event(b, now, "skip", f"no entry: {why}" + ("" if final else " (tried again on the next look)"))
            self._reject(b, now, why + ("" if final else " (tried again)"))
            st["last_skip"] = key
        return None

    async def settle_expired(self, sid: str, b: dict, pos: dict, ctx: Ctx) -> bool:
        """Legs still open after their expiry (no executable price was there before it): settled at their intrinsic
        value on NIFTY's close of the expiry day (the exchange's final settlement price), read as the index's previous
        close on the session after it. True when the position was handled here."""
        exp = date.fromisoformat(pos["expiry"])
        legs = [l for l in pos["legs"] if l.get("exit") is None]
        if not legs or ctx.date <= exp:
            return False
        last = ist(float(ctx.d1.t[-1])).date() if ctx.d1.n else None
        if ctx.spot_prev is None or last != exp:
            if not pos.get("settle_said"):
                event(b, ctx.now, "wait", f"expired on {exp.isoformat()}: its settlement price (NIFTY's close that day) is not read yet")
                pos["settle_said"] = True
                self._dirty.add(sid)
            return True
        s_px = float(ctx.spot_prev)
        decided = round(self.clock(), 3)  # the settlement decided (data only: the records' exit_decided_at)
        pos["exit_decided_at"] = decided
        for l in legs:
            intrinsic = max(0.0, s_px - l["strike"]) if l["type"] == "CE" else max(0.0, l["strike"] - s_px)
            stt = 0.00125 * intrinsic * l["qty"] if l["side"] == "buy" and intrinsic > 0 else 0.0  # STT on an exercised option
            l.update({"exit": round(intrinsic, 2), "exit_at": ctx.now, "exit_reason": f"expired: settled at its intrinsic value on NIFTY's close {s_px:.2f}",
                      "exit_note": "settlement", "charges": round(l["charges"] + stt, 2), "exit_decided_at": decided})
            b["charges"] = round(b.get("charges", 0.0) + stt, 2)
            event(b, ctx.now, "exit", f"{l['exit_reason']}: {l['symbol']} at {intrinsic:.2f}")
        self._finish(sid, b, pos, legs[-1]["exit_reason"], ctx.now)
        return True

    async def missed_stops(self, pos: dict, ctx: Ctx, open_legs: List[dict], last_priced: Dict[str, float]) -> Tuple[Optional[str], Dict[str, str]]:
        """A stop the looks did not see: the futures' finished 1-minute bars since the entry (a look's last trade can
        miss a touch in between), and a sold leg's own 1-minute bars when it was not priced for over GAP_S (a failed
        read, no quote, a restart), read at most once a minute. (a reason for the whole position or None, {leg: reason})."""
        d = pos.get("dir", 1)
        whole = None
        f = ctx.f1
        if f.n and (pos.get("under_stop") is not None or pos.get("under_target") is not None):
            start = math.floor(float(pos["opened_at"]) / 60) * 60 + 60  # bars that began after the entry's minute
            for j in np.where(f.t >= start)[0]:  # every finished bar since the entry: a hit is acted on once (the position closes)
                lo, hi, t = float(f.low[j]), float(f.high[j]), int(f.t[j])
                if pos.get("under_stop") is not None and ((lo - pos["under_stop"]) if d > 0 else (pos["under_stop"] - hi)) <= 0:
                    whole = f"stop: NIFTY futures reached {pos['under_stop']:.2f} at {hhmm(minute_of(t))} (its 1-minute bar); closed at the next executable price"
                    break
                if pos.get("under_target") is not None and ((hi - pos["under_target"]) if d > 0 else (pos["under_target"] - lo)) >= 0:
                    whole = f"target: NIFTY futures reached {pos['under_target']:.2f} at {hhmm(minute_of(t))} (its 1-minute bar); closed at the next executable price"
                    break
        legs: Dict[str, str] = {}
        if pos.get("leg_stop_pct") and hasattr(self.feed, "today_bars"):
            for l in open_legs:
                if l["side"] != "sell" or not l.get("stop") or l.get("closing"):
                    continue
                seen = float(last_priced.get(l["key"]) or l.get("entry_at") or pos["opened_at"])
                if ctx.now - seen <= GAP_S or ctx.now - float(l.get("bars_at") or 0) < 60:
                    continue
                l["bars_at"] = ctx.now
                try:
                    rows = await self.feed.today_bars(l["key"])
                except Exception:  # noqa: BLE001 - its book's offer is still checked at every look; read again in a minute
                    continue
                for r in rows:
                    if r[0] + 60 > seen and r[0] >= math.floor(float(l.get("entry_at") or pos["opened_at"]) / 60) * 60 + 60 and r[2] >= l["stop"]:
                        legs[l["key"]] = f"leg stop: {l['symbol']} traded at {r[2]:.2f} at {hhmm(minute_of(r[0]))} (stop {l['stop']:.2f}) while prices were not read; closed at the next executable price"
                        break
        return whole, legs

    async def manage(self, sid: str, b: dict, s, pos: dict, ctx: Ctx) -> None:
        now, q = ctx.now, self.quotes
        open_legs = [l for l in pos["legs"] if l.get("exit") is None]
        last_priced = {l["key"]: l.get("mark_at") for l in open_legs}  # before this look's marks
        priced: Dict[str, float] = {}
        for l in open_legs:
            lq = q.get(l["key"])
            if lq is not None:
                l["ltp"] = lq.ltp
            px = leg_value(l, lq)
            if px is not None:
                l["mark"], l["mark_at"] = round(px, 2), now
                priced[l["key"]] = px
        pnl, _, live = open_pnl(pos, q)
        if pnl is not None:
            pos["last_pnl"] = round(pnl, 2)
            pos["best"] = max(pos.get("best", 0.0), pnl)
        if await self.settle_expired(sid, b, pos, ctx):
            return
        pending = [l for l in open_legs if l.get("closing")]
        if pending:  # exits already decided: closed as soon as their book can take them
            for l in pending:
                await self.close_legs(sid, b, pos, [l], l["closing"], now)
            if pos.get("closed"):
                return
            open_legs = [l for l in pos["legs"] if l.get("exit") is None]
            if all(l.get("closing") for l in open_legs):
                return
        reason = None
        if pos.get("manual_exit"):
            reason = MANUAL_EXIT
        elif ctx.minute >= pos["exit_min"]:
            reason = f"time {hhmm(pos['exit_min'])}"
        else:
            whole, leg_hits = await self.missed_stops(pos, ctx, open_legs, last_priced)
            # each sold leg's own stop: its book's offer now, or its own bars after a gap
            if pos.get("leg_stop_pct"):
                for l in open_legs:
                    if l["side"] != "sell" or not l.get("stop") or l.get("closing"):
                        continue
                    lq = q.get(l["key"])
                    offer = lq.ask if lq is not None and lq.ask else None
                    hit = None
                    if offer is not None and offer >= l["stop"]:
                        hit = f"leg stop: {l['symbol']} offered at {offer:.2f} (stop {l['stop']:.2f})"
                    elif l["key"] in leg_hits:
                        hit = leg_hits[l["key"]]
                    if hit:
                        await self.close_legs(sid, b, pos, [l], hit, now, decided_at=self.clock())
                if pos.get("closed"):
                    return
                open_legs = [l for l in pos["legs"] if l.get("exit") is None]
                pnl, _, live = open_pnl(pos, q)
            d = pos.get("dir", 1)
            if whole:
                reason = whole
            elif ctx.fresh and pos.get("under_stop") is not None and (ctx.ltp - pos["under_stop"]) * d <= 0:
                reason = f"stop: NIFTY futures at {ctx.ltp:.2f} (stop {pos['under_stop']:.2f})"
            elif ctx.fresh and pos.get("under_target") is not None and (ctx.ltp - pos["under_target"]) * d >= 0:
                reason = f"target: NIFTY futures at {ctx.ltp:.2f} (target {pos['under_target']:.2f})"
            gross_now = None if pnl is None or not live else pnl + sum(l["charges"] for l in pos["legs"])
            if reason is None and gross_now is not None:  # the P&L rules: only on prices every open leg can close at now
                paid = sum(l["entry"] * l["qty"] for l in pos["legs"] if l["side"] == "buy")
                if pos.get("prem_stop_pct") is not None and paid and gross_now <= -pos["prem_stop_pct"] * paid:
                    reason = f"premium stop: down {pos['prem_stop_pct']:.0%} of the premium"
                if reason is None and pos.get("trail_pct") is not None:
                    r = pos["trail_pct"] * paid
                    best_gross = max(pos.get("best_gross", 0.0), gross_now)
                    pos["best_gross"] = best_gross
                    if r > 0 and best_gross >= r and gross_now <= max(0.0, best_gross - r):
                        reason = f"trailing stop: {gross_now:,.0f} after a best of {best_gross:,.0f} (1R = Rs {r:,.0f})"
                if reason is None and pos.get("target_rs") is not None and gross_now >= pos["target_rs"]:
                    reason = f"target: Rs {pos['target_rs']:,.0f} reached"
                if reason is None and pos.get("stop_rs") is not None and gross_now <= -pos["stop_rs"]:
                    reason = f"stop: Rs {pos['stop_rs']:,.0f} lost"
            if reason is None and pos.get("max_hold_min") and now - pos["opened_at"] >= pos["max_hold_min"] * 60:
                reason = f"time limit: {pos['max_hold_min']} minutes"
            if reason is None and ctx.bars_fresh:
                reason = s.manage(ctx, pos)
            full = ctx.fresh and ctx.bars_fresh and all(l["key"] in priced for l in open_legs if not l.get("closing"))
            if full:
                pos["seen_at"] = now
                pos.pop("wait_said", None)
            elif reason is None and not pos.get("wait_said"):
                missing = [l["symbol"] for l in open_legs if l["key"] not in priced]
                event(b, now, "wait", "checks on what is there; " + (f"no executable price for {', '.join(missing)}" if missing else "NIFTY futures' data is stale")
                      + ": a stop crossed meanwhile is caught on the bars when prices return")
                pos["wait_said"] = True
                self._dirty.add(sid)
        if reason:
            await self.close_legs(sid, b, pos, [l for l in pos["legs"] if l.get("exit") is None and not l.get("closing")], reason, now,
                                  decided_at=self.clock())
        elif now - (pos.get("marked_at") or 0) > 60:
            pos["marked_at"] = now

    async def close_legs(self, sid: str, b: dict, pos: dict, legs: List[dict], reason: str, now: float,
                         decided_at: Optional[float] = None) -> None:
        """Closes these legs at their order book's executable price now. A leg its book cannot take (no quote, no bid /
        offer) keeps `closing` and is tried again at every look: no exit price is ever made up. decided_at: the clock
        when this exit rule fired (data only): each leg's exit_decided_at, kept while it waits; the position's (and
        its trade's) is that of the legs whose exit closed it."""
        q = self.quotes
        if decided_at is not None:
            decided_at = round(decided_at, 3)
            pos["exit_decided_at"] = decided_at
        for l in legs:
            if decided_at is not None and l.get("exit_decided_at") is None:
                l["exit_decided_at"] = decided_at
            px, why = exit_price(q.get(l["key"]), l["side"], l["qty"])
            side = "sell" if l["side"] == "buy" else "buy"
            if px is None:
                if l.get("closing") != reason:
                    event(b, now, "wait", f"{reason}: {side.upper()} {l['symbol']} waits ({why}); tried again at every look, no price is made up")
                l["closing"] = reason
                continue
            ch = order_charges(side, px * l["qty"])
            note = (f"UNRESOLVED_EXIT on {pos['unresolved']['day']}: closed at the next executable price after the close"
                    if pos.get("unresolved") and pos["unresolved"].get("day") != day_of(now) else "")
            l.update({"exit": round(px, 2), "exit_at": now, "exit_reason": reason, "exit_note": note, "exit_filled_at": round(self.clock(), 3),
                      "exit_quote_at": getattr(q.get(l["key"]), "time", None), "charges": round(l["charges"] + ch["total"], 2),
                      "brokerage": round(l.get("brokerage", 0.0) + ch["brokerage"], 2)})
            l.pop("closing", None)
            if l.get("exit_decided_at") is not None:
                pos["exit_decided_at"] = l["exit_decided_at"]
            b["charges"] = round(b.get("charges", 0.0) + ch["total"], 2)
            event(b, now, "exit", f"{reason}: {side.upper()} {l['symbol']} x{l['qty']} @ {px:.2f}")
        self._dirty.add(sid)
        if all(l.get("exit") is not None for l in pos["legs"]):
            self._finish(sid, b, pos, reason, now)

    def _finish(self, sid: str, b: dict, pos: dict, reason: str, now: float) -> None:
        gross = sum((1 if l["side"] == "buy" else -1) * (l["exit"] - l["entry"]) * l["qty"] for l in pos["legs"])
        ch = sum(l["charges"] for l in pos["legs"])
        trade = {"id": pos["id"], "day": pos["day"], "opened_at": pos["opened_at"], "closed_at": now, "held_min": round((now - pos["opened_at"]) / 60, 1),
                 "why": pos["why"], "expiry": pos["expiry"], "legs": pos["legs"], "under_entry": pos["under_entry"], "under_stop": pos.get("under_stop"),
                 "under_target": pos.get("under_target"), "target_rs": pos.get("target_rs"), "stop_rs": pos.get("stop_rs"), "plan": pos.get("plan"),
                 "gross": round(gross, 2), "charges": round(ch, 2), "brokerage": round(sum(l.get("brokerage", 0.0) for l in pos["legs"]), 2),
                 "net": round(gross - ch, 2), "exit_reason": reason, "margin": pos["margin"], "margin_basis": pos.get("margin_basis", "estimated"),
                 "margin_how": pos.get("margin_how"), "upstox_margin": pos.get("upstox_margin"),
                 "lot_size": pos["lot_size"], "lots": pos.get("lots", LOTS), "incomplete": pos.get("incomplete"), "manual": bool(pos.get("manual_exit")),
                 "unresolved_exit": pos.get("unresolved"), "decided_at": pos.get("decided_at"), "exit_decided_at": pos.get("exit_decided_at"),
                 **{k: pos.get(k) for k in ("leg_stop_pct", "prem_stop_pct", "trail_pct", "max_hold_min", "exit_min", "credit", "max_loss", "max_gain")}}
        b["trades"] = (b.get("trades") or []) + [trade]
        self._hold(sid, "note_trade_close", sid, self.strats.get(sid), trade, self.quotes, now, self.book_id(sid), VERSION)
        b["realized"] = round(sum(t["net"] for t in b["trades"]), 2)
        b["position"] = None
        pos["closed"] = True
        self._dirty.add(sid)


def status_of(trial: "OptionsTrial", sid: str, now: Optional[float] = None, inputs: Optional[dict] = None) -> dict:
    """What a book is doing, in a word and a line: Off, On, In a trade, Exit pending, Blocked, Done / Skipped today."""
    now = now or time.time()
    b = trial.books.get(sid)
    on = trial.is_on(sid)
    s = trial.strats[sid]
    pos = (b or {}).get("position")
    if pos is not None:
        closing = [l for l in pos["legs"] if l.get("exit") is None and l.get("closing")]
        if closing:
            return {"state": "exiting", "label": "Exit pending", "text": f"{closing[0]['closing']}: waits for an executable price"}
        return {"state": "in_trade", "label": "In a trade", "text": pos.get("why") or ""}
    if not on:
        return {"state": "off", "label": "Off", "text": "switched off: no new entries"}
    blocked = s.blocked(inputs if inputs is not None else trial.inputs())
    if blocked:
        return {"state": "blocked", "label": s.blocked_label, "text": blocked}
    if b is None:
        return {"state": "waiting", "label": "On", "text": "its book starts at the next look"}
    why = trial.stale(b, s)
    if why:
        return {"state": "waiting", "label": "On", "text": f"its book is archived and a new one started at the next switch ({why})"}
    st = (b.get("state") or {}).get(day_of(now)) or {}
    if st.get("trades", 0) >= s.max_trades:
        return {"state": "done", "label": "Done for today", "text": f"{st['trades']} of {s.max_trades} trades taken today"}
    if st.get("skipped"):
        return {"state": "skipped", "label": "Skipped today" if s.max_trades == 1 or st.get("done") else "On", "text": st["skipped"]}
    return {"state": "waiting", "label": "On", "text": "waiting for its signal"}


def _stop_text(t: dict) -> Optional[str]:
    out = []
    if t.get("under_stop") is not None:
        out.append(f"NIFTY futures {t['under_stop']:.2f}")
    stops = [f"{l['symbol']} {l['stop']:.2f}" for l in t.get("legs") or [] if l.get("stop")]
    if stops:
        out.append("leg stops " + ", ".join(stops))
    if t.get("prem_stop_pct"):
        out.append(f"premium -{t['prem_stop_pct']:.0%}")
    if t.get("trail_pct"):
        out.append(f"trailing 1R ({t['trail_pct']:.0%} of the premium)")
    if t.get("stop_rs") is not None:
        out.append(f"Rs {t['stop_rs']:,.0f} lost")
    return "; ".join(out) or None


def _target_text(t: dict) -> Optional[str]:
    out = []
    if t.get("under_target") is not None:
        out.append(f"NIFTY futures {t['under_target']:.2f}")
    if t.get("target_rs") is not None:
        out.append(f"Rs {t['target_rs']:,.0f} gained")
    return "; ".join(out) or None


def trade_row(t: dict, open_pnl_now: Optional[float] = None) -> dict:
    """One trade (or the open position) for the daily summary: entry, exit, stop, target, P&L, charges, holding time."""
    legs = [{k: l.get(k) for k in ("symbol", "side", "qty", "entry", "entry_at", "exit", "exit_at", "exit_reason", "stop", "charges", "closing")}
            for l in t.get("legs") or []]
    closed = t.get("closed_at") is not None
    return {"id": t["id"], "open": not closed, "entry_at": t["opened_at"], "entry_time": hhmm(minute_of(t["opened_at"])),
            "exit_at": t.get("closed_at"), "exit_time": hhmm(minute_of(t["closed_at"])) if closed else None,
            "held_min": t.get("held_min"), "why": t.get("why"), "plan": t.get("plan"), "expiry": t.get("expiry"), "legs": legs,
            "under_entry": t.get("under_entry"), "stop_loss": _stop_text(t), "target": _target_text(t),
            "gross": t.get("gross"), "charges": t.get("charges"), "brokerage": t.get("brokerage"),
            "net": t.get("net") if closed else open_pnl_now, "exit_reason": t.get("exit_reason"), "incomplete": t.get("incomplete"),
            "margin": t.get("margin"), "margin_basis": t.get("margin_basis", "estimated"), "margin_how": t.get("margin_how"),
            "upstox_margin": t.get("upstox_margin"), "manual": bool(t.get("manual") or t.get("manual_exit")), "time_exit": _time_exit(t)}


def _time_exit(t: dict) -> Optional[str]:
    """When its time rules close it if nothing else does: its own exit time, or sooner its longest hold."""
    if t.get("opened_at") is None:
        return None
    m = t.get("exit_min") or EXIT_MIN
    if t.get("max_hold_min"):
        m = min(m, minute_of(t["opened_at"] + t["max_hold_min"] * 60))
    return hhmm(m)


def day_report(book: Optional[dict], s, day: str, quotes: Optional[Dict[str, Quote]] = None) -> dict:
    """A book's day: every trade with its entry, exit, stop, target, gross P&L, charges, net P&L and holding time; the
    day's win rate and drawdown; the book's drawdown to that day; and why entries were refused or the day skipped."""
    base = {"id": s.sid, "name": s.name, "short": s.short, "verified": s.verified, "source_status": s.source_status(), "day": day}
    if book is None:
        return {**base, "started": False, "trades": [], "count": 0, "wins": 0, "losses": 0, "win_rate": None, "gross": 0.0, "charges": 0.0,
                "net": 0.0, "day_drawdown": 0.0, "book_drawdown": 0.0, "avg_hold_min": None, "rejected": [], "skipped": None, "blocked": None}
    tr = [t for t in book.get("trades") or [] if t["day"] == day]
    rows = [trade_row(t) for t in tr]
    pos = book.get("position")
    if pos is not None and pos.get("day") == day:
        rows.append(trade_row(pos, open_pnl(pos, quotes or {})[0] if quotes else pos.get("last_pnl")))
    nets = [t["net"] for t in tr]
    eq = peak = dd = 0.0
    for x in nets:
        eq += x
        peak = max(peak, eq)
        dd = min(dd, eq - peak)
    beq, bpeak, bdd = CAPITAL, CAPITAL, 0.0
    for t in book.get("trades") or []:
        if t["day"] > day:
            break
        beq += t["net"]
        bpeak = max(bpeak, beq)
        bdd = min(bdd, beq - bpeak)
    st = (book.get("state") or {}).get(day) or {}
    holds = [t["held_min"] for t in tr if t.get("held_min") is not None]
    wins = sum(1 for x in nets if x > 0)
    return {**base, "started": True, "trades": rows, "count": len(tr), "wins": wins, "losses": len(tr) - wins,
            "win_rate": round(100 * wins / len(tr), 1) if tr else None, "gross": round(sum(t["gross"] for t in tr), 2),
            "charges": round(sum(t["charges"] for t in tr), 2), "net": round(sum(nets), 2), "day_drawdown": round(dd, 2),
            "book_drawdown": round(bdd, 2), "avg_hold_min": round(sum(holds) / len(holds), 1) if holds else None,
            "incomplete_entries": sum(1 for t in tr if t.get("incomplete")),
            "rejected": list((book.get("rejected") or {}).get(day) or []), "skipped": st.get("skipped"), "blocked": st.get("blocked")}


# --- SHADOW mode (the owner's review of 24 Dec 2026) ---------------------------------------------------------------------

SHADOW_BOOK_KEY = "optshadow:book:"
SHADOW_SWITCH_KEY = "optshadow:switch"
SHADOW_ARCHIVE_KEY = "optshadow:archive:"
SHADOW_LEASE_KEY = "optshadow:lease"
MODES = ("off", "shadow", "paper")


class ShadowTrial(OptionsTrial):
    """SHADOW mode: the same strategies, rules, sizing and simulated fills as the paper trial, in books of their own
    (optshadow:*) whose outcomes are HYPOTHETICAL: never a paper trade, never in a paper book's, the trial's or any
    portfolio's P&L, and recorded apart (shadow_signals / shadow_trades). A strategy is in one mode at a time: off,
    shadow or paper (set_mode). Every strategy starts off here as in the paper trial; with none in shadow mode the
    shadow trial reads nothing from the market."""

    BOOK_KEY, SWITCH_KEY, ARCHIVE_KEY, LEASE_KEY = SHADOW_BOOK_KEY, SHADOW_SWITCH_KEY, SHADOW_ARCHIVE_KEY, SHADOW_LEASE_KEY
    HYPOTHETICAL = True


def mode_of(paper: Optional[OptionsTrial], shadow: Optional[OptionsTrial], sid: str) -> str:
    if paper is not None and paper.is_on(sid):
        return "paper"
    if shadow is not None and shadow.is_on(sid):
        return "shadow"
    return "off"


async def set_mode(paper: OptionsTrial, shadow: Optional[OptionsTrial], sid: str, mode: str, now: Optional[float] = None) -> str:
    """One strategy into one mode: the other trial's switch goes off first (its open position, if any, is managed to its
    exit as a switch-off always does)."""
    if mode not in MODES:
        raise ValueError(f"mode is one of {', '.join(MODES)}")
    if mode == "shadow" and shadow is None:
        raise ValueError("the shadow trial does not run on this server")
    await paper.load()
    if shadow is not None:
        await shadow.load()
    if mode != "paper" and paper.is_on(sid):
        await paper.set_on(sid, False, now=now)
    if shadow is not None and mode != "shadow" and shadow.is_on(sid):
        await shadow.set_on(sid, False, now=now)
    if mode == "paper" and not paper.is_on(sid):
        await paper.set_on(sid, True, now=now)
    if mode == "shadow" and shadow is not None and not shadow.is_on(sid):
        await shadow.set_on(sid, True, now=now)
    return mode_of(paper, shadow, sid)
