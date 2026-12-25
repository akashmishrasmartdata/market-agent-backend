"""
The owner's earlier real trades, analysed (GET /v1/account/analysis): Upstox's trade list for a range, matched into
closed trades in code, and every number the Trades & P&L page shows, next to Upstox's own P&L statement and charges.

Matching, per contract (one instrument: a share, or an option / future of one expiry and strike):
  Upstox's trade list gives each fill's day, not its time. So a day's buys and sells of a contract are matched with
  each other first, at that day's average prices (a same-day trade: its P&L does not depend on the order of the fills),
  and what is left over closes earlier days' quantity first in, first out, or opens new quantity. Shares are never
  carried short: a sale of shares with nothing bought in the range sold shares bought before it (listed, not matched).
  Quantity still open at the end of the range is listed, not valued: an option that reached its expiry without a
  closing trade was settled by the exchange, and a settlement is not a trade (Upstox's P&L statement has it).

Charges come from Upstox as totals for the range, not per trade: net P&L = the trades' P&L minus those totals, shown
only when no filter narrows the trades (a filter cannot split the charges).

Upstox is asked once per range and segment and the answer kept for CACHE_SECONDS, so changing a filter answers at once;
Refresh (fresh=1) asks Upstox again.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import upstox_account
from .upstox_account import IST, Account, AccountError, parse_day

SEGMENTS = ("EQ", "FO", "COM", "CD")
SEGMENT_NAMES = {"EQ": "Equity", "FO": "F&O", "COM": "Commodity", "CD": "Currency"}
KINDS = ("CE", "PE", "FUT", "EQ")
WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
CACHE_SECONDS = 600
CACHE_SIZE = 8
DTE_BUCKETS = ((0, 0, "Expiry day"), (1, 2, "1–2 days"), (3, 7, "3–7 days"), (8, 30, "8–30 days"), (31, 10**6, "31+ days"))
HOLD_BUCKETS = ((0, 0, "Same day"), (1, 1, "1 day"), (2, 5, "2–5 days"), (6, 20, "6–20 days"), (21, 10**6, "21+ days"))

_cache: "OrderedDict[tuple, Tuple[float, dict]]" = OrderedDict()


def today_ist() -> date:
    return datetime.now(IST).date()


def forget() -> None:
    _cache.clear()


# --- loading from Upstox ---------------------------------------------------------------------------------------------------


async def load(start: date, end: date, segment: str = "ALL", fresh: bool = False, account: Optional[Account] = None) -> dict:
    """The range's fills, Upstox's P&L statement and charges, for one segment or all four. A part that fails is named in
    "errors" and the rest still comes back; a sign-in that has ended (409) stops everything."""
    who = (upstox_account.session_info() or {}).get("user_id")
    key = (start, end, segment, who)
    hit = _cache.get(key)
    if hit and not fresh and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    acc = account or Account()
    fills: List[dict] = []
    report: List[dict] = []
    errors: Dict[str, str] = {}
    truncated: List[str] = []
    charges: Optional[Dict[str, float]] = None
    for seg in SEGMENTS if segment == "ALL" else (segment,):
        name = SEGMENT_NAMES.get(seg, seg)
        try:
            got = await acc.trades_between(start, end, seg)
        except AccountError as exc:
            if exc.status == 409:
                raise
            errors[f"{name} trades"] = str(exc)
            got = None
        if got is not None:
            fills += got["rows"]
            if got["truncated"]:
                truncated.append(name)
            if not got["rows"]:
                continue  # nothing traded in this segment: no statement or charges to ask for
        try:
            report += await acc.pnl_report(start, end, seg)
        except AccountError as exc:
            if exc.status == 409:
                raise
            errors[f"{name} P&L statement"] = str(exc)
        try:
            ch = await acc.charges(start, end, seg)
            charges = {k: round((charges or {}).get(k, 0.0) + v, 2) for k, v in ch.items()}
        except AccountError as exc:
            if exc.status == 409:
                raise
            errors[f"{name} charges"] = str(exc)
    data = {"start": start.isoformat(), "end": end.isoformat(), "segment": segment, "fills": fills, "report": report, "charges": charges,
            "errors": errors, "truncated": truncated, "fetched_at": datetime.now(IST).isoformat(timespec="seconds")}
    _cache[key] = (time.time(), data)
    _cache.move_to_end(key)
    while len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return data


# --- fills and contracts -----------------------------------------------------------------------------------------------------


def kind_of(f: dict) -> str:
    o = str(f.get("option_type") or "").upper().strip()
    if o in ("CE", "PE"):
        return o
    seg = str(f.get("asked_segment") or f.get("segment") or "").upper()
    if seg in ("EQ", "MF") or (not f.get("expiry") and seg not in ("FO", "COM", "CD")):
        return "EQ"
    return "FUT"


def _strike_text(x: Optional[float]) -> str:
    if x is None:
        return ""
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.2f}".rstrip("0")


def normalize(f: dict) -> dict:
    """A fill with what the analysis groups by: the underlying, the kind (CE / PE / FUT / EQ), the contract's name and key."""
    kind = kind_of(f)
    under = str(f.get("symbol") or f.get("scrip_name") or "?").strip().upper()
    expiry = parse_day(f.get("expiry"))
    strike = f.get("strike")
    if kind in ("CE", "PE"):
        contract = f"{under} {_strike_text(strike)} {kind}" + (f" {expiry:%d %b %Y}" if expiry else "")
    elif kind == "FUT":
        contract = f"{under} FUT" + (f" {expiry:%d %b %Y}" if expiry else "")
    else:
        contract = under
    seg = str(f.get("asked_segment") or f.get("segment") or "").upper()
    key = f.get("instrument_key") or "|".join([seg, under, expiry.isoformat() if expiry else "", _strike_text(strike), kind])
    day = parse_day(f.get("day"))
    qty = abs(float(f.get("qty") or 0))
    price = float(f.get("price") or 0)
    return {"day": day, "side": "buy" if str(f.get("side")).lower().startswith("b") else "sell", "qty": qty, "price": price,
            "value": round(qty * price, 2), "underlying": under, "kind": kind, "contract": contract, "key": key, "segment": seg,
            "exchange": f.get("exchange"), "expiry": expiry, "strike": strike, "trade_id": str(f.get("trade_id") or ""),
            "isin": f.get("isin"), "scrip_name": f.get("scrip_name")}


def _trade_order(t: str) -> Tuple[int, Any]:
    return (0, int(t)) if t.isdigit() else (1, t)


# --- matching ---------------------------------------------------------------------------------------------------------------


@dataclass
class Lot:
    direction: int  # 1 bought (long), -1 sold first (short)
    qty: float
    price: float
    day: date


def _trip(meta: dict, direction: int, qty: float, entry_day: date, exit_day: date, buy: float, sell: float) -> dict:
    buy_value, sell_value = round(qty * buy, 2), round(qty * sell, 2)
    entry = buy if direction == 1 else sell
    exit_ = sell if direction == 1 else buy
    pnl = round(sell_value - buy_value, 2)
    entry_value = qty * entry
    expiry: Optional[date] = meta["expiry"]
    return {"contract": meta["contract"], "key": meta["key"], "underlying": meta["underlying"], "kind": meta["kind"],
            "segment": meta["segment"], "exchange": meta["exchange"], "expiry": expiry.isoformat() if expiry else None,
            "strike": meta["strike"], "direction": "long" if direction == 1 else "short", "qty": qty,
            "entry_day": entry_day.isoformat(), "exit_day": exit_day.isoformat(), "entry_price": round(entry, 4), "exit_price": round(exit_, 4),
            "buy_value": buy_value, "sell_value": sell_value, "pnl": pnl, "pnl_pct": round(pnl / entry_value * 100, 2) if entry_value else None,
            "days_held": (exit_day - entry_day).days, "same_day": entry_day == exit_day,
            "dte": (expiry - entry_day).days if expiry and meta["kind"] != "EQ" else None, "weekday": WEEKDAYS[exit_day.weekday()]}


def match(fills: Iterable[dict], today: date) -> Tuple[List[dict], List[dict]]:
    """Closed trades and what is still open, from normalized fills (see the module's note)."""
    by_key: Dict[str, List[dict]] = defaultdict(list)
    for f in fills:
        if f["day"] is not None and f["qty"] > 0:
            by_key[f["key"]].append(f)
    trips: List[dict] = []
    opens: List[dict] = []
    for key, rows in by_key.items():
        meta = rows[0]
        lots: deque = deque()
        days: Dict[date, List[dict]] = defaultdict(list)
        for f in rows:
            days[f["day"]].append(f)
        for day in sorted(days):
            rs = days[day]
            b_qty = sum(f["qty"] for f in rs if f["side"] == "buy")
            s_qty = sum(f["qty"] for f in rs if f["side"] == "sell")
            b_avg = sum(f["value"] for f in rs if f["side"] == "buy") / b_qty if b_qty else 0.0
            s_avg = sum(f["value"] for f in rs if f["side"] == "sell") / s_qty if s_qty else 0.0
            same = min(b_qty, s_qty)
            if same > 0:
                first = min(rs, key=lambda f: _trade_order(f["trade_id"]))
                trips.append(_trip(meta, 1 if first["side"] == "buy" else -1, same, day, day, b_avg, s_avg))
            left, side, price = (b_qty - same, 1, b_avg) if b_qty > s_qty else (s_qty - same, -1, s_avg)
            while left > 1e-9 and lots and lots[0].direction == -side:
                lot = lots[0]
                take = min(left, lot.qty)
                buy, sell = (price, lot.price) if side == 1 else (lot.price, price)
                trips.append(_trip(meta, lot.direction, take, lot.day, day, buy, sell))
                lot.qty -= take
                left -= take
                if lot.qty <= 1e-9:
                    lots.popleft()
            if left > 1e-9:
                if side == -1 and meta["kind"] == "EQ":
                    # shares cannot be carried short: a sale with nothing bought in the range sold shares bought before it,
                    # so it is listed and a later buy opens new shares instead of "covering" it
                    opens.append(_open(meta, Lot(-1, left, price, day), today))
                else:
                    lots.append(Lot(side, left, price, day))
        for lot in lots:
            opens.append(_open(meta, lot, today))
    trips.sort(key=lambda t: (t["exit_day"], t["entry_day"], t["contract"]))
    opens.sort(key=lambda o: (o["since"], o["contract"]))
    return trips, opens


def _open(meta: dict, lot: Lot, today: date) -> dict:
    expiry: Optional[date] = meta["expiry"]
    ended = bool(expiry and expiry < today and meta["kind"] != "EQ")
    if ended and lot.direction == 1:
        note = "Reached expiry with no closing trade: the exchange settled it (₹0 if it expired worthless)."
    elif ended:
        note = "Sold and reached expiry with no buy back: the exchange settled it."
    elif lot.direction == -1 and meta["kind"] == "EQ":
        note = "Sold without a buy in this range: shares bought before the start date."
    elif lot.direction == -1:
        note = "Sold without a buy in this range: a short, or bought before the start date."
    else:
        note = "Still held, or sold after the end date."
    return {"contract": meta["contract"], "key": meta["key"], "underlying": meta["underlying"], "kind": meta["kind"], "segment": meta["segment"],
            "direction": "long" if lot.direction == 1 else "short", "qty": lot.qty, "price": round(lot.price, 4),
            "value": round(lot.qty * lot.price, 2), "since": lot.day.isoformat(), "expiry": expiry.isoformat() if expiry else None,
            "ended": ended, "note": note}


# --- filters ------------------------------------------------------------------------------------------------------------------


@dataclass
class Filters:
    underlying: List[str] = field(default_factory=list)
    kind: List[str] = field(default_factory=list)
    expiry: List[str] = field(default_factory=list)
    direction: str = ""  # long | short
    holding: str = ""  # same_day | carried
    result: str = ""  # win | loss

    @staticmethod
    def parse(underlying: str = "", kind: str = "", expiry: str = "", direction: str = "", holding: str = "", result: str = "") -> "Filters":
        split = lambda s: [x.strip() for x in (s or "").split(",") if x.strip()]  # noqa: E731
        return Filters([u.upper() for u in split(underlying)], [k.upper() for k in split(kind) if k.upper() in KINDS], split(expiry),
                       direction if direction in ("long", "short") else "", holding if holding in ("same_day", "carried") else "",
                       result if result in ("win", "loss") else "")

    def any(self) -> bool:
        return bool(self.underlying or self.kind or self.expiry or self.direction or self.holding or self.result)

    def contract_ok(self, x: dict) -> bool:
        exp = x.get("expiry")
        exp = exp.isoformat() if isinstance(exp, date) else exp
        return ((not self.underlying or x["underlying"] in self.underlying) and (not self.kind or x["kind"] in self.kind)
                and (not self.expiry or (exp or "") in self.expiry))

    def trip_ok(self, t: dict) -> bool:
        return (self.contract_ok(t) and (not self.direction or t["direction"] == self.direction)
                and (not self.holding or t["same_day"] == (self.holding == "same_day"))
                and (not self.result or (t["pnl"] > 0 if self.result == "win" else t["pnl"] < 0)))

    def as_dict(self) -> dict:
        return {"underlying": self.underlying, "kind": self.kind, "expiry": self.expiry, "direction": self.direction, "holding": self.holding,
                "result": self.result}


# --- the numbers ------------------------------------------------------------------------------------------------------------


def _r(x: Optional[float], n: int = 2) -> Optional[float]:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, n)


def _group(trips: List[dict], key) -> Dict[Any, dict]:
    out: Dict[Any, dict] = {}
    for t in trips:
        k = key(t)
        if k is None:
            continue
        g = out.setdefault(k, {"pnl": 0.0, "trades": 0, "wins": 0, "losses": 0, "gross_profit": 0.0, "gross_loss": 0.0, "qty": 0.0})
        g["pnl"] += t["pnl"]
        g["trades"] += 1
        g["qty"] += t["qty"]
        if t["pnl"] > 0:
            g["wins"] += 1
            g["gross_profit"] += t["pnl"]
        elif t["pnl"] < 0:
            g["losses"] += 1
            g["gross_loss"] += -t["pnl"]
    return out


def _finish(name: Any, g: dict, turnover: Optional[float] = None) -> dict:
    decided = g["wins"] + g["losses"]
    row = {"name": name, "pnl": round(g["pnl"], 2), "trades": g["trades"], "wins": g["wins"], "losses": g["losses"],
           "win_rate": _r(g["wins"] / decided * 100, 1) if decided else None, "gross_profit": round(g["gross_profit"], 2),
           "gross_loss": round(g["gross_loss"], 2), "profit_factor": _r(g["gross_profit"] / g["gross_loss"]) if g["gross_loss"] else None,
           "avg": round(g["pnl"] / g["trades"], 2) if g["trades"] else None}
    if turnover is not None:
        row["turnover"] = round(turnover, 2)
    return row


def _bucket(v: Optional[int], buckets) -> Optional[str]:
    if v is None:
        return None
    for lo, hi, name in buckets:
        if lo <= v <= hi:
            return name
    return None


def _nice(step: float) -> float:
    if step <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(step))
    for m in (1, 2, 2.5, 5, 10):
        if step <= m * p:
            return m * p
    return 10 * p


def distribution(pnls: List[float], bins: int = 16) -> List[dict]:
    """Closed trades by P&L, in bins of a round width; 0 is always a bin edge, so a bin is all wins or all losses."""
    if not pnls:
        return []
    lo, hi = min(pnls), max(pnls)
    if lo == hi:
        return [{"lo": lo, "hi": hi, "count": len(pnls), "pnl": round(sum(pnls), 2)}]
    step = _nice((hi - lo) / bins)
    start = math.floor(lo / step) * step
    n = max(1, math.ceil((hi - start) / step + 1e-9))
    out = [{"lo": round(start + i * step, 2), "hi": round(start + (i + 1) * step, 2), "count": 0, "pnl": 0.0} for i in range(n)]
    for p in pnls:
        i = max(0, min(n - 1, int((p - start) // step)))
        out[i]["count"] += 1
        out[i]["pnl"] += p
    for b in out:
        b["pnl"] = round(b["pnl"], 2)
    return out


def summarize(trips: List[dict], fills: List[dict], opens: List[dict]) -> dict:
    """Every figure, series and breakdown for one slice of closed trades and fills."""
    pnls = [t["pnl"] for t in trips]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p < 0]
    gp, gl = sum(wins), -sum(losses)
    decided = len(wins) + len(losses)
    buy_value = sum(f["value"] for f in fills if f["side"] == "buy")
    sell_value = sum(f["value"] for f in fills if f["side"] == "sell")

    # day by day: P&L on the day a trade closed, money traded on the day of the fill
    day_rows: Dict[str, dict] = {}
    for f in fills:
        d = day_rows.setdefault(f["day"].isoformat(), {"pnl": 0.0, "trades": 0, "wins": 0, "losses": 0, "turnover": 0.0, "fills": 0})
        d["turnover"] += f["value"]
        d["fills"] += 1
    for t in trips:
        d = day_rows.setdefault(t["exit_day"], {"pnl": 0.0, "trades": 0, "wins": 0, "losses": 0, "turnover": 0.0, "fills": 0})
        d["pnl"] += t["pnl"]
        d["trades"] += 1
        d["wins"] += t["pnl"] > 0
        d["losses"] += t["pnl"] < 0
    daily, cum, peak, max_dd, dd_day, peak_day = [], 0.0, 0.0, 0.0, None, None
    run_peak_day = None
    for day in sorted(day_rows):
        d = day_rows[day]
        cum += d["pnl"]
        if cum > peak:
            peak, run_peak_day = cum, day
        dd = cum - peak
        if dd < max_dd:
            max_dd, dd_day, peak_day = dd, day, run_peak_day
        daily.append({"day": day, "pnl": round(d["pnl"], 2), "cum": round(cum, 2), "drawdown": round(dd, 2), "trades": d["trades"],
                      "wins": d["wins"], "losses": d["losses"], "turnover": round(d["turnover"], 2), "fills": d["fills"]})
    closed_days = [d for d in daily if d["trades"]]
    green = [d for d in closed_days if d["pnl"] > 0]
    red = [d for d in closed_days if d["pnl"] < 0]

    # streaks, in the order trades closed
    best_w = best_l = cur_w = cur_l = 0
    for p in pnls:
        cur_w, cur_l = (cur_w + 1, 0) if p > 0 else ((0, cur_l + 1) if p < 0 else (0, 0))
        best_w, best_l = max(best_w, cur_w), max(best_l, cur_l)

    months: Dict[str, float] = defaultdict(float)
    for f in fills:
        months[f["day"].isoformat()[:7]] += f["value"]
    m_groups = _group(trips, lambda t: t["exit_day"][:7])
    monthly = [_finish(m, m_groups.get(m, {"pnl": 0.0, "trades": 0, "wins": 0, "losses": 0, "gross_profit": 0.0, "gross_loss": 0.0, "qty": 0}),
                       months.get(m, 0.0)) for m in sorted(set(months) | set(m_groups))]

    u_turn: Dict[str, float] = defaultdict(float)
    for f in fills:
        u_turn[f["underlying"]] += f["value"]
    by_under = sorted((_finish(k, g, u_turn.get(k, 0.0)) for k, g in _group(trips, lambda t: t["underlying"]).items()),
                      key=lambda r: r["pnl"], reverse=True)
    k_groups = _group(trips, lambda t: t["kind"])
    by_kind = [_finish(k, k_groups[k]) for k in KINDS if k in k_groups]
    w_groups = _group(trips, lambda t: t["weekday"])
    by_weekday = [_finish(w, w_groups[w]) for w in WEEKDAYS if w in w_groups]
    d_groups = _group(trips, lambda t: _bucket(t["dte"], DTE_BUCKETS))
    by_dte = [_finish(name, d_groups[name]) for _lo, _hi, name in DTE_BUCKETS if name in d_groups]
    h_groups = _group(trips, lambda t: _bucket(t["days_held"], HOLD_BUCKETS))
    by_holding = [_finish(name, h_groups[name]) for _lo, _hi, name in HOLD_BUCKETS if name in h_groups]
    s_groups = _group(trips, lambda t: t["direction"])
    by_direction = [_finish(name, s_groups[name]) for name in ("long", "short") if name in s_groups]

    best = max(trips, key=lambda t: t["pnl"]) if trips else None
    worst = min(trips, key=lambda t: t["pnl"]) if trips else None
    ended = [o for o in opens if o["ended"] and o["direction"] == "long"]
    kpis = {
        "realised_pnl": round(sum(pnls), 2), "trades": len(trips), "wins": len(wins), "losses": len(losses), "flat": len(trips) - decided,
        "win_rate": _r(len(wins) / decided * 100, 1) if decided else None, "gross_profit": round(gp, 2), "gross_loss": round(gl, 2),
        "profit_factor": _r(gp / gl) if gl else None, "avg_win": _r(gp / len(wins)) if wins else None,
        "avg_loss": _r(-gl / len(losses)) if losses else None,
        "payoff": _r((gp / len(wins)) / (gl / len(losses))) if wins and losses else None,
        "expectancy": _r(sum(pnls) / len(trips)) if trips else None,
        "best_trade": {"contract": best["contract"], "pnl": best["pnl"], "day": best["exit_day"]} if best else None,
        "worst_trade": {"contract": worst["contract"], "pnl": worst["pnl"], "day": worst["exit_day"]} if worst else None,
        "fills": len(fills), "buy_value": round(buy_value, 2), "sell_value": round(sell_value, 2), "turnover": round(buy_value + sell_value, 2),
        "days_traded": len({f["day"] for f in fills}), "days_closed": len(closed_days), "green_days": len(green), "red_days": len(red),
        "best_day": {"day": max(closed_days, key=lambda d: d["pnl"])["day"], "pnl": max(d["pnl"] for d in closed_days)} if closed_days else None,
        "worst_day": {"day": min(closed_days, key=lambda d: d["pnl"])["day"], "pnl": min(d["pnl"] for d in closed_days)} if closed_days else None,
        "max_drawdown": round(max_dd, 2), "max_drawdown_day": dd_day, "max_drawdown_from": peak_day,
        "win_streak": best_w, "loss_streak": best_l,
        "avg_days_held": _r(sum(t["days_held"] for t in trips) / len(trips), 1) if trips else None,
        "same_day_trades": sum(1 for t in trips if t["same_day"]), "carried_trades": sum(1 for t in trips if not t["same_day"]),
        "open_lots": len(opens), "ended_without_close": len(ended), "ended_without_close_value": round(sum(o["value"] for o in ended), 2),
        "underlyings": len({t["underlying"] for t in trips}),
    }
    return {"kpis": kpis, "daily": daily, "monthly": monthly, "by_underlying": by_under, "by_kind": by_kind, "by_weekday": by_weekday,
            "by_dte": by_dte, "by_holding": by_holding, "by_direction": by_direction, "distribution": distribution(pnls)}


def _out_fill(f: dict) -> dict:
    return {**f, "day": f["day"].isoformat() if f["day"] else None, "expiry": f["expiry"].isoformat() if f["expiry"] else None}


def build(data: dict, flt: Filters, today: Optional[date] = None) -> dict:
    """The page's answer for one slice: the figures, the series, the breakdowns and the rows, plus Upstox's statement."""
    today = today or today_ist()
    fills = [f for f in (normalize(x) for x in data["fills"]) if f["day"] is not None]
    trips, opens = match(fills, today)
    all_pnl = round(sum(t["pnl"] for t in trips), 2)
    count: Dict[str, int] = defaultdict(int)
    for f in fills:
        count[f["underlying"]] += 1
    options = {
        "underlyings": sorted(count, key=lambda u: (-count[u], u)),
        "kinds": [k for k in KINDS if any(f["kind"] == k for f in fills)],
        "expiries": sorted({f["expiry"].isoformat() for f in fills if f["expiry"]}, reverse=True),
    }
    f_fills = [f for f in fills if flt.contract_ok(f)]
    f_trips = [t for t in trips if flt.trip_ok(t)]
    f_opens = [o for o in opens if flt.contract_ok(o) and (not flt.direction or o["direction"] == flt.direction)]
    out = summarize(f_trips, f_fills, f_opens)
    charges = data.get("charges")
    filtered = flt.any()
    report = data.get("report") or []
    rep_pnl = [r["pnl"] for r in report if r.get("pnl") is not None]
    return {
        "range": {"start": data["start"], "end": data["end"], "segment": data["segment"]}, "fetched_at": data.get("fetched_at"),
        "errors": data.get("errors") or {}, "truncated": data.get("truncated") or [], "filters": flt.as_dict(), "filtered": filtered,
        "options": options, **out,
        "charges": charges, "all_trades_pnl": all_pnl,
        "net_pnl": round(all_pnl - charges["total"], 2) if charges is not None and not filtered else None,
        "trips": list(reversed(f_trips)), "fills": [_out_fill(f) for f in sorted(f_fills, key=lambda f: (f["day"], _trade_order(f["trade_id"])), reverse=True)],
        "open": f_opens,
        "statement": {"rows": report, "count": len(report), "pnl": round(sum(rep_pnl), 2) if rep_pnl else None},
    }
