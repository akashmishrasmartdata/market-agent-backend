"""Where a strategy trades (the owner's choice on the Strategies page, TradingStrategy.markets): which indices, and all
the Nifty 500 stocks or only the ones picked.

* Indices: the Indian indices that have options and futures to trade (an index signal buys its at-the-money call or
  put; its futures give the volume and VWAP the rules read). Sector indices such as Nifty IT have neither, so they
  cannot be traded. Not chosen yet: NIFTY and BANKNIFTY, as before this choice existed.
* Stocks: "all" (every Nifty 500 member, through the scanner's shortlist each minute) or up to MAX_STOCKS members.

Stored as {"index": "all" | [ids], "stocks": "all" | [symbols]}; a live trader reads it every 30 s with the switches.
Replays and backtests keep their own instruments (the standard test, the shadow paper test).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

# id -> (name, exchange, options). The order is the page's.
INDICES: Dict[str, tuple] = {
    "NIFTY": ("Nifty 50", "NSE", "weekly and monthly options"),
    "BANKNIFTY": ("Nifty Bank", "NSE", "monthly options"),
    "FINNIFTY": ("Nifty Financial Services", "NSE", "monthly options"),
    "MIDCPNIFTY": ("Nifty Midcap Select", "NSE", "monthly options"),
    "NIFTYNXT50": ("Nifty Next 50", "NSE", "monthly options"),
    "SENSEX": ("Sensex", "BSE", "weekly and monthly options"),
    "BANKEX": ("Bankex", "BSE", "monthly options"),
}
INDEX_IDS: List[str] = list(INDICES)
DEFAULT_INDEX: List[str] = ["NIFTY", "BANKNIFTY"]
MAX_STOCKS = 50
# Strategies made for one index only (NIFTY Options 5-Layer: NIFTY options): that index, whatever is stored.
FIXED_INDEX: Dict[str, List[str]] = {"nifty-options-5layer": ["NIFTY"]}


class MarketsError(ValueError):
    pass


def stock_symbol(s: str) -> str:
    """RELIANCE.NS / reliance / NSE:RELIANCE -> RELIANCE."""
    s = str(s or "").strip().upper()
    if ":" in s:
        s = s.split(":", 1)[1]
    return s[:-3] if s.endswith(".NS") else s


def of(row: Any) -> dict:
    """The choice as stored, filled in: {"index": "all" | [ids], "stocks": "all" | [symbols]}."""
    m = getattr(row, "markets", None) or {}
    idx = m.get("index")
    fixed = FIXED_INDEX.get(getattr(row, "id", None) or "")
    if fixed:
        idx = list(fixed)
    elif idx != "all":
        idx = [x for x in INDEX_IDS if x in (idx or [])] or list(DEFAULT_INDEX)
    st = m.get("stocks")
    if st != "all":
        st = list(dict.fromkeys(stock_symbol(x) for x in st or [] if stock_symbol(x))) or "all"
    return {"index": idx, "stocks": st}


def indices(m: dict) -> List[str]:
    """The index ids a choice trades ("all" spelt out)."""
    return list(INDEX_IDS) if m["index"] == "all" else list(m["index"])


def check(index: Union[str, List[str], None], stocks: Union[str, List[str], None], members: Optional[set]) -> dict:
    """A choice sent by the page, checked: what is saved. members: the Nifty 500 symbols (None: not checked)."""
    out: Dict[str, Any] = {}
    if index is not None:
        if index == "all":
            out["index"] = "all"
        else:
            if not isinstance(index, list) or not index:
                raise MarketsError("choose at least one index, or All")
            bad = [x for x in index if str(x).upper() not in INDICES]
            if bad:
                raise MarketsError(f"{', '.join(map(str, bad))} cannot be traded: the indices with options are {', '.join(INDEX_IDS)}")
            out["index"] = [x for x in INDEX_IDS if x in {str(y).upper() for y in index}]
    if stocks is not None:
        if stocks == "all":
            out["stocks"] = "all"
        else:
            if not isinstance(stocks, list) or not stocks:
                raise MarketsError("choose at least one stock, or All")
            syms = list(dict.fromkeys(stock_symbol(x) for x in stocks if stock_symbol(x)))
            if len(syms) > MAX_STOCKS:
                raise MarketsError(f"at most {MAX_STOCKS} stocks a strategy ({len(syms)} chosen); choose All to trade every Nifty 500 stock")
            if members is not None:
                bad = [x for x in syms if x not in members]
                if bad:
                    raise MarketsError(f"{', '.join(bad[:5])}{' and more' if len(bad) > 5 else ''} {'is' if len(bad) == 1 else 'are'} not in the Nifty 500, "
                                       "which is what the trader scans")
            out["stocks"] = syms
    return out


def text(m: dict, instruments: str) -> str:
    """In words, for the audit and the page: 'NIFTY, FINNIFTY' / 'all indices' / 'all Nifty 500 stocks' / '3 stocks'."""
    parts = []
    if instruments in ("index", "both"):
        parts.append("all indices" if m["index"] == "all" else ", ".join(m["index"]))
    if instruments in ("stocks", "both"):
        parts.append("all Nifty 500 stocks" if m["stocks"] == "all" else f"{len(m['stocks'])} stock{'s' if len(m['stocks']) != 1 else ''}: {', '.join(m['stocks'][:8])}"
                     + ("…" if len(m["stocks"]) > 8 else ""))
    return "; ".join(parts)
