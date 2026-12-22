"""
The portfolio management engine: every live trader's book seen together. Exposure by sector, by instrument and by
direction (as % of the traders' total capital), the largest positions, how the open positions move together (the
correlation of their last 60 daily returns), the portfolio limits in use, and how the learner would share the risk
budget between the strategies in the current regime (allocation.py).
"""

from __future__ import annotations

import asyncio
from typing import Dict, List, Optional

import numpy as np

from . import allocation, store

SPOT = {"NIFTY": "^NSEI", "BANKNIFTY": "^NSEBANK", "FINNIFTY": "^CNXFIN", "SENSEX": "^BSESN", "BANKEX": "^BSEBANKEX"}
CORR_DAYS = 60


def _r(x: Optional[float], d: int = 2) -> Optional[float]:
    return None if x is None or not np.isfinite(x) else round(float(x), d)


def positions_of(tr) -> List[dict]:
    out = []
    for p in tr.positions.values():
        out.append({"trader": tr.name, "agent_id": tr.agent_id, "id": p.id, "symbol": p.symbol, "underlying": p.underlying, "sector": p.sector or "Other",
                    "instrument": p.instrument, "side": p.side, "holding": "intraday", "qty": p.qty, "notional": p.entry_price * p.qty, "pnl": p.mtm(),
                    "strategy": p.strategy_name})
    for p in tr.swing.positions.values():
        last = p["track"].get("last") or p["entry"]
        out.append({"trader": tr.name, "agent_id": tr.agent_id, "id": p["id"], "symbol": p["symbol"], "underlying": p["symbol"], "sector": p["sector"] or "Other",
                    "instrument": "equity", "side": "long", "holding": "swing", "qty": p["qty"], "notional": p["entry"] * p["qty"], "pnl": (last - p["entry"]) * p["qty"],
                    "strategy": p["strategy_name"]})
    return out


def _share(rows: List[dict], key, capital: float) -> List[dict]:
    agg: Dict[str, dict] = {}
    for r in rows:
        k = key(r)
        a = agg.setdefault(k, {"name": k, "notional": 0.0, "positions": 0, "pnl": 0.0})
        a["notional"] += r["notional"]
        a["positions"] += 1
        a["pnl"] += r["pnl"]
    out = sorted(agg.values(), key=lambda a: -a["notional"])
    for a in out:
        a["pct"] = _r(a["notional"] / capital * 100 if capital else 0, 2)
        a["notional"], a["pnl"] = _r(a["notional"]), _r(a["pnl"])
    return out


async def correlations(market, symbols: List[str]) -> dict:
    """The correlation matrix of the last CORR_DAYS daily returns (index options and futures on their index)."""
    syms = list(dict.fromkeys(symbols))[:25]
    rets: Dict[str, np.ndarray] = {}

    async def one(s: str) -> None:
        name = SPOT.get(s, s if "." in s or s.startswith("^") else f"{s}.NS")
        try:
            c = await market.candles(name)
        except Exception:  # noqa: BLE001 - a symbol without history is left out of the matrix
            return
        close = np.asarray(c.close, dtype=float)[-(CORR_DAYS + 1):]
        if len(close) > 20:
            rets[s] = np.diff(np.log(close))

    await asyncio.gather(*(one(s) for s in syms))
    names = [s for s in syms if s in rets]
    n = min((len(rets[s]) for s in names), default=0)
    matrix = []
    pairs = []
    for a in names:
        row = []
        for b in names:
            x, y = rets[a][-n:], rets[b][-n:]
            v = 1.0 if a == b else (float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None)
            row.append(_r(v, 3))
            if a < b and v is not None and abs(v) >= 0.7:
                pairs.append({"a": a, "b": b, "corr": _r(v, 3)})
        matrix.append(row)
    return {"symbols": names, "matrix": matrix, "days": n, "high_pairs": sorted(pairs, key=lambda p: -abs(p["corr"]))[:10]}


async def overview(mgr) -> dict:
    traders = list(mgr.live.values())
    books = mgr.books()
    capital = sum(b["capital"] for b in books)
    equity = sum(b["equity"] for b in books)
    rows = [r for tr in traders for r in positions_of(tr)]
    exposure = sum(r["notional"] for r in rows)
    lim = mgr.gov.s.limits
    room = mgr.gov.portfolio_room(books)
    regime = traders[0].regime.get("regime") if traders else None
    alloc = traders[0]._alloc if traders else allocation.compute([])
    corr = await correlations(mgr.services.market, [r["underlying"] for r in rows]) if len(rows) >= 2 else {"symbols": [], "matrix": [], "days": 0, "high_pairs": []}
    names = {k: v.name for k, v in (await store.load_strategies()).items()}

    def named(xs: List[dict]) -> List[dict]:
        return [{"strategy": x["strategy"], "strategy_name": names.get(x["strategy"], x["strategy"]), "share": x["share"], "factor": x.get("factor"),
                 "n": x.get("n"), "p_positive": x.get("p_positive")} for x in xs]

    long_n = sum(r["notional"] for r in rows if r["side"] == "long")
    short_n = exposure - long_n
    return {
        "traders": [b | {"status": "paused" if mgr.live[b["agent_id"]].paused else ("killed" if mgr.live[b["agent_id"]].killed else "running"),
                         "capital": _r(b["capital"]), "equity": _r(b["equity"]), "day_pnl": _r(b["day_pnl"]), "exposure": _r(b["exposure"])} for b in books],
        "totals": {"capital": _r(capital), "equity": _r(equity), "day_pnl": _r(sum(b["day_pnl"] for b in books)), "exposure": _r(exposure),
                   "exposure_pct": _r(exposure / capital * 100 if capital else 0), "net_long_pct": _r((long_n - short_n) / capital * 100 if capital else 0),
                   "positions": len(rows), "unrealized": _r(sum(r["pnl"] for r in rows))},
        "by_sector": _share(rows, lambda r: r["sector"], capital),
        "by_instrument": _share(rows, lambda r: r["instrument"], capital),
        "by_direction": _share(rows, lambda r: r["side"], capital),
        "by_holding": _share(rows, lambda r: r["holding"], capital),
        "largest": sorted(({**r, "notional": _r(r["notional"]), "pnl": _r(r["pnl"]), "pct": _r(r["notional"] / capital * 100 if capital else 0)} for r in rows),
                          key=lambda r: -(r["notional"] or 0))[:15],
        "correlation": corr,
        "limits": {"max_daily_loss_all_pct": lim.max_daily_loss_all_pct, "max_open_all": lim.max_open_all, "max_exposure_all_pct": lim.max_exposure_all_pct,
                   "room": room, "kill_all": mgr.gov.s.kill_all},
        "allocation": {"regime": regime, "shares": named(allocation.shares(alloc, regime) if regime else []), "any": named(allocation.shares(alloc, "any"))},
    }
