"""
Paper fills from the live order book: a buy takes the asks level by level, a sell the bids, plus a little slippage for
the time an order takes. An entry fills only what the visible book holds (a partial fill; refused below a fifth of the
order); an exit always completes, the part beyond the book at the worst level less extra slippage. With no book (an
index or a quiet moment), the last price plus half a typical spread and the slippage. Nothing here reaches a broker.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .scanner import Quote

TYPICAL_HALF_SPREAD_BPS = 3.0
# A replay has no order book: its fills take the risk settings' slippage plus this half spread, the backtest's 3 bps a
# side in all (backtest.BtConfig.slippage_bps: "includes half the spread"), so a replayed day and the backtest of it
# price every fill alike (they were 2 bps at a level and 5 at the market before).
REPLAY_HALF_SPREAD_BPS = 1.0


@dataclass
class Fill:
    qty: int
    price: float  # average
    levels: int
    note: str = ""

    @property
    def value(self) -> float:
        return self.qty * self.price


def _walk(book: List[Tuple[float, float]], qty: int, lot: int) -> Tuple[int, float, int]:
    left, cost, used = qty, 0.0, 0
    for price, avail in book:
        if left <= 0:
            break
        take = min(left, int(avail // lot * lot) if lot > 1 else int(avail))
        if take <= 0:
            continue
        cost += take * price
        left -= take
        used += 1
    got = qty - left
    return got, (cost / got if got else 0.0), used


def fill(action: str, qty: int, q: Quote, slippage_bps: float, lot: int = 1, must_complete: bool = False,
         half_spread_bps: float = TYPICAL_HALF_SPREAD_BPS) -> Optional[Fill]:
    """Simulated market order. action = buy or sell. None when an entry finds too little in the book. half_spread_bps:
    added when there is no order book (a replay passes 0: its slippage already holds the backtest's half spread)."""
    sgn = 1 if action == "buy" else -1
    slip = slippage_bps / 10000
    book = q.asks if action == "buy" else q.bids
    if not book:
        px = q.ltp * (1 + sgn * (half_spread_bps / 10000 + slip))
        return Fill(qty, round(px, 4), 0, "no order book: the last price plus a typical half spread" if half_spread_bps else "no order book: the last price plus slippage")
    got, avg, used = _walk(book, qty, lot)
    if got >= qty:
        return Fill(qty, round(avg * (1 + sgn * slip), 4), used)
    if must_complete:
        worst = book[-1][0] if book else q.ltp
        rest = qty - got
        rest_px = worst * (1 + sgn * 3 * slip)
        total = (avg * got + rest_px * rest) / qty if got else rest_px
        return Fill(qty, round(total * (1 + sgn * slip), 4), used, f"{rest} beyond the visible book, at its worst level less extra slippage")
    if got < max(lot, qty * 0.2):
        return None
    return Fill(got, round(avg * (1 + sgn * slip), 4), used, f"partly filled: {got} of {qty} (all the visible book offered)")
