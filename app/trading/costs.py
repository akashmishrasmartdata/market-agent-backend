"""
What an intraday round trip costs in India (discount-broker rates as of 2026; every rate is a setting so it can be kept
current): brokerage per executed order, STT, exchange transaction charges, SEBI fee, stamp duty and GST. Slippage is
separate (execution.py / backtest.py): it is a price, not a charge.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

# Per segment: STT on the sell side, exchange charge (both sides), stamp duty (buy side), all as fractions of value.
RATES = {
    "equity_intraday": {"stt_sell": 0.00025, "exchange": 0.0000297, "stamp_buy": 0.00003},
    # F&O STT from 1 April 2026 (Budget 2026-27): futures 0.05% (was 0.02%), options 0.15% of the premium (was 0.1%).
    "futures": {"stt_sell": 0.0005, "exchange": 0.0000173, "stamp_buy": 0.00002},
    "options": {"stt_sell": 0.0015, "exchange": 0.0003503, "stamp_buy": 0.00003},  # on the premium
    # Delivery (swing / positional, held overnight): STT 0.1% on BOTH sides, stamp 0.015% on buys, no brokerage at a
    # discount broker, a DP charge on each sell (as app/paper.py bills it).
    "equity_delivery": {"stt_sell": 0.001, "stt_buy": 0.001, "exchange": 0.0000297, "stamp_buy": 0.00015, "dp_sell": 15.93},
}
SEBI = 0.000001  # ₹10 a crore
GST = 0.18  # on brokerage + exchange + SEBI


@dataclass
class Broker:
    per_order: float = 20.0  # ₹ per executed order, at most
    pct: float = 0.0003  # or this share of the order's value, whichever is lower (equity intraday); F&O is flat

    def brokerage(self, segment: str, value: float) -> float:
        if segment == "equity_intraday":
            return min(self.per_order, self.pct * value)
        if segment == "equity_delivery":
            return 0.0
        return self.per_order


def charges(segment: str, side: str, value: float, broker: Broker = Broker()) -> Dict[str, float]:
    """The charges of one executed order (side = buy or sell) worth `value` rupees."""
    r = RATES[segment]
    brokerage = broker.brokerage(segment, value)
    stt = r["stt_sell"] * value if side == "sell" else r.get("stt_buy", 0.0) * value
    exchange = r["exchange"] * value
    sebi = SEBI * value
    stamp = r["stamp_buy"] * value if side == "buy" else 0.0
    gst = GST * (brokerage + exchange + sebi)
    dp = r.get("dp_sell", 0.0) if side == "sell" else 0.0
    total = brokerage + stt + exchange + sebi + stamp + gst + dp
    return {k: round(v, 2) for k, v in {"brokerage": brokerage, "stt": stt, "exchange": exchange, "sebi": sebi, "stamp": stamp, "gst": gst, "total": total}.items()}


def round_trip_orders(segment: str, side: str, entry_value: float, exit_values, broker: Broker = Broker()) -> float:
    """Charges for opening a position and closing it in one or more exit orders (a part booked early, then the rest):
    each exit order pays its own brokerage, as a broker bills it."""
    first, second = ("buy", "sell") if side == "long" else ("sell", "buy")
    out = charges(segment, first, entry_value, broker)["total"]
    out += sum(charges(segment, second, float(v), broker)["total"] for v in exit_values if v and v > 0)
    return round(out, 2)


def round_trip(segment: str, side: str, entry_value: float, exit_value: float, broker: Broker = Broker()) -> float:
    """Charges for opening and closing a position: a long buys then sells, a short sells then buys (the buy pays stamp
    duty, the sell pays STT)."""
    first, second = ("buy", "sell") if side == "long" else ("sell", "buy")
    return round(charges(segment, first, entry_value, broker)["total"] + charges(segment, second, exit_value, broker)["total"], 2)
