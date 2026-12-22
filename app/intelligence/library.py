"""
The predefined strategy library: one ready strategy per concept, built on the intelligence engines' detectors, plus
the existing built-ins that already were one (opening range breakout, head and shoulders, flag, BOS continuation and
the ATPS). They are ordinary built-in strategies (backtest, research, Strategies page), and like every built-in they
start switched off. None of them may paper-trade on its own: with the validated-strategy gate (the default) only an
approved version of the master strategy (ATPS) does, and a switched-on library strategy is watched in shadow only (every
check runs, the would-be trade is recorded, nothing is placed; discovery.permission).

Every template here is version 1.0 of an idea, with thresholds named in the rules; research decides whether any of
them has an edge. None is assumed to.
"""

from __future__ import annotations

from typing import Dict, List

from .base import ALL, ANY, C, I

SESSION = {"session_start": "09:30", "session_end": "14:30"}
RISK = {"target": {"type": "rr", "value": 2}, "max_hold_minutes": 60, "min_rr": 1.5}


def S(**kw) -> dict:
    """A shifted operand: {"ind", "params", "out", "shift"}."""
    shift = kw.pop("shift", 0)
    ind = kw.pop("ind")
    out = kw.pop("out", None)
    d = I(ind, out, **kw)
    d["shift"] = shift
    return d


ST = {"strength": 3}
SMC = {"strength": 3, "displacement": 1.5}
BLK = {"displacement": 1.5, "max_age": 150}
FVG = {"min_atr": 0.1, "max_age": 120}
LIQ = {"strength": 3, "tolerance": 0.15}
PA = {"lookback": 20, "retest_bars": 10, "tolerance": 0.25}
VPP = {"mode": "previous", "value_area": 70}
SR = {"strength": 5, "tolerance": 0.3}
SDZ = {"departure": 1.5, "base_bars": 3}


def _t(name: str, desc: str, long_entry: dict, short_entry: dict, stop: dict, **kw) -> dict:
    d = {"name": name, "description": desc, "timeframe": "5m", "instruments": "both", "direction": "both", "long_entry": long_entry,
         "short_entry": short_entry, "stop": stop, **SESSION, **RISK, "avoid_tags": ["event"]}
    d.update(kw)
    return d


TEMPLATES: Dict[str, dict] = {
    "smc-choch-reversal": _t(
        "CHoCH reversal (SMC)", "Change of character: the first close through the last swing against the structure (a swing high in a downtrend), "
        "closing over the 20 EMA; the mirror for a turn down. Stop beyond the last swing.",
        ALL(C(I("structure", "choch_up", **ST), "is"), C("close", "gt", I("ema", period=20))),
        ALL(C(I("structure", "choch_down", **ST), "is"), C("close", "lt", I("ema", period=20))),
        {"type": "swing", "value": 3}, counter_trend=True),
    "smc-order-block-retest": _t(
        "Order block retest (SMC)", "In a bullish structure the price comes back to the last bullish order block and closes back above it; the "
        "mirror at a bearish block in a bearish structure. Stop beyond the block.",
        ALL(C(I("smc_blocks", "bull_retest", **BLK), "is"), C(I("structure", "trend", **ST), "gt", 0)),
        ALL(C(I("smc_blocks", "bear_retest", **BLK), "is"), C(I("structure", "trend", **ST), "lt", 0)),
        {"type": "indicator", "operand": I("smc_blocks", "bull_bottom", **BLK), "short_operand": I("smc_blocks", "bear_top", **BLK)}),
    "smc-mss": _t(
        "Market structure shift (SMC)", "A change of character made by a displacement bar (a body of 1.5 ATR or more closing near its "
        "extreme): the structure turns with force. Stop beyond the last swing.",
        C(I("smc", "mss_up", **SMC), "is"), C(I("smc", "mss_down", **SMC), "is"), {"type": "swing", "value": 3}, counter_trend=True),
    "fvg-retest": _t(
        "Fair value gap retest", "In a bullish structure a bar wicks into an open bullish gap and closes back above it; the mirror at a bearish "
        "gap. Stop beyond the gap.",
        ALL(C(I("fvg_zones", "bull_retest", **FVG), "is"), C(I("structure", "trend", **ST), "gt", 0)),
        ALL(C(I("fvg_zones", "bear_retest", **FVG), "is"), C(I("structure", "trend", **ST), "lt", 0)),
        {"type": "indicator", "operand": I("fvg_zones", "near_bull_bottom", **FVG), "short_operand": I("fvg_zones", "near_bear_top", **FVG)}),
    "fvg-inverse": _t(
        "Inverse fair value gap", "A bearish gap the price closed through becomes support (an inverse gap): buy its retest that closes back "
        "above it; the mirror for a broken bullish gap. Stop beyond it.",
        C(I("fvg_zones", "ifvg_bull_retest", **FVG), "is"), C(I("fvg_zones", "ifvg_bear_retest", **FVG), "is"),
        {"type": "indicator", "operand": I("fvg_zones", "ifvg_bull_bottom", **FVG), "short_operand": I("fvg_zones", "ifvg_bear_top", **FVG)}),
    "liquidity-sweep-reversal": _t(
        "Liquidity sweep reversal", "A bar runs the stops under an untaken swing low and closes back above it, as a green bar; the mirror over a "
        "swing high. Stop beyond the sweep bar.",
        ALL(C(I("liquidity", "ssl_swept", **LIQ), "is"), C("close", "gt", "open")),
        ALL(C(I("liquidity", "bsl_swept", **LIQ), "is"), C("close", "lt", "open")),
        {"type": "indicator", "operand": I("price", "low"), "short_operand": I("price", "high")}, counter_trend=True),
    "liquidity-equal-sweep": _t(
        "Equal highs / lows sweep", "Two swing lows at about one price (equal lows: stops pile up under them) are run and the bar closes back "
        "above; the mirror at equal highs. Stop beyond the sweep bar.",
        C(I("liquidity", "eql_swept", **LIQ), "is"), C(I("liquidity", "eqh_swept", **LIQ), "is"),
        {"type": "indicator", "operand": I("price", "low"), "short_operand": I("price", "high")}, counter_trend=True),
    "vp-poc-reclaim": _t(
        "POC reclaim (volume profile)", "The close crosses back over the previous session's point of control on the VWAP's side; the mirror "
        "under it. Stop 1.2 ATR.",
        ALL(C("close", "cross_above", I("vp", "poc", **VPP)), C("close", "gt", I("vwap", "vwap"))),
        ALL(C("close", "cross_below", I("vp", "poc", **VPP)), C("close", "lt", I("vwap", "vwap"))),
        {"type": "atr", "value": 1.2}),
    "vp-vah-breakout": _t(
        "VAH breakout / VAL breakdown", "The close breaks over the previous session's value area high with above-normal volume (long), or under "
        "its value area low (short). Stop 1.2 ATR.",
        ALL(C("close", "cross_above", I("vp", "vah", **VPP)), C(I("rvol"), "gt", 1.2)),
        ALL(C("close", "cross_below", I("vp", "val", **VPP)), C(I("rvol"), "gt", 1.2)),
        {"type": "atr", "value": 1.2}),
    "vp-val-rejection": _t(
        "VAL / VAH rejection", "The price tests the previous session's value area low and closes back inside it with a bullish rejection; the "
        "mirror at the value area high. Target: the point of control.",
        ALL(C("low", "lte", I("vp", "val", **VPP)), C("close", "gt", I("vp", "val", **VPP)), C("close", "gt", "open")),
        ALL(C("high", "gte", I("vp", "vah", **VPP)), C("close", "lt", I("vp", "vah", **VPP)), C("close", "lt", "open")),
        {"type": "atr", "value": 1.0}, target={"type": "indicator", "operand": I("vp", "poc", **VPP)}, min_rr=1.2, counter_trend=True),
    "pa-breakout-retest": _t(
        "Breakout retest (price action)", "After a close over the 20-bar high, a bar comes back to that level and closes above it as a green bar; "
        "the mirror after a breakdown. Stop under the broken level.",
        ALL(C(I("price_action", "retest_up", **PA), "is"), C("close", "gt", "open")),
        ALL(C(I("price_action", "retest_down", **PA), "is"), C("close", "lt", "open")),
        {"type": "indicator", "operand": I("price_action", "breakout_level", **PA), "short_operand": I("price_action", "breakdown_level", **PA)}),
    "pa-false-breakout": _t(
        "False breakout reversal (price action)", "A breakdown under the 20-bar low that closes back over it within 10 bars (trapped sellers): "
        "long; a failed breakout: short. Stop beyond the last swing.",
        C(I("price_action", "false_down", **PA), "is"), C(I("price_action", "false_up", **PA), "is"), {"type": "swing", "value": 3}, counter_trend=True),
    "double-top-bottom": _t(
        "Double top / bottom", "Two swing lows at about the same price and a close over the high between them (double bottom): long; the "
        "mirror for a double top. Stop beyond the last swing.",
        C(I("double_top_bottom", "double_bottom", strength=5, tolerance=0.3), "is"), C(I("double_top_bottom", "double_top", strength=5, tolerance=0.3), "is"),
        {"type": "swing", "value": 5}, timeframe="15m", max_hold_minutes=120, counter_trend=True),
    "engulfing-reversal": _t(
        "Engulfing reversal (candles)", "A bullish engulfing bar after weakness (RSI under 45); a bearish engulfing bar after strength (RSI over "
        "55). Stop beyond the last swing.",
        ALL(C(I("bullish_engulfing"), "is"), C(I("rsi"), "lt", 45)), ALL(C(I("bearish_engulfing"), "is"), C(I("rsi"), "gt", 55)),
        {"type": "swing", "value": 3}, counter_trend=True),
    "inside-bar-breakout": _t(
        "Inside bar breakout (candles)", "The bar before was an inside bar and this one closes beyond its high (long, over the 20 EMA) or low "
        "(short, under it). Stop beyond the inside bar.",
        ALL(C(S(ind="inside_bar", shift=1), "is"), C("close", "gt", S(ind="price", out="high", shift=1)), C("close", "gt", I("ema", period=20))),
        ALL(C(S(ind="inside_bar", shift=1), "is"), C("close", "lt", S(ind="price", out="low", shift=1)), C("close", "lt", I("ema", period=20))),
        {"type": "indicator", "operand": S(ind="price", out="low", shift=1), "short_operand": S(ind="price", out="high", shift=1)}),
    "pin-bar-rejection": _t(
        "Pin bar at support / resistance (candles)", "A bullish pin bar within half an ATR of a support zone; a bearish pin bar within half an "
        "ATR of resistance. Stop beyond the pin's wick.",
        ALL(C(I("pin_bar_bull"), "is"), C(I("sr_zones", "room_down_atr", **SR), "lte", 0.5)),
        ALL(C(I("pin_bar_bear"), "is"), C(I("sr_zones", "room_up_atr", **SR), "lte", 0.5)),
        {"type": "indicator", "operand": I("price", "low"), "short_operand": I("price", "high")}, counter_trend=True),
    "orb-retest": _t(
        "Opening range retest", "After the price has run half an ATR past the 15-minute opening range high, it comes back to it and closes "
        "above as a green bar; the mirror under the low. Stop at the range's middle.",
        ALL(C(I("day", "high"), "gt", {**I("orb", "high", minutes=15), "add_atr": 0.5}), C("low", "lte", I("orb", "high", minutes=15)),
            C("close", "gt", I("orb", "high", minutes=15)), C("close", "gt", "open")),
        ALL(C(I("day", "low"), "lt", {**I("orb", "low", minutes=15), "add_atr": -0.5}), C("high", "gte", I("orb", "low", minutes=15)),
            C("close", "lt", I("orb", "low", minutes=15)), C("close", "lt", "open")),
        {"type": "indicator", "operand": I("orb", "mid", minutes=15)}, session_start="09:45", session_end="12:30"),
    "orb-failed": _t(
        "Failed opening range breakout", "The price broke under the 15-minute opening range low by 0.3 ATR and closes back over it (long); the "
        "mirror over the high. Stop beyond the day's extreme.",
        ALL(C(I("day", "low"), "lt", {**I("orb", "low", minutes=15), "add_atr": -0.3}), C("close", "cross_above", I("orb", "low", minutes=15))),
        ALL(C(I("day", "high"), "gt", {**I("orb", "high", minutes=15), "add_atr": 0.3}), C("close", "cross_below", I("orb", "high", minutes=15))),
        {"type": "indicator", "operand": I("day", "low"), "short_operand": I("day", "high")}, session_start="09:45", session_end="13:00", counter_trend=True),
    "supply-demand-zone": _t(
        "Demand / supply zone reaction", "The price returns to a fresh demand zone (a base before a rise, not visited since) and closes green "
        "inside it; the mirror at fresh supply. Stop beyond the zone.",
        ALL(C(I("supply_demand", "in_demand", **SDZ), "is"), C(I("supply_demand", "demand_fresh", **SDZ), "is"), C("close", "gt", "open")),
        ALL(C(I("supply_demand", "in_supply", **SDZ), "is"), C(I("supply_demand", "supply_fresh", **SDZ), "is"), C("close", "lt", "open")),
        {"type": "indicator", "operand": I("supply_demand", "demand_low", **SDZ), "short_operand": I("supply_demand", "supply_high", **SDZ)}, counter_trend=True),
}

# The library's codes -> (strategy id, concept). The ones not in TEMPLATES were built-ins already.
LIBRARY: Dict[str, tuple] = {
    "SMC-001": ("price-action", "Smart money concepts", "BOS continuation"),
    "SMC-002": ("smc-choch-reversal", "Smart money concepts", "CHoCH reversal"),
    "SMC-003": ("smc-order-block-retest", "Smart money concepts", "Order block retest"),
    "SMC-004": ("smc-mss", "Smart money concepts", "Market structure shift"),
    "FVG-001": ("fvg-retest", "Fair value gaps", "FVG retest"),
    "FVG-002": ("fvg-inverse", "Fair value gaps", "Inverse FVG"),
    "LIQ-001": ("liquidity-sweep-reversal", "Liquidity", "Liquidity sweep reversal"),
    "LIQ-002": ("liquidity-equal-sweep", "Liquidity", "Equal high / low sweep"),
    "VP-001": ("vp-poc-reclaim", "Volume profile", "POC reclaim"),
    "VP-002": ("vp-vah-breakout", "Volume profile", "VAH breakout"),
    "VP-003": ("vp-val-rejection", "Volume profile", "VAL rejection"),
    "PA-001": ("pa-breakout-retest", "Price action", "Breakout retest"),
    "PA-002": ("pa-false-breakout", "Price action", "False breakout reversal"),
    "CP-001": ("head-shoulders", "Chart patterns", "Head and shoulders"),
    "CP-002": ("double-top-bottom", "Chart patterns", "Double top / bottom"),
    "CP-003": ("flag-breakout", "Chart patterns", "Flag breakout"),
    "CS-001": ("engulfing-reversal", "Candlestick patterns", "Engulfing reversal"),
    "CS-002": ("inside-bar-breakout", "Candlestick patterns", "Inside bar breakout"),
    "CS-003": ("pin-bar-rejection", "Candlestick patterns", "Pin bar rejection"),
    "SD-001": ("supply-demand-zone", "Supply and demand", "Demand / supply zone"),
    "ORB-001": ("opening-range-breakout", "Opening range", "Opening range breakout"),
    "ORB-002": ("orb-retest", "Opening range", "Opening range retest"),
    "ORB-003": ("orb-failed", "Opening range", "Failed opening range breakout"),
    "ATPS-001": ("atps-stocks", "Existing ATPS (frozen v1.0)", "Adaptive trend pullback (stocks)"),
    "ATPS-002": ("atps-index", "Existing ATPS (frozen v1.0)", "Adaptive trend pullback (index)"),
}
BY_ID: Dict[str, dict] = {sid: {"code": code, "concept": concept, "title": title, "template": sid in TEMPLATES} for code, (sid, concept, title) in LIBRARY.items()}


def entries() -> List[dict]:
    return [{"code": code, "strategy_id": sid, "concept": concept, "title": title, "template": sid in TEMPLATES} for code, (sid, concept, title) in LIBRARY.items()]
