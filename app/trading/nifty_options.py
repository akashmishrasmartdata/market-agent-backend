"""
NIFTY Options 5-Layer: one strategy for NIFTY options only (the owner's design of 22 Dec 2026).

The analysis is split into five layers; each one says what it found and why, and a trade needs every layer:

  Layer 1  market direction, 15-minute chart: market structure, EMA 9 / 21 / 50, VWAP, the market regime, SMC
           -> BULLISH / BEARISH / SIDEWAYS / CHOPPY
  Layer 2  opportunity, 5-minute chart: one of three setups (below)            -> POTENTIAL BUY / POTENTIAL SELL / NO TRADE
  Layer 3  entry timing, 1-minute chart: candle confirmation, momentum or rejection, volume expansion, stop distance
           -> ENTRY READY / WAIT / REJECT
  Layer 4  the option contract: CE for a rise, PE for a fall, at the money or one strike in the money, by delta,
           spread, open interest, premium and expiry                          -> ELIGIBLE OPTION CONTRACT / NO TRADE
  Layer 5  risk and cost: 1:2 planned on the premium, 0.5% of capital at risk, 30 minutes at most, charges and spread
           a small share of the risk; the AI's chances are recorded and used only after validation
           -> TRADE APPROVED / NO TRADE

The three setups (research priority from the owner's review), each with its own primary engines; the others in the
table support or are optional, and no setup needs every engine (all engines mandatory would fire late and rarely):

  trend_pullback   EMA + VWAP + volume + market structure: in the direction, a pullback to the 5m 21 EMA on lighter
                   volume that held the 50 EMA
  breakout_retest  price action + volume + liquidity: a 5m breakout on volume, retested, without a liquidity grab
                   against it (no sweep-and-fail at the level)
  sweep_reversal   liquidity + CHoCH + price action: the 5m swing low (high) swept, then a change of character or a
                   break of structure, back over the 5m 9 EMA. Also allowed when the 15m chart is sideways.

The rules are ordinary strategy rules (strategy.py) on NIFTY's futures (their volume and VWAP); the engine buys the
option. Version 1.0 numbers are named here; research decides whether any of it has an edge. None is assumed to.
Results are judged on the option premiums actually quoted (shadow outcomes on the contract's own 1-minute bars), never
on the index's points. Like every strategy it starts switched off, and with the validated-strategy gate on a switched-on
version is watched in shadow only until it passes VALIDATION on its own shadow record and its owner approves it.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

SID = "nifty-options-5layer"
NAME = "NIFTY Options 5-Layer"
UNDERLYING = "NIFTY"
IST = ZoneInfo("Asia/Kolkata")
L1_TF, L2_TF, L3_TF = "15m", "5m", "1m"

SETUPS = {
    "trend_pullback": "Trend pullback (EMA + VWAP + volume + market structure)",
    "breakout_retest": "Breakout and retest (price action + volume + liquidity)",
    "sweep_reversal": "Liquidity sweep reversal (liquidity + CHoCH + price action)",
}
# How each setup uses the engines (the owner's table; research decides the final configuration).
ENGINE_ROLES = {
    "ema": {"trend_pullback": "primary", "breakout_retest": "supporting", "sweep_reversal": "optional"},
    "volume": {"trend_pullback": "primary", "breakout_retest": "primary", "sweep_reversal": "supporting"},
    "market_structure": {"trend_pullback": "primary", "breakout_retest": "primary", "sweep_reversal": "primary"},
    "smart_money_concepts": {"trend_pullback": "supporting", "breakout_retest": "supporting", "sweep_reversal": "primary"},
    "fair_value_gap": {"trend_pullback": "supporting", "breakout_retest": "optional", "sweep_reversal": "supporting"},
    "liquidity": {"trend_pullback": "supporting", "breakout_retest": "primary", "sweep_reversal": "primary"},
    "price_action": {"trend_pullback": "primary", "breakout_retest": "primary", "sweep_reversal": "primary"},
    "volume_profile": {"trend_pullback": "supporting", "breakout_retest": "supporting", "sweep_reversal": "supporting"},
    "candlestick_patterns": {"trend_pullback": "supporting", "breakout_retest": "supporting", "sweep_reversal": "supporting"},
    "options_intelligence": {"trend_pullback": "required", "breakout_retest": "required", "sweep_reversal": "required"},
    "risk_management": {"trend_pullback": "required", "breakout_retest": "required", "sweep_reversal": "required"},
}

# Layer 4 and 5 (version 1.0): which contract may be bought, and how much of the risk the costs may take.
CONTRACT = {
    "strikes": ("ATM", "ITM1"),  # at the money, or one strike in the money
    "min_delta": 0.40, "max_delta": 0.75, "best_delta": 0.55,
    "max_spread_pct": 1.0,  # (ask - bid) / mid, %
    "min_oi_lots": 200,
    "min_premium": 20.0,  # rupees: under it the tick and the charges are too large a share
    "max_quote_age_s": 120,
}
MAX_COST_R = 0.25  # charges plus the spread paid, as a share of the premium at risk (the cost study's rule)
MAX_HOLD = 30
RISK_PCT = 0.5

# What its shadow record must show before its owner may approve it to paper-trade (all on option premiums, after
# costs, on sessions no research saw: the record starts when it is switched on).
VALIDATION = {"min_trades": 40, "min_sessions": 20, "min_profit_factor": 1.5, "max_p": 0.10, "max_drawdown_r": 20.0, "cost_stress": 1.5}


# --- the rules (plain dicts: strategy.py reads them; no import of it here, it imports this module) ------------------


def _i(ind: str, out: Optional[str] = None, **params) -> dict:
    d: Dict[str, Any] = {"ind": ind, "params": params}
    if out:
        d["out"] = out
    return d


def _c(left, op: str, right=None, **kw) -> dict:
    d = {"left": left, "op": op, **kw}
    if right is not None:
        d["right"] = right
    return d


def _on(o: Any, tf: str) -> Any:
    if isinstance(o, str):
        o = {"price": o}
    return {**o, "tf": tf}


def _f(text: str) -> dict:
    return {"formula": text}


def _all(*xs) -> dict:
    return {"all": list(xs)}


def _any(*xs) -> dict:
    return {"any": list(xs)}


LIQ = "strength=3, tolerance=0.15"
# 1 unless the 15m regime is choppy (code 4) / sideways (code 3): the same number on a market turned upside down
NOT_CHOPPY = 'min(abs(regime_state(out="regime") - 4), 1)'
NOT_SIDEWAYS = 'min(abs(regime_state(out="regime") - 3), 1)'
PA = "lookback=20, retest_bars=10, tolerance=0.25"


def layer1(sgn: int) -> Dict[str, dict]:
    """Layer 1 on the 15-minute chart: every part must agree for BULLISH (sgn 1) or BEARISH (sgn -1)."""
    gt = "gt" if sgn > 0 else "lt"
    tf = L1_TF
    return {
        "Market structure: higher highs and lows" if sgn > 0 else "Market structure: lower highs and lows": _c(_on(_i("structure", "trend"), tf), gt, 0),
        "EMA 9 > 21 > 50" if sgn > 0 else "EMA 9 < 21 < 50": _all(_c(_on(_i("ema", period=9), tf), gt, _on(_i("ema", period=21), tf)),
                                                                   _c(_on(_i("ema", period=21), tf), gt, _on(_i("ema", period=50), tf))),
        "Price above VWAP" if sgn > 0 else "Price below VWAP": _c(_on("close", tf), gt, _on(_i("vwap", "vwap"), tf)),
        "Regime not against it, not choppy": _all(_c(_on(_i("regime_state", "bias"), tf), "gte" if sgn > 0 else "lte", 0),
                                                  _c(_on(_f(NOT_CHOPPY), tf), "gt", 0.5),
                                                  _c(_on(_i("chop", period=14), tf), "lte", 61.8)),
        "SMC: no market structure shift against it (4 bars)": _c(_on(_f(f'highest(smc(strength=3, displacement=1.5, out="{"mss_down" if sgn > 0 else "mss_up"}"), 4)'), tf), "lt", 0.5),
    }


def sideways() -> Dict[str, dict]:
    """The 15-minute regime itself reads sideways (ADX under 20, not choppy): only sweep reversals are allowed."""
    tf = L1_TF
    return {"Regime: sideways (ADX under 20)": _c(_on(_f(NOT_SIDEWAYS), tf), "lt", 0.5),
            "Not choppy": _c(_on(_i("chop", period=14), tf), "lte", 61.8)}


def layer2(sgn: int) -> Dict[str, Dict[str, dict]]:
    """Layer 2 on the 5-minute chart: each setup's conditions (all of a setup's must hold)."""
    tf = L2_TF
    gt = "gt" if sgn > 0 else "lt"
    up = sgn > 0
    pull = (_f("(lowest(low, 6) - ema(21)) / atr(14)") if up else _f("(ema(21) - highest(high, 6)) / atr(14)"))
    held = (_f("lowest(close, 6) - ema(50)") if up else _f("ema(50) - highest(close, 6)"))
    return {
        "trend_pullback": {
            "5m structure with it": _c(_on(_i("structure", "trend"), tf), gt, 0),
            "5m EMA 9 beyond 21": _c(_on(_i("ema", period=9), tf), gt, _on(_i("ema", period=21), tf)),
            "Pullback came to the 21 EMA (within 0.3 ATR)": _c(_on(pull, tf), "lte", 0.3),
            "Held the 50 EMA": _c(_on(held, tf), "gt", 0),
            "5m price beyond VWAP": _c(_on("close", tf), gt, _on(_i("vwap", "vwap"), tf)),
            "Pullback on lighter volume": _c(_on(_f("avg(prev(volume, 1), 5) / avg(prev(volume, 6), 20)"), tf), "lt", 1),
        },
        "breakout_retest": {
            ("Breakout retested (3 bars)" if up else "Breakdown retested (3 bars)"):
                _c(_on(_f(f'highest(price_action({PA}, out="{"retest_up" if up else "retest_down"}"), 3)'), tf), "gte", 0.5),
            "Volume 1.5x usual in the last hour": _c(_on(_f("highest(rvol(20), 12)"), tf), "gte", 1.5),
            "No liquidity grab against it (3 bars)": _c(_on(_f(f'highest(liquidity({LIQ}, out="{"bsl_swept" if up else "ssl_swept"}"), 3)'), tf), "lt", 0.5),
            "5m structure not against it": _c(_on(_i("structure", "trend"), tf), "gte" if up else "lte", 0),
        },
        "sweep_reversal": {
            ("Swing low swept (6 bars)" if up else "Swing high swept (6 bars)"):
                _c(_on(_f(f'highest(liquidity({LIQ}, out="{"ssl_swept" if up else "bsl_swept"}"), 6)'), tf), "gte", 0.5),
            "Then CHoCH or BOS with it": _any(_c(_on(_f(f'highest(structure(strength=3, out="{"choch_up" if up else "choch_down"}"), 6)'), tf), "gte", 0.5),
                                              _c(_on(_f(f'highest(structure(strength=3, out="{"bos_up" if up else "bos_down"}"), 3)'), tf), "gte", 0.5)),
            "Back beyond the 5m 9 EMA": _c(_on("close", tf), gt, _on(_i("ema", period=9), tf)),
        },
    }


def layer3(sgn: int) -> Dict[str, dict]:
    """Layer 3 on the 1-minute chart: the entry candle."""
    up = sgn > 0
    return {
        "Confirmation candle": _all(_c("close", "gt" if up else "lt", "open"),
                                    _c(_f("(close - low) / (high - low)") if up else _f("(high - close) / (high - low)"), "gte", 0.5)),
        "Momentum or rejection": _any(_c(_f("close - highest(prev(high, 1), 3)") if up else _f("lowest(prev(low, 1), 3) - close"), "gt", 0),
                                      _c(_f("(min(open, close) - low) / atr(14)") if up else _f("(high - max(open, close)) / atr(14)"), "gte", 0.3)),
        "Volume expansion (1.2x)": _c(_i("rvol", period=20), "gte", 1.2),
    }


STOP_DIST = "(close - lowest(low, 5)) / atr(14)"
STOP_DIST_SHORT = "(highest(high, 5) - close) / atr(14)"


def layer3_stop(sgn: int) -> Dict[str, dict]:
    """Layer 3's REJECT part: the stop (the last 5 one-minute bars' extreme) 0.5-3 ATR away, the price not stretched."""
    up = sgn > 0
    return {
        "Stop distance at least 0.5 ATR": _c(_f(STOP_DIST if up else STOP_DIST_SHORT), "gte", 0.5),
        "Stop distance at most 3 ATR": _c(_f(STOP_DIST if up else STOP_DIST_SHORT), "lte", 3.0),
        "Not stretched (within 2 ATR of the 1m 21 EMA)": _c(_f("(close - ema(21)) / atr(14)") if up else _f("(ema(21) - close) / atr(14)"), "lte", 2.0),
    }


def entry_rule(sgn: int) -> dict:
    l1, l2 = layer1(sgn), layer2(sgn)
    setups = [_all(*l2[k].values()) for k in SETUPS]
    with_direction = _all(*l1.values(), _any(*setups))
    in_range = _all(*sideways().values(), _all(*l2["sweep_reversal"].values()))
    return _all(_any(with_direction, in_range), *layer3(sgn).values(), *layer3_stop(sgn).values())


DEFINITION = {
    "name": NAME,
    "description": ("NIFTY options only, in five layers: the 15m direction (structure, EMA 9/21/50, VWAP, regime, SMC), one of three 5m setups "
                    "(trend pullback, breakout and retest, liquidity sweep reversal), the 1m entry candle (confirmation, momentum or rejection, "
                    "volume expansion, stop 0.5-3 ATR), then the option contract (ATM or one strike ITM by delta, spread, OI and premium) and the "
                    "risk (1:2 on the premium, 0.5% at risk, 30 minutes at most, costs at most 0.25R). Research version 1.0: judged on the "
                    "option premiums, not the index's points."),
    "timeframe": L3_TF, "instruments": "index", "direction": "both", "holding": "intraday",
    "session_start": "09:30", "session_end": "14:30", "avoid_tags": ["event", "anomaly"],
    "long_entry": entry_rule(1), "short_entry": entry_rule(-1),
    "stop": {"type": "indicator", "value": 0, "operand": _f("lowest(low, 5) - 0.1 * atr(14)"), "short_operand": _f("highest(high, 5) + 0.1 * atr(14)")},
    "target": {"type": "rr", "value": 2}, "min_rr": 2, "max_hold_minutes": MAX_HOLD, "models": "off",
}


def handles(sid: Optional[str]) -> bool:
    return sid == SID


# --- Layer 4: the contract ---------------------------------------------------------------------------------------------


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def legs_from_chain(ch: dict, underlying: str, side: str, expiry: str, n_itm: int = 1) -> List[dict]:
    """The at-the-money contract and the next n_itm strikes in the money (calls under the money for a rise, puts over
    it for a fall), in the format view.option_for gives, plus "moneyness"."""
    rows = sorted(ch.get("rows") or [], key=lambda r: r["strike"])
    strikes = [r["strike"] for r in rows]
    atm = (ch.get("summary") or {}).get("atm_strike")
    if atm not in strikes:
        return []
    i = strikes.index(atm)
    steps = [b - a for a, b in zip(strikes, strikes[1:]) if b > a]
    kind = "CE" if side == "long" else "PE"
    picks = [(atm, "ATM")] + [(strikes[i - k] if side == "long" else strikes[i + k], f"ITM{k}") for k in range(1, n_itm + 1)
                              if (0 <= i - k if side == "long" else i + k < len(strikes))]
    out = []
    for strike, money in picks:
        row = next(r for r in rows if r["strike"] == strike)
        leg = row["ce" if side == "long" else "pe"] or {}
        if not leg.get("key"):
            continue
        out.append({"key": leg["key"], "symbol": f"{underlying} {expiry} {strike:g} {kind}", "lot": int(ch.get("lot_size") or 0), "premium": leg.get("ltp"),
                    "delta": abs(_num(leg.get("delta")) or 0.0) or None, "iv": leg.get("iv"), "expiry": expiry, "strike": strike, "oi": leg.get("oi"),
                    "chain_volume": leg.get("volume"), "theta": leg.get("theta"), "gamma": leg.get("gamma"), "vega": leg.get("vega"), "kind": kind,
                    "bid": leg.get("bid"), "ask": leg.get("ask"), "spot": (ch.get("summary") or {}).get("spot"), "step": min(steps) if steps else None,
                    "chain_as_of": ch.get("as_of"), "moneyness": money})
    return out


async def legs(options, underlying: str, side: str, today=None) -> List[dict]:
    """The candidates for Layer 4 from the live chain: the nearest expiry after today (an expiring contract's premium
    moves too fast for these stops: that is the expiry risk), at the money and one strike in the money."""
    if options is None:
        return []
    info = await options.expiries(underlying)
    day = today or datetime.now(IST).date()
    exps = [e for e in info["expiries"] if datetime.fromisoformat(e["date"]).date() > day] or info["expiries"]
    if not exps:
        return []
    ch = await options.chain(underlying, exps[0]["date"])
    return legs_from_chain(ch, underlying, side, exps[0]["date"], n_itm=len(CONTRACT["strikes"]) - 1)


def judge_leg(leg: dict, quote: Optional[dict] = None, now: Optional[float] = None) -> dict:
    """One contract against Layer 4's rules: {"ok", "why" (the failed rules), "spread_pct", "oi_lots", ...}."""
    q = quote or {}
    bid, ask = _num(q.get("bid", leg.get("bid"))), _num(q.get("ask", leg.get("ask")))
    ltp = _num(q.get("ltp", leg.get("premium")))
    lot = int(leg.get("lot") or 0)
    delta = _num(leg.get("delta"))
    oi = _num(leg.get("oi"))
    mid = (bid + ask) / 2 if bid and ask and ask >= bid else None
    spread = 100 * (ask - bid) / mid if mid else None
    oi_lots = oi / lot if oi is not None and lot else None
    prem = ask or ltp
    why = []
    if not bid or not ask:
        why.append("no two-sided quote")
    elif spread is not None and spread > CONTRACT["max_spread_pct"]:
        why.append(f"spread {spread:.2f}% (most {CONTRACT['max_spread_pct']:g}%)")
    if delta is None:
        why.append("no delta in the chain")
    elif not CONTRACT["min_delta"] <= delta <= CONTRACT["max_delta"]:
        why.append(f"delta {delta:.2f} (needs {CONTRACT['min_delta']:g}-{CONTRACT['max_delta']:g})")
    if oi_lots is None:
        why.append("no open interest")
    elif oi_lots < CONTRACT["min_oi_lots"]:
        why.append(f"open interest {oi_lots:,.0f} lots (needs {CONTRACT['min_oi_lots']})")
    if prem is None or prem < CONTRACT["min_premium"]:
        why.append(f"premium ₹{prem or 0:,.2f} (needs ₹{CONTRACT['min_premium']:g})")
    t = _num(q.get("time"))
    if now is not None and t and now - t > CONTRACT["max_quote_age_s"]:
        why.append(f"quote {now - t:.0f} s old")
    return {"symbol": leg.get("symbol"), "strike": leg.get("strike"), "kind": leg.get("kind"), "moneyness": leg.get("moneyness"), "delta": delta,
            "iv": _num(leg.get("iv")), "theta": _num(leg.get("theta")), "gamma": _num(leg.get("gamma")), "vega": _num(leg.get("vega")),
            "premium": prem, "bid": bid, "ask": ask, "spread_pct": None if spread is None else round(spread, 3),
            "oi_lots": None if oi_lots is None else round(oi_lots), "expiry": leg.get("expiry"), "ok": not why, "why": why}


def pick_contract(cands: List[dict], quotes: Optional[Dict[str, dict]] = None, now: Optional[float] = None) -> dict:
    """Layer 4: the eligible contract whose delta is nearest the best (0.55), the tighter spread breaking a tie;
    {"verdict": ELIGIBLE OPTION CONTRACT | NO TRADE, "chosen": the leg or None, "considered": [judgements]}."""
    seen = []
    for leg in cands:
        j = judge_leg(leg, (quotes or {}).get(leg.get("key")), now)
        seen.append((j, leg))
    ok = [(j, leg) for j, leg in seen if j["ok"]]
    ok.sort(key=lambda x: (abs((x[0]["delta"] or 0) - CONTRACT["best_delta"]), x[0]["spread_pct"] or 0))
    chosen = ok[0][1] if ok else None
    why = "" if chosen else ("no contract in the chain" if not seen else "; ".join(f"{j['moneyness']}: {', '.join(j['why'])}" for j, _ in seen))
    return {"verdict": "ELIGIBLE OPTION CONTRACT" if chosen else "NO TRADE", "chosen": chosen, "considered": [j for j, _ in seen], "why": why}


def layer5(cost_r: Optional[float], rr: Optional[float], hold: Optional[int], risk_pct: Optional[float], governance: Optional[dict] = None) -> dict:
    """Layer 5 on the numbers the engine worked out: the costs' share of the risk, the planned reward to risk, the
    holding time and the risk a trade. The AI's chances are not used until the strategy is validated."""
    checks = []

    def add(name: str, ok: bool, text: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "text": text})

    add("Charges and spread", cost_r is not None and cost_r <= MAX_COST_R,
        f"{cost_r:.2f}R of the risk (most {MAX_COST_R:g}R)" if cost_r is not None else "not worked out")
    add("Planned reward to risk", rr is not None and rr >= 1.999, f"1:{rr:.2f} (needs 1:2)" if rr is not None else "not worked out")
    add("Holding time", hold is not None and hold <= MAX_HOLD, f"{hold} minutes at most (limit {MAX_HOLD})" if hold is not None else "not set")
    add("Risk a trade", risk_pct is not None and risk_pct <= RISK_PCT + 1e-9, f"{risk_pct:g}% of capital (most {RISK_PCT:g}%)" if risk_pct is not None else "not set")
    ok = all(c["ok"] for c in checks)
    g = governance or {}
    return {"verdict": "TRADE APPROVED" if ok else "NO TRADE", "checks": checks,
            "ai": "Target, stop and false-breakout chances are recorded only: the AI is used after this strategy is validated.",
            "mode": g.get("mode"), "governance": g.get("why")}


# --- the readout: every layer at the last finished bar --------------------------------------------------------------------


def _eval(cond: dict, f, i: int = -1) -> Optional[bool]:
    from . import strategy as strategies

    try:
        v = strategies.evaluate(strategies.norm_cond(cond, "rule"), f, None)
    except Exception:  # noqa: BLE001 - a rule that cannot be read is unknown, never true
        return None
    if not len(v):
        return None
    return bool(v[i])


def _parts(conds: Dict[str, dict], f) -> List[dict]:
    return [{"check": name, "ok": _eval(c, f)} for name, c in conds.items()]


def direction(f) -> dict:
    """Layer 1's verdict at the last bar of a 1-minute frame (its 15m chart is built from it, finished bars only)."""
    bull, bear, side_ = _parts(layer1(1), f), _parts(layer1(-1), f), _parts(sideways(), f)
    chop_ok = _eval(_c(_on(_i("chop", period=14), L1_TF), "lte", 61.8), f)
    not_choppy = _eval(_c(_on(_f(NOT_CHOPPY), L1_TF), "gt", 0.5), f)
    if all(p["ok"] for p in bull):
        verdict = "BULLISH"
    elif all(p["ok"] for p in bear):
        verdict = "BEARISH"
    elif chop_ok is False or not_choppy is False:
        verdict = "CHOPPY"
    else:
        verdict = "SIDEWAYS"
    return {"verdict": verdict, "bullish": bull, "bearish": bear, "sideways": side_, "range_trades": all(p["ok"] for p in side_),
            "chart": L1_TF}


def readout(f) -> dict:
    """Layers 1-3 at the last finished bar, for both sides: what the strategy sees now and why."""
    l1 = direction(f)
    sides = []
    if l1["verdict"] == "BULLISH":
        sides = [("long", 1)]
    elif l1["verdict"] == "BEARISH":
        sides = [("short", -1)]
    elif l1["range_trades"]:
        sides = [("long", 1), ("short", -1)]
    l2 = {"verdict": "NO TRADE", "side": None, "setups": {}, "chart": L2_TF,
          "why": {"CHOPPY": "the 15m chart is choppy: no trade", "SIDEWAYS": "no direction on the 15m chart"}.get(l1["verdict"], "")}
    for side, sgn in sides:
        allowed = list(SETUPS) if l1["verdict"] in ("BULLISH", "BEARISH") else ["sweep_reversal"]
        found = {}
        for k in allowed:
            parts = _parts(layer2(sgn)[k], f)
            found[k] = {"name": SETUPS[k], "ok": all(p["ok"] for p in parts), "parts": parts}
        l2["setups"][side] = found
        hit = [k for k, v in found.items() if v["ok"]]
        if hit and l2["side"] is None:
            l2.update({"verdict": "POTENTIAL BUY" if side == "long" else "POTENTIAL SELL", "side": side, "found": hit, "why": ""})
    if l2["side"] is None and sides and not l2["why"]:
        l2["why"] = "none of the setups is complete on the 5m chart"
    l3 = {"verdict": "WAIT", "chart": L3_TF, "parts": [], "why": "no setup to time yet"}
    if l2["side"]:
        sgn = 1 if l2["side"] == "long" else -1
        parts, guard = _parts(layer3(sgn), f), _parts(layer3_stop(sgn), f)
        if not all(p["ok"] for p in guard):
            l3 = {"verdict": "REJECT", "chart": L3_TF, "parts": parts + guard, "why": "; ".join(p["check"] for p in guard if not p["ok"]) + ": not met"}
        elif all(p["ok"] for p in parts):
            l3 = {"verdict": "ENTRY READY", "chart": L3_TF, "parts": parts + guard, "why": ""}
        else:
            l3 = {"verdict": "WAIT", "chart": L3_TF, "parts": parts + guard, "why": "waiting for: " + ", ".join(p["check"] for p in parts if not p["ok"])}
    return {"layer1": l1, "layer2": l2, "layer3": l3, "bar_time": float(f.t[-1]) if f.n else None}


def setups_now(f, side: str) -> List[str]:
    """The setups complete at the last bar on this side (recorded with each decision, so results split by setup)."""
    sgn = 1 if side == "long" else -1
    return [k for k in SETUPS if all(p["ok"] for p in _parts(layer2(sgn)[k], f))]


# --- validation on its own shadow record (option premiums) ------------------------------------------------------------------


def _stats(rs: List[float], days: List[str]) -> dict:
    n = len(rs)
    if not n:
        return {"trades": 0}
    wins, losses = [x for x in rs if x > 0], [-x for x in rs if x < 0]
    eq, peak, dd = 0.0, 0.0, 0.0
    for x in rs:
        eq += x
        peak = max(peak, eq)
        dd = max(dd, peak - eq)
    by: Dict[str, float] = {}
    for x, d in zip(rs, days):
        by[d] = by.get(d, 0.0) + x
    m = sum(rs) / n
    g = len(by)
    p = None
    if g > 1:
        # one-sided p of the mean > 0, clustered by session (each session's sum of R)
        se = math.sqrt(sum((v - m * sum(1 for d2 in days if d2 == d)) ** 2 for d, v in by.items())) / n * math.sqrt(g / (g - 1))
        p = 0.0 if se == 0 and m > 0 else (1.0 if se == 0 else 0.5 * math.erfc((m / se) / math.sqrt(2)))
    return {"trades": n, "sessions": g, "avg_net_r": round(m, 4), "total_net_r": round(sum(rs), 3), "win_rate": round(len(wins) / n, 4),
            "profit_factor": round(sum(wins) / sum(losses), 3) if losses else None, "max_drawdown_r": round(dd, 3), "p_avg_gt0": None if p is None else round(p, 5)}


def option_net(r: dict, stress: float = 1.0) -> Optional[float]:
    """A shadow row's result on the option premium after costs (costs times `stress`); None when it was not priced."""
    g = r.get("option_gross_r")
    if g is None:
        return None
    return float(g) - stress * float(r.get("option_cost_r") or 0.0)


def validation(rows: List[dict], version: Optional[int] = None) -> dict:
    """Its shadow record against VALIDATION, on option premiums after costs: collecting, failed or passed (then its owner
    may approve it). Every setup is reported apart; a setup is not a pass on its own here (the strategy is)."""
    mine = [r for r in rows if version is None or str(r.get("version")) == str(version)]
    priced = [r for r in mine if option_net(r) is not None]
    rs, days = [option_net(r) for r in priced], [str(r.get("day")) for r in priced]
    st = _stats(rs, days)
    stress = [option_net(r, VALIDATION["cost_stress"]) for r in priced]
    st["avg_net_r_costs_x1_5"] = round(sum(stress) / len(stress), 4) if stress else None
    by_setup = {}
    for k in SETUPS:
        sub = [r for r in priced if k in (r.get("setups") or [])]
        by_setup[k] = {"name": SETUPS[k], **_stats([option_net(r) for r in sub], [str(r.get("day")) for r in sub])}
    under = [r for r in mine if r.get("r") is not None]
    st_under = _stats([float(r["r"]) for r in under], [str(r.get("day")) for r in under])
    v = VALIDATION
    fails = []
    if st["trades"] < v["min_trades"] or (st.get("sessions") or 0) < v["min_sessions"]:
        state = "collecting"
        why = f"{st['trades']} of {v['min_trades']} priced trades, {st.get('sessions') or 0} of {v['min_sessions']} sessions"
    else:
        if not st["avg_net_r"] > 0:
            fails.append(f"average {st['avg_net_r']:+.2f}R after costs (needs above 0)")
        if (st["p_avg_gt0"] or 1) > v["max_p"]:
            fails.append(f"p {st['p_avg_gt0']} (needs at most {v['max_p']})")
        if (st["profit_factor"] or 0) < v["min_profit_factor"]:
            fails.append(f"profit factor {st['profit_factor']} (needs {v['min_profit_factor']})")
        if st["max_drawdown_r"] >= v["max_drawdown_r"]:
            fails.append(f"drawdown {st['max_drawdown_r']}R (under {v['max_drawdown_r']:g}R = 10% at 0.5% a trade)")
        if not (st["avg_net_r_costs_x1_5"] or 0) > 0:
            fails.append(f"costs x1.5: {st['avg_net_r_costs_x1_5']:+.2f}R (needs above 0)")
        state = "failed" if fails else "passed"
        why = "; ".join(fails) if fails else "every gate passed on option premiums after costs: awaiting the owner's approval"
    return {"state": state, "why": why, "gates": v, "option_premiums": st, "by_setup": by_setup, "underlying_points": st_under,
            "unpriced": len(mine) - len(priced), "version": version,
            "note": "Shadow trades are would-be trades on live option quotes: no fill or queue is real. The underlying's points are shown "
                    "apart and are never evidence of option profits."}
