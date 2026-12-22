"""
Options intelligence engine (index options; live only: past option chains are not available to this app).

From the live option chain (app/market/options.py) and the futures' quote:
- positioning: put-call ratio (OI and volume), max pain and the futures' distance from it, OI support and resistance;
- OI build-up of the futures from today's price change and open interest change: LONG_BUILDUP (price up, OI up),
  SHORT_BUILDUP (down, up), SHORT_COVERING (up, down), LONG_UNWINDING (down, down); and of the options near the money
  (calls written vs puts written);
- volatility: at-the-money IV, the skew (out-of-the-money put IV minus call IV, two strikes away), the expected move,
  and the IV percentile against the ATM IVs recorded on earlier days (none until enough days are recorded);
- the contract check before a trade: a live two-sided quote, the bid-ask spread, traded today, open interest, the quote's
  age. An option failing it is not traded (engine.decide).

The index's own move is not the option's: a 20-point move in Nifty is about delta × 20 points of premium, less theta.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Dict, List, Optional

from .base import IST, LIVE_ONLY, Module, num

MAX_SPREAD_PCT = 5.0  # of the mid price
MIN_OI_LOTS = 100  # open interest, in lots (the chain gives units)
MAX_QUOTE_AGE_S = 120  # the last trade's age while the market is open
MAX_BOOK_AGE_S = 15  # the bid and ask's own age (when they were read), apart from the last trade's
MAX_STRIKE_STEPS = 1.5  # an "at-the-money" strike further than this many strike steps from the spot: the chain is stale
EXPIRY_RISK_DAYS = (1.0, 3.0)  # under 1 day to expiry: high (and the expiry day itself is not traded); under 3: elevated
SKEW_STRIKES = 2
IV_MIN_DAYS = 20  # recorded days before an IV percentile is given


def buildup(price_change: Optional[float], oi_change: Optional[float]) -> Optional[str]:
    if price_change is None or oi_change is None or price_change == 0 or oi_change == 0:
        return None
    if price_change > 0:
        return "LONG_BUILDUP" if oi_change > 0 else "SHORT_COVERING"
    return "SHORT_BUILDUP" if oi_change > 0 else "LONG_UNWINDING"


def skew(rows: List[dict], atm: float, k: int = SKEW_STRIKES) -> Optional[float]:
    strikes = [r["strike"] for r in rows]
    if atm not in strikes:
        return None
    i = strikes.index(atm)
    if i - k < 0 or i + k >= len(rows):
        return None
    put_iv, call_iv = rows[i - k]["pe"].get("iv") or 0, rows[i + k]["ce"].get("iv") or 0
    return num(put_iv - call_iv) if put_iv > 0 and call_iv > 0 else None


def near_money_writing(rows: List[dict], atm: float, k: int = 3) -> dict:
    near = [r for r in rows if abs(r["strike"] - atm) <= k * _step(rows)]
    ce = sum(r["ce"].get("chg_oi") or 0 for r in near)
    pe = sum(r["pe"].get("chg_oi") or 0 for r in near)
    view = None
    if ce > 0 and ce > 1.5 * max(pe, 0):
        view = "CALL_WRITING (resistance building: bearish lean)"
    elif pe > 0 and pe > 1.5 * max(ce, 0):
        view = "PUT_WRITING (support building: bullish lean)"
    return {"ce_oi_added": ce, "pe_oi_added": pe, "view": view}


def _step(rows: List[dict]) -> float:
    ks = sorted(r["strike"] for r in rows)
    d = [b - a for a, b in zip(ks, ks[1:]) if b > a]
    return min(d) if d else 50.0


def iv_percentile(history: Dict[str, float], iv: Optional[float]) -> Optional[float]:
    vals = [float(v) for v in history.values() if v]
    if iv is None or len(vals) < IV_MIN_DAYS:
        return None
    return num(100 * sum(1 for v in vals if v <= iv) / len(vals), 1)


def check_contract(leg: dict, lot_size: Optional[int] = None, expiry: Optional[str] = None, now: Optional[float] = None,
                   market_open: bool = True, spot: Optional[float] = None, strike: Optional[float] = None,
                   step: Optional[float] = None, kind: Optional[str] = None) -> dict:
    """Whether an option can be traded on its quote: {ok, failed: [why], spread_pct, oi_lots}. Fail-closed: anything
    missing (the key, a price, the bid or ask, the quote's time, the lot size, the expiry) rejects it, as an invalid one
    does. `leg`: key, ltp, bid, ask, oi (in units: Upstox reports option open interest in quantity, so it is divided
    by the lot size), volume, time (the last trade, epoch seconds)."""
    failed: List[str] = []
    t_now = now or time.time()
    ltp, bid, ask = leg.get("ltp") or 0, leg.get("bid") or 0, leg.get("ask") or 0
    spread = None
    if not leg.get("key"):
        failed.append("no instrument key (invalid contract)")
    lot = int(lot_size or 0) if str(lot_size or "").replace(".", "", 1).isdigit() else 0
    if lot <= 0 or (lot_size is not None and float(lot_size) != lot):
        failed.append(f"invalid lot size ({lot_size!r})")
    if not expiry:
        failed.append("no expiry date")
    else:
        try:
            exp = datetime.fromisoformat(str(expiry)[:10]).date()
            if exp < datetime.fromtimestamp(t_now, IST).date():
                failed.append(f"expired contract ({exp.isoformat()})")
        except ValueError:
            failed.append(f"invalid expiry {expiry!r}")
    if ltp <= 0:
        failed.append("no traded price")
    if bid <= 0 or ask <= 0:
        failed.append("no two-sided quote (bid and ask)")
    elif ask < bid:
        failed.append("crossed quote (ask under bid)")
    else:
        mid = (bid + ask) / 2
        spread = 100 * (ask - bid) / mid if mid > 0 else None
        if spread is None or spread > MAX_SPREAD_PCT:
            failed.append(f"bid-ask spread {spread or 0:.1f}% of the price (over {MAX_SPREAD_PCT:g}%)")
    oi = leg.get("oi")
    oi_lots = (float(oi) / lot) if oi is not None and lot > 0 else None
    if oi_lots is None:
        failed.append("no open interest figure")
    elif oi_lots < MIN_OI_LOTS:
        failed.append(f"open interest {oi_lots:,.0f} lots (under {MIN_OI_LOTS:,})")
    if market_open:
        if leg.get("volume") is None:
            failed.append("no volume figure")
        elif (leg.get("volume") or 0) <= 0:
            failed.append("not traded today")
        t = leg.get("time")
        if not t:
            failed.append("no quote time: its freshness cannot be checked")
        elif t_now - float(t) > MAX_QUOTE_AGE_S:
            failed.append(f"stale price: last trade {int(t_now - float(t))} s ago")
        qt = leg.get("quote_time")
        if qt is not None and t_now - float(qt) > MAX_BOOK_AGE_S:
            failed.append(f"stale bid and ask: read {int(t_now - float(qt))} s ago (most {MAX_BOOK_AGE_S} s)")
    out = {"ok": not failed, "failed": failed, "spread_pct": num(spread, 2), "oi_lots": num(oi_lots, 0),
           "trade_age_s": num(t_now - float(leg["time"]), 0) if leg.get("time") else None,
           "quote_age_s": num(t_now - float(leg["quote_time"]), 0) if leg.get("quote_time") is not None else None}
    # The strike against the spot: an at-the-money pick far from the spot means the chain (or the spot) is stale.
    if strike is not None and spot:
        stp = float(step or 0) or 50.0
        dist = (float(strike) - float(spot)) / stp
        itm = (dist < 0) if kind == "CE" else (dist > 0) if kind == "PE" else None
        out["moneyness"] = {"strike": num(strike), "spot": num(spot), "steps_from_spot": num(dist, 2), "step": num(stp),
                            "label": "ATM" if abs(dist) <= 0.5 else ("ITM" if itm else "OTM") if itm is not None else None}
        if abs(dist) > MAX_STRIKE_STEPS:
            failed.append(f"strike {float(strike):g} is {abs(dist):.1f} strikes from the spot {float(spot):,.1f}: not at the money (stale chain?)")
    # Expiry risk: time decay and gamma grow fast in the last days; the expiry day itself is not traded.
    if expiry:
        try:
            end = datetime.fromisoformat(str(expiry)[:10]).replace(hour=15, minute=30, tzinfo=IST).timestamp()
            dte = max(0.0, (end - t_now) / 86400)
            risk = "high" if dte < EXPIRY_RISK_DAYS[0] else "elevated" if dte < EXPIRY_RISK_DAYS[1] else "normal"
            out["expiry_risk"] = {"days_to_expiry": num(dte, 2), "level": risk}
            if datetime.fromisoformat(str(expiry)[:10]).date() == datetime.fromtimestamp(t_now, IST).date():
                failed.append("expiry day: the contract expires today (its premium decays to its intrinsic value by the close)")
        except ValueError:
            pass
    out["ok"] = not failed
    return out


def depth_check(levels: List[tuple], qty: float, side: str = "buy") -> dict:
    """The order's quantity against the visible depth on the side it takes (the asks for a buy): {ok, best_qty,
    depth_qty, levels, avg_fill, worst_price}. Fail-closed: no depth, or an order larger than the 5 levels shown."""
    lv = [(float(p), float(q)) for p, q in (levels or []) if p and q and float(p) > 0 and float(q) > 0]
    if not lv:
        return {"ok": False, "why": "no order book depth: the fill cannot be checked", "depth_qty": 0, "best_qty": 0}
    total = sum(q for _, q in lv)
    left, cost, worst = float(qty), 0.0, lv[0][0]
    for p, q in lv:
        take = min(left, q)
        cost += take * p
        left -= take
        worst = p
        if left <= 0:
            break
    filled = float(qty) - max(left, 0.0)
    out = {"ok": left <= 0, "qty": float(qty), "best_qty": lv[0][1], "depth_qty": total, "levels": len(lv),
           "avg_fill": num(cost / filled, 2) if filled else None, "worst_price": num(worst, 2),
           "walks_levels": float(qty) > lv[0][1]}
    if left > 0:
        out["why"] = f"order of {qty:,.0f} is over the {total:,.0f} shown on {len(lv)} level(s) of the {'asks' if side == 'buy' else 'bids'}"
    return out


def premium_economics(premium: float, bid: Optional[float], ask: Optional[float], charges_pu: float, risk_pu: float,
                      theta: Optional[float] = None, hold_minutes: Optional[float] = None) -> dict:
    """What an option trade costs on its premium before the market moves, per unit and in R (risk_pu = the premium at
    risk a unit): half the spread paid on the way in and again on the way out, the charges, and the time decay over the
    longest hold (theta is per calendar day; a session's minutes count as that share of the day, a conservative
    reading). A report: the trade's stop and target are the strategy's."""
    mid = (bid + ask) / 2 if bid and ask and ask >= bid > 0 else None
    spread_cost = (ask - bid) if mid else None  # half in, half out
    decay = abs(float(theta)) * min(1.0, float(hold_minutes or 0) / 375.0) if theta else None
    total = sum(x for x in (spread_cost, charges_pu, decay) if x is not None)
    r = lambda x: num(x / risk_pu, 3) if x is not None and risk_pu else None  # noqa: E731
    return {"premium": num(premium, 2), "mid": num(mid, 2), "spread_cost_pu": num(spread_cost, 2), "charges_pu": num(charges_pu, 2),
            "theta_decay_pu": num(decay, 2), "total_pu": num(total, 2), "spread_r": r(spread_cost), "charges_r": r(charges_pu),
            "decay_r": r(decay), "total_r": r(total), "theta_known": theta is not None,
            "note": "Costs before the market moves; the outcome is judged on the premium (premium_outcome), not on the index."}


def premium_outcome(entry_premium: float, exit_premium: float, risk_pu: float, delta: Optional[float] = None,
                    underlying_move: Optional[float] = None, charges_pu: float = 0.0) -> dict:
    """A closed (or shadow) option trade judged on its premium: the net result a unit and in R, and against what the
    delta alone says the underlying's move was worth (the rest is time decay, IV change and the spread)."""
    gross = float(exit_premium) - float(entry_premium)
    net = gross - float(charges_pu or 0)
    implied = float(delta) * float(underlying_move) if delta is not None and underlying_move is not None else None
    return {"gross_pu": num(gross, 2), "net_pu": num(net, 2), "net_r": num(net / risk_pu, 3) if risk_pu else None,
            "delta_implied_pu": num(implied, 2), "decay_iv_spread_pu": num(gross - implied, 2) if implied is not None else None}


def analyse(chain: dict, future: Optional[dict] = None, iv_history: Optional[Dict[str, float]] = None) -> dict:
    """The chain read into the snapshot's options part. future: {ltp, prev_close, oi, prev_oi} of the futures (optional)."""
    s = chain.get("summary") or {}
    rows = chain.get("rows") or []
    atm = s.get("atm_strike")
    row = next((r for r in rows if r["strike"] == atm), None)
    fut_bu = None
    if future:
        pc = (future.get("ltp") or 0) - (future.get("prev_close") or 0) if future.get("prev_close") else None
        oc = (future.get("oi") or 0) - (future.get("prev_oi") or 0) if future.get("prev_oi") else None
        fut_bu = buildup(pc, oc)
    spot = s.get("spot")
    mp = s.get("max_pain")
    legs = {}
    try:  # the chain's own time stands for its quotes' (it has no per-quote time)
        chain_time = datetime.fromisoformat(chain["as_of"]).timestamp() if chain.get("as_of") else None
    except (TypeError, ValueError):
        chain_time = None
    if row:
        for side in ("ce", "pe"):
            leg = row[side]
            legs[side.upper()] = {"strike": atm, "ltp": leg.get("ltp"), "bid": leg.get("bid"), "ask": leg.get("ask"), "iv": leg.get("iv"),
                                  "delta": leg.get("delta"), "theta": leg.get("theta"), "oi": leg.get("oi"), "volume": leg.get("volume"),
                                  "check": check_contract({**leg, "time": chain_time}, chain.get("lot_size"), chain.get("expiry"))}
    return {
        "underlying": chain.get("underlying") or chain.get("name"), "expiry": chain.get("expiry"), "as_of": chain.get("as_of"), "lot_size": chain.get("lot_size"),
        "spot": spot, "atm_strike": atm, "pcr_oi": s.get("pcr_oi"), "pcr_volume": s.get("pcr_volume"), "max_pain": mp,
        "max_pain_gap_pct": num(100 * (spot - mp) / mp, 2) if spot and mp else None, "oi_support": s.get("support"), "oi_resistance": s.get("resistance"),
        "atm_iv": s.get("atm_iv"), "iv_skew": skew(rows, atm) if atm is not None else None, "iv_percentile": iv_percentile(iv_history or {}, s.get("atm_iv")),
        "iv_days_recorded": len(iv_history or {}), "expected_move": s.get("expected_move"), "expected_move_pct": s.get("expected_move_pct"),
        "days_to_expiry": s.get("days_to_expiry"), "futures_buildup": fut_bu, "near_money": near_money_writing(rows, atm) if atm is not None and rows else None,
        "atm_contracts": legs, "quality": LIVE_ONLY,
        "note": "the index's move is not the option's: about delta × the move in premium, less time decay",
    }


def _none(_f, _i) -> dict:  # options are read from the live chain, not from bars
    return {}


MODULE = Module(
    id="options_intelligence", label="Options intelligence", version="1.0", quality=LIVE_ONLY,
    description="Index options from the live chain: put-call ratio, max pain, OI support / resistance, OI build-up of the futures and near "
                "the money, ATM IV, IV skew, expected move, IV percentile (once enough days are recorded) and the contract check "
                "(spread, liquidity, stale price) every option trade must pass.",
    read=_none, features=lambda f, i: {}, rule=None,
    not_mandatory="past option chains are not available, so a rule on them could never be backtested; the contract check applies to every option trade anyway",
    per_bar=False,
)
