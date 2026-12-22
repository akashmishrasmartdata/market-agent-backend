"""
Smart money concepts engine, built on the market structure engine's swings:

- BOS / CHoCH: a close through the last confirmed swing, with the trend (break of structure) or against it (change of
  character), from the "structure" detector.
- Displacement: a bar whose body is at least `displacement` ATR and that closes in the outer 30% of its range.
- Market structure shift (MSS): a change of character made by a displacement (the breaking bar or one of the two before).
- Order blocks: the opposite-coloured bar just before a strong bar (a body of at least `displacement` ATR; unlike the
  displacement above, its close need not be in the outer 30% of its range); UNTESTED until the price comes back into it,
  TESTED after, gone once a close goes through it. One block a side is followed: a newer one replaces it.
- Breaker blocks: an order block the price closed through becomes a zone of the other side (a broken bullish block is
  resistance); a retest is a return into it that closes back out on the new side.
- Premium / discount / equilibrium: where the close sits in the dealing range between the last swing low and high.

There is no one accepted mathematical definition of these ideas: these are this app's, version 1.0, and a later
version is a new version (the version is kept with every decision).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from ..trading.indicators import Frame, P, reg
from . import incremental
from .base import AMBIGUOUS, EXACT, ANY, C, I, Module, latest, masked, side_of, val

STRENGTH = 3
DISPLACEMENT = 1.5
RECENT = 10


def _displacement(f: Frame, k: float) -> np.ndarray:
    a = f.get("atr", {"period": 14})
    body = f.close - f.open
    rng = f.high - f.low
    with np.errstate(invalid="ignore", divide="ignore"):
        pos = np.where(rng > 0, (f.close - f.low) / rng, 0.5)
        up = (body >= k * a) & (pos >= 0.7)
        dn = (-body >= k * a) & (pos <= 0.3)
    return np.where(up, 1.0, np.where(dn, -1.0, 0.0))


@reg("smc", "Smart money: displacement, MSS, premium / discount", "structure",
     [P("strength", STRENGTH, 1, 20, "Swing bars each side"), P("displacement", DISPLACEMENT, 0.5, 10, "Displacement body, in ATR")],
     outputs=(("displacement", "Displacement bar (+1 up, -1 down, 0 none)"), ("mss_up", "Market structure shift up"), ("mss_down", "Market structure shift down"),
              ("range_high", "Dealing range high (last swing high)"), ("range_low", "Dealing range low (last swing low)"),
              ("equilibrium", "Equilibrium (the range's middle)"), ("range_position", "Close in the range (0 low, 1 high)"),
              ("zone", "Zone (+1 premium, -1 discount, 0 at equilibrium)")),
     description="A displacement is a strong bar (body of N ATR, closing near its extreme). A market structure shift is a change of "
                 "character made by one. The dealing range runs from the last swing low to the last swing high: above its middle is "
                 "premium (sell side), below is discount (buy side).", warmup_bars=140)
def _smc(f: Frame, strength, displacement):
    p = {"strength": int(strength)}
    disp = _displacement(f, float(displacement))
    ch_u, ch_d = f.get("structure", p, "choch_up"), f.get("structure", p, "choch_down")
    recent_up = np.maximum.reduce([disp, np.r_[0, disp[:-1]], np.r_[0, 0, disp[:-2]]]) > 0 if f.n >= 2 else disp > 0
    recent_dn = np.minimum.reduce([disp, np.r_[0, disp[:-1]], np.r_[0, 0, disp[:-2]]]) < 0 if f.n >= 2 else disp < 0
    hi, lo = f.get("structure", p, "last_high"), f.get("structure", p, "last_low")
    with np.errstate(invalid="ignore", divide="ignore"):
        width = hi - lo
        pos = np.where(width > 0, (f.close - lo) / width, np.nan)
        zone = np.where(np.isnan(pos), np.nan, np.where(pos > 0.55, 1.0, np.where(pos < 0.45, -1.0, 0.0)))
        eq = np.where(width > 0, (hi + lo) / 2, np.nan)
    known = np.isfinite(f.get("atr", {"period": 14}))
    out = masked({"displacement": disp, "mss_up": ((ch_u > 0) & recent_up).astype(float), "mss_down": ((ch_d > 0) & recent_dn).astype(float)}, known)
    return {**out, "range_high": np.where(width > 0, hi, np.nan), "range_low": np.where(width > 0, lo, np.nan), "equilibrium": eq,
            "range_position": pos, "zone": zone}


BLOCK_NAMES = ("bull_top", "bull_bottom", "bull_status", "bull_age", "bear_top", "bear_bottom", "bear_status", "bear_age",
               "bull_breaker_top", "bull_breaker_bottom", "bear_breaker_top", "bear_breaker_bottom")
BLOCK_SIGNALS = ("bull_retest", "bear_retest", "bull_breaker_retest", "bear_breaker_retest")


@reg("smc_blocks", "Order blocks and breaker blocks", "structure",
     [P("displacement", DISPLACEMENT, 0.5, 10, "Strong bar, in ATR"), P("max_age", 150, 10, 1000, "Forgotten after, bars")],
     outputs=(("bull_top", "Bullish order block top"), ("bull_bottom", "Bullish order block bottom"), ("bull_status", "Bullish block (1 untested, 2 tested)"),
              ("bull_age", "Bullish block age, bars"), ("bear_top", "Bearish order block top"), ("bear_bottom", "Bearish order block bottom"),
              ("bear_status", "Bearish block (1 untested, 2 tested)"), ("bear_age", "Bearish block age, bars"),
              ("bull_retest", "Back at the bullish block, holding (1 = yes)"), ("bear_retest", "Back at the bearish block, holding"),
              ("bull_breaker_top", "Bullish breaker top (a broken bearish block, now support)"), ("bull_breaker_bottom", "Bullish breaker bottom"),
              ("bear_breaker_top", "Bearish breaker top (a broken bullish block, now resistance)"), ("bear_breaker_bottom", "Bearish breaker bottom"),
              ("bull_breaker_retest", "Retest of the bullish breaker, holding"), ("bear_breaker_retest", "Retest of the bearish breaker, holding")),
     overlay=True,
     description="Order blocks (the last opposite bar before a strong move) with their state: untested until the price returns, "
                 "tested after, gone once a close goes through. A broken block turns into a breaker block of the other side; "
                 "a return into it that closes back out is its retest.", warmup_bars=140)
def _smc_blocks(f: Frame, displacement, max_age):
    fills = {k: np.nan for k in BLOCK_NAMES} | {k: 0.0 for k in BLOCK_SIGNALS}
    o, _ = incremental.run(f, ("smc_blocks", float(displacement), int(max_age)),
                           lambda src, out: _blocks_walk(src, out, float(displacement), int(max_age)), fills)
    sig = {k: o.pop(k) for k in BLOCK_SIGNALS}
    return {**o, **masked(sig, np.isfinite(f.get("atr", {"period": 14})))}


def _blocks_walk(src, out, k, age_max):
    """The blocks bar by bar (a generator a longer frame of the same bars continues: incremental.py)."""
    bull = bear = None  # [top, bottom, born, tested]
    bbrk = sbrk = None  # breakers: [top, bottom, born]
    t = 1
    while True:
        a, close, opn, high, low = src.atr, src.close, src.open, src.high, src.low
        sig = {x: out[x] for x in BLOCK_SIGNALS}
        while t < src.n:
            c, o, h, lo = close[t], opn[t], high[t], low[t]
            # Retests and breaks of what was there before this bar.
            if bull is not None:
                if c < bull[1]:
                    sbrk, bull = [bull[0], bull[1], t], None  # broken: resistance from now on
                elif lo <= bull[0]:
                    if c >= bull[1] and o > bull[0]:
                        sig["bull_retest"][t] = 1
                    bull[3] = True
            if bear is not None:
                if c > bear[0]:
                    bbrk, bear = [bear[0], bear[1], t], None
                elif h >= bear[1]:
                    if c <= bear[0] and o < bear[1]:
                        sig["bear_retest"][t] = 1
                    bear[3] = True
            if bbrk is not None and bbrk[2] < t:
                if c < bbrk[1]:
                    bbrk = None
                elif lo <= bbrk[0] and c > bbrk[0]:
                    sig["bull_breaker_retest"][t] = 1
            if sbrk is not None and sbrk[2] < t:
                if c > sbrk[0]:
                    sbrk = None
                elif h >= sbrk[1] and c < sbrk[1]:
                    sig["bear_breaker_retest"][t] = 1
            # A new block: this bar is the displacement, the bar before is the block.
            if np.isfinite(a[t]):
                body = c - o
                if body >= k * a[t] and close[t - 1] < opn[t - 1]:
                    bull = [high[t - 1], low[t - 1], t, False]
                elif -body >= k * a[t] and close[t - 1] > opn[t - 1]:
                    bear = [high[t - 1], low[t - 1], t, False]
            if bull is not None and t - bull[2] > age_max:
                bull = None
            if bear is not None and t - bear[2] > age_max:
                bear = None
            if bbrk is not None and t - bbrk[2] > age_max:
                bbrk = None
            if sbrk is not None and t - sbrk[2] > age_max:
                sbrk = None
            if bull is not None:
                out["bull_top"][t], out["bull_bottom"][t], out["bull_status"][t], out["bull_age"][t] = bull[0], bull[1], 2.0 if bull[3] else 1.0, t - bull[2]
            if bear is not None:
                out["bear_top"][t], out["bear_bottom"][t], out["bear_status"][t], out["bear_age"][t] = bear[0], bear[1], 2.0 if bear[3] else 1.0, t - bear[2]
            if bbrk is not None:
                out["bull_breaker_top"][t], out["bull_breaker_bottom"][t] = bbrk[0], bbrk[1]
            if sbrk is not None:
                out["bear_breaker_top"][t], out["bear_breaker_bottom"][t] = sbrk[0], sbrk[1]
            t += 1
        yield


P_SMC = {"strength": STRENGTH, "displacement": DISPLACEMENT}
P_BLK = {"displacement": DISPLACEMENT, "max_age": 150}
STATUS = {1.0: "UNTESTED", 2.0: "TESTED"}
EVENTS = {
    "BOS_UP": ("structure", {"strength": STRENGTH}, "bos_up"), "BOS_DOWN": ("structure", {"strength": STRENGTH}, "bos_down"),
    "CHOCH_UP": ("structure", {"strength": STRENGTH}, "choch_up"), "CHOCH_DOWN": ("structure", {"strength": STRENGTH}, "choch_down"),
}


def _zone(f: Frame, i: int, side: str, kind: str) -> Optional[dict]:
    pre = f"{side}_" if kind == "order_block" else f"{side}_breaker_"
    top, bot = val(f, "smc_blocks", P_BLK, pre + "top", i, 2), val(f, "smc_blocks", P_BLK, pre + "bottom", i, 2)
    if top is None or bot is None:
        return None
    z = {"type": "BULLISH" if side == "bull" else "BEARISH", "low": bot, "high": top}
    if kind == "order_block":
        z["status"] = STATUS.get(val(f, "smc_blocks", P_BLK, f"{side}_status", i) or 0.0)
        z["age_bars"] = val(f, "smc_blocks", P_BLK, f"{side}_age", i, 0)
    return z


def read(f: Frame, i: int) -> dict:
    last, ago = latest(f, i, RECENT, EVENTS, side=side_of)
    zone = val(f, "smc", P_SMC, "zone", i)
    mss, mss_ago = latest(f, i, RECENT, {"BULLISH": ("smc", P_SMC, "mss_up"), "BEARISH": ("smc", P_SMC, "mss_down")}, side=side_of)
    disp = val(f, "smc", P_SMC, "displacement", i)
    amb = last == AMBIGUOUS
    return {
        "bos": AMBIGUOUS if amb else None if not last or not last.startswith("BOS") else ("BULLISH" if last.endswith("UP") else "BEARISH"),
        "choch": AMBIGUOUS if amb else None if not last or not last.startswith("CHOCH") else ("BULLISH" if last.endswith("UP") else "BEARISH"),
        "last_break_bars_ago": ago, "market_structure_shift": mss, "mss_bars_ago": mss_ago,
        "displacement": None if not disp else ("BULLISH" if disp > 0 else "BEARISH"),
        "order_blocks": [z for z in (_zone(f, i, "bull", "order_block"), _zone(f, i, "bear", "order_block")) if z],
        "breaker_blocks": [z for z in (_zone(f, i, "bull", "breaker"), _zone(f, i, "bear", "breaker")) if z],
        "price_zone": None if zone is None else ("PREMIUM" if zone > 0 else "DISCOUNT" if zone < 0 else "EQUILIBRIUM"),
        "dealing_range": [val(f, "smc", P_SMC, "range_low", i, 2), val(f, "smc", P_SMC, "range_high", i, 2)],
        "equilibrium": val(f, "smc", P_SMC, "equilibrium", i, 2), "range_position": val(f, "smc", P_SMC, "range_position", i, 3),
        "order_block_retest": _side(val(f, "smc_blocks", P_BLK, "bull_retest", i), val(f, "smc_blocks", P_BLK, "bear_retest", i)),
        "definition": "v1.0: displacement = body ≥ 1.5 ATR closing in its outer 30%; order block = last opposite bar before it",
    }


def _side(up: Optional[float], down: Optional[float]):
    if up is None or down is None:
        return None
    return AMBIGUOUS if up and down else "BULLISH" if up else "BEARISH" if down else None


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    a = val(f, "atr", {"period": 14}, "value", i)
    c = float(f.close[i]) if f.n else None

    def dist(level: Optional[float]) -> Optional[float]:
        return None if level is None or not a or c is None else (c - level) / a

    up, dn = val(f, "smc", P_SMC, "mss_up", i), val(f, "smc", P_SMC, "mss_down", i)
    mss, _ = latest(f, i, RECENT, {"1": ("smc", P_SMC, "mss_up"), "-1": ("smc", P_SMC, "mss_down")}, side=lambda n: int(n))
    br, bs = val(f, "smc_blocks", P_BLK, "bull_retest", i), val(f, "smc_blocks", P_BLK, "bear_retest", i)
    return {
        "smc_zone": val(f, "smc", P_SMC, "zone", i), "smc_range_position": val(f, "smc", P_SMC, "range_position", i),
        "smc_displacement": val(f, "smc", P_SMC, "displacement", i),
        "smc_mss": None if up is None or dn is None else 0.0 if mss in (None, AMBIGUOUS) else float(mss),
        "smc_bull_ob_dist_atr": dist(val(f, "smc_blocks", P_BLK, "bull_top", i)), "smc_bear_ob_dist_atr": dist(val(f, "smc_blocks", P_BLK, "bear_bottom", i)),
        "smc_bull_ob_status": val(f, "smc_blocks", P_BLK, "bull_status", i), "smc_bear_ob_status": val(f, "smc_blocks", P_BLK, "bear_status", i),
        "smc_ob_retest": None if br is None or bs is None else br - bs,
    }


def rule(side: str) -> dict:
    if side == "long":
        return ANY(C(I("smc", "zone", **P_SMC), "lt", 0), C(I("smc_blocks", "bull_retest", **P_BLK), "is"))
    return ANY(C(I("smc", "zone", **P_SMC), "gt", 0), C(I("smc_blocks", "bear_retest", **P_BLK), "is"))


MODULE = Module(
    id="smart_money_concepts", label="Smart money concepts", version="1.0", quality=EXACT,
    description="Break of structure, change of character, market structure shift, displacement, order blocks (untested / tested), "
                "breaker blocks and the premium / discount zones of the dealing range.",
    read=read, features=features, rule=rule,
    rule_text={"long": "the price is in the discount half of the dealing range, or retesting a bullish order block",
               "short": "the price is in the premium half of the dealing range, or retesting a bearish order block"},
    indicators=("structure", "smc", "smc_blocks"), warmup=140,
)
