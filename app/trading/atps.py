"""
AI Adaptive Trend Pullback Strategy (ATPS): the single strategy the agent trades (the owner's spec of 17 Dec 2026).

    Strategy finds the setup -> the AI validates it -> a trade quality score ranks it -> the risk engine approves it
    -> the execution engine enters it once the price crosses the confirmation candle.

* The rules (strategy.BUILTINS "atps-stocks" and "atps-index") are the spec's BUY / SELL conditions that bars can check,
  on completed candles only: the trend on the longer chart, EMA 9 > 21 > 50, ADX over 25, higher highs and lows, the
  price beyond VWAP, a pullback to the 21 EMA on falling volume, a confirmation candle on 1.5x volume, RSI 50-70.
* assess() then scores the setup out of 100 (trend 20, EMA alignment 15, volume 20, VWAP 10, market structure 10, AI 15,
  reward to risk 10) and lists every mandatory condition that fails. A failed one rejects the trade whatever its score;
  80 and up is traded (90 and up first), 70-79 goes on the watchlist only, under 70 is rejected. The score is a
  measure of how cleanly the setup matches the strategy, not a chance of profit.
* enforce() holds a trader's settings to the strategy on a single-strategy server (config.SINGLE_STRATEGY, on unless set
  off): the spec's risk limits as the most it may take, paper only, no swing (overnight) positions, no plan that moves
  the target or extends the hold, the models only validating. What trades is what the owner switches on on the
  Strategies page (TradingStrategy.trading: one strategy or several, ATPS or not; none on = no new trades).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from . import strategy as strategies
from .indicators import Frame

NAME = strategies.ATPS_NAME
VERSION = "1.0"
IDS = strategies.ATPS_IDS

# The spec's own configuration, as given (section 13).
CONFIG: Dict[str, Any] = {
    "strategy": {
        "name": NAME, "version": VERSION, "mode": "SINGLE_STRATEGY", "trading_mode": "PAPER_TRADING",
        "auto_strategy_switching": False, "independent_model_trading": False,
        "indicators": {"ema": [9, 21, 50, 200], "vwap": True, "relative_volume": 1.5, "rsi_period": 14, "adx_minimum": 25, "atr_period": 14},
        "trade_rules": {"minimum_quality_score": 80, "minimum_risk_reward": 2.0, "risk_per_trade_pct": 0.5, "maximum_daily_loss_pct": 1.5,
                        "maximum_daily_trades": 5, "maximum_open_positions": 3, "maximum_consecutive_losses": 3},
        "learning": {"enabled": True, "strategy_switching": False, "parameter_optimization": True, "backtesting_required": True,
                     "out_of_sample_validation": True, "automatic_unvalidated_updates": False},
    }
}
TIMEFRAMES = {
    "stocks": {"watchlist": "the Nifty 500", "trend": "1h", "confirm": "15m", "entry": "5m", "hold": "the same trading day"},
    "index": {"watchlist": "NIFTY and BANKNIFTY (their futures give volume and VWAP)", "trend": "15m", "confirm": "5m", "entry": "1m", "hold": "30 minutes"},
}
RULES = CONFIG["strategy"]["trade_rules"]
WEIGHTS = {"trend": 20, "ema": 15, "volume": 20, "vwap": 10, "structure": 10, "ai": 15, "rr": 10}
LABELS = {"trend": "Trend strength", "ema": "EMA alignment", "volume": "Volume confirmation", "vwap": "VWAP confirmation",
          "structure": "Market structure", "ai": "AI prediction", "rr": "Reward to risk"}
BASE = 0.6  # a part's share of its points when its conditions hold; the rest comes from how strongly they hold
HIGH_PRIORITY = 90
RVOL_MIN = float(CONFIG["strategy"]["indicators"]["relative_volume"])
ADX_MIN = float(CONFIG["strategy"]["indicators"]["adx_minimum"])
VWAP_FAR_ATR = 5.0  # the VWAP part's points for closeness end this many ATR (of the confirmation chart) from VWAP; "moved too far" is the stretch rule
NEWS_AGAINST = 0.3  # FinBERT's score this far against the trade (−0.3 for a buy) is a conflicting prediction
STALE_BARS = 2  # the newest finished bar may be at most this many bars old when the decision is made


def _clip(x: float) -> float:
    return 0.0 if not np.isfinite(x) else float(min(1.0, max(0.0, x)))


def _num(x: Optional[float]) -> float:
    return float("nan") if x is None else float(x)


class _Reader:
    """Operand values at bar i of a frame, any chart (the strategy language's own reading, so the score sees what the
    rules see)."""

    def __init__(self, f: Frame, i: int) -> None:
        self.f, self.i = f, i

    def __call__(self, o: dict, tf: Optional[str] = None) -> float:
        op = strategies.norm_operand({**o, "tf": tf} if tf else o, "atps")
        x = strategies.operand_values(op, self.f, None)
        return float(x[self.i]) if len(x) and np.isfinite(x[self.i]) else float("nan")


def band(score: int, min_score: int = 80, watch_score: int = 70) -> str:
    if score >= max(HIGH_PRIORITY, min_score):
        return "high priority"
    if score >= min_score:
        return "eligible"
    if score >= watch_score:
        return "watchlist"
    return "reject"


def assess(sd: strategies.StrategyDef, f: Frame, i: int, side: str, entry: float, stop: float, target: float,
           ai: Optional[dict] = None, now: Optional[float] = None) -> dict:
    """The trade quality score of a setup at bar i of its entry chart, and the mandatory conditions that fail.

    ai: {"p": the models' chance for this direction (None = no answer), "agree": the price and direction models agree
    (1 / 0 / None), "news": FinBERT's score of the stock's news (−1..+1 or None)}; None = not checked (a backtest without
    the models: the AI's 15 points are left out and the rest scaled to 100). now: the decision's time (the data must be
    fresh); None in a backtest."""
    g = sd.quality or strategies.QualityGate()
    v = _Reader(f, i)
    sgn = 1 if side == "long" else -1
    tr, cf = g.trend_tf, g.confirm_tf
    n = strategies.ATPS_PULLBACK_BARS
    E = lambda p: {"ind": "ema", "params": {"period": p}}  # noqa: E731
    beyond = lambda a, b: bool(np.isfinite(a) and np.isfinite(b) and sgn * (a - b) > 0)  # noqa: E731

    close, open_, high, low = float(f.close[i]), float(f.open[i]), float(f.high[i]), float(f.low[i])
    atr = v({"ind": "atr", "params": {"period": 14}})
    ema9, ema21, ema50 = v(E(9)), v(E(21)), v(E(50))
    c9, c21, c50 = v(E(9), cf), v(E(21), cf), v(E(50), cf)
    t9, t21, t50, t200 = v(E(9), tr), v(E(21), tr), v(E(50), tr), v(E(200), tr)
    t_close = v({"price": "close"}, tr)
    c_atr = v({"ind": "atr", "params": {"period": 14}}, cf)
    adx = v({"ind": "adx", "out": "adx"}, cf)
    st_c, st_e, st_t = (v({"ind": "structure", "out": "trend"}, x) for x in (cf, None, tr))
    vwap = v({"ind": "vwap", "out": "vwap"}) if f.has_volume else float("nan")
    rvol = v({"ind": "rvol", "params": {"period": 20}}) if f.has_volume else float("nan")
    rsi = v({"ind": "rsi", "params": {"period": 14}})
    pull_vol = v({"formula": f"avg(prev(volume, 1), {n - 1}) / avg(prev(volume, {n}), 20)"}) if f.has_volume else float("nan")
    lo = max(0, i - n + 1)
    p_ext = float(np.min(f.low[lo:i + 1])) if side == "long" else float(np.max(f.high[lo:i + 1]))
    c_ext = float(np.min(f.close[lo:i + 1])) if side == "long" else float(np.max(f.close[lo:i + 1]))

    failed: List[str] = []
    parts: List[dict] = []

    def part(key: str, conds: List[tuple], strength: float, why: str) -> None:
        ok = all(c for c, _ in conds)
        failed.extend(t for c, t in conds if not c)
        pts = WEIGHTS[key] * (BASE * ok + (1 - BASE) * _clip(strength))
        parts.append({"key": key, "label": LABELS[key], "points": round(pts, 1), "max": WEIGHTS[key], "ok": ok, "why": why})

    word = "bullish" if side == "long" else "bearish"
    # Trend strength (20): the longer chart's trend and price against its 200 EMA, ADX on the confirmation chart.
    stack_t = beyond(t9, t21) and beyond(t21, t50)
    part("trend", [(beyond(t21, t50), f"the {tr} trend is not {word} (21 EMA {t21:,.2f}, 50 EMA {t50:,.2f})"),
                   (beyond(t_close, t200), f"the {tr} price {t_close:,.2f} is not {'above' if sgn > 0 else 'below'} its 200 EMA {t200:,.2f}"),
                   (np.isfinite(adx) and adx > ADX_MIN, f"ADX {adx:.0f} on the {cf} chart is not over {ADX_MIN:g} (a sideways or weak trend)")],
         0.5 * _clip((adx - ADX_MIN) / 15) + 0.5 * stack_t,
         f"{tr}: 21 EMA {'over' if sgn > 0 else 'under'} the 50, price vs 200 EMA; ADX {adx:.0f} ({cf})" + ("; EMAs stacked on the trend chart too" if stack_t else ""))
    # EMA alignment (15): 9 > 21 > 50 on the confirmation chart; stronger when spread apart and stacked on the entry chart too.
    stack_c = beyond(c9, c21) and beyond(c21, c50)
    stack_e = beyond(ema9, ema21) and beyond(ema21, ema50)
    spread = sgn * (c9 - c50) / c_atr if np.isfinite(c_atr) and c_atr > 0 else float("nan")
    part("ema", [(stack_c, f"EMA 9 / 21 / 50 not aligned on the {cf} chart ({c9:,.2f} / {c21:,.2f} / {c50:,.2f})")],
         0.5 * stack_e + 0.5 * _clip(spread / 1.0),
         f"{cf}: 9 / 21 / 50 {'stacked' if stack_c else 'tangled'}, 9 to 50 apart by {spread:.2f} ATR" + ("; stacked on the entry chart too" if stack_e else ""))
    # Volume confirmation (20): the confirmation candle on 1.5x volume, the pullback on falling volume.
    part("volume", [(np.isfinite(rvol) and rvol >= RVOL_MIN, f"the confirmation candle's volume is {rvol:.2f}x usual, under {RVOL_MIN:g}x"),
                    (np.isfinite(pull_vol) and pull_vol < 1, f"the pullback's volume did not fall ({pull_vol:.2f}x the bars before it)")],
         0.5 * _clip((rvol - RVOL_MIN) / 1.5) + 0.5 * _clip((1 - pull_vol) / 0.5),
         f"confirmation candle {rvol:.2f}x usual volume; pullback {pull_vol:.2f}x the volume before it")
    # VWAP confirmation (10): beyond VWAP; more points the nearer it is (in the confirmation chart's ATR: a day's trend
    # takes the price many 1-minute ATRs from VWAP). Too far from the 21 EMA is the stretch rule below.
    unit = c_atr if np.isfinite(c_atr) and c_atr > 0 else atr
    dist = sgn * (close - vwap) / unit if np.isfinite(unit) and unit > 0 and np.isfinite(vwap) else float("nan")
    part("vwap", [(beyond(close, vwap), f"the price {close:,.2f} is not {'above' if sgn > 0 else 'below'} VWAP {vwap:,.2f}")],
         1 - _clip((dist - 1) / (VWAP_FAR_ATR - 1)), f"{dist:.2f} ATR ({cf}) {'above' if sgn > 0 else 'below'} VWAP")
    # Market structure (10): higher highs and lows (lower for a sale) on the confirmation chart; the entry and trend charts add.
    same = lambda x: bool(np.isfinite(x) and sgn * x > 0)  # noqa: E731
    part("structure", [(same(st_c), f"no {'higher highs and higher lows' if sgn > 0 else 'lower highs and lower lows'} on the {cf} chart")],
         0.5 * same(st_e) + 0.5 * same(st_t),
         f"{cf}: {'HH/HL' if sgn > 0 else 'LH/LL'} {'yes' if same(st_c) else 'no'}; entry chart {'agrees' if same(st_e) else 'does not'}, {tr} {'agrees' if same(st_t) else 'does not'}")
    # AI prediction (15): the models validate; none of them trades on its own.
    if ai is not None:
        p, agree, news = ai.get("p"), ai.get("agree"), ai.get("news")
        conds = [(p is not None, "the AI models gave no prediction for this bar: not validated")]
        if p is not None:
            conds.append((p > 0.5, f"the AI does not confirm: {p:.0%} for a {'rise' if sgn > 0 else 'fall'}"))
        conds.append((agree != 0, "the AI's predictions conflict: the price forecast and the direction models point different ways"))
        conds.append((news is None or sgn * float(news) > -NEWS_AGAINST, f"the news sentiment ({_num(news):+.2f}, FinBERT) is against the trade"))
        part("ai", conds, 0.7 * _clip((_num(p) - 0.5) / 0.15) + 0.3 * (agree == 1),
             (f"models {p:.0%} for this direction" if p is not None else "no model answer") + ("; price forecast agrees" if agree == 1 else "")
             + (f"; news {float(news):+.2f}" if news is not None else ""))
    # Reward to risk (10): at least 1:2; full points when no level (a swing, today's or yesterday's extreme) stands before the target.
    risk = sgn * (entry - stop)
    rr = sgn * (target - entry) / risk if risk > 0 else 0.0
    levels = [v({"ind": "structure", "out": "last_high" if sgn > 0 else "last_low"}, cf), v({"ind": "day", "out": "high" if sgn > 0 else "low"}),
              v({"ind": "prev_day", "out": "high" if sgn > 0 else "low"})]
    ahead = [x for x in levels if np.isfinite(x) and sgn * (x - entry) > 0]
    room_r = (min(sgn * (x - entry) for x in ahead) / risk) if ahead and risk > 0 else None
    blocked = room_r is not None and room_r < rr
    part("rr", [(rr >= float(RULES["minimum_risk_reward"]) - 1e-6, f"reward to risk 1:{rr:.2f} is under 1:{RULES['minimum_risk_reward']:g}")],
         (_clip(room_r / rr) if rr > 0 else 0.0) if blocked else 1.0,
         f"1:{rr:.2f}" + (f"; a level {room_r:.2f}R away stands before the target" if blocked else "; nothing in the way before the target"))

    # Mandatory, not scored: the pullback, the confirmation candle, RSI, not stretched, fresh and complete data.
    near = sgn * (p_ext - ema21) / atr if np.isfinite(atr) and atr > 0 else float("nan")
    if not (np.isfinite(near) and near <= strategies.ATPS_NEAR_EMA21_ATR):
        failed.append(f"no pullback to the 21 EMA in the last {n} bars")
    if not beyond(c_ext, ema50):
        failed.append("the pullback went through the 50 EMA")
    rng = high - low
    body_ok = (close > open_ if sgn > 0 else close < open_) and rng > 0 and (close - low if sgn > 0 else high - close) >= 0.5 * rng
    if not body_ok:
        failed.append(f"no completed {word} confirmation candle")
    lo_r, hi_r = (50, 70) if sgn > 0 else (30, 50)
    if not (np.isfinite(rsi) and lo_r <= rsi <= hi_r):
        failed.append(f"RSI {rsi:.0f} is outside {lo_r}–{hi_r}")
    stretch = sgn * (close - ema21) / atr if np.isfinite(atr) and atr > 0 else float("nan")
    if not (np.isfinite(stretch) and stretch <= strategies.ATPS_MAX_STRETCH_ATR):
        failed.append(f"the price is {stretch:.1f} ATR beyond the 21 EMA: already moved too far")
    step = f.interval * 60
    if now is not None and now - (float(f.t[i]) + step) > STALE_BARS * step + 30:
        failed.append(f"the market data is stale: the newest {sd.timeframe} candle ended {int((now - float(f.t[i]) - step) // 60)} min ago")
    same_day = [j for j in range(lo, i + 1) if f.day[j] == f.day[i]]
    if any(float(f.t[b]) - float(f.t[a]) != step for a, b in zip(same_day, same_day[1:])):
        failed.append(f"the market data is incomplete: a {sd.timeframe} candle is missing in the last {n}")

    total = sum(x["points"] for x in parts)
    most = sum(x["max"] for x in parts)
    score = int(round(total * 100 / most)) if most else 0
    seen = set()
    failed = [x for x in failed if not (x in seen or seen.add(x))]
    return {"score": score, "band": band(score, g.min_score, g.watch_score), "min_score": g.min_score, "parts": parts, "failed": failed,
            "ai_checked": ai is not None, "rr": round(rr, 2), "room_r": None if room_r is None else round(room_r, 2)}


def text(q: dict) -> str:
    """The score in one line, for the decision's notes."""
    parts = ", ".join(f"{x['label'].split()[0].lower()} {x['points']:g}/{x['max']}" for x in q["parts"])
    return f"quality {q['score']}/100 ({q['band']}): {parts}" + ("" if q["ai_checked"] else " (AI not checked: scaled to 100)")


# --- the trader's settings held to the strategy --------------------------------------------------------------------------

LOCKS = [
    ("strategies", "only the strategies you switch on on the Strategies page (one or several; none on = no new trades)"),
    ("risk.risk_per_trade_pct", f"at most {RULES['risk_per_trade_pct']}% of capital at risk a trade"),
    ("risk.max_daily_loss_pct", f"new trades stop for the day at a {RULES['maximum_daily_loss_pct']}% loss"),
    ("risk.max_trades_per_day", f"at most {RULES['maximum_daily_trades']} trades a day"),
    ("risk.max_open_positions", f"at most {RULES['maximum_open_positions']} open at once"),
    ("risk.min_rr", f"reward to risk at least 1:{RULES['minimum_risk_reward']:g} (no nearer target)"),
    ("risk.max_consecutive_losses", f"{RULES['maximum_consecutive_losses']} losses in a row stop the day"),
    ("execution.broker", "paper trading only"),
    ("swing.enabled", "no overnight (swing) positions"),
    ("plan", "the target stays 2R and the hold is not extended (no adaptive plan); the best signals by quality score get the slots"),
    ("use_models", "the AI models validate every signal (they never trade on their own)"),
    ("llm_mode", "no LLM note on every trade (the morning outlook and evening review stay)"),
    ("unvalidated", "only an approved version of the master strategy paper-trades on its own; every other switched-on strategy "
                    "is watched in shadow only (its would-be trades recorded, none placed)"),
]


def enforce(cfg: Any) -> List[str]:
    """Holds a TraderConfig to the single strategy, in place; what had to change, in words (empty = it already did).
    The risk limits are the most it may take: a stricter setting the owner chose stays."""
    out: List[str] = []

    def put(obj: Any, attr: str, value: Any, what: str) -> None:
        if getattr(obj, attr) != value:
            out.append(f"{what}: {getattr(obj, attr)!r} → {value!r}")
            setattr(obj, attr, value)

    r = cfg.risk
    put(r, "risk_per_trade_pct", min(r.risk_per_trade_pct, float(RULES["risk_per_trade_pct"])), "risk per trade %")
    put(r, "max_daily_loss_pct", min(r.max_daily_loss_pct, float(RULES["maximum_daily_loss_pct"])), "daily loss limit %")
    put(r, "max_trades_per_day", min(r.max_trades_per_day, int(RULES["maximum_daily_trades"])), "trades a day")
    put(r, "max_open_positions", min(r.max_open_positions, int(RULES["maximum_open_positions"])), "open positions")
    put(r, "max_consecutive_losses", min(r.max_consecutive_losses, int(RULES["maximum_consecutive_losses"])), "losses in a row")
    put(r, "min_rr", max(r.min_rr, float(RULES["minimum_risk_reward"])), "least reward to risk")
    put(r, "rr_floor", max(r.rr_floor, r.min_rr), "nearer target floor")
    put(cfg.execution, "broker", "paper", "broker")
    put(cfg.swing, "enabled", False, "swing positions")
    for attr, value in (("adaptive", False), ("manage", False), ("with_stock_trend", False), ("patience", False), ("select_best", True)):
        put(cfg.plan, attr, value, f"plan.{attr}")
    put(cfg, "use_models", True, "AI validation")
    if cfg.llm_mode == "enhanced":
        put(cfg, "llm_mode", "hybrid", "LLM")
    put(cfg, "unvalidated", "paper_test", "unvalidated strategies")
    put(cfg, "stock_hold_max", 375, "stock hold, minutes")
    put(cfg, "index_hold_max", min(cfg.index_hold_max, 30), "index hold, minutes")
    return out


def summary(on: bool) -> dict:
    """What the API shows: the spec's configuration, the timeframes, the score's parts, what is held to it."""
    return {"on": on, "id": list(IDS), "name": NAME, "version": VERSION, "config": CONFIG, "timeframes": TIMEFRAMES,
            "weights": [{"key": k, "label": LABELS[k], "max": w} for k, w in WEIGHTS.items()],
            "bands": [{"from": HIGH_PRIORITY, "decision": "high priority"}, {"from": 80, "decision": "eligible"}, {"from": 70, "decision": "watchlist only"},
                      {"from": 0, "decision": "reject"}],
            "locks": [{"setting": k, "rule": t} for k, t in LOCKS],
            "flow": ["the strategy finds the setup", "the AI validates it", "the quality score ranks it", "the risk engine approves it",
                     "the execution engine enters it (paper)"]}
