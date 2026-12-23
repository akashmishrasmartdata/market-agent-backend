"""
Strategy research for ATPS v1.1 (the owner's P2 instruction of 17 Dec 2026): find out from the bars whether any version
of the single strategy has a trading edge after all costs, and prove it before it may trade. ATPS v1.0 stays the
unchanged baseline (strategy._atps with its defaults; tests/data/atps_v1_0.json).

    the bars -> indicator contribution (each filter added to the EMA core, and each taken out of the full rules)
    -> parameter search (Optuna's TPE, else a seeded random search; on the TRAINING sessions only, a fixed budget)
    -> VALIDATION sessions (the best few by training; one is chosen there)
    -> walk-forward (the search run again on each earlier stretch, tested on the stretch after it)
    -> the untouched OUT-OF-SAMPLE sessions (once, for the chosen candidate, ATPS v1.0 and random entries)
    -> random-entry baseline, parameter stability, slippage and charges stress, the deflated Sharpe for the trials tried
    -> the acceptance gates -> a candidate, or NO VALID STRATEGY (and autonomous trading stays off)
    -> shadow paper: each new session replayed through the trader with v1.0's rules and the candidate's (no orders,
       no learning, nothing kept in the agent's record) -> the owner's approval -> the candidate becomes ATPS's next
       version (v1.1); rollback restores the rules before it.

* The sessions are split in time order: training 50%, validation 20%, out-of-sample 30%. The search never sees a bar of
  the out-of-sample sessions (its bars are cut off before them), and they are read only after one candidate is chosen.
* Every result goes through the portfolio and the risk limits the trader has on a single-strategy server (atps.enforce:
  0.5% risk a trade, 1.5% daily loss, 5 trades a day, 3 open positions, 3 losses in a row; the risk settings' 10% of the
  capital in a position, 25% in a sector, 30 minutes before a stock that lost is traded again, positions paid in full
  without leverage): a signal the limits refuse is not traded, as live. Drawdowns are in % of the capital (fixed 0.5%
  risk, and compounding), not in R.
* The fills are the backtest's (3 bps slippage a side with half the spread, the charges of the segment: brokerage, STT,
  exchange, SEBI, stamp duty, GST); the stop wins when a bar reaches both the stop and the target.
* The search space is the owner's list, bounded: EMAs (fast 5/9/13/20, slow 21/26/34/50, long 50/100/200), relative
  volume (off, 1.2-2.5x), ADX (off, 15-30), VWAP, RSI, market structure and falling pullback volume on or off, the
  pullback's depth, the stop (the swing, or 1-2.5 ATR), the target (2-3R: the spec's least reward to risk is 1:2, so
  1:1.5 would weaken a risk rule and is only reported), trailing or fixed, the entry / confirmation / trend charts,
  the session window, and the quality score (only with v1.0's EMAs, which it reads).
* What it cannot fix from here is said in the report: the stock list is today's (survivorship), the index futures have
  few sessions, the AI models' past answers are made offline.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import statistics
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import atps, lab, store
from . import backtest as bt
from . import strategy as strategies
from .indicators import IST_OFFSET, Frame
from .plan import PlanSettings
from .risk import RiskConfig
from .views import IST

logger = logging.getLogger("trading.discovery")

CAPITAL = 1_000_000.0
SPLIT = (0.5, 0.7)  # training until 50% of the sessions, validation until 70%, out-of-sample the rest
MIN_TRAIN_TRADES = 40
MIN_VALID_TRADES = 15
MIN_OOS_TRADES = 30
TOP_K = 5  # the best by training that are tried on the validation sessions
TRIALS = 120
WF_TRIALS = 40
WF_CUTS = (0.55, 0.7, 0.85, 1.0)  # of the sessions before the out-of-sample ones: 3 walk-forward folds
RANDOM_RUNS = 20
STABLE_SHARE = 0.7
DSR_MIN = 0.95
ACCEPT = {"pf": 1.5, "max_dd_pct": 10.0, "sharpe": 1.0}
SLIPPAGE_BPS = bt.BtConfig.slippage_bps
PLAN = PlanSettings(adaptive=False, manage=False, with_stock_trend=False)  # ATPS trades its own plan (atps.enforce)
GAMMA = 0.5772156649  # Euler-Mascheroni, for the expected best Sharpe of N trials

_R = RiskConfig()
RISK = {"risk_pct": float(atps.RULES["risk_per_trade_pct"]), "daily_loss_pct": float(atps.RULES["maximum_daily_loss_pct"]),
        "max_trades": int(atps.RULES["maximum_daily_trades"]), "max_open": int(atps.RULES["maximum_open_positions"]),
        "max_streak": int(atps.RULES["maximum_consecutive_losses"]), "position_pct": _R.max_position_pct, "sector_pct": _R.max_sector_pct,
        "cooldown_min": _R.revenge_cooldown_minutes, "leverage": _R.leverage, "futures_margin_pct": _R.futures_margin_pct,
        "suspend_dd_pct": _R.max_drawdown_pct}

KINDS = {"stocks": atps.IDS[0], "index": atps.IDS[1]}
BASE = {"stocks": {"tf": "5m", "confirm": "15m", "trend": "1h", "hold": 375, "window": "09:30-14:45", "expire": 2},
        "index": {"tf": "1m", "confirm": "5m", "trend": "15m", "hold": 30, "window": "09:30-15:00", "expire": 3}}
V10 = {"fast": 9, "slow": 21, "mid": 50, "long_ema": 200, "adx": 25, "structure": True, "vwap": True, "rvol": 1.5, "falling_volume": True,
       "rsi": True, "near_atr": atps.strategies.ATPS_NEAR_EMA21_ATR, "stretch_atr": atps.strategies.ATPS_MAX_STRETCH_ATR, "stop_atr": None,
       "rr": 2.0, "trail": True, "models": "confirm", "quality": 80}
TF_MIN = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60}

# The owner's research list, bounded (ordered choices: parameter stability moves one step each way).
COMMON: List[Tuple[str, list]] = [
    ("fast", [5, 9, 13, 20]), ("slow", [21, 26, 34, 50]), ("long_ema", [50, 100, 200]),
    ("rvol", [None, 1.2, 1.5, 2.0, 2.5]), ("adx", [None, 15, 20, 25, 30]),
    ("vwap", [False, True]), ("rsi", [False, True]), ("structure", [False, True]), ("falling_volume", [False, True]),
    ("near_atr", [0.1, 0.25, 0.5, 1.0]), ("stop_atr", [None, 1.0, 1.5, 2.0, 2.5]), ("rr", [2.0, 2.5, 3.0]), ("trail", [False, True]),
]
SPACE: Dict[str, List[Tuple[str, list]]] = {
    "stocks": [("tf", ["5m", "10m", "15m"]), ("confirm", ["15m", "30m", "1h"]), ("trend", ["15m", "30m", "1h"]),
               ("window", ["09:30-14:45", "09:30-13:00", "09:45-14:45", "10:00-14:45", "09:30-11:30", "11:30-14:45"])] + COMMON,
    "index": [("tf", ["1m", "3m", "5m"]), ("confirm", ["5m", "15m", "30m"]), ("trend", ["15m", "30m", "1h"]), ("hold", [30, 60]),
              ("window", ["09:30-15:00", "09:30-13:00", "10:00-15:00", "09:30-11:30"])] + COMMON,
}
QUALITY = [None, 80]  # only with v1.0's EMAs (the score reads EMA 9 / 21 / 50 / 200)
LABELS = {"tf": "entry chart", "confirm": "confirmation chart", "trend": "trend chart", "window": "entry window", "hold": "most minutes held",
          "fast": "fast EMA", "slow": "slow EMA", "mid": "middle EMA", "long_ema": "trend EMA", "rvol": "relative volume", "adx": "ADX over",
          "vwap": "VWAP filter", "rsi": "RSI filter", "structure": "market structure", "falling_volume": "pullback on falling volume",
          "near_atr": "pullback depth (ATR)", "stretch_atr": "not stretched (ATR)", "stop_atr": "stop (ATR; none = the swing)", "rr": "target (R)",
          "trail": "trailing stop", "quality": "quality score", "models": "AI"}

KEY = "discovery:"  # + run id: a research report
RUNS_KEY = "discovery:runs"  # the runs, newest last (summaries)
PIPE_KEY = "discovery:pipeline:"  # + strategy id: its candidate's stages
APPROVED_KEY = "discovery:approved"  # {strategy id: {"version", "label", ...}}: the validated version per strategy
AUDIT_KEY = "discovery:audit"


class DiscoveryError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


# --- the candidate rules ----------------------------------------------------------------------------------------------


def normal(kind: str, p: dict) -> dict:
    """The parameters made whole and consistent: v1.0's where not given; the confirmation chart longer than the entry
    chart, the trend chart at least as long; the middle EMA longer than the slow one; the quality score only with v1.0's
    EMAs."""
    q = {**BASE[kind], **V10, **{k: v for k, v in p.items()}}
    e = TF_MIN[q["tf"]]
    # A longer chart must be a whole number of entry bars (a 10-minute strategy reads 30m and 1h, not 15m).
    fits = [t for t in ("5m", "15m", "30m", "1h") if TF_MIN[t] > e and TF_MIN[t] % e == 0]
    if q["confirm"] not in fits:
        q["confirm"] = next((t for t in fits if TF_MIN[t] >= TF_MIN[q["confirm"]]), fits[-1])
    if TF_MIN[q["trend"]] < TF_MIN[q["confirm"]] or TF_MIN[q["trend"]] % e:
        q["trend"] = next(t for t in fits if TF_MIN[t] >= max(TF_MIN[q["confirm"]], TF_MIN[q["trend"]]))
    if q["slow"] >= q["mid"]:
        q["mid"] = next(m for m in (50, 100, 200) if m > q["slow"])
    if q["fast"] >= q["slow"]:
        q["fast"] = max(x for x in (5, 9, 13, 20) if x < q["slow"])
    if (q["fast"], q["slow"], q["mid"], q["long_ema"]) != (9, 21, 50, 200):
        q["quality"] = None
    for k in ("rr", "near_atr"):
        q[k] = float(q[k])
    return q


def key_of(kind: str, p: dict) -> str:
    return json.dumps(normal(kind, p), sort_keys=True, default=str)


def definition(kind: str, p: Optional[dict] = None) -> dict:
    """ATPS's rules for these parameters (none: v1.0, exactly strategy.BUILTINS)."""
    q = normal(kind, p or {})
    start, end = q.pop("window").split("-")
    b = {k: q.pop(k) for k in ("tf", "confirm", "trend", "hold", "expire")}
    return strategies._atps(b["tf"], b["confirm"], b["trend"], kind, b["hold"], start, end, b["expire"], **q)


def changes(kind: str, p: dict) -> List[str]:
    """What a candidate changes from v1.0, in words."""
    a, b = normal(kind, {}), normal(kind, p)

    def show(v: Any) -> str:
        return "off" if v is None or v is False else ("on" if v is True else f"{v:g}" if isinstance(v, float) else str(v))
    return [f"{LABELS.get(k, k)}: {show(a[k])} -> {show(b[k])}" for k in a if a[k] != b[k]]


# --- the data -----------------------------------------------------------------------------------------------------------


@dataclass
class Data:
    kind: str
    frames: Dict[str, Dict[str, Frame]]  # by entry chart
    market: dict
    lots: Dict[str, int]
    sessions: List[int]  # IST day numbers of the test
    problems: List[str] = field(default_factory=list)
    sectors: Dict[str, str] = field(default_factory=dict)
    _cut: Dict[tuple, Dict[str, Frame]] = field(default_factory=dict)

    @property
    def start_ts(self) -> int:
        return int(self.market.get("start_ts") or 0)

    def day_ts(self, d: int) -> int:
        return int(d) * 86400 - IST_OFFSET

    def split(self) -> dict:
        n = len(self.sessions)
        a, b = round(n * SPLIT[0]), round(n * SPLIT[1])
        parts = {"train": self.sessions[:a], "valid": self.sessions[a:b], "oos": self.sessions[b:]}
        return {k: {"sessions": v, "start": self.day_ts(v[0]) if v else None, "end": self.day_ts(v[-1] + 1) if v else None,
                    "from": _date(v[0]) if v else None, "to": _date(v[-1]) if v else None, "count": len(v)} for k, v in parts.items()}

    def upto(self, tf: str, end_ts: Optional[int]) -> Dict[str, Frame]:
        """The frames with nothing at or after end_ts (the search never holds a bar of the sessions it must not see)."""
        if end_ts is None:
            return self.frames[tf]
        k = (tf, int(end_ts))
        if k not in self._cut:
            self._cut[k] = {s: _cut(f, end_ts) for s, f in self.frames[tf].items()}
        return self._cut[k]


def _date(d: int) -> str:
    return datetime.fromtimestamp(int(d) * 86400 - IST_OFFSET + 6 * 3600, IST).date().isoformat()


def _cut(f: Frame, end_ts: int) -> Frame:
    keep = f.t < end_ts
    a = np.column_stack([f.t, f.open, f.high, f.low, f.close, f.volume])[keep]
    return Frame(a, f.interval, f.symbol)


def universe_of(name: str) -> List[str]:
    """The stocks a research tests: the Nifty 50 (the default: the server fetches every chart of each from Upstox), the
    Nifty 500 (ATPS's watchlist, from the shell on a machine with the memory for it), or a comma list."""
    from ..market import symbols as symbols_mod
    if name.lower() == "nifty50":
        return list(symbols_mod.NIFTY50)
    if name.lower() == "nifty500":
        from . import universe
        return [m.yahoo for m in universe.parse(universe.SNAPSHOT.read_text())]
    return [x.strip().upper() if x.strip().upper().endswith(".NS") else f"{x.strip().upper()}.NS" for x in name.split(",") if x.strip()]


def sectors_of(symbols: Sequence[str]) -> Dict[str, str]:
    try:
        from . import universe
        members = {m.symbol: m.industry for m in universe.parse(universe.SNAPSHOT.read_text())}
    except Exception:  # noqa: BLE001 - no sector limit then
        return {}
    return {s: members.get(s.removesuffix(".NS"), "Other") for s in symbols}


async def load(market, kind: str, symbols: Optional[List[str]] = None, days: Optional[int] = None, tfs: Optional[List[str]] = None) -> Data:
    """The bars of every entry chart in the search, all starting their test on the same day (the warm-up is the widest
    candidate's: a 200 EMA on the hourly chart)."""
    tfs = tfs or [c for c in dict(SPACE[kind])["tf"]]
    days = days or (240 if kind == "stocks" else 50)
    frames: Dict[str, Dict[str, Frame]] = {}
    mk: dict = {}
    lots: dict = {}
    problems: List[str] = []
    for tf in tfs:
        sd = strategies.parse(definition(kind, {"tf": tf, "confirm": "1h", "trend": "1h", "slow": 50, "long_ema": 200}))
        fr, m, lt, pr = await lab.frames_for(market, sd, symbols or universe_of("nifty50"), days)
        frames[tf], lots = fr, lt or lots
        problems += [f"{tf}: {x}" for x in pr]
        if not mk or int(m.get("start_ts") or 0) > int(mk.get("start_ts") or 0):
            mk = m
    base = frames[tfs[0]]
    if not base:
        raise DiscoveryError("no bars could be loaded: " + "; ".join(problems[:4]))
    sessions = bt.sessions_of(base, int(mk.get("start_ts") or 0))
    return Data(kind, frames, mk, lots, list(sessions), problems, sectors_of([k for k in base if k not in lots]))


# --- trades, the portfolio and the numbers -------------------------------------------------------------------------------


def trades(sd: strategies.StrategyDef, data: Data, start_ts: int, end_ts: Optional[int], slippage_bps: float = SLIPPAGE_BPS,
           p_dir: Optional[Callable] = None, models_confirm: bool = False, signals: Optional[Callable[[Frame], Optional[dict]]] = None,
           counts: Optional[dict] = None) -> List[dict]:
    """Every trade the rules take on each instrument (one position at a time per instrument), entered from start_ts and
    before end_ts, on bars that end at end_ts. signals(frame): given entries instead of the rules' (random entries)."""
    frames = data.upto(sd.timeframe, end_ts)
    tape = bt.tape_of(data.market.get("regime"), data.market.get("vix"), data.market.get("closes"))
    closes = data.market.get("closes") or {}
    counts = counts if counts is not None else {}
    out: List[dict] = []
    kw = dict(capital=CAPITAL, hold_cap=sd.max_hold_minutes, start_ts=int(start_ts), plan=PLAN, min_rr=2.0, max_cost_share=0.25,
              slippage_bps=slippage_bps, p_dir=p_dir, models_confirm=models_confirm, risk_pct=RISK["risk_pct"], max_position_pct=RISK["position_pct"])
    for k, f in frames.items():
        if k in data.lots:
            cfg = bt.BtConfig(**{**kw, "segment": "futures", "lot_size": data.lots[k], "max_position_pct": 1000})
        else:
            cfg = bt.BtConfig(**kw)
        sig = signals(f) if signals is not None else None
        out += bt.simulate(sd, f, cfg, tape, counts, closes.get(k), signals=sig)
    if end_ts is not None:
        out = [t for t in out if t["entry_time"] < end_ts]
    out.sort(key=lambda t: (t["entry_time"], t["symbol"]))
    return out


def with_costs(ts: List[dict], mult: float) -> List[dict]:
    """The same trades with the charges multiplied (a stress test)."""
    out = []
    for t in ts:
        net = t["gross"] - t["charges"] * mult
        out.append({**t, "charges": t["charges"] * mult, "net": net, "r": net / t["risk_rupees"] if t["risk_rupees"] else 0.0})
    return out


def _ist_day(ts: float) -> int:
    return int((ts + IST_OFFSET) // 86400)


def portfolio(ts: List[dict], capital: float = CAPITAL, rules: Optional[dict] = None, sectors: Optional[Dict[str, str]] = None) -> dict:
    """The trades as one book with the trader's risk limits (RISK), in time order: a signal the limits refuse is not
    taken (the best quality score first among signals of the same minute). Closed positions count when they close.
    Returns the trades taken, how many each limit refused, and when the drawdown limit would have suspended trading.
    (A refused trade's instrument could have signalled again before that trade would have closed; that later signal is
    not added here.)"""
    r = {**RISK, **(rules or {})}
    sectors = sectors or {}
    order = sorted(ts, key=lambda t: (t["entry_time"], -(t.get("quality") or 0), t["symbol"]))
    taken: List[dict] = []
    refused: Counter = Counter()
    open_: List[dict] = []
    equity = peak = capital
    day = None
    day_start = capital
    day_pnl = 0.0
    n_today = 0
    streak = 0
    last_loss: Dict[str, float] = {}
    suspended_on = None

    def close_until(ts_: float) -> None:
        nonlocal equity, day_pnl, streak, peak, suspended_on
        for p in sorted([p for p in open_ if p["exit_time"] <= ts_], key=lambda p: p["exit_time"]):
            open_.remove(p)
            equity += p["net"]
            day_pnl += p["net"]
            streak = streak + 1 if p["net"] < 0 else 0
            if p["net"] < 0:
                last_loss[p["symbol"]] = p["exit_time"]
            peak = max(peak, equity)
            if suspended_on is None and equity / peak - 1 <= -r["suspend_dd_pct"] / 100:
                suspended_on = _date(_ist_day(p["exit_time"]))

    for t in order:
        d = _ist_day(t["entry_time"])
        if d != day:
            close_until(float("inf"))
            day, day_start, day_pnl, n_today, streak, last_loss = d, equity, 0.0, 0, 0, {}
        close_until(t["entry_time"])
        notional = t["entry"] * t["qty"]
        fut = t["symbol"] not in sectors and "FUT" in t["symbol"]
        block = notional * (r["futures_margin_pct"] / 100 if fut and r["leverage"] else 1.0)
        sec = "Index" if fut else sectors.get(t["symbol"], "Other")
        why = None
        if streak >= r["max_streak"]:
            why = "losses in a row"
        elif day_pnl <= -r["daily_loss_pct"] / 100 * day_start:
            why = "daily loss limit"
        elif n_today >= r["max_trades"]:
            why = "trades a day"
        elif len(open_) >= r["max_open"]:
            why = "open positions"
        elif t["entry_time"] - last_loss.get(t["symbol"], -1e18) < r["cooldown_min"] * 60:
            why = "cooling off after a loss"
        elif not fut and sum(p["_notional"] for p in open_ if p["_sector"] == sec) + notional > r["sector_pct"] / 100 * equity:
            why = "sector limit"
        elif sum(p["_block"] for p in open_) + block > equity:
            why = "cash" if not fut or r["leverage"] else "cash (a futures lot needs its full value without leverage)"
        if why:
            refused[why] += 1
            continue
        p = {**t, "_notional": notional, "_block": block, "_sector": sec}
        open_.append(p)
        taken.append(t)
        n_today += 1
    close_until(float("inf"))
    return {"trades": taken, "refused": dict(refused), "suspended_on": suspended_on, "rules": r}


def violations(ts: List[dict], rules: Optional[dict] = None) -> List[str]:
    """The trades taken checked again against the limits, independently of portfolio(): any breach is listed."""
    r = {**RISK, **(rules or {})}
    out = []
    by_day: Dict[int, List[dict]] = defaultdict(list)
    for t in ts:
        by_day[_ist_day(t["entry_time"])].append(t)
        if t["risk_rupees"] > CAPITAL * r["risk_pct"] / 100 * 1.001:
            out.append(f"{t['symbol']} {_date(_ist_day(t['entry_time']))}: risked ₹{t['risk_rupees']:,.0f}")
    for d, xs in by_day.items():
        if len(xs) > r["max_trades"]:
            out.append(f"{_date(d)}: {len(xs)} trades")
        for t in xs:
            n_open = sum(1 for o in xs if o["entry_time"] <= t["entry_time"] < o["exit_time"])
            if n_open > r["max_open"]:
                out.append(f"{_date(d)}: {n_open} open at once")
                break
    return out


def _ci(x: np.ndarray, seed: int = 7, n: int = 2000) -> List[Optional[float]]:
    if len(x) < 5:
        return [None, None]
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return [round(float(np.percentile(m, 5)), 4), round(float(np.percentile(m, 95)), 4)]


def daily(ts: List[dict], sessions: Sequence[int]) -> np.ndarray:
    """Net ₹ by session (by exit day), every session counted (a day without a trade is 0)."""
    days = {int(d): 0.0 for d in sessions}
    for t in ts:
        d = _ist_day(t["exit_time"] - 1)
        if d in days:
            days[d] += t["net"]
    return np.array([days[d] for d in sorted(days)])


def metrics(ts: List[dict], sessions: Sequence[int], capital: float = CAPITAL) -> dict:
    """The numbers the gates read: trades, win rate, average R after charges (and before), its 90% range, profit
    factor (₹), return, Sharpe (daily, every session, annualised), the deepest drawdown (% of the capital, fixed risk,
    and compounding)."""
    n = len(ts)
    out: dict = {"trades": n, "sessions": len(sessions), "trades_per_day": round(n / max(len(sessions), 1), 2)}
    if not n:
        return {**out, "win_rate": None, "avg_r": None, "avg_r_ci90": [None, None], "profit_factor": None, "sharpe": None, "max_dd_pct": 0.0,
                "net_rupees": 0.0, "return_pct": 0.0, "avg_gross_r": None, "cost_r": None, "compounding_dd_pct": 0.0}
    r = np.array([t["r"] for t in ts], float)
    net = np.array([t["net"] for t in ts], float)
    gross_r = np.array([t["gross"] / t["risk_rupees"] if t["risk_rupees"] else 0.0 for t in ts])
    pos, neg = net[net > 0].sum(), -net[net < 0].sum()
    dl = daily(ts, sessions) / capital
    sd = float(dl.std(ddof=1)) if len(dl) > 1 else 0.0
    eq = 1 + np.cumsum(dl)
    dd = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min()) if len(eq) else 0.0
    ceq = np.cumprod(1 + dl)
    cdd = float((ceq / np.maximum.accumulate(np.r_[1.0, ceq])[1:] - 1).min()) if len(ceq) else 0.0
    return {**out, "win_rate": round(float((r > 0).mean()), 3), "avg_r": round(float(r.mean()), 4), "median_r": round(float(np.median(r)), 4),
            "avg_r_ci90": _ci(r), "avg_gross_r": round(float(gross_r.mean()), 4), "cost_r": round(float((gross_r - r).mean()), 4),
            "profit_factor": round(float(pos / neg), 3) if neg > 0 else None, "net_rupees": round(float(net.sum()), 2),
            "return_pct": round(float(net.sum() / capital * 100), 3), "sharpe": round(float(dl.mean() / sd * math.sqrt(252)), 3) if sd > 0 else None,
            "max_dd_pct": round(dd * 100, 3), "compounding_dd_pct": round(cdd * 100, 3), "daily_sharpe": round(float(dl.mean() / sd), 5) if sd > 0 else None}


def sessions_in(data: Data, start_ts: int, end_ts: Optional[int]) -> List[int]:
    return [d for d in data.sessions if data.day_ts(d) >= start_ts and (end_ts is None or data.day_ts(d) < end_ts)]


def evaluate(kind: str, p: dict, data: Data, start_ts: int, end_ts: Optional[int], keep: bool = False, **kw) -> dict:
    """One set of parameters on one stretch, through the portfolio: its numbers (and trades when keep)."""
    try:
        sd = strategies.parse(definition(kind, p))
    except strategies.StrategyError as exc:  # a combination the strategy language cannot carry: no trades (the search moves on)
        m = metrics([], sessions_in(data, start_ts, end_ts))
        return {"metrics": {**m, "signals": 0, "refused": {}, "suspended_on": None, "error": str(exc)[:200]}, "trades": [], "raw": []}
    counts: dict = {}
    raw = trades(sd, data, start_ts, end_ts, counts=counts, **kw)
    book = portfolio(raw, rules=_rules(kind), sectors=data.sectors)
    m = metrics(book["trades"], sessions_in(data, start_ts, end_ts))
    m["signals"] = len(raw)
    m["refused"] = book["refused"]
    m["suspended_on"] = book["suspended_on"]
    out = {"metrics": m}
    if keep:
        out["trades"] = book["trades"]
        out["raw"] = raw
    return out


def _rules(kind: str) -> dict:
    # A futures lot of NIFTY is worth more than the whole capital: the index research assumes leverage is on (its margin).
    return {"leverage": True} if kind == "index" else {}


def objective(m: dict) -> float:
    """What the search maximises on the training sessions: the Sharpe (it weighs the average against its spread and the
    number of trading days), with too few trades scored below any real result."""
    if m["trades"] < MIN_TRAIN_TRADES or m.get("sharpe") is None:
        return -10.0 + m["trades"] / MIN_TRAIN_TRADES
    return float(m["sharpe"])


# --- the search ----------------------------------------------------------------------------------------------------------


Evaluator = Callable[[List[Tuple[dict, int, Optional[int]]]], List[dict]]


def sequential(kind: str, data: Data) -> Evaluator:
    def run(jobs: List[Tuple[dict, int, Optional[int]]]) -> List[dict]:
        return [evaluate(kind, p, data, s, e)["metrics"] for p, s, e in jobs]
    return run


def _suggest(kind: str, trial) -> dict:
    p = {name: trial.suggest_categorical(name, choices) for name, choices in SPACE[kind]}
    if (p["fast"], p["slow"], p["long_ema"]) == (9, 21, 200):
        p["quality"] = trial.suggest_categorical("quality", QUALITY)
    return p


def search(kind: str, run: Evaluator, start_ts: int, end_ts: int, trials: int, seed: int = 7, batch: int = 1,
           progress: Optional[Callable[[str, float], None]] = None, what: str = "search") -> dict:
    """A fixed number of trials on [start_ts, end_ts): Optuna's TPE sampler (seeded) when installed, else a seeded random
    search. Every trial is kept (the optimisation report, and the deflated Sharpe counts them)."""
    seen: Dict[str, dict] = {}
    rows: List[dict] = []
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(
            seed=seed, multivariate=True, constant_liar=True, n_startup_trials=max(10, trials // 4)))
        sampler = "Optuna TPE (seed %d)" % seed
    except ImportError:  # the research still runs, with a plainer search
        study, sampler = None, "seeded random search (Optuna not installed)"
    rng = np.random.default_rng(seed)
    done = 0
    while done < trials:
        k = min(batch, trials - done)
        if study is not None:
            asks = [study.ask() for _ in range(k)]
            ps = [_suggest(kind, t) for t in asks]
        else:
            asks = [None] * k
            ps = [{n: c[int(rng.integers(len(c)))] for n, c in SPACE[kind]} for _ in range(k)]
            for p in ps:
                if (p["fast"], p["slow"], p["long_ema"]) == (9, 21, 200):
                    p["quality"] = QUALITY[int(rng.integers(2))]
        keys = [key_of(kind, p) for p in ps]
        todo_keys = list(dict.fromkeys(kk for kk in keys if kk not in seen))  # each new rule set once (the sampler repeats some)
        todo = [(json.loads(kk), start_ts, end_ts) for kk in todo_keys]
        for kk, m in zip(todo_keys, run(todo) if todo else []):
            seen[kk] = m
        for t, p, kk in zip(asks, ps, keys):
            m = seen[kk]
            val = objective(m)
            if study is not None:
                study.tell(t, val)
            rows.append({"trial": len(rows) + 1, "params": normal(kind, p), "key": kk, "objective": round(val, 4), "metrics": m})
        done += k
        if progress:
            progress(f"{what}: {done} of {trials} trials", done / trials)
    return {"sampler": sampler, "trials": rows, "distinct": len(seen)}


def best(rows: List[dict], k: int) -> List[dict]:
    out, keys = [], set()
    for r in sorted(rows, key=lambda r: -r["objective"]):
        if r["key"] in keys or r["metrics"]["trades"] < MIN_TRAIN_TRADES:
            continue
        keys.add(r["key"])
        out.append(r)
        if len(out) >= k:
            break
    return out


# --- the checks ----------------------------------------------------------------------------------------------------------


def deflated_sharpe(daily_sr: Optional[float], returns: np.ndarray, trial_srs: Sequence[float]) -> dict:
    """The deflated Sharpe ratio (Bailey and López de Prado): the chance that the chosen Sharpe beats the best one N
    trials with no skill would show by luck, given how much the trials' Sharpes spread and the returns' skew and fat
    tails. Daily Sharpe, not annualised."""
    srs = [s for s in trial_srs if s is not None and np.isfinite(s)]
    n, T = len(srs), len(returns)
    if daily_sr is None or n < 2 or T < 10:
        return {"probability": None, "trials": n, "note": "too few trials or sessions"}
    v = float(np.var(srs, ddof=1))
    nd = statistics.NormalDist()
    sr0 = math.sqrt(v) * ((1 - GAMMA) * nd.inv_cdf(1 - 1 / n) + GAMMA * nd.inv_cdf(1 - 1 / (n * math.e)))
    x = returns - returns.mean()
    s = float(returns.std())
    skew = float((x ** 3).mean() / s ** 3) if s > 0 else 0.0
    kurt = float((x ** 4).mean() / s ** 4) if s > 0 else 3.0
    den = 1 - skew * daily_sr + (kurt - 1) / 4 * daily_sr ** 2
    z = (daily_sr - sr0) * math.sqrt(T - 1) / math.sqrt(max(den, 1e-9))
    return {"probability": round(nd.cdf(z), 4), "trials": n, "expected_best_by_luck": round(sr0, 5), "daily_sharpe": round(daily_sr, 5),
            "skew": round(skew, 3), "kurtosis": round(kurt, 3), "sessions": T}


def neighbours(kind: str, p: dict) -> List[Tuple[str, dict]]:
    """Each parameter one step either way (a flag flipped): an edge that is real does not vanish next door."""
    q = normal(kind, p)
    out = []
    for name, choices in SPACE[kind]:
        if q.get(name) not in choices:
            continue
        i = choices.index(q[name])
        for j in (i - 1, i + 1):
            if 0 <= j < len(choices):
                n = {**q, name: choices[j]}
                if key_of(kind, n) != key_of(kind, q):
                    out.append((f"{LABELS.get(name, name)} {choices[i]} -> {choices[j]}", n))
    return out


def random_signals(sd: strategies.StrategyDef, data: Data, start_ts: int, end_ts: Optional[int], seed: int) -> Callable[[Frame], dict]:
    """Entries with no skill: per instrument and side as many as the rules make in the stretch, at random bars of the
    rules' entry window and days."""
    rng = np.random.default_rng(seed)
    s0, s1 = (int(x[:2]) * 60 + int(x[3:]) for x in (sd.session_start, sd.session_end))

    def make(f: Frame) -> dict:
        real = sd.signals(f)
        ok = (f.t >= start_ts) & ((f.t < end_ts) if end_ts is not None else True) & (f.minute >= s0) & (f.minute < min(s1, bt.LAST_ENTRY_MINUTE))
        idx = np.flatnonzero(ok)
        out = {}
        for side, arr in real.items():
            k = int(np.count_nonzero(arr[ok])) if len(arr) == f.n else 0
            a = np.zeros(f.n, dtype=bool)
            if k and len(idx):
                a[rng.choice(idx, size=min(k, len(idx)), replace=False)] = True
            out[side] = a
        return out
    return make


def random_baseline(kind: str, p: dict, data: Data, start_ts: int, end_ts: Optional[int], runs: int = RANDOM_RUNS) -> dict:
    d = definition(kind, p)
    d.pop("quality", None)  # random bars are no setups: the score would turn them all down
    sd = strategies.parse(d)
    rows = []
    for k in range(runs):
        raw = trades(sd, data, start_ts, end_ts, signals=random_signals(sd, data, start_ts, end_ts, 100 + k))
        m = metrics(portfolio(raw, rules=_rules(kind), sectors=data.sectors)["trades"], sessions_in(data, start_ts, end_ts))
        rows.append({"avg_r": m["avg_r"], "sharpe": m["sharpe"], "trades": m["trades"], "profit_factor": m["profit_factor"]})
    av = np.array([r["avg_r"] for r in rows if r["avg_r"] is not None])
    sh = np.array([r["sharpe"] for r in rows if r["sharpe"] is not None])
    return {"runs": runs, "rows": rows, "avg_r_median": round(float(np.median(av)), 4) if len(av) else None,
            "avg_r_p95": round(float(np.percentile(av, 95)), 4) if len(av) else None, "sharpe_p95": round(float(np.percentile(sh, 95)), 3) if len(sh) else None}


def breakdown(ts: List[dict]) -> dict:
    """The trades by market regime, side, time of day, month, weekday and stop distance (volatility): where an edge is
    and where it is not."""
    def group(key: Callable[[dict], str]) -> List[dict]:
        g: Dict[str, List[dict]] = defaultdict(list)
        for t in ts:
            g[key(t)].append(t)
        out = []
        for k, xs in sorted(g.items()):
            r = np.array([x["r"] for x in xs])
            net = np.array([x["net"] for x in xs])
            neg = -net[net < 0].sum()
            out.append({"group": k, "trades": len(xs), "win_rate": round(float((r > 0).mean()), 3), "avg_r": round(float(r.mean()), 4),
                        "profit_factor": round(float(net[net > 0].sum() / neg), 3) if neg > 0 else None})
        return out
    stop_pct = sorted(abs(t["entry"] - t["stop"]) / t["entry"] for t in ts) if ts else []
    cuts = [stop_pct[len(stop_pct) // 3], stop_pct[2 * len(stop_pct) // 3]] if len(stop_pct) >= 3 else [0, 0]

    def vol(t: dict) -> str:
        x = abs(t["entry"] - t["stop"]) / t["entry"]
        return "1 tight stop (calm)" if x <= cuts[0] else "2 middle" if x <= cuts[1] else "3 wide stop (volatile)"
    wd = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    return {"regime": group(lambda t: t.get("regime") or "unknown"), "side": group(lambda t: t["side"]),
            "time": group(lambda t: bt.bucket(int(t.get("entry_minute") or 0))),
            "month": group(lambda t: datetime.fromtimestamp(t["entry_time"], IST).strftime("%Y-%m")),
            "weekday": group(lambda t: f"{datetime.fromtimestamp(t['entry_time'], IST).weekday()} {wd[datetime.fromtimestamp(t['entry_time'], IST).weekday()]}"),
            "volatility": group(vol), "stop_pct_cuts": [round(c * 100, 3) for c in cuts]}


def _diff_ci(a: np.ndarray, b: np.ndarray, seed: int = 7, n: int = 2000) -> List[Optional[float]]:
    """90% range of mean(a) - mean(b) (independent samples, bootstrapped)."""
    if len(a) < 5 or len(b) < 5:
        return [None, None]
    rng = np.random.default_rng(seed)
    d = rng.choice(a, (n, len(a))).mean(axis=1) - rng.choice(b, (n, len(b))).mean(axis=1)
    return [round(float(np.percentile(d, 5)), 4), round(float(np.percentile(d, 95)), 4)]


MIN_EFFECT_TRADES = 20  # on each side: below it a part is neither kept nor offered for removal


def effect(with_: List[dict], without: List[dict]) -> dict:
    a, b = np.array([t["r"] for t in with_]), np.array([t["r"] for t in without])
    ci = _diff_ci(a, b)
    verdict = ("too few trades to tell" if min(len(a), len(b)) < MIN_EFFECT_TRADES or ci[0] is None else
               "adds value" if ci[0] > 0 else "hurts" if ci[1] < 0 else "no measurable effect")
    return {"avg_r_diff": round(float(a.mean() - b.mean()), 4) if len(a) and len(b) else None, "diff_ci90": ci, "verdict": verdict}


ABLATION = [
    ("ema", "Test 1: EMA only (trend, alignment, the pullback and the confirmation candle)",
     {"adx": None, "structure": False, "vwap": False, "rvol": None, "falling_volume": False, "rsi": False, "quality": None}),
    ("ema_volume", "Test 2: EMA + volume", {"adx": None, "structure": False, "vwap": False, "rsi": False, "quality": None}),
    ("ema_volume_vwap", "Test 3: EMA + volume + VWAP", {"adx": None, "structure": False, "rsi": False, "quality": None}),
    ("ema_volume_structure", "Test 4: EMA + volume + market structure", {"adx": None, "vwap": False, "rsi": False, "quality": None}),
    ("ema_volume_adx", "Test 5: EMA + volume + ADX", {"structure": False, "vwap": False, "rsi": False, "quality": None}),
    ("ema_volume_rsi", "Test 6: EMA + volume + RSI", {"adx": None, "structure": False, "vwap": False, "quality": None}),
    ("full_no_quality", "Complete rules without the quality score", {"quality": None}),
    ("v1_0", "Test 8: complete ATPS v1.0", {}),
]
LEAVE_ONE_OUT = [("adx", {"adx": None}), ("market structure", {"structure": False}), ("VWAP", {"vwap": False}),
                 ("relative volume", {"rvol": None}), ("falling pullback volume", {"falling_volume": False}), ("RSI", {"rsi": False}),
                 ("quality score", {"quality": None}), ("trailing stop", {"trail": False})]
REPORTED_ONLY = [("target 1:1.5 (below the spec's least 1:2: reported, never a candidate)", {"rr": 1.5})]


def _loo(p: dict) -> dict:
    """A filter taken out, measured with the quality score off: a score of 80 asks for the same conditions (ADX, VWAP,
    structure, volume, ...), so with it on, taking one filter out changes no trade and says nothing."""
    return p if "quality" in p else {**p, "quality": None}


def ablation(kind: str, data: Data, start_ts: int, end_ts: int, run_many: Callable[[List[Tuple[dict, int, Optional[int]]]], List[dict]]) -> dict:
    """Indicator contribution on the sessions before the out-of-sample ones: each filter added to the EMA core, and
    each taken out of the full rules (without the quality score, which re-checks them; the score itself is taken out of
    v1.0); an effect counts when its 90% range is clear of zero."""
    jobs = [p for _, _, p in ABLATION] + [_loo(p) for _, p in LEAVE_ONE_OUT] + [p for _, p in REPORTED_ONLY]
    res = run_many([(p, start_ts, end_ts) for p in jobs])
    out = {"tests": [], "leave_one_out": [], "reported_only": []}
    by = {}
    for (key, label, p), r in zip(ABLATION, res[:len(ABLATION)]):
        by[key] = r
        out["tests"].append({"key": key, "label": label, "params": p, **{k: r["metrics"][k] for k in _SHOW}})
    core = by["ema_volume"]
    for row in out["tests"]:
        if row["key"].startswith("ema_volume_"):
            row["vs_ema_volume"] = effect(by[row["key"]]["trades"], core["trades"])
    out["tests"][1]["vs_ema"] = effect(core["trades"], by["ema"]["trades"])
    for (name, p), r in zip(LEAVE_ONE_OUT, res[len(ABLATION):len(ABLATION) + len(LEAVE_ONE_OUT)]):
        ref = "v1_0" if "quality" in p else "full_no_quality"
        e = effect(by[ref]["trades"], r["trades"])
        out["leave_one_out"].append({"without": name, "params": _loo(p), "against": ref, **{k: r["metrics"][k] for k in _SHOW}, "full_vs_without": e,
                                     "keep": e["verdict"] == "adds value"})
    for (name, p), r in zip(REPORTED_ONLY, res[len(ABLATION) + len(LEAVE_ONE_OUT):]):
        out["reported_only"].append({"label": name, "params": p, **{k: r["metrics"][k] for k in _SHOW}})
    out["removal_candidates"] = [x["without"] for x in out["leave_one_out"] if x["full_vs_without"]["verdict"] in ("no measurable effect", "hurts")]
    return out


_SHOW = ("trades", "win_rate", "avg_r", "avg_r_ci90", "avg_gross_r", "profit_factor", "sharpe", "max_dd_pct", "return_pct")


def ai_report(kind: str, data: Data, tables: Optional[Dict[str, Dict[str, float]]], ahead: Dict[str, int], train_end: int,
              end_ts: Optional[int] = None) -> dict:
    """Each AI model on its own, and their weighted consensus, against v1.0's trades (the rules and the quality score,
    the AI part left out) before end_ts (the out-of-sample start: like the indicator contribution, it never reads those
    sessions): how often its direction was right, and the trades it would keep against the ones it would turn down (a
    model that only cuts trades, without better ones, is no reason for a mandatory filter). tables:
    {model: {"SYMBOL|signal bar start": P(up)}} made offline with the ML server's own code (the past answers are not
    stored anywhere); ahead: bars ahead per entry chart."""
    if not tables:
        return {"ran": False, "note": "the models' answers for past bars are made offline with the ML server's code: none were given"}
    sd = strategies.parse(definition(kind, {}))
    base = trades(sd, data, data.start_ts, end_ts)
    frames = data.frames[sd.timeframe]
    n_ahead = int(ahead.get(sd.timeframe, 6))

    def p_side(tab: Dict[str, float], t: dict) -> Optional[float]:
        p = tab.get(f"{t['symbol'].removesuffix('.NS')}|{int(t['signal_time'])}")
        return None if p is None else (float(p) if t["side"] == "long" else 1 - float(p))

    def moved_up(t: dict) -> Optional[bool]:
        f = frames.get(t["symbol"])
        if f is None:
            return None
        i = int(np.searchsorted(f.t, t["signal_time"]))
        if i + n_ahead >= f.n or f.t[i] != t["signal_time"]:
            return None
        return bool(f.close[i + n_ahead] > f.close[i])

    rows = []
    covered_all = [t for t in base if all(p_side(tab, t) is not None for tab in tables.values())]
    for name, tab in tables.items():
        got = [(t, p_side(tab, t)) for t in base]
        got = [(t, p) for t, p in got if p is not None]
        if not got:
            rows.append({"model": name, "answers": 0, "verdict": "no answers for these trades"})
            continue
        hits = [(p > 0.5) == (mu if t["side"] == "long" else not mu) for t, p in got if (mu := moved_up(t)) is not None]
        kept = [t for t, p in got if p > 0.5]
        dropped = [t for t, p in got if p <= 0.5]
        allr = [t for t, _ in got]
        auc = _auc([p for _, p in got], [t["r"] > 0 for t, _ in got])
        e = effect(kept, dropped)
        rows.append({"model": name, "answers": len(got), "coverage": round(len(got) / max(len(base), 1), 3),
                     "direction_hit_rate": round(float(np.mean(hits)), 3) if hits else None, "auc_win": auc,
                     "kept": len(kept), "dropped": len(dropped), "avg_r_all": _avg(allr), "avg_r_kept": _avg(kept), "avg_r_dropped": _avg(dropped),
                     "kept_vs_dropped": e, "verdict": ("helps: keep it as a filter" if e["verdict"] == "adds value" else
                                                       "hurts" if e["verdict"] == "hurts" else
                                                       "no measurable help: not a reason for a mandatory filter")})
    # The weighted consensus: weights from each model's direction hit rate on the training sessions only, tried after them.
    w, hit_train = {}, {}
    for name, tab in tables.items():
        tr = [(t, p_side(tab, t)) for t in covered_all if t["entry_time"] < train_end]
        hits = [(p > 0.5) == (mu if t["side"] == "long" else not mu) for t, p in tr if p is not None and (mu := moved_up(t)) is not None]
        hit_train[name] = round(float(np.mean(hits)), 3) if hits else None
        w[name] = max(0.0, float(np.mean(hits)) - 0.5) if hits else 0.0
    later = [t for t in covered_all if t["entry_time"] >= train_end]
    cons = None
    if later and not sum(w.values()) > 0:
        cons = {"weights": {k: 0.0 for k in w}, "train_hit_rates": hit_train, "trades": len(later), "kept": None,
                "verdict": "no model's direction was right more than half the time on the training sessions: nothing to weight, no consensus"}
    if sum(w.values()) > 0 and later:
        sw = sum(w.values())
        ps = [(t, sum(w[m] * p_side(tables[m], t) for m in tables) / sw) for t in later]
        kept = [t for t, p in ps if p > 0.5]
        dropped = [t for t, p in ps if p <= 0.5]
        e = effect(kept, dropped)
        cons = {"weights": {k: round(v, 4) for k, v in w.items()}, "train_hit_rates": hit_train, "trades": len(later), "kept": len(kept), "avg_r_all": _avg(later),
                "avg_r_kept": _avg(kept), "avg_r_dropped": _avg(dropped), "kept_vs_dropped": e,
                "verdict": "helps" if e["verdict"] == "adds value" else "no measurable help" if e["verdict"] != "hurts" else "hurts"}
    eq = None  # every model with the same weight, judged on the same sessions
    if later:
        ps = [(t, float(np.mean([p_side(tables[m], t) for m in tables]))) for t in later]
        kept = [t for t, p in ps if p > 0.5]
        dropped = [t for t, p in ps if p <= 0.5]
        e = effect(kept, dropped)
        eq = {"trades": len(later), "kept": len(kept), "avg_r_all": _avg(later), "avg_r_kept": _avg(kept), "avg_r_dropped": _avg(dropped),
              "kept_vs_dropped": e, "verdict": "helps" if e["verdict"] == "adds value" else "hurts" if e["verdict"] == "hurts" else "no measurable help"}
    return {"ran": True, "base_trades": len(base), "ahead_bars": n_ahead, "models": rows, "consensus": cons, "equal_weights": eq,
            "until": _date(_ist_day(end_ts)) if end_ts else None,
            "consensus_note": "weights = each model's direction hit rate over 50% on the training sessions; judged on the validation sessions after them",
            "news": "FinBERT (news): no dated archive of past headlines per stock exists here, so its effect on past trades cannot be measured; the "
                    "live trader's news scores are kept with each decision for a forward check"}


def _avg(ts: List[dict]) -> Optional[float]:
    return round(float(np.mean([t["r"] for t in ts])), 4) if ts else None


def _auc(scores: List[float], labels: List[bool]) -> Optional[float]:
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if len(pos) < 5 or len(neg) < 5:
        return None
    s = np.array(scores)
    ranks = s.argsort().argsort() + 1.0
    rp = ranks[np.array(labels)].sum()
    return round(float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 3)


# --- the whole research --------------------------------------------------------------------------------------------------


def research(kind: str, data: Data, trials: int = TRIALS, wf_trials: int = WF_TRIALS, seed: int = 7, run: Optional[Evaluator] = None,
             run_full: Optional[Callable] = None, batch: int = 1, progress: Optional[Callable[[str, float], None]] = None,
             ai_tables: Optional[Dict[str, Dict[str, float]]] = None, ai_ahead: Optional[Dict[str, int]] = None) -> dict:
    """The research of one kind (stocks or index), start to verdict. run: evaluates parameter sets in a batch (a
    process pool offline; sequential on the server); run_full: the same with trades kept."""
    t0 = time.time()
    run = run or sequential(kind, data)
    run_full = run_full or (lambda jobs: [evaluate(kind, p, data, s, e, keep=True) for p, s, e in jobs])
    prog = progress or (lambda what, x: None)
    sp = data.split()
    s0 = data.start_ts
    v0, o0, o1 = sp["valid"]["start"], sp["oos"]["start"], None
    rep: dict = {"kind": kind, "strategy": KINDS[kind], "made_at": time.time(), "verdict": None,
                 "data": {"sessions": len(data.sessions), "from": _date(data.sessions[0]), "to": _date(data.sessions[-1]),
                          "split": {k: {kk: v[kk] for kk in ("from", "to", "count")} for k, v in sp.items()},
                          "instruments": sorted(next(iter(data.frames.values()))), "entry_charts": sorted(data.frames, key=TF_MIN.get),
                          "problems": data.problems[:20], "costs": f"segment charges (brokerage, STT, exchange, SEBI, stamp, GST) and {SLIPPAGE_BPS:g} bps slippage a side",
                          "risk": {k: v for k, v in {**RISK, **_rules(kind)}.items()},
                          "limits": [
                              "the stocks are today's list: companies that left it are missing (survivorship bias); a list as it stood on each day is not available here",
                              "a signal the risk limits refused leaves its instrument free in live trading, where a later signal could come sooner",
                              "the daily loss limit counts closed trades only (live also counts open positions' loss)",
                          ] + (["a NIFTY futures lot is worth more than the capital: the index research assumes leverage is on (15% margin); "
                                "with the default settings (leverage off) the trader cannot afford one"] if kind == "index" else [])}}
    if sp["oos"]["count"] < 10 or sp["train"]["count"] < 20:
        rep["verdict"] = "no_valid_strategy"
        rep["summary"] = [f"NO VALID STRATEGY: only {len(data.sessions)} sessions of bars; at least 20 to train and 10 untouched are needed"]
        return rep

    # 1. v1.0, the baseline: before the out-of-sample sessions, and on them (it is not chosen there, so this leaks nothing).
    prog("ATPS v1.0 baseline", 0.01)
    b_pre, b_oos = run_full([({}, s0, o0), ({}, o0, o1)])
    rep["baseline"] = {"pre_oos": b_pre["metrics"], "oos": b_oos["metrics"], "regimes": breakdown(b_pre["trades"] + b_oos["trades"]),
                       "violations": violations(b_pre["trades"] + b_oos["trades"])}
    rep["baseline"]["random_pre_oos"] = random_baseline(kind, {}, data, s0, o0, runs=max(5, RANDOM_RUNS // 2))
    rep["baseline"]["random_oos"] = random_baseline(kind, {}, data, o0, o1, runs=max(5, RANDOM_RUNS // 2))

    # 2. Indicator contribution (before the out-of-sample sessions).
    prog("indicator contribution", 0.05)
    rep["ablation"] = ablation(kind, data, s0, o0, run_full)
    if ai_tables is not None or ai_ahead is not None:  # each AI model's contribution, also before the out-of-sample sessions
        prog("AI models", 0.08)
        rep["ai"] = ai_report(kind, data, ai_tables, ai_ahead or {}, v0, o0)

    # 3. The search, on the training sessions only (their bars end where validation starts).
    srch = search(kind, run, s0, v0, trials, seed, batch, lambda w, x: prog(w, 0.1 + 0.45 * x))
    top = best(srch["trials"], TOP_K)
    rep["search"] = {"sampler": srch["sampler"], "trials": len(srch["trials"]), "distinct": srch["distinct"], "objective": "training Sharpe (daily, annualised), at least "
                     f"{MIN_TRAIN_TRADES} trades", "space": {n: c for n, c in SPACE[kind]}, "quality_choices": QUALITY,
                     "minimum_trades": {"train": MIN_TRAIN_TRADES, "valid": MIN_VALID_TRADES, "oos": MIN_OOS_TRADES},
                     "all": [{"trial": r["trial"], "objective": r["objective"], "params": r["params"],
                              **{k: r["metrics"][k] for k in ("trades", "avg_r", "profit_factor", "sharpe", "win_rate")}} for r in srch["trials"]],
                     "positive_share": round(float(np.mean([r["metrics"]["avg_r"] is not None and r["metrics"]["avg_r"] > 0 for r in srch["trials"]])), 3)}

    # 4. Validation: the best few by training on the validation sessions (bars still end before the out-of-sample ones).
    prog("validation", 0.56)
    vres = run([(r["params"], v0, o0) for r in top])
    cands = []
    for r, vm in zip(top, vres):
        ok = vm["trades"] >= MIN_VALID_TRADES and (vm["avg_r"] or -1) > 0 and (vm["sharpe"] or -1) > 0
        why = ("passed validation" if ok else
               f"only {vm['trades']} validation trades (at least {MIN_VALID_TRADES})" if vm["trades"] < MIN_VALID_TRADES else
               f"lost on the validation sessions (average {vm['avg_r']:+.3f}R, Sharpe {vm['sharpe']})" if vm["avg_r"] is not None else "no validation trades")
        cands.append({"trial": r["trial"], "params": r["params"], "changes": changes(kind, r["params"]), "train": r["metrics"], "valid": vm, "passed": ok, "why": why})
    rep["validation"] = cands
    passed = [c for c in cands if c["passed"]]
    chosen = max(passed, key=lambda c: c["valid"]["sharpe"]) if passed else None

    # 5. Walk-forward: the search run again on each earlier stretch, its best tried on the stretch after it.
    pre = sessions_in(data, s0, o0)
    cuts = [data.day_ts(pre[min(int(len(pre) * c), len(pre) - 1)]) if c < 1 else o0 for c in WF_CUTS]
    folds = []
    for k in range(len(cuts) - 1):
        prog(f"walk-forward fold {k + 1}", 0.6 + 0.15 * k / (len(cuts) - 1))
        s = search(kind, run, s0, cuts[k], wf_trials, seed + 101 * (k + 1), batch, None)
        b = best(s["trials"], 1)
        if not b:
            folds.append({"fold": k + 1, "train_to": _date(_ist_day(cuts[k]) - 1), "test": [_date(_ist_day(cuts[k])), _date(_ist_day(cuts[k + 1]) - 1)],
                          "params": None, "test_metrics": None, "note": "no trial had enough trades"})
            continue
        tm = run([(b[0]["params"], cuts[k], cuts[k + 1])])[0]
        folds.append({"fold": k + 1, "train_to": _date(_ist_day(cuts[k]) - 1), "test": [_date(_ist_day(cuts[k])), _date(_ist_day(cuts[k + 1]) - 1)],
                      "params": b[0]["params"], "train_sharpe": b[0]["metrics"]["sharpe"], "test_metrics": tm})
    pos = sum(1 for f in folds if f.get("test_metrics") and (f["test_metrics"]["avg_r"] or -1) > 0)
    tr_sh = [f["train_sharpe"] for f in folds if f.get("train_sharpe") is not None]
    te_sh = [f["test_metrics"]["sharpe"] for f in folds if f.get("test_metrics") and f["test_metrics"]["sharpe"] is not None]
    rep["walk_forward"] = {"folds": folds, "positive": pos, "of": len(folds), "trials_per_fold": wf_trials,
                           "efficiency": round(float(np.mean(te_sh) / np.mean(tr_sh)), 3) if tr_sh and te_sh and np.mean(tr_sh) > 0 else None}

    rep["candidate"] = None
    if chosen is None:
        rep["verdict"] = "no_valid_strategy"
        rep["summary"] = ["NO VALID STRATEGY: none of the best training results was positive on the validation sessions, so no candidate was chosen "
                          "and the untouched out-of-sample sessions were not used for any candidate (only for v1.0's baseline)."]
        rep["gates"] = []
        rep["seconds"] = round(time.time() - t0, 1)
        prog("done", 1.0)
        return rep

    # 6. The untouched out-of-sample sessions, once, for the chosen candidate.
    prog("out-of-sample (once)", 0.78)
    p = chosen["params"]
    c_pre, c_oos = run_full([(p, s0, o0), (p, o0, o1)])
    cm = c_oos["metrics"]
    sd = strategies.parse(definition(kind, p))
    prog("random entries", 0.82)
    rnd = random_baseline(kind, p, data, o0, o1)
    prog("stress", 0.86)
    slip2 = evaluate(kind, p, data, o0, o1, slippage_bps=2 * SLIPPAGE_BPS)["metrics"]
    slip3 = evaluate(kind, p, data, o0, o1, slippage_bps=3 * SLIPPAGE_BPS)["metrics"]
    cost15 = metrics(portfolio(with_costs(c_oos["raw"], 1.5), rules=_rules(kind), sectors=data.sectors)["trades"], sessions_in(data, o0, o1))
    prog("parameter stability", 0.9)
    nb = neighbours(kind, p)
    nres = run([(q, s0, o0) for _, q in nb])
    ref = c_pre["metrics"]["sharpe"] or 0
    stab_rows = [{"change": lbl, "avg_r": m["avg_r"], "sharpe": m["sharpe"], "trades": m["trades"],
                  "holds": (m["avg_r"] or -1) > 0 and (m["sharpe"] or -1) >= 0.5 * ref} for (lbl, _), m in zip(nb, nres)]
    stable = round(float(np.mean([r["holds"] for r in stab_rows])), 3) if stab_rows else None
    tr_daily = daily(run_full([(p, s0, v0)])[0]["trades"], sessions_in(data, s0, v0)) / CAPITAL
    dsr = deflated_sharpe(chosen["train"].get("daily_sharpe"), tr_daily, [r["metrics"].get("daily_sharpe") for r in srch["trials"]])
    leak = bt.leakage_check(sd, data.frames.get(sd.timeframe, {}), start_ts=s0)
    whole = c_pre["trades"] + c_oos["trades"]
    allm = metrics(whole, data.sessions)
    viol = violations(whole)
    rep["candidate"] = {"params": p, "changes": chosen["changes"], "definition": definition(kind, p), "train": chosen["train"], "valid": chosen["valid"],
                        "pre_oos": c_pre["metrics"], "oos": cm, "whole": allm, "random_oos": rnd,
                        "stress": {"slippage_x2": slip2, "slippage_x3": slip3, "charges_x1_5": cost15},
                        "stability": {"rows": stab_rows, "share": stable}, "deflated_sharpe": dsr, "leakage": {k: leak.get(k) for k in ("ok", "checked", "leaks")},
                        "regimes": breakdown(whole), "violations": viol, "consistency": bt.walk_forward(np.array([t["r"] for t in whole]))}
    g = []

    def gate(key: str, label: str, value: Any, ok: Optional[bool], target: str) -> None:
        g.append({"key": key, "label": label, "value": value, "value_text": value_text(key, value), "target": target, "passed": bool(ok)})
    ci = cm["avg_r_ci90"]
    gate("oos_trades", "Out-of-sample trades", cm["trades"], cm["trades"] >= MIN_OOS_TRADES, f">= {MIN_OOS_TRADES}")
    gate("expectancy", "Net expectancy after all costs (out of sample)", cm["avg_r"], (cm["avg_r"] or -1) > 0, "> 0R")
    gate("credible", "Statistically credible (90% range of the out-of-sample average)", ci, ci[0] is not None and ci[0] > 0, "lower end > 0")
    gate("profit_factor", "Profit factor (out of sample)", cm["profit_factor"], (cm["profit_factor"] or 0) > ACCEPT["pf"], f"> {ACCEPT['pf']}")
    gate("drawdown", "Maximum drawdown (portfolio, whole test)", allm["max_dd_pct"], allm["max_dd_pct"] > -ACCEPT["max_dd_pct"], f"< {ACCEPT['max_dd_pct']:g}%")
    gate("sharpe", "Sharpe (out of sample)", cm["sharpe"], (cm["sharpe"] or -9) > ACCEPT["sharpe"], f"> {ACCEPT['sharpe']:g}")
    gate("walk_forward", "Walk-forward folds positive", f"{pos} of {len(folds)}", len(folds) > 0 and pos >= math.ceil(2 * len(folds) / 3), "at least 2 of 3")
    gate("random", "Beats random entries (out of sample)", [cm["avg_r"], rnd["avg_r_p95"]],
         cm["avg_r"] is not None and rnd["avg_r_p95"] is not None and cm["avg_r"] > rnd["avg_r_p95"], "above their 95th percentile")
    gate("stability", "Parameter stability (neighbours that hold up)", stable, stable is not None and stable >= STABLE_SHARE, f">= {STABLE_SHARE:.0%}")
    gate("slippage", "Still positive at double slippage (out of sample)", slip2["avg_r"], (slip2["avg_r"] or -1) > 0, "> 0R")
    gate("overfitting", f"Deflated Sharpe for the {dsr.get('trials')} trials tried", dsr.get("probability"), (dsr.get("probability") or 0) >= DSR_MIN, f">= {DSR_MIN}")
    gate("leakage", "No look-ahead (data leakage) found", leak.get("ok"), leak.get("ok") is not False, "none")
    gate("risk", "Risk-limit violations", len(viol), not viol, "0")
    rep["gates"] = g
    failed = [x for x in g if not x["passed"]]
    rep["verdict"] = "candidate" if not failed else "no_valid_strategy"
    rep["summary"] = ([f"ATPS v1.1 CANDIDATE: every gate passed ({', '.join(chosen['changes']) or 'v1.0 rules'}); next: shadow paper, then the owner's approval"]
                      if not failed else
                      [f"NO VALID STRATEGY: the best validated candidate failed {len(failed)} of {len(g)} gates: " + "; ".join(
                          f"{x['label']} {x['value']} (needs {x['target']})" for x in failed)])
    rep["seconds"] = round(time.time() - t0, 1)
    prog("done", 1.0)
    return rep


def value_text(key: str, v: Any) -> str:
    """A gate's value as the page shows it."""
    def num(x: Any, unit: str = "") -> str:
        return "none" if x is None else f"{x:+.3f}{unit}" if unit == "R" else f"{x:.2f}{unit}" if isinstance(x, float) else f"{x}{unit}"
    if key in ("expectancy", "slippage"):
        return num(v, "R")
    if key == "credible":
        return f"{num(v[0], 'R')} to {num(v[1], 'R')}" if isinstance(v, (list, tuple)) and len(v) == 2 else num(v)
    if key == "random":
        return f"{num(v[0], 'R')} against random's {num(v[1], 'R')}" if isinstance(v, (list, tuple)) and len(v) == 2 else num(v)
    if key == "drawdown":
        return num(v, "%")
    if key == "stability":
        return "none" if v is None else f"{v:.0%}"
    if key == "leakage":
        return "none found" if v is not False else "found"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return num(v)


def summary_of(rep: dict) -> dict:
    """A run's line in the list."""
    c = rep.get("candidate") or {}
    return {"id": rep.get("id"), "kind": rep.get("kind"), "made_at": rep.get("made_at"), "verdict": rep.get("verdict"), "summary": (rep.get("summary") or [""])[0],
            "trials": (rep.get("search") or {}).get("trials"), "sessions": (rep.get("data") or {}).get("sessions"),
            "baseline_oos_avg_r": ((rep.get("baseline") or {}).get("oos") or {}).get("avg_r"), "candidate_oos_avg_r": (c.get("oos") or {}).get("avg_r"),
            "gates_passed": sum(1 for x in rep.get("gates") or [] if x["passed"]), "gates": len(rep.get("gates") or []), "source": rep.get("source")}


def clean(x: Any) -> Any:
    """JSON-safe (no NaN or infinity, numpy numbers made plain)."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# --- the pipeline on the server ------------------------------------------------------------------------------------------

SHADOW_MIN_SESSIONS = 15
SHADOW_MIN_TRADES = 30
SHADOW_MAX_SESSIONS = 40
STAGES = ("shadow", "awaiting_approval", "approved", "rejected", "failed_shadow", "rolled_back")


def locked(sid: str) -> Optional[str]:
    """Why these rules may not be edited directly (None: they may): on a single-strategy server ATPS changes only through
    the research, the shadow paper test and the owner's approval (no unvalidated parameter updates). Restoring an earlier
    version stays open (a rollback); the restored version is then not validated until approved."""
    from .. import config
    if config.SINGLE_STRATEGY and sid in atps.IDS:
        return (f"{atps.NAME}'s rules change only through the strategy research: a candidate that passes every gate, then the shadow paper "
                "test, then your approval (Strategy research page). Restoring an earlier version is still possible.")
    return None


def validated(approved: Optional[dict], sid: str, version: Optional[int]) -> bool:
    """Whether this version of the strategy passed the research, the shadow paper test and the owner's approval."""
    a = (approved or {}).get(sid) or {}
    return version is not None and a.get("version") == version


# The execution governance (the owner's review of 22 Dec 2026): one approved master strategy trades on paper on its own,
# with its instrument-specific configurations (ATPS for stocks, ATPS for the index); every other strategy, and every
# version of the master that has not passed the research, the shadow paper test and the owner's approval, is watched in
# shadow only (each signal goes through every check and its would-be outcome is recorded, no paper trade). Real orders
# stay off (config.LIVE_TRADING_ENABLED).
FAILED_VERDICTS = ("losing", "unproven")
# The strategies that may be approved to paper-trade on their own: the master (ATPS, through the strategy research and
# the shadow paper test) and NIFTY Options 5-Layer (through its own shadow record on option premiums,
# nifty_options.VALIDATION, which its routes check before the owner's approval is taken).
OPTIONS_MASTERS = ("nifty-options-5layer",)


def masters() -> tuple:
    """Read at each call (atps.IDS may change at run time, as the tests change it)."""
    return tuple(atps.IDS) + OPTIONS_MASTERS

GOVERNANCE_TEXT = {
    "approved": "Approved: passed the research, the shadow paper test and your approval. Switched on, it paper-trades on its own.",
    "failed": "Validation failed: it is watched in shadow only when switched on (every signal is checked and its would-be outcome "
              "recorded, no paper trade).",
    "unvalidated": "Not validated: research and backtests only. Switched on, it is watched in shadow only (no paper trade).",
    "not_master": "Only the master strategy (ATPS) and NIFTY Options 5-Layer can be approved to trade on their own; this one is watched in shadow only when switched on.",
    # The owner turned the validation gate off on this server (REQUIRE_VALIDATED_STRATEGY=off): no approval needed.
    "gate_off": "Not validated, and the validation gate is off on this server: switched on, it paper-trades (the trader's setting "
                "for unvalidated strategies says at what size). Real orders stay off.",
}


def permission(row: Any, approved: Optional[dict], gate: bool = True, replay: bool = False) -> dict:
    """What this strategy version may do: {"status": approved | failed | unvalidated | not_master, "mode": paper | shadow
    | off, "why"}. `gate` is config.REQUIRE_VALIDATED_STRATEGY: with it off (a test or research server) every switched-on
    strategy paper-trades as before. A replay (research) trades every strategy it replays."""
    sid, version = getattr(row, "id", None), getattr(row, "version", None)
    on = bool(getattr(row, "trading", None))
    verdict = (getattr(row, "backtest", None) or {}).get("verdict")
    master = masters()
    if validated(approved, sid, version) and sid in master:
        status = "approved"
    elif sid not in master:
        status = "failed" if verdict in FAILED_VERDICTS else "not_master" if verdict == "validated" else "unvalidated"
    else:
        status = "failed" if verdict in FAILED_VERDICTS else "unvalidated"
    if replay:
        mode = "paper"
    elif not on:
        mode = "off"
    else:
        mode = "paper" if status == "approved" or not gate else "shadow"
    why = GOVERNANCE_TEXT["gate_off" if status != "approved" and not gate and not replay else status]
    if status == "failed" and verdict:
        why += f" (backtest verdict: {verdict})"
    other = ((approved or {}).get(sid) or {}).get("version")
    if status != "approved" and other is not None:
        why += f" (version {version} is not the approved version {other})"
    return {"status": status, "mode": mode, "why": why}


class Discovery:
    """The research runs and the candidate's way to trading: shadow paper each evening, the owner's approval, rollback.
    Nothing here changes a strategy without the owner's approval, and nothing trades."""

    def __init__(self, services, cache: store.Cache, shadow_day: Optional[Callable] = None, clock: Callable[[], float] = time.time) -> None:
        self.services, self.cache, self.clock = services, cache, clock
        self.shadow_day = shadow_day  # (strategy id, definitions {label: rules}, day) -> {label: [trades]}
        self.status: dict = {"state": "idle"}
        self.task: Optional[asyncio.Task] = None
        self._shadowing = False

    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    async def runs(self) -> List[dict]:
        return list(reversed(await self.cache.get(RUNS_KEY) or []))

    async def report(self, rid: str) -> Optional[dict]:
        return await self.cache.get(KEY + rid)

    async def approved(self) -> dict:
        return await self.cache.get(APPROVED_KEY) or {}

    async def pipeline(self, sid: str) -> Optional[dict]:
        return await self.cache.get(PIPE_KEY + sid)

    async def audit(self) -> List[dict]:
        return list(reversed(await self.cache.get(AUDIT_KEY) or []))

    async def _audit(self, what: str, sid: Optional[str], by: Optional[str], data: Optional[dict] = None) -> None:
        rows = (await self.cache.get(AUDIT_KEY) or [])[-499:]
        rows.append(clean({"at": self.clock(), "what": what, "strategy": sid, "by": by or "the owner", **(data or {})}))
        await self.cache.put(AUDIT_KEY, rows)
        logger.info("strategy research: %s (%s) by %s", what, sid, by)

    async def save(self, rep: dict, source: str = "server") -> dict:
        rep = clean({**rep, "id": rep.get("id") or uuid.uuid4().hex[:12], "source": source})
        await self.cache.put(KEY + rep["id"], rep)
        runs = [r for r in (await self.cache.get(RUNS_KEY) or []) if r.get("id") != rep["id"]][-49:]
        runs.append(summary_of(rep))
        await self.cache.put(RUNS_KEY, runs)
        await self._audit(f"research run {rep['id']} ({rep.get('kind')}): {rep.get('verdict')}", KINDS.get(rep.get("kind") or ""), source,
                          {"run": rep["id"], "verdict": rep.get("verdict")})
        if rep.get("verdict") == "candidate":
            await self._propose(rep)
        return rep

    async def _propose(self, rep: dict) -> None:
        sid = KINDS[rep["kind"]]
        cur = await self.pipeline(sid)
        if cur and cur.get("stage") in ("shadow", "awaiting_approval"):
            cur.setdefault("superseded", []).append({"run": cur.get("run"), "at": self.clock()})
        row = (await store.load_strategies([sid])).get(sid)
        label = next_label(((await self.approved()).get(sid) or {}).get("label"),  # past a version that went live, even one rolled back
                           (cur or {}).get("label") if (cur or {}).get("stage") in ("approved", "rolled_back") else None)
        await self.cache.put(PIPE_KEY + sid, clean({
            "strategy": sid, "run": rep["id"], "stage": "shadow", "at": self.clock(), "label": label, "definition": rep["candidate"]["definition"],
            "changes": rep["candidate"]["changes"], "base_version": row.version if row is not None else None, "oos": rep["candidate"]["oos"],
            "shadow": {"days": [], "candidate": [], "active": []}, "history": [{"at": self.clock(), "stage": "shadow", "why": "passed every research gate"}]}))
        await self._audit("candidate entered shadow paper", sid, "research", {"run": rep["id"]})

    # --- running a research on the server (its bars from Upstox) ---------------------------------------------------------

    async def start(self, kind: str, trials: int = TRIALS, days: Optional[int] = None, by: Optional[str] = None) -> dict:
        if kind not in KINDS:
            raise DiscoveryError("kind is stocks or index")
        if self.running():
            raise DiscoveryError("a research run is already going: wait for it to finish (its progress is on the page), then start the next", 409)
        from .pipelines import quiet_hours
        if quiet_hours(self.clock()):
            raise DiscoveryError("a research run backtests the strategy hundreds of times: start it after 15:45 or before 08:45 IST, or at the "
                                 "weekend, so the live traders keep the server", 409)
        self.status = {"state": "running", "kind": kind, "started_at": self.clock(), "progress": 0.0, "step": "loading bars", "by": by}
        self.task = asyncio.create_task(self._run(kind, int(trials), days, by), name=f"discovery-{kind}")
        return self.status

    async def _run(self, kind: str, trials: int, days: Optional[int], by: Optional[str]) -> None:
        def prog(what: str, x: float) -> None:
            self.status.update({"step": what, "progress": round(x, 3)})
        try:
            data = await load(self.services.market, kind, None, days)
            rep = await asyncio.to_thread(research, kind, data, trials, WF_TRIALS, 7, None, None, 1, prog)
            rep = await self.save(rep, by or "server")
            self.status = {"state": "done", "kind": kind, "finished_at": self.clock(), "run": rep["id"], "verdict": rep["verdict"]}
        except asyncio.CancelledError:
            self.status = {"state": "cancelled", "kind": kind, "finished_at": self.clock()}
            raise
        except Exception as exc:  # noqa: BLE001 - said on the page
            logger.exception("strategy research failed")
            self.status = {"state": "failed", "kind": kind, "finished_at": self.clock(), "error": str(exc)[:300]}

    async def stop(self) -> None:
        if self.running():
            self.task.cancel()

    # --- shadow paper ------------------------------------------------------------------------------------------------------

    async def tick(self, today: Optional[str] = None, session_done: bool = True) -> List[dict]:
        """After a trading session: each candidate in shadow paper gets that session replayed with the active rules and its
        own (once per day), then is judged when it has enough of them."""
        if self.shadow_day is None or self._shadowing or not session_done:
            return []
        today = today or datetime.fromtimestamp(self.clock(), IST).date().isoformat()
        out = []
        self._shadowing = True
        try:
            for sid in KINDS.values():
                pipe = await self.pipeline(sid)
                if not pipe or pipe.get("stage") != "shadow" or today in (pipe["shadow"].get("days") or []):
                    continue
                row = (await store.load_strategies([sid])).get(sid)
                if row is None:
                    continue
                got = await self.shadow_day(sid, {"active": row.definition, "candidate": pipe["definition"]}, today)
                if got is None:
                    continue  # no session that day (a holiday) or no bars: tried again tomorrow
                pipe = await self.pipeline(sid) or pipe
                pipe["shadow"]["days"].append(today)
                for k in ("active", "candidate"):
                    pipe["shadow"][k] += [{x: t.get(x) for x in ("symbol", "side", "r", "net", "entry_time", "exit_time", "reason")} for t in got.get(k) or []]
                pipe["shadow"]["verdict"] = judge_shadow(pipe)
                v = pipe["shadow"]["verdict"]
                if v["state"] in ("passed", "failed"):
                    pipe["stage"] = "awaiting_approval" if v["state"] == "passed" else "failed_shadow"
                    pipe["history"].append({"at": self.clock(), "stage": pipe["stage"], "why": v["why"]})
                    await self._audit(f"shadow paper {v['state']}: {v['why']}", sid, "shadow paper")
                await self.cache.put(PIPE_KEY + sid, clean(pipe))
                out.append({"strategy": sid, "day": today, "verdict": v})
        finally:
            self._shadowing = False
        return out

    # --- the owner's decisions ---------------------------------------------------------------------------------------------

    async def approve(self, sid: str, by: Optional[str], note: str = "") -> dict:
        pipe = await self.pipeline(sid)
        if not pipe or pipe.get("stage") != "awaiting_approval":
            raise DiscoveryError("there is no candidate waiting for approval: it needs every research gate and the shadow paper test first", 409)
        from .. import db
        async with db.sessions()() as s:
            row = await s.get(db.TradingStrategy, sid)
            if row is None:
                raise DiscoveryError("that strategy does not exist", 404)
            if pipe.get("base_version") is not None and row.version != pipe["base_version"]:
                raise DiscoveryError("the strategy's rules changed after the research: run the research again", 409)
            frm = row.version
            sd = strategies.parse(pipe["definition"])
            row.definition, row.backtest = sd.model_dump(mode="json"), None
            to = await store.add_version(s, row, f"ATPS v{pipe['label']}: research run {pipe['run']}, shadow paper passed, approved by {by or 'the owner'}"
                                                 + (f" ({note})" if note else ""))
            await s.commit()
        ap = await self.approved()
        ap[sid] = {"version": to, "label": pipe["label"], "run": pipe["run"], "from": frm, "at": self.clock(), "by": by or "the owner",
                   "previous": {k: v for k, v in (ap.get(sid) or {}).items() if k != "previous"} or None}
        await self.cache.put(APPROVED_KEY, clean(ap))
        pipe["stage"] = "approved"
        pipe["approved"] = ap[sid]
        pipe["history"].append({"at": self.clock(), "stage": "approved", "why": f"approved by {by or 'the owner'}" + (f": {note}" if note else "")})
        await self.cache.put(PIPE_KEY + sid, clean(pipe))
        await self._audit(f"ATPS v{pipe['label']} activated as version {to} (was {frm})", sid, by, {"run": pipe["run"], "version": to, "from": frm})
        return pipe

    async def reject(self, sid: str, by: Optional[str], note: str = "") -> dict:
        pipe = await self.pipeline(sid)
        if not pipe or pipe.get("stage") not in ("shadow", "awaiting_approval", "failed_shadow"):
            raise DiscoveryError("there is no candidate to reject", 409)
        pipe["stage"] = "rejected"
        pipe["history"].append({"at": self.clock(), "stage": "rejected", "why": f"rejected by {by or 'the owner'}" + (f": {note}" if note else "")})
        await self.cache.put(PIPE_KEY + sid, clean(pipe))
        await self._audit("candidate rejected" + (f": {note}" if note else ""), sid, by, {"run": pipe.get("run")})
        return pipe

    async def rollback(self, sid: str, by: Optional[str], note: str = "") -> dict:
        """The rules before the approved version come back as the next version; the strategy is then not validated (no
        autonomous trading) unless the rules it returns to were themselves approved before."""
        ap = await self.approved()
        cur = ap.get(sid)
        if not cur:
            raise DiscoveryError("no approved version of this strategy to roll back", 409)
        from .. import db
        from sqlalchemy import select
        async with db.sessions()() as s:
            row = await s.get(db.TradingStrategy, sid)
            if row is None:
                raise DiscoveryError("that strategy does not exist", 404)
            old = (await s.execute(select(db.TradingStrategyVersion).where(db.TradingStrategyVersion.strategy_id == sid,
                                                                          db.TradingStrategyVersion.version == cur.get("from")))).scalar_one_or_none()
            if old is None:
                raise DiscoveryError(f"version {cur.get('from')} is not kept", 404)
            row.definition, row.backtest = old.definition, None
            to = await store.add_version(s, row, f"rolled back from ATPS v{cur.get('label')} (version {cur['version']}) to version {cur.get('from')} by {by or 'the owner'}"
                                                 + (f" ({note})" if note else ""))
            await s.commit()
        prev = cur.get("previous")
        if prev:
            ap[sid] = {**prev, "version": to, "restored_from": cur["version"]}
        else:
            ap.pop(sid, None)
        await self.cache.put(APPROVED_KEY, clean(ap))
        pipe = await self.pipeline(sid) or {"strategy": sid, "history": []}
        pipe["stage"] = "rolled_back"
        pipe.setdefault("history", []).append({"at": self.clock(), "stage": "rolled_back", "why": f"rolled back by {by or 'the owner'}" + (f": {note}" if note else "")})
        await self.cache.put(PIPE_KEY + sid, clean(pipe))
        await self._audit(f"rolled back ATPS v{cur.get('label')} to version {cur.get('from')} (now version {to})", sid, by, {"version": to})
        return {"version": to, "validated": sid in ap}

    async def state(self) -> dict:
        """Everything the page shows."""
        from .. import config
        ap = await self.approved()
        rows = await store.load_strategies(list(KINDS.values()))
        strat = []
        for kind, sid in KINDS.items():
            r = rows.get(sid)
            ok = validated(ap, sid, r.version if r is not None else None)
            strat.append({"kind": kind, "strategy": sid, "name": r.name if r is not None else sid, "version": r.version if r is not None else None,
                          "label": (ap.get(sid) or {}).get("label") if ok else ("1.0" if r is not None and is_v1_0(sid, r.definition) else None),
                          "validated": ok, "pipeline": await self.pipeline(sid)})
        on = bool(config.SINGLE_STRATEGY and config.REQUIRE_VALIDATED_STRATEGY)
        # What trades is what the owner switched on (Strategies page); switching one on is the owner's approval.
        switched = await store.switched_on() if config.SINGLE_STRATEGY else []
        names = {**{sid: r.name for sid, r in rows.items()}, **{sid: r.name for sid, r in (await store.load_strategies([x for x in switched if x not in rows])).items()}}
        return {"status": self.status, "strategies": strat, "runs": await self.runs(), "audit": (await self.audit())[:50],
                "autonomous": {"gate_on": on, "any_validated": any(s["validated"] for s in strat),
                               "switched_on": [{"id": x, "name": names.get(x, x)} for x in switched],
                               "note": (("no strategy is switched on (Strategies page): no new trades" if not switched else
                                         "only the strategies switched on on the Strategies page trade: " + ", ".join(names.get(x, x) for x in switched))
                                        if config.SINGLE_STRATEGY else
                                        "only the validated version trades" if on else "the validation gate is off on this server (REQUIRE_VALIDATED_STRATEGY=0)")},
                "acceptance": {**ACCEPT, "min_oos_trades": MIN_OOS_TRADES, "stable_share": STABLE_SHARE, "dsr": DSR_MIN,
                               "shadow_sessions": SHADOW_MIN_SESSIONS, "shadow_trades": SHADOW_MIN_TRADES}}


def next_label(*went_live: Optional[str]) -> str:
    """The version a new candidate is called: 1.1 after v1.0, then 1.2 once a 1.1 went live (approved, even if rolled
    back since), and so on."""
    seen = [(1, 0)]
    for lbl in went_live:
        try:
            seen.append(tuple(int(x) for x in str(lbl).split(".")[:2]))
        except (TypeError, ValueError):
            pass
    major, minor = max(v for v in seen if len(v) == 2)
    return f"{major}.{minor + 1}"


def judge_shadow(pipe: dict) -> dict:
    """The candidate's shadow paper after enough sessions: positive after costs, not reliably worse than its
    out-of-sample backtest promised, and not worse than the active rules on the same sessions."""
    sh = pipe["shadow"]
    days, c, a = len(sh["days"]), sh["candidate"], sh["active"]
    rc = np.array([t["r"] for t in c if t.get("r") is not None], float)
    ra = np.array([t["r"] for t in a if t.get("r") is not None], float)
    base = {"sessions": days, "trades": len(rc), "avg_r": round(float(rc.mean()), 4) if len(rc) else None,
            "active_trades": len(ra), "active_avg_r": round(float(ra.mean()), 4) if len(ra) else None}
    if days < SHADOW_MIN_SESSIONS or len(rc) < SHADOW_MIN_TRADES:
        if days >= SHADOW_MAX_SESSIONS:
            return {**base, "state": "failed", "why": f"only {len(rc)} trades in {days} sessions (needs {SHADOW_MIN_TRADES})"}
        return {**base, "state": "waiting", "why": f"{days} of {SHADOW_MIN_SESSIONS} sessions, {len(rc)} of {SHADOW_MIN_TRADES} trades"}
    lo = ((pipe.get("oos") or {}).get("avg_r_ci90") or [None])[0]
    net = np.array([t["net"] for t in c if t.get("net") is not None], float)
    pf = float(net[net > 0].sum() / -net[net < 0].sum()) if (net < 0).any() else None
    ok = rc.mean() > 0 and (pf is None or pf > 1.0) and (lo is None or rc.mean() >= lo) and (not len(ra) or rc.mean() >= ra.mean())
    why = (f"{len(rc)} shadow trades averaged {rc.mean():+.3f}R (profit factor {pf if pf is None else round(pf, 2)}) against "
           + (f"the active rules' {ra.mean():+.3f}R" if len(ra) else "no trade of the active rules") + f"; the backtest's out-of-sample range started at {lo}")
    if ok:
        return {**base, "state": "passed", "profit_factor": pf, "why": why}
    if days >= SHADOW_MAX_SESSIONS or rc.mean() <= 0:
        return {**base, "state": "failed", "profit_factor": pf, "why": why}
    return {**base, "state": "waiting", "profit_factor": pf, "why": why + " (not yet clear)"}


def is_v1_0(sid: str, definition_: dict) -> bool:
    """Whether these rules are ATPS v1.0's (as stored: parsed and dumped)."""
    try:
        return strategies.parse(definition_).model_dump(mode="json") == strategies.parse(strategies.BUILTINS[sid]).model_dump(mode="json")
    except strategies.StrategyError:
        return False


# --- running it from a shell (a machine with the Upstox token, several cores) ------------------------------------------------

_POOL: Dict[str, Any] = {}


def _one(job: Tuple[dict, int, Optional[int]]) -> dict:
    p, s, e = job
    return evaluate(_POOL["kind"], p, _POOL["data"], s, e)["metrics"]


def _full(job: Tuple[dict, int, Optional[int]]) -> dict:
    p, s, e = job
    r = evaluate(_POOL["kind"], p, _POOL["data"], s, e, keep=True)
    for k in ("trades", "raw"):
        r[k] = [{x: v for x, v in t.items() if x not in ("path", "snapshot")} for t in r[k]]
    return r


def run_pooled(kind: str, data: Data, trials: int, workers: int, progress=None, ai_tables=None) -> dict:
    """research() with its backtests in a pool of processes (forked: each holds the bars; recycled every few backtests,
    since the indicators of many rule sets add up)."""
    import multiprocessing as mp
    _POOL.update(kind=kind, data=data)
    with mp.get_context("fork").Pool(workers, maxtasksperchild=6) as pool:
        return research(kind, data, trials, WF_TRIALS, 7, lambda jobs: pool.map(_one, jobs, chunksize=1),
                        lambda jobs: pool.map(_full, jobs, chunksize=1), workers, progress, ai_tables,
                        {"1m": 6, "3m": 2, "5m": 6, "10m": 3, "15m": 2} if ai_tables else None)


async def _main(argv: List[str]) -> None:
    """python -m app.trading.discovery run <stocks|index> [--universe nifty50|nifty500|A,B,C] [--trials N] [--days N] [--workers N]
           [--out file.json] [--ai tables.json] [--save]
       python -m app.trading.discovery import <report.json>   (an offline run into this server's records: the page lists it)"""
    import argparse
    from .. import db
    ap = argparse.ArgumentParser(prog="python -m app.trading.discovery")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("kind", choices=list(KINDS))
    r.add_argument("--universe", default="nifty50", help="stocks: nifty50 (default), nifty500 or a comma list")
    r.add_argument("--trials", type=int, default=TRIALS)
    r.add_argument("--days", type=int, default=None)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--out", default=None)
    r.add_argument("--ai", default=None, help="the models' past answers {model: {'SYMBOL|bar start': P(up)}}")
    r.add_argument("--save", action="store_true", help="also save it into this server's records")
    i = sub.add_parser("import")
    i.add_argument("file")
    a = ap.parse_args(argv)
    if a.cmd == "import":
        await db.init_db()
        rep = await Discovery(None, store.Cache()).save(json.load(open(a.file)), source="offline")
        print(f"saved run {rep['id']}: {rep.get('verdict')}")
        return
    from ..services import default_services
    t0 = time.time()
    data = await load(default_services().market, a.kind, universe_of(a.universe) if a.kind == "stocks" else None, a.days)
    tables = json.load(open(a.ai)) if a.ai else None
    rep = await asyncio.to_thread(run_pooled, a.kind, data, a.trials, a.workers,
                                  lambda what, x: print(f"{time.time() - t0:7.0f}s {x:5.1%} {what}", flush=True),
                                  {k: v for k, v in tables.items() if not k.startswith("_")} if tables else None)
    rep = clean({**rep, "id": uuid.uuid4().hex[:12]})
    out = a.out or f"research-{a.kind}-{rep['id']}.json"
    with open(out, "w") as fh:
        json.dump(rep, fh)
    print(f"{rep['verdict']}: {(rep.get('summary') or [''])[0]}\nwritten to {out}")
    if a.save:
        await db.init_db()
        await Discovery(None, store.Cache()).save(rep, source="shell")


if __name__ == "__main__":
    import sys
    asyncio.run(_main(sys.argv[1:]))
