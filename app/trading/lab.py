"""
The strategy lab: backtests on Upstox's past intraday bars, strategies written from a plain description (the LLM turns
the words into the rules; the code checks every rule and the backtest says whether it works), and stop/target
proposals applied only after a backtest shows the change helps.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Dict, List, Optional, Tuple

from ..intraday import finished, in_session
from ..llm import LlmError
from ..market.data import MarketDataError
from . import backtest as bt
from . import store
from . import strategy as strategies
from .indicators import REGISTRY, Frame

DEFAULT_SYMBOLS = ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS", "AXISBANK.NS", "KOTAKBANK.NS"]
DEFAULT_DAYS = {"1m": 20, "3m": 30, "5m": 60, "10m": 75, "15m": 90, "30m": 180, "1h": 300, "1d": 1100}
INDEX_UNDERLYINGS = ["NIFTY", "BANKNIFTY"]


class LabError(Exception):
    pass


async def frames_for(market, sd: strategies.StrategyDef, symbols: List[str], days: int) -> Tuple[Dict[str, Frame], Optional[Frame], dict, List[str]]:
    """Bars of the strategy's size: the stocks, or the index futures for an index strategy; and the Nifty's bars for
    the regime. Returns (frames, regime frame, lot sizes by frame, problems)."""
    if sd.swing:
        return await daily_frames(market, symbols, days)
    if not hasattr(market, "key_bars"):
        raise LabError("backtests need Upstox's intraday bars (UPSTOX_ACCESS_TOKEN in Backend/.env)")
    tf = sd.timeframe
    problems: List[str] = []
    frames: Dict[str, Frame] = {}
    lots: Dict[str, int] = {}
    sem = asyncio.Semaphore(4)

    async def stock(sym: str) -> None:
        async with sem:
            try:
                inst, bars = await market.intraday_bars(sym, tf, days)
                bars = in_session(finished(bars, tf), inst.exchange)
                if len(bars) >= 100:
                    frames[sym] = Frame(bars, sd.minutes, sym)
                else:
                    problems.append(f"{sym}: only {len(bars)} bars")
            except MarketDataError as exc:
                problems.append(f"{sym}: {exc}")

    async def index(u: str) -> None:
        async with sem:
            fut = await market.index_future(u)
            if not fut:
                problems.append(f"{u}: no futures contract")
                return
            try:
                bars = in_session(finished(await market.key_bars(fut["key"], tf, days, name=fut["contract"]), tf), "NSE")
            except MarketDataError as exc:
                problems.append(f"{u}: {exc}")
                return
            if len(bars) >= 100:
                frames[fut["contract"]] = Frame(bars, sd.minutes, fut["contract"])
                lots[fut["contract"]] = int(fut["lot_size"])

    jobs = []
    if sd.instruments in ("stocks", "both"):
        jobs += [stock(s if "." in s or s.startswith("^") else f"{s}.NS") for s in symbols]
    if sd.instruments in ("index", "both"):
        jobs += [index(u) for u in INDEX_UNDERLYINGS]
    await asyncio.gather(*jobs)
    regime = None
    try:
        inst, nb = await market.intraday_bars("^NSEI", tf, days)
        nb = in_session(finished(nb, tf), inst.exchange)
        regime = Frame(nb, sd.minutes, "^NSEI") if len(nb) >= 60 else None
    except MarketDataError as exc:
        problems.append(f"Nifty 50 (for the regime): {exc}")
    return frames, regime, lots, problems


async def daily_frames(market, symbols: List[str], days: int) -> Tuple[Dict[str, Frame], Optional[Frame], dict, List[str]]:
    """Daily bars for a swing strategy: the stocks' and the Nifty's (for the regime and its tags), the last `days`
    calendar days."""
    from .swing import daily_bars

    problems: List[str] = []
    frames: Dict[str, Frame] = {}
    cut = int(time.time()) - days * 86400
    sem = asyncio.Semaphore(4)

    async def one(sym: str) -> Optional[Frame]:
        async with sem:
            try:
                bars = [b for b in daily_bars(await market.candles(sym)) if b[0] >= cut]
            except MarketDataError as exc:
                problems.append(f"{sym}: {exc}")
                return None
        if len(bars) < 150:
            problems.append(f"{sym}: only {len(bars)} daily bars")
            return None
        return Frame(bars, strategies.DAY_MINUTES, sym)

    syms = [s if "." in s or s.startswith("^") else f"{s}.NS" for s in symbols]
    got = await asyncio.gather(*(one(s) for s in syms))
    for s, f in zip(syms, got):
        if f is not None:
            frames[s] = f
    regime = await one("^NSEI")
    return frames, regime, {}, problems


def run_on(sd: strategies.StrategyDef, frames: Dict[str, Frame], regime: Optional[Frame], lots: dict, capital: float = 1_000_000) -> dict:
    stocks = {k: f for k, f in frames.items() if k not in lots}
    out_trades: List[dict] = []
    res_parts = []
    if stocks:
        r = bt.run(sd, stocks, bt.BtConfig(capital=capital), regime)
        out_trades += r["_trades"]
        res_parts.append(r)
    for k, lot in lots.items():
        # Index futures: sized on a futures margin (a lot is worth far more than 10% of the capital).
        r = bt.run(sd, {k: frames[k]}, bt.BtConfig(capital=capital, segment="futures", lot_size=lot, max_position_pct=1000), regime, leakage=False)
        out_trades += r["_trades"]
    out_trades.sort(key=lambda t: t["entry_time"])
    res = bt.score(out_trades, capital=capital)
    if res_parts:
        for k in ("counts", "leakage", "note"):
            if k in res_parts[0]:
                res[k] = res_parts[0][k]
    res["hindsight"] = bt.hindsight(out_trades)
    res["sample"] = [{k: v for k, v in t.items() if k not in ("path", "snapshot")} for t in out_trades[-200:]]
    res["_trades"] = out_trades
    return res


async def backtest(market, sd: strategies.StrategyDef, symbols: Optional[List[str]] = None, days: Optional[int] = None) -> dict:
    if sd.live_only:
        raise LabError("this strategy uses live facts (the models' answers, news or market breadth at the moment), which past bars do not have: it can only be paper-tested live")
    days = days or DEFAULT_DAYS[sd.timeframe]
    t0 = time.time()
    frames, regime, lots, problems = await frames_for(market, sd, symbols or DEFAULT_SYMBOLS, days)
    if not frames:
        raise LabError("no bars could be loaded: " + "; ".join(problems[:4]))
    res = await asyncio.to_thread(run_on, sd, frames, regime, lots)
    res["setup"] = {"timeframe": sd.timeframe, "days": days, "instruments": sorted(frames), "bars": sum(f.n for f in frames.values()),
                    "problems": problems, "seconds": round(time.time() - t0, 1),
                    "costs": ("delivery charges (STT both sides, exchange, SEBI, stamp, DP charge, GST; no brokerage) and 3 bps slippage a side; held up to "
                              f"{sd.max_hold_days} trading days" if sd.swing else
                              "intraday charges (brokerage, STT, exchange, SEBI, stamp, GST) and 3 bps slippage a side; index futures on margin")}
    return res


async def save_backtest(row_id: str, sd: strategies.StrategyDef, res: dict) -> None:
    trades = res.pop("_trades", [])
    samples = []
    for t in trades:
        s = store.sample_of(t, "backtest")
        s.update({"strategy": row_id, "timeframe": sd.timeframe, "models": None})
        samples.append(s)
    await store.add_samples(samples, "backtest", row_id, replace_backtest=True)
    from .. import db  # local: keeps this module importable without the database

    async with db.sessions()() as s:
        row = await s.get(db.TradingStrategy, row_id)
        if row is not None:
            row.backtest = store.clean({k: v for k, v in res.items() if k not in ("sample", "hindsight")} | {"at": time.time()})
            definition, score = row.definition, row.backtest
            await s.commit()
            await store.note_version_backtest(row_id, definition, score)


# --- proposals ------------------------------------------------------------------------------------------------------------


def changed(definition: dict, change: dict) -> dict:
    d = json.loads(json.dumps(definition))
    if "stop_multiple" in change:
        stop = d.get("stop") or {"type": "atr", "value": 1.5}
        if stop.get("type") not in ("atr", "pct"):
            raise LabError(f"this strategy's stop is set by {stop.get('type')}; change it in the editor")
        stop["value"] = round(float(stop.get("value", 1.5)) * float(change["stop_multiple"]), 3)
        d["stop"] = stop
    if "target_rr" in change:
        d["target"] = {"type": "rr", "value": float(change["target_rr"])}
        d["min_rr"] = min(float(d.get("min_rr", 1.5)), float(change["target_rr"]))
    return d


async def test_change(market, definition: dict, change: dict, symbols: Optional[List[str]] = None, days: Optional[int] = None) -> dict:
    """Backtests the strategy as it is and as changed, on the same bars; the change is worth applying only if it does
    better and is not losing."""
    old = strategies.parse(definition)
    new_def = changed(definition, change)
    new = strategies.parse(new_def)
    days = days or DEFAULT_DAYS[old.timeframe]
    frames, regime, lots, problems = await frames_for(market, old, symbols or DEFAULT_SYMBOLS, days)
    if not frames:
        raise LabError("no bars could be loaded: " + "; ".join(problems[:4]))
    a = await asyncio.to_thread(run_on, old, frames, regime, lots)
    b = await asyncio.to_thread(run_on, new, frames, regime, lots)
    keep = ("trades", "win_rate", "avg_r", "avg_r_ci90", "profit_factor", "net_rupees", "verdict", "why", "out_of_sample")
    better = b.get("trades", 0) >= 20 and (b.get("avg_r") or -9) > (a.get("avg_r") or -9) + 0.02 and b.get("verdict") != "losing"
    return {"current": {k: a.get(k) for k in keep}, "changed": {k: b.get(k) for k in keep}, "definition": new_def, "better": better,
            "why": ("the change did better on the same bars and is not losing" if better else
                    "the change did not do clearly better on the same bars (or is still losing): not applied"), "_new": b}


# --- a strategy from words ---------------------------------------------------------------------------------------------------


def _catalog_text() -> str:
    lines = []
    for k, spec in REGISTRY.items():
        params = ", ".join(f"{p.name}={p.default}" for p in spec.params)
        # an output whose label explains its codes (a pattern's type: 1 ascending, ...) keeps the label: "eq" needs the code
        outs = "/".join(f"{o} [{lab}]" if any(ch.isdigit() for ch in lab) else o for o, lab in spec.outputs)
        lines.append(f"{k}({params}) -> {outs}")
    return "\n".join(lines)


DSL = """A strategy is JSON:
{"name", "description", "timeframe": "1m|3m|5m|10m|15m|30m|1h|1d", "instruments": "stocks|index|both", "direction": "long|short|both",
 "regimes": [] or a subset of ["bullish","bearish","sideways","volatile","uncertain"], "counter_trend": false,
 "session_start": "09:20", "session_end": "15:00",
 "long_entry": rule, "short_entry": rule, "long_exit": rule or null, "short_exit": rule or null,
 "stop": {"type": "atr|pct|indicator|swing", "value": n, "operand": operand (indicator only)},
 "target": {"type": "rr|atr|pct|indicator", "value": n, "operand": operand (indicator only)},
 "trailing": {"type": "none|atr|pct|indicator", "value": n, "after_r": 1, "operand": operand (indicator only)},
 "max_hold_minutes": 60, "min_rr": 1.5, "models": "off|confirm",
 "holding": "intraday|swing" (swing = timeframe 1d, stocks, long only, held up to "max_hold_days": n trading days, delivery charges),
 "entry": {"type": "market|limit", "offset_atr": 0.1, "expire_bars": 2} (limit = wait for a small pullback; optional),
 "scale_out": {"enabled": false, "at_r": 1, "fraction": 0.5, "move_stop": "entry|none"} (book part early; optional),
 "require_tags": [], "avoid_tags": [] (subsets of ["strong","momentum","quiet","turbulent","anomaly","event"]; optional)}
A rule: {"all": [rule, ...]} | {"any": [rule, ...]} | {"not": rule} |
 {"left": operand, "op": "gt|gte|lt|lte|eq|cross_above|cross_below|near", "right": operand} |
 {"left": operand, "op": "rising|falling", "bars": n} | {"left": operand, "op": "between", "low": operand, "high": operand} |
 {"left": operand, "op": "is|is_not"} (a yes/no output, e.g. a candle pattern or supertrend direction up) ; near takes "pct".
 An output with codes in [brackets] (a pattern's type) is compared with "eq" to the code, e.g. a triangle's type eq 1 (ascending).
An operand: a number | "close"|"open"|"high"|"low"|"volume"|"hl2"|"hlc3"|"ohlc4" |
 {"ind": id, "params": {...}, "out": output, "shift": bars back (optional), "tf": a longer chart (optional)} |
 {"formula": "(close - ema(20)) / atr(14)"} (arithmetic on prices and indicators: + - * /, ema(20), bbands(20, 2, out=\"upper\"), abs, max, min, prev(x, n), change(x, n), avg(x, n), highest(x, n), lowest(x, n), sum(x, n)) | {"ctx": "model_prob_up|model_expected_return_pct|models_agree|news_sentiment|nifty_change_pct|breadth|sector_change_pct|scanner_score"} (live only: cannot be backtested; use only when asked).
"tf" reads the indicator from a longer chart than the strategy's own, at its last finished bar (multi-timeframe): one of
 3m|5m|10m|15m|30m|1h|1d, longer than the strategy's timeframe and a multiple of it (1d = daily works with any), e.g.
 a 5m strategy "only above the 15-minute 50 EMA" = {"left": "close", "op": "gt", "right": {"ind": "ema", "params": {"period": 50}, "tf": "15m"}}.
 Daily indicators have about 20 days of history live: keep their periods at 20 or less.
A buying strategy needs long_entry; a short-selling one short_entry; "both" needs both (mirror the rules).
Only use these indicators (id(params with defaults) -> outputs; omit params to use the defaults):
"""


async def draft(llm, text: str) -> dict:
    """The LLM writes the rules from a description; the code checks them (one retry with the error)."""
    examples = {k: strategies.BUILTINS[k] for k in ("ema-crossover", "opening-range-breakout")}
    system = ("You turn a trader's description of an intraday strategy for Indian markets (NSE) into a strategy JSON for a backtesting engine. "
              "Follow the format exactly, use only the listed indicators and outputs, and keep sensible risk (always a stop). "
              "If the description leaves something out, choose a common, conservative default and say so in notes.")
    schema = {"type": "object", "additionalProperties": False, "required": ["strategy_json", "notes"],
              "properties": {"strategy_json": {"type": "string", "description": "The strategy as a JSON object, as text"}, "notes": {"type": "string"}}}
    prompt = f"{DSL}{_catalog_text()}\n\nTwo examples:\n{json.dumps(examples)}\n\nThe trader's description:\n{text.strip()}"
    attempts, err, usage = 0, None, []
    for _ in range(2):
        attempts += 1
        try:
            res = await llm.complete_json(system, prompt if err is None else f"{prompt}\n\nYour last answer failed the check: {err}\nFix it.", schema, max_tokens=8000)
        except LlmError as exc:
            raise LabError(f"the LLM could not write it ({exc})") from exc
        usage.append(res)
        try:
            d = json.loads(res.data.get("strategy_json") or "{}")
            sd = strategies.parse(d)
        except (json.JSONDecodeError, strategies.StrategyError) as exc:
            err = str(exc)
            continue
        return {"definition": sd.model_dump(mode="json"), "rules": sd.rules_text(), "notes": res.data.get("notes", ""), "attempts": attempts,
                "live_only": sd.live_only, "_results": usage}
    raise LabError(f"the rules it wrote did not pass the check twice ({err}); describe the entry and exit more precisely")
