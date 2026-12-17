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
from .execution import REPLAY_HALF_SPREAD_BPS
from . import store
from .plan import PlanSettings
from . import strategy as strategies
from .indicators import IST_OFFSET, REGISTRY, Frame
from .views import days_for

MARKET_TF = "5m"  # the live trader reads the market's regime from 5-minute bars
DEFAULT_SYMBOLS = ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS", "SBIN.NS", "BHARTIARTL.NS", "LT.NS", "AXISBANK.NS", "KOTAKBANK.NS"]
DEFAULT_DAYS = {"1m": 20, "3m": 30, "5m": 60, "10m": 75, "15m": 90, "30m": 180, "1h": 300, "1d": 1100}
INDEX_UNDERLYINGS = ["NIFTY", "BANKNIFTY"]


class LabError(Exception):
    pass


def warm_up_days(sd: strategies.StrategyDef) -> int:
    """Calendar days of bars fetched before a backtest's own days, so its indicators have settled when it starts (as
    live, where the frames carry weeks of history): an RSI 14 read 42 bars after its start was up to 6.6 points off.
    A swing strategy's are daily bars (about 245 sessions a year), not capped: its daily history comes whole anyway
    (HISTORY_YEARS), as live; a swing test once started its EMA 200 on its first day."""
    if sd.swing:
        need = sd.settle_bars()
        return -(-need * 365 // 245) + 7 if need else 0
    need = sd.bars_needed()
    return days_for(sd.minutes, need) if need else 0


async def frames_for(market, sd: strategies.StrategyDef, symbols: List[str], days: int) -> Tuple[Dict[str, Frame], dict, dict, List[str]]:
    """Bars of the strategy's size: the stocks, or the index futures for an index strategy; and the market as the live
    trader reads it: the Nifty's 5-minute bars (its regime, tags and day change), India VIX's 5-minute bars, and the
    official daily closes the day changes start from. The bars start warm_up_days(sd) earlier; the test itself is the
    last `days` (market["start_ts"]). Returns (frames, market {regime, vix, closes, start_ts}, lot sizes by frame,
    problems)."""
    if sd.swing:
        return await daily_frames(market, symbols, days, warm_up_days(sd))
    if not hasattr(market, "key_bars"):
        raise LabError("backtests need Upstox's intraday bars (UPSTOX_ACCESS_TOKEN in Backend/.env)")
    tf = sd.timeframe
    test_days, warm = days, warm_up_days(sd)
    days = test_days + warm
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
    mk: dict = {"regime": None, "vix": None, "closes": {}, "start_ts": 0, "warm_up_days": warm}
    if warm and frames:
        # The test's first day: `test_days` before the last day of bars (as the bars were fetched, back from today).
        last = max(int(f.day[-1]) for f in frames.values() if f.n)
        mk["start_ts"] = (last - test_days) * 86400 - IST_OFFSET

    async def five(sym: str, what: str) -> Optional[Frame]:
        try:
            inst, b = await market.intraday_bars(sym, MARKET_TF, days)
        except MarketDataError as exc:
            problems.append(f"{what}: {exc}")
            return None
        b = in_session(finished(b, MARKET_TF), inst.exchange)
        return Frame(b, 5, sym) if len(b) >= 60 else None

    async def closes(sym: str) -> None:
        async with sem:
            try:
                mk["closes"][sym] = bt.closes_by_day(await market.candles(sym))
            except MarketDataError:
                pass  # the day change then starts from the last 1-minute bar's close

    # As live: the regime from the Nifty's 5-minute bars, whatever the strategy's own size; India VIX up 8% = volatile.
    mk["regime"], mk["vix"] = await asyncio.gather(five("^NSEI", "Nifty 50 (for the regime)"), five("^INDIAVIX", "India VIX (for the regime)"))
    await asyncio.gather(*(closes(k) for k in [k for k in frames if k not in lots] + ["^NSEI", "^INDIAVIX"]))
    return frames, mk, lots, problems


async def daily_frames(market, symbols: List[str], days: int, warm: int = 0) -> Tuple[Dict[str, Frame], dict, dict, List[str]]:
    """Daily bars for a swing strategy: the stocks' and the Nifty's (for the regime and its tags). The test is the last
    `days` calendar days (market["start_ts"]); the `warm` days before it, as far as the history goes, only settle the
    indicators."""
    from .swing import daily_bars

    problems: List[str] = []
    frames: Dict[str, Frame] = {}
    cut = int(time.time()) - days * 86400
    sem = asyncio.Semaphore(4)

    async def one(sym: str) -> Optional[Frame]:
        async with sem:
            try:
                bars = [b for b in daily_bars(await market.candles(sym)) if b[0] >= cut - warm * 86400]
            except MarketDataError as exc:
                problems.append(f"{sym}: {exc}")
                return None
        own = sum(1 for b in bars if b[0] >= cut)
        if own < 150:
            problems.append(f"{sym}: only {own} daily bars")
            return None
        return Frame(bars, strategies.DAY_MINUTES, sym)

    syms = [s if "." in s or s.startswith("^") else f"{s}.NS" for s in symbols]
    got = await asyncio.gather(*(one(s) for s in syms))
    for s, f in zip(syms, got):
        if f is not None:
            frames[s] = f
    regime = await one("^NSEI")
    return frames, {"regime": regime, "vix": None, "closes": {}, "start_ts": cut, "warm_up_days": warm}, {}, problems


def standard_test(sd: strategies.StrategyDef, symbols: Optional[List[str]], days: Optional[int]) -> Optional[str]:
    """None when a backtest is at least the standard one (the default instruments' count and days) and so may replace
    the strategy's saved verdict and backtest samples; else why it may not (a 5-day test on two stocks once turned a
    validated strategy into "too few" and halved its live size)."""
    need = DEFAULT_DAYS[sd.timeframe]
    if days is not None and days < need:
        return f"{days} days is shorter than the standard test ({need} days for {sd.timeframe} bars)"
    if symbols and len(symbols) < len(DEFAULT_SYMBOLS) and sd.instruments != "index":
        return f"{len(symbols)} stocks are fewer than the standard test's {len(DEFAULT_SYMBOLS)}"
    return None


def plan_of(cfg) -> dict:
    """The trade plan settings a backtest uses: the running agent's (its plan, least reward to risk, most charges for the
    reward and longest holds)."""
    return {"settings": cfg.plan, "min_rr": cfg.risk.min_rr, "max_cost_share": cfg.risk.max_cost_share, "stock_hold": cfg.stock_hold_max, "index_hold": cfg.index_hold_max,
            # its fills' slippage as a replay prices them (the settings' plus the backtest's half spread: execution.py)
            "slippage_bps": float(cfg.risk.slippage_bps) + REPLAY_HALF_SPREAD_BPS}


def run_on(sd: strategies.StrategyDef, frames: Dict[str, Frame], market: Optional[dict], lots: dict, capital: float = 1_000_000,
           plan: Optional[dict] = None) -> dict:
    """The stocks and the index futures run apart (different charges and sizing) on one market tape, scored together
    over every session of the test; the look-ahead check covers both, and its finding counts in the verdict."""
    p = plan or {}
    mk = market or {}
    kw = {"plan": p.get("settings") or PlanSettings(), "min_rr": float(p.get("min_rr") or 2.0), "max_cost_share": float(p.get("max_cost_share") or 0.25),
          "p_dir": p.get("p_dir"), "models_confirm": bool(p.get("models_confirm")),  # the models' answers: only an experiment has them (versus.py)
          **({"slippage_bps": float(p["slippage_bps"])} if p.get("slippage_bps") is not None else {})}
    tape = bt.tape_of(mk.get("regime"), mk.get("vix"), mk.get("closes"))
    start = int(mk.get("start_ts") or 0)  # the bars before it only warm the indicators up
    sessions = bt.sessions_of(frames, start)
    stocks = {k: f for k, f in frames.items() if k not in lots}
    out_trades: List[dict] = []
    counts: dict = {}
    note = None
    parts = []
    if stocks:
        parts.append(bt.run(sd, stocks, bt.BtConfig(capital=capital, hold_cap=int(p.get("stock_hold") or 120), start_ts=start, **kw), leakage=False, tape=tape,
                            closes=mk.get("closes"), sessions=sessions))
    for k, lot in lots.items():
        # Index futures: sized on a futures margin (a lot is worth far more than 10% of the capital).
        parts.append(bt.run(sd, {k: frames[k]}, bt.BtConfig(capital=capital, segment="futures", lot_size=lot, max_position_pct=1000,
                                                            hold_cap=int(p.get("index_hold") or 30), start_ts=start, **kw), leakage=False, tape=tape, sessions=sessions))
    for r in parts:
        out_trades += r["_trades"]
        for c, v in (r.get("counts") or {}).items():
            counts[c] = counts.get(c, 0) + v
        note = note or r.get("note")
    out_trades.sort(key=lambda t: t["entry_time"])
    res = bt.score(out_trades, capital=capital, sessions=sessions)
    res["counts"] = counts
    if note:
        res["note"] = note
    res["leakage"] = bt.leakage_check(sd, frames, start_ts=start)
    bt.judge_leakage(res)
    res["market"] = {"regime": "Nifty 50 daily bars" if sd.swing else "Nifty 50 5-minute bars, as live" if mk.get("regime") is not None else "none (no Nifty bars)",
                     "vix": mk.get("vix") is not None, "vix_volatile_bars": tape.vix_volatile if tape is not None else 0,
                     "official_closes": len(mk.get("closes") or {})}
    res["hindsight"] = bt.hindsight(out_trades)
    res["sample"] = [{k: v for k, v in t.items() if k not in ("path", "snapshot")} for t in out_trades[-200:]]
    res["_trades"] = out_trades
    return res


async def backtest(market, sd: strategies.StrategyDef, symbols: Optional[List[str]] = None, days: Optional[int] = None, plan: Optional[dict] = None) -> dict:
    if sd.live_only:
        raise LabError("this strategy uses live facts (the models' answers, news or market breadth at the moment), which past bars do not have: it can only be paper-tested live")
    days = days or DEFAULT_DAYS[sd.timeframe]
    t0 = time.time()
    frames, mk, lots, problems = await frames_for(market, sd, symbols or DEFAULT_SYMBOLS, days)
    if not frames:
        raise LabError("no bars could be loaded: " + "; ".join(problems[:4]))
    res = await asyncio.to_thread(run_on, sd, frames, mk, lots, 1_000_000, plan)
    slip = f"{float((plan or {}).get('slippage_bps') or bt.BtConfig.slippage_bps):g} bps slippage a side"
    res["setup"] = {"timeframe": sd.timeframe, "days": days, "warm_up_days": mk.get("warm_up_days", 0), "instruments": sorted(frames),
                    "bars": sum(f.n for f in frames.values()),
                    "problems": problems, "seconds": round(time.time() - t0, 1),
                    "costs": ("delivery charges (STT both sides, exchange, SEBI, stamp, DP charge, GST; no brokerage) and " + slip + "; held up to "
                              f"{sd.max_hold_days} trading days" if sd.swing else
                              "intraday charges (brokerage, STT, exchange, SEBI, stamp, GST) and " + slip + "; index futures on margin"),
                    "plan": None if sd.swing else _plan_text(plan, sd)}
    return res


def _plan_text(plan: Optional[dict], sd: Optional[strategies.StrategyDef] = None) -> str:
    p = plan or {}
    st = p.get("settings") or PlanSettings()
    if sd is not None and sd.quality is not None:  # the single strategy runs its own fixed plan (backtest.py), as live
        return "the strategy's own plan: the target at its 1:2, its own holding time, no early exits or moved targets (as the live trader runs it)"
    if not st.adaptive and not st.manage:
        return "the strategy's own stop, target and time (the trade plan is off)"
    parts = []
    if st.adaptive:
        parts.append(f"each trade's own target (at least 1:{float(p.get('min_rr') or 2.0):g}: the past has no model answers) and holding time "
                     f"(up to {int(p.get('stock_hold') or 120)} min for stocks, {int(p.get('index_hold') or 30)} min for index futures)")
    if st.manage:
        parts.append("checked against its plan at every bar (early exits, tighter stops, targets moved further while the trend is strong)")
    if st.with_stock_trend:
        parts.append("a stock in its own clear trend traded against the market at 0.6× size")
    return "the agent's trade plan: " + "; ".join(parts)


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


async def test_change(market, definition: dict, change: dict, symbols: Optional[List[str]] = None, days: Optional[int] = None,
                      plan: Optional[dict] = None) -> dict:
    """Backtests the strategy as it is and as changed, on the same bars; the change is worth applying only if it does
    better and is not losing."""
    old = strategies.parse(definition)
    new_def = changed(definition, change)
    new = strategies.parse(new_def)
    days = days or DEFAULT_DAYS[old.timeframe]
    frames, mk, lots, problems = await frames_for(market, old, symbols or DEFAULT_SYMBOLS, days)
    if not frames:
        raise LabError("no bars could be loaded: " + "; ".join(problems[:4]))
    a = await asyncio.to_thread(run_on, old, frames, mk, lots, 1_000_000, plan)
    b = await asyncio.to_thread(run_on, new, frames, mk, lots, 1_000_000, plan)
    keep = ("trades", "win_rate", "avg_r", "avg_r_ci90", "profit_factor", "net_rupees", "verdict", "why", "out_of_sample")
    better = b.get("trades", 0) >= 20 and (b.get("avg_r") or -9) > (a.get("avg_r") or -9) + 0.02 and b.get("verdict") != "losing"
    # Saved as the editor saves it (every field), so that saving it again unchanged is not taken for an edit.
    return {"current": {k: a.get(k) for k in keep}, "changed": {k: b.get(k) for k in keep}, "definition": new.model_dump(mode="json"), "better": better,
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
