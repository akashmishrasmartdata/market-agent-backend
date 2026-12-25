"""
The monitoring view of the whole trading agent: its 17 engines, each with whether it is working, what it is doing now
and where to see it. Built from what is already in memory and a few counts from the database (no outside calls), so
the Engines page can poll it.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from sqlalchemy import func, select

from .. import config, db, upstox_account
from ..market.upstox import session_open
from . import store
from . import strategy as strategies
from .indicators import REGISTRY


def _e(key: str, name: str, what: str, status: str, facts: List[str], page: Optional[str] = None, note: Optional[str] = None) -> dict:
    return {"key": key, "name": name, "what": what, "status": status, "facts": [f for f in facts if f], "page": page, "note": note}


async def status(mgr) -> dict:
    s = mgr.services
    traders = list(mgr.live.values())
    tr = traders[0] if traders else None
    market = s.market
    upstox = hasattr(market, "full_quotes")
    feed = getattr(s, "feed", None)
    since = datetime.now(timezone.utc) - timedelta(days=1)
    async with db.sessions()() as ses:
        n_samples = (await ses.execute(select(func.count()).select_from(db.TradingSample))).scalar_one()
        by_source = dict((await ses.execute(select(db.TradingSample.source, func.count()).group_by(db.TradingSample.source))).all())
        n_orders = (await ses.execute(select(func.count()).select_from(db.TradingOrder).where(db.TradingOrder.created_at >= since))).scalar_one()
        n_failed = (await ses.execute(select(func.count()).select_from(db.TradingOrder).where(db.TradingOrder.created_at >= since, db.TradingOrder.status.in_(["rejected", "failed"])))).scalar_one()
        n_audit = (await ses.execute(select(func.count()).select_from(db.TradingAudit).where(db.TradingAudit.at >= since))).scalar_one()
        n_closed = (await ses.execute(select(func.count()).select_from(db.TradingTrade).where(db.TradingTrade.status == "closed", db.TradingTrade.mode == "live"))).scalar_one()
    rows = await store.load_strategies()
    parsed = []
    for r in rows.values():
        try:
            parsed.append((r, strategies.parse(r.definition)))
        except strategies.StrategyError:
            pass
    validated = sum(1 for r, _ in parsed if (r.backtest or {}).get("verdict") == "validated")
    backtested = sum(1 for r, _ in parsed if r.backtest)
    swing_n = sum(1 for _, sd in parsed if sd.swing)
    cats = sorted({spec.category for spec in REGISTRY.values()})
    patterns = [k for k, spec in REGISTRY.items() if spec.category == "structure"]
    meta = await mgr.meta.load()
    gov = mgr.gov.snapshot()
    active = gov.get("active") or {}
    running = [t for t in traders if not t.paused and not t.killed]
    positions = sum(len(t.positions) for t in traders)
    swing_pos = sum(len(t.swing.positions) for t in traders)
    pending = sum(len(t.pending) for t in traders)
    decisions = sum(len(t.decisions) for t in traders)
    taken = sum(1 for t in traders for d in t.decisions if d.get("result") == "taken")
    reg = tr.regime if tr else {}
    scan = tr.scan_info if tr else {}
    ml_url = getattr(s.ml, "base_url", None) or getattr(config, "ML_SERVER_URL", None)
    books = mgr.books()
    exposure = sum(b["exposure"] for b in books)
    capital = sum(b["capital"] for b in books) or 1.0
    last_ml = (tr._market_ml if tr else {}) or {}

    nse_open = session_open("NSE", datetime.now(timezone.utc))
    closed_note = "NSE is closed: this runs each minute 09:15-15:30 IST"

    def on(x: bool) -> str:
        return "ok" if x else "off"

    engines = [
        _e("market_data", "Market data", "Live quotes, the order book and bars from 1 minute to monthly, Indian markets only (Upstox; Yahoo for missing daily history)",
           "ok" if upstox and (feed is None or feed.connected or not nse_open) else ("warn" if upstox else "off"),
           ["Upstox" if upstox else "Yahoo only (no UPSTOX_ACCESS_TOKEN)",
            (f"live feed {'connected' if feed.connected else 'not connected'}" + ("" if feed.connected or nse_open else " (NSE closed)")) if feed else "no live feed",
            "bars 1m · 3m · 5m · 10m · 15m · 30m · 1h · 1D · 1W · 1M"], "/markets"),
        _e("technical", "Technical analysis", "Indicators, candlestick and chart patterns, support / resistance, supply / demand zones, custom formulas",
           "ok", [f"{len(REGISTRY)} indicators in {len(cats)} groups", f"{len(patterns)} market-structure and chart-pattern indicators", "formula operands (safe expressions)"], "/strategies"),
        _e("fundamental", "Fundamental analysis", "Company health 0-100 from the reported financials (growth, margins, debt, returns)",
           on(getattr(s, "fundamentals", None) is not None), ["used as the fundamental_score fact in strategy rules", "see an instrument page, Fundamentals tab"], None),
        _e("news", "News and sentiment", "News sentiment per stock and shock detection; the events calendar restricts trading around results and major events",
           on(getattr(s, "sentiment", None) is not None and getattr(s, "events", None) is not None),
           ["news_shock and event restrictions checked on every signal", "event tag blocks strategies that avoid events"], "/events"),
        _e("regime", "Market regime", "Trend / range / volatile from the Nifty, breadth and VIX, plus tags (strong, momentum, quiet, turbulent, anomaly, event)",
           "ok" if tr and (reg.get("why") != "no scan yet" or not nse_open) else ("warn" if tr else "off"),
           [closed_note if tr and reg.get("why") == "no scan yet" and not nse_open else None, f"now: {reg.get('regime')}" if reg else None, f"tags: {', '.join(reg.get('tags') or []) or 'none'}" if reg else None,
            f"hidden Markov turbulence {last_ml.get('turbulent_prob')}" if last_ml.get("turbulent_prob") is not None else None], "/autotrader"),
        _e("prediction", "AI prediction", "Direction and size of the next move (LightGBM, XGBoost and more on the ML server), GARCH volatility, HMM regime, Isolation Forest anomalies; models muted where they have been wrong",
           "ok" if ml_url else "off", [f"ML server {ml_url}" if ml_url else "ML_SERVER_URL not set", "standard output: direction, probability, expected move, volatility, confidence"], "/learning"),
        _e("strategy", "Strategy", "Rule-based strategies (built-in, your own, or written from words), intraday and swing / positional, versioned",
           "ok" if parsed else "warn", [f"{len(parsed)} strategies ({swing_n} swing)", f"{validated} validated by backtest"], "/strategies"),
        _e("scanner", "Opportunity scanner", "Each minute the Nifty 500 is scored on one batch of live quotes; the best few get bars and every strategy's rules",
           "ok" if scan.get("priced") or (tr and not nse_open) else ("warn" if tr else "off"),
           [closed_note if tr and not scan.get("priced") and not nse_open else None, f"{scan.get('priced')} of {scan.get('members')} priced" if scan else None, f"shortlist: {', '.join((scan.get('shortlist') or [])[:6])}" if scan else None], "/autotrader"),
        _e("decision", "AI decision", "Every signal through the same ordered checks, with a scorecard; the outcome is buy, sell or hold (skipped, with the reason)",
           "ok" if tr else "off", [f"{decisions} recent decisions, {taken} taken" if tr else None], "/autotrader"),
        _e("risk", "Risk", "Position size from the stop, daily loss, drawdown, sector, exposure and correlation limits, losses in a row, cooldowns",
           "ok" if tr else "off", [f"risk {tr.cfg.risk.risk_per_trade_pct}% a trade, exposure cap {tr.cfg.risk.max_exposure_pct:g}%" if tr else None,
                                   f"correlation ≥ {tr.cfg.risk.correlation_limit} counts, most {tr.cfg.risk.max_correlated}" if tr else None], "/autotrader"),
        _e("execution", "Trade execution", "Market and limit orders, partial exits, modify / cancel, every order recorded and reconciled; paper broker unless every live gate is open",
           "ok", [f"{n_orders} orders in 24 h ({n_failed} failed or rejected)", f"real orders: {'possible' if config.LIVE_TRADING_ENABLED and upstox_account.connected() else 'off'}"], "/control?tab=safety"),
        _e("monitoring", "Position monitoring", "Every few seconds: stop, target, trailing stop, scale-out, exit rule, holding limit, 15:20 square-off; swing positions each minute",
           "ok" if tr else "off", [f"{positions} intraday positions, {pending} resting orders, {swing_pos} swing positions"], "/autotrader"),
        _e("learning", "Self-learning", "Each closed trade is reviewed and filed; the learner, the strategy allocation (bandit), the trade-outcome model (champion / challenger with rollback) and proposals learn from them; the optimizer tries a small menu of rule changes each evening, chosen on older sessions and checked on the newest, and undoes one its live trades do worse with",
           "ok" if n_samples else "warn", [f"{n_samples} samples (" + ", ".join(f"{k} {v}" for k, v in sorted(by_source.items())) + ")",
                                         f"outcome model: {meta.get('state')}" + (f", champion AUC {meta['champion']['auc']:.3f}" if (meta.get("champion") or {}).get("auc") is not None else "")], "/learning"),
        _e("backtesting", "Backtesting", "Past bars with real charges and slippage: Sharpe, Sortino, drawdown, walk-forward, stress tests, a look-ahead check",
           "ok", [f"{backtested} of {len(parsed)} strategies backtested", f"{validated} validated (incl. with charges doubled)"], "/strategies"),
        _e("paper", "Paper trading", "Live markets, simulated fills on the real order book; replays of past days run the same engine",
           "ok" if running else ("warn" if traders else "off"), [f"{len(running)} of {len(traders)} traders running", f"{n_closed} closed live paper trades"], "/autotrader"),
        _e("portfolio", "Portfolio management", "All traders together: exposure by sector / instrument / direction, correlation, allocation and portfolio limits",
           "ok" if traders else "off", [f"exposure {exposure / capital * 100:.0f}% of ₹{capital:,.0f}" if traders else None], "/control?tab=portfolio"),
        _e("safety", "Safety and governance", "Global kill switch, circuit breakers (market move, stale data, order failures, runaway), portfolio limits, live-trading permission, audit log",
           "warn" if gov.get("kill_all") or active else "ok",
           ["GLOBAL KILL SWITCH ON" if gov.get("kill_all") else "kill switch off", f"{len(active)} breaker(s) active" if active else "no breaker active", f"{n_audit} audit entries in 24 h"], "/control?tab=safety"),
    ]
    return {"at": time.time(), "engines": engines, "ok": sum(1 for e in engines if e["status"] == "ok"), "total": len(engines)}
