"""
The Stock Market Intelligence agent, designed from the project brief: a Supervisor with the specialist agents as its
skills, paper trading only, numbered requirements with what covers each (and, honestly, what is not built yet).
Created on first start when the database has no agent; the owner changes it like any other agent.
"""

from __future__ import annotations

from .skills import SKILLS
from .types import AgentDefinition, ScheduleSpec

DEFAULT_AGENT = AgentDefinition.model_validate(
    {
        "name": "Stock Market Intelligence Agent",
        "goal": (
            "Give data-driven market predictions for the Indian market (Nifty 50, Bank Nifty, Nifty 50 stocks, gold and "
            "silver): expected price and range, direction with its probability, news and technical sentiment, risk and a "
            "confidence level, and explain why. Never claim certainty; give no signal when the confidence is too low."
        ),
        "role": {
            "title": "the Supervisor of the stock market specialist agents",
            "skills": list(SKILLS),
            "data_scope": "Daily prices (Yahoo Finance), company facts, news headlines (RSS), the ML server's finance models",
        },
        "instructions": [
            "When someone asks to predict an instrument, use report.market_prediction with the horizon they name (1 = next trading day).",
            "For 'which stocks look strongest', use report.watchlist_scan.",
            "When the backtest shows the price models did not beat the random walk, say it in one plain sentence.",
            "Mention news headlines only from news.sentiment results, with their source.",
            "For questions about how accurate or reliable the models are, use backtest.model_validation.",
        ],
        "guardrails": {
            "denied_topics": ["placing real buy or sell orders", "guaranteed returns or 'sure-shot' tips", "personal tax or legal advice"],
            "min_confidence_for_signal": "medium",
        },
        "budget": {"period": "month", "limit_usd": 50, "timezone": "Asia/Kolkata"},
        "rules": [
            {"id": "rule-1", "title": "Data date", "text": "Always say which day's close the answer is based on."},
            {"id": "rule-2", "title": "No signal means no signal", "text": "When the report says no signal or sideways, do not suggest buying or selling."},
            {"id": "rule-3", "title": "High risk", "text": "When the risk level is high, put the risk first in the answer."},
        ],
        "watchlist": ["^NSEI", "^NSEBANK", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS", "SBIN.NS", "BHARTIARTL.NS", "GOLDBEES.NS"],
        "default_horizon_days": 1,
        "requirements": [
            {"id": "R1", "text": "Stock price forecasting: expected future price and range", "covered_by": ["skill:prediction.price_forecast", "skill:report.market_prediction"], "status": "done", "how": "Kronos + Chronos-2 on the ML server, ensemble weighted by backtest error"},
            {"id": "R2", "text": "Market direction: bullish, bearish or sideways with a probability", "covered_by": ["skill:prediction.direction", "skill:report.market_prediction"], "status": "done", "how": "LightGBM + XGBoost and the price models, combined by rules"},
            {"id": "R3", "text": "Index forecasting: Nifty 50, Sensex, Bank Nifty", "covered_by": ["skill:report.market_prediction"], "status": "done", "how": "^NSEI, ^BSESN, ^NSEBANK daily candles"},
            {"id": "R4", "text": "Market volatility and risk of a significant decline", "covered_by": ["skill:risk.assess"], "status": "done", "how": "volatility, 95% VaR over the horizon, worst past loss, drawdown, beta"},
            {"id": "R5", "text": "Market sentiment from news", "covered_by": ["skill:news.sentiment"], "status": "done", "how": "RSS headlines scored by FinBERT (non-commercial licence; LLM when switched off)"},
            {"id": "R6", "text": "Technical analysis: RSI, MACD, moving averages, volume, support and resistance", "covered_by": ["skill:technical.analyze"], "status": "done", "how": "computed from daily candles"},
            {"id": "R7", "text": "Fundamental analysis: earnings, revenue, debt, valuation", "covered_by": ["skill:fundamental.snapshot"], "status": "partial", "how": "latest ratios from Yahoo Finance; no financial-report reading yet"},
            {"id": "R8", "text": "Economic analysis: inflation, interest rates, currency, global markets", "covered_by": ["skill:macro.snapshot"], "status": "partial", "how": "Nifty, Sensex, India VIX, USD/INR, gold, silver, crude (Indian prices with Upstox); no inflation / RBI data feed yet"},
            {"id": "R9", "text": "Stock ranking: strongest predicted performance", "covered_by": ["skill:report.watchlist_scan"], "status": "done", "how": "forecast return per unit of risk over the watchlist"},
            {"id": "R10", "text": "Commodity forecasting: gold, silver, crude", "covered_by": ["skill:report.market_prediction"], "status": "partial", "how": "Gold and silver via the NSE ETFs GOLDBEES/SILVERBEES (years of history); MCX futures have live prices and charts but too little history for a full forecast"},
            {"id": "R11", "text": "Backtesting and a track record of the predictions", "covered_by": ["skill:backtest.strategy", "skill:backtest.track_record", "skill:backtest.model_validation"], "status": "done", "how": "paper strategy backtests with costs; every prediction checked after its date; walk-forward validation of every model over the Nifty 50"},
            {"id": "R12", "text": "Risk and confidence check; no signal when confidence is insufficient", "covered_by": ["guardrail:min_confidence_for_signal", "skill:report.market_prediction"], "status": "done", "how": "confidence from backtests and agreement, decided in code"},
            {"id": "R13", "text": "Daily automated market analysis", "covered_by": ["schedule:Daily pre-market report"], "status": "partial", "how": "a schedule ready to switch on (off by default: it spends LLM budget every weekday)"},
            {"id": "R14", "text": "Intraday movement prediction", "covered_by": [], "status": "cannot", "how": "needs intraday data from a licensed provider (Upstox / Kite); daily candles only for now"},
            {"id": "R15", "text": "Portfolio analysis: expected returns and portfolio risk", "covered_by": [], "status": "cannot", "how": "not built yet (needs the holdings as input)"},
            {"id": "R16", "text": "Alerts by email or WhatsApp", "covered_by": [], "status": "cannot", "how": "not built yet; schedule results are saved and readable through the API"},
            {"id": "R17", "text": "Financial LLM (FinGPT)", "covered_by": [], "status": "cannot", "how": "needs a GPU / 16 GB+ server; the Supervisor LLM does the financial reasoning meanwhile"},
        ],
    }
)

DEFAULT_SCHEDULES = [
    ScheduleSpec(
        label="Daily pre-market report",
        cron="45 8 * * 1-5",
        timezone="Asia/Kolkata",
        task="Give the market prediction report for Nifty 50 and Bank Nifty for the next trading day, then scan the watchlist for the next 5 trading days.",
        enabled=False,
    )
]
