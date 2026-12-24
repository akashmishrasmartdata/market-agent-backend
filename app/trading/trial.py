"""
The strategy trial (the owner's request of 23 Dec 2026): eleven published strategies, each in a paper book of its own,
side by side for a week or more, to see which works best. On the owner's word of the same day ("improve the 11
themselves") each one trades its published rules as far as the sources could be read; what a source does not say, or
what could not be read, is named in its definition (trial.pending: SOURCE VERIFICATION PENDING / DATA PENDING).

  - Rule strategies on the Nifty 50 stocks (Rs 10 lakh, at most 10 positions of Rs 1 lakh, long only: no short overnight
    in the cash market, delivery charges, SLIPPAGE_BPS a side):
      Parabolic SAR      Wilder's stop and reverse as a stop order, long side: bought when the day's high touches the falling SAR,
                         sold when the low touches the rising SAR, at the SAR (or the open, past it on a gap).
      ADX + DI           StockCharts: +DI over -DI with ADX over 25 (signalled at the close); the stop is the signal day's
                         low (the DI crossing back does not sell), trailed by the Parabolic SAR.
      Ichimoku           StockCharts' pullback: above the cloud's lower line, a close under the base line, then a close
                         over the conversion line; the stop is the pullback's low, trailed by the Parabolic SAR.
      Supertrend         10, 3 on weekly bars (Quantified Strategies' test), signalled at the week's last close.
      EMA 20/50, Williams %R(2): their rules on the day's close (close_rules).
    Their signals at a close are filled at the next session's open (see Fills below).
  - Bollinger mean reversion (CrossTrade): 5-minute bars, long and short, intraday; replayed bar by bar after the close
    on the day's bars (a signal bar's close -> the next bar's open, the stop, the middle-band target, the 15-bar time
    stop, flat at 15:25).
  - Portfolios: Dual momentum GEM (US funds, monthly, in rupees), the Nifty100 Low Volatility 30 and the Nifty200
    Momentum 30 (NSE's methods, with their buffers and weights).
  - Buy the dip (the 10 furthest below the 20-day average, weekly): no published rules, Experimental.

What trades is what the owner switches on on the Strategies page. A book starts on the first evening after its switch
went on; switched off, it opens nothing new (its positions leave on their own rules, a portfolio at its next review).
Paper only: no order is ever sent, and the auto trader never trades these.

Fills (FILL, per book): next_open, the realistic one: a signal at a close is an order filled at the next session's open
(stops during the day, the SAR as a stop order); close: as the sources publish them, at the signal's close (kept for the
backtests). The same code runs the backtests (backtest(); trial_reference.json): what the rules did, not what they will do.

History: a book belongs to the engine (VERSION) and the strategy's rules version (rules_version); when either changes,
or the owner resets it, the book is archived (ARCHIVE_KEY, never deleted) and a new one is started. New rules switch the
strategy off (store.ensure_builtins): a new version never trades on an old switch.

The books live in the trading cache (BOOKS_KEY); each evening's run is recorded (RUNS_KEY) and claimed once (DONE_KEY).
"""

from __future__ import annotations

import asyncio
import bisect
import json
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from zoneinfo import ZoneInfo

from . import costs
from . import trial_lists
from .indicators import DAY_MINUTES, Frame, atr, hh, ll, shift

IST = ZoneInfo("Asia/Kolkata")


# The rule helpers of app/trading/strategy.py (the same dicts), here so that this module can be imported before it:
# strategy.py reads DEFINITIONS at its end, and this module imports it after DEFINITIONS (below).
def I(ind: str, out: Optional[str] = None, **params) -> dict:  # noqa: E743
    d: Dict[str, Any] = {"ind": ind, "params": params}
    if out:
        d["out"] = out
    return d


def C(left, op: str, right=None, **kw) -> dict:
    d = {"left": left, "op": op, **kw}
    if right is not None:
        d["right"] = right
    return d


def ANY(*xs) -> dict:
    return {"any": list(xs)}


def F(text: str) -> dict:
    return {"formula": text}


logger = logging.getLogger("trading.trial")

VERSION = "2026-12-23-realistic"  # the engine's version: a book kept under another is archived and a new one started (never reset)
CAPITAL = 1_000_000.0
SLOTS = 10
SLOT_RUPEES = 100_000.0
SLIPPAGE_BPS = 3.0
SEGMENT = "equity_delivery"
INTRADAY_SEGMENT = "equity_intraday"
US_SEGMENT = "us_fund"
US_COST_PCT = 0.10  # a side, assumed for US funds through an Indian broker (no Indian STT); the rupee conversion is not charged
MIN_TRADE_RUPEES = 2_000.0  # a portfolio's rebalance leaves out smaller changes (the charges would be most of them)
RUN_AFTER_MIN = 15 * 60 + 45  # IST: the day's daily bars are final by then
RUN_UNTIL_MIN = 23 * 60
RETRY_SECONDS = 15 * 60  # a run that found no data for today tries again this much later
MIN_BARS = 260  # a year of daily bars and a little more
KEEP_CLOSED = 2000
KEEP_RUNS = 60
BOOKS_KEY = "trial:books"
ARCHIVE_KEY = "trial:archive:"  # + strategy id + ":" + when: a book of earlier rules (or engine), or reset; kept, never deleted
ENGINE_NOTE = "a signal at a close is now filled at the next session's open; win rates count a whole position as one trade"
FILL = "next_open"  # a signal at a close is filled at the next session's open; "close": as published, at the signal's close
FILLS = ("next_open", "close")
FILL_TEXT = ("a signal at a day's close is filled at the next session's open (plus slippage), as a real order would be; stops are "
             "touched during the day (at the stop, or the open past it); the SAR as a stop order; the indices at their review day's "
             "close; GEM at the next US close; Bollinger at the next 5-minute bar's open")
RUNS_KEY = "trial:runs"
DONE_KEY = "trial:done:"  # + day
COMPARE = ("atps-stocks", "atps-index", "nifty-options-5layer")  # the owner's other strategies, shown beside the trial
REFERENCE = Path(__file__).parent / "trial_reference.json"  # in git (data/ is not)
EPOCH_ORD = date(1970, 1, 1).toordinal()  # Frame.day (IST day number) + this = date ordinal

NIFTY = "^NSEI"
SAR_STEP, SAR_MAX = 0.02, 0.2
# Bollinger mean reversion (CrossTrade, its page and its Pine Script)
BB_PERIOD, BB_MULT, BB_ADX_MAX, BB_ATR, BB_STOP_ATR, BB_TIME_BARS, BB_WICK_BODY, BB_STRUCTURE = 20, 2.0, 25.0, 14, 1.0, 15, 1.5, 20
LAST_SIGNAL_MIN = 15 * 60 + 15  # a signal bar starting at or after 15:15 would enter on the flattening bar
FLAT_MIN = 15 * 60 + 20  # flat at the close of the 15:20 bar (15:25), as an intraday (MIS) position must be
# Dual momentum GEM: Antonacci's funds (his FAQ: IVV, VEU, BND) and T-bills (BIL)
GEM = {"us": "IVV", "world": "VEU", "bonds": "BND", "bills": "BIL"}
GEM_NAMES = {"IVV": "S&P 500 (IVV)", "VEU": "the world outside the US (VEU)", "BND": "US bonds (BND)", "BIL": "T-bills (BIL)"}
# The NSE indices
INDEX_MONTHS = {"low_vol_30": (3, 6, 9, 12), "momentum_30": (6, 12)}
SNAPSHOT_REVIEW = {"low_vol_30": (2026, 9), "momentum_30": (2026, 6)}  # the reviews trial_lists' members come from
LOW_VOL_KEEP, LOW_VOL_CAP = 60, 0.03
MOM_IN, MOM_OUT, MOM_CAP = 15, 45, 0.05
INDEX_SIZE = 30

_ON_CLOSE = dict(timeframe="1d", holding="swing", direction="long", instruments="stocks", own_book=True, max_hold_days=250, min_rr=0,
                 stop={"type": "pct", "value": 99}, target={"type": "pct", "value": 100})  # stop and target unused (own_book)
ROC20 = I("roc", period=20)
BOOK_50 = "its own paper book in the strategy trial: Rs 10 lakh, at most 10 positions of Rs 1 lakh, the Nifty 50 stocks, delivery charges"
RANK_50 = "; more signals than free positions: the highest 20-day rate of change first (the trial's own rule)"
FILL_RULE = "the signal at the day's close; filled at the next session's open, plus slippage (as published: at that close)"
SAR_TRAIL = ("then the Parabolic SAR (0.02 step, 0.2 maximum) while it is below the price and above that low: sold at the stop "
             "(at the open, when the day opens below it)")


def _d(name: str, category: str, kind: str, description: str, source: str, claim: str, here: str = "", verified: str = "verified",
       pending: Optional[List[str]] = None, rules: Optional[Dict[str, str]] = None, universe: str = "nifty50", **extra: Any) -> dict:
    """here: what differs from the published version (checked against the sources on 23 Dec 2026)."""
    text = f"{description} Source: {source}. Published claim: {claim}." + (f" Here: {here}." if here else "")
    trial = {"kind": kind, "category": category, "universe": universe, "source": source[:600], "verified": verified,
             "pending": list(pending or []), "rules": dict(rules or {})}
    return {**_ON_CLOSE, "name": name, "description": text, "trial": trial, **extra}


# The eleven, with their published rules.
DEFINITIONS: Dict[str, dict] = {
    "web-parabolic-sar": _d(
        "Parabolic SAR (stop and reverse, long side)", "swing", "sar",
        "Wilder's Parabolic SAR as a stop order: buy when the day's high touches the falling SAR, sell when the day's low touches the rising SAR.",
        "J. Welles Wilder, New Concepts in Technical Trading Systems (1978); StockCharts ChartSchool, Parabolic SAR (0.02 step, 0.2 maximum, "
        "never inside the last two bars' range); eSignal's Parabolic SAR study ('whenever the market penetrates this stop and reverse point, "
        "you liquidate your current position and take the opposite position')", "a trend-follower: few wins, larger ones",
        "the long side only: Wilder's system is always in the market, reversing to a short at each touch; the cash market holds no short "
        "overnight, so the short half is left out (a deviation from the source)", verified="partly",
        pending=["Wilder's book could not be read (no copy online): the rules are from secondary sources that agree with each other "
                 "(StockCharts, eSignal, Incredible Charts): SOURCE VERIFICATION PENDING",
                 "long only: Wilder's stop and reverse goes short at each touch (left out in the cash market): a deviation from the source"],
        rules={"buy_when": "the day's high touches the falling SAR (0.02 step, 0.2 maximum): bought at the SAR, or at the open when the day "
                           "opens above it (a stop order resting from the evening before)",
               "exit_long_when": "the day's low touches the rising SAR: sold at the SAR, or at the open when the day opens below it",
               "stop": "the SAR itself: it rises each day by the acceleration factor (0.02 more for each new high, at most 0.2), never above "
                       "the last two days' lows", "target": "none (the SAR only)", "trailing": "the SAR",
               "entry": "a stop order at the SAR (more touches than free positions: the highest 20-day rate of change of the evening "
                        "before first)", "hold": "until the SAR is touched", "book": BOOK_50 + RANK_50}),
    "web-adx-di": _d(
        "ADX + DI cross with a low stop (daily)", "swing", "adx_di",
        "Buy when +DI crosses above -DI with ADX(14) over 25; the stop is the signal day's low, trailed by the Parabolic SAR.",
        "StockCharts ChartSchool, Average Directional Index (ADX): buy on +DI crossing above -DI with ADX above 25, stop at the signal "
        "day's low ('the signal remains in force as long as this low holds, even if +DI crosses back below -DI'), a Parabolic SAR "
        "trailing stop", "a trend-follower", verified="partly",
        pending=["Wilder's extreme-point rule (secondary sources: eSignal, Oxford Strat: after the cross, buy only when the price passes "
                 "the cross day's high) is not used: the trial follows StockCharts (bought on the cross itself); the book's own wording "
                 "could not be read: SOURCE VERIFICATION PENDING"],
        rules={"buy_when": "+DI(14) crosses above -DI(14) while ADX(14) is above 25 at the day's close: bought at the next session's open "
                           "(as published: at that close); not bought when it opens at or under the stop",
               "exit_long_when": "only at the stop: +DI crossing back below -DI does not sell",
               "stop": "the signal day's low, " + SAR_TRAIL + "; from the day it is bought",
               "target": "none", "trailing": "the Parabolic SAR (above the first stop only)",
               "entry": FILL_RULE, "hold": "until the stop is touched", "book": BOOK_50 + RANK_50}),
    "web-dual-momentum": _d(
        "Dual momentum GEM (monthly)", "allocation", "gem",
        "Antonacci's Global Equities Momentum: each month, the S&P 500 if it beat T-bills over 12 months (or the world outside the US, "
        "if that did better still), otherwise US bonds.",
        "Gary Antonacci, Dual Momentum Investing (2014): S&P 500, MSCI ACWI ex-US and US aggregate bonds, 12-month total returns, "
        "monthly; ETF stand-ins IVV, VEU and BND from his FAQ, T-bills as BIL; the absolute test first, as he uses it (his book's p. 98, "
        "quoted from his email in the Quantopian forum and by Index Swing Trader, 2016); his paper Absolute Momentum (2014): excess "
        "return over T-bills, monthly, total returns",
        "about 17% a year 1974-2013 in the book, with smaller falls than stocks", universe="gem", verified="partly",
        pending=["Antonacci's own site (optimalmomentum.com) and book could not be read: the order of the tests (the S&P 500 against "
                 "T-bills first, then against the world) is from two secondary accounts that quote him; the book's flowchart (p. 101) "
                 "tests the world first, which differs in one case (the world ahead while the S&P 500 is under T-bills: bonds here, "
                 "the world there): SOURCE VERIFICATION PENDING"],
        rules={"buy_when": "on the month's last US close: if IVV (the S&P 500) gained more than BIL (T-bills) over 12 months, the stronger "
                           "over 12 months of IVV and VEU (the world outside the US); otherwise BND (US bonds). All of the book in that "
                           "one fund (total returns, in rupees)",
               "exit_long_when": "when a month's choice is another fund", "stop": "none", "target": "none", "trailing": "none",
               "entry": "at the next US session's close (decided on the month-end close)", "hold": "a month at least",
               "book": "its own paper book: Rs 10 lakh in one US fund at a time, valued in rupees; 0.10% a side and 3 bps assumed for "
                       "US funds (no Indian STT). Paper only: an Indian investor would hold these through an overseas account (LRS)"}),
    "web-ichimoku": _d(
        "Ichimoku pullback (daily)", "swing", "ichimoku",
        "StockCharts' Ichimoku strategy: with prices above the cloud's lower line, a pullback below the base line, then a buy as the close "
        "moves back above the conversion line; the stop is the pullback's low, trailed by the Parabolic SAR.",
        "StockCharts ChartSchool, Ichimoku Cloud Trading Strategies (published 18 Mar 2024; Ichimoku 9, 26, 52): 'price is above the "
        "lowest line of the cloud (bullish bias) / price moves below the Base Line (pullback) / price moves above the Conversion Line "
        "(upturn)'; 'the low just before a buy signal would be logical for an initial stop-loss'; a Parabolic SAR or 2-ATR trailing stop",
        "a trend-follower",
        "of StockCharts' two trailing stops the trial uses the Parabolic SAR (as for ADX); the article's own scan (close over Span B, "
        "Span A over Span B, a close crossing the base line) does not match its text: the trial follows the text",
        rules={"buy_when": "the close is above the cloud's lower line (the bias), it closed under the base line (26) since (the pullback), "
                           "and it now closes above the conversion line (9): bought at the next session's open (as published: at that "
                           "close); not bought when it opens at or under the stop",
               "exit_long_when": "only at the stop", "stop": "the pullback's lowest low (the low just before the signal), " + SAR_TRAIL,
               "target": "none", "trailing": "the Parabolic SAR (above the first stop only)", "entry": FILL_RULE,
               "hold": "until the stop is touched", "book": BOOK_50 + RANK_50}),
    "web-low-volatility": _d(
        "Nifty100 Low Volatility 30 (quarterly)", "allocation", "low_vol_30",
        "NSE's Nifty100 Low Volatility 30: the 30 Nifty 100 stocks whose daily returns moved least over a year, weighted by low volatility, "
        "reviewed each quarter.",
        "NSE Indices, Nifty Indices Methodology Document (November 2026), section 17, Nifty100 Low Volatility 30", "index-like returns with "
        "smaller falls", universe="nifty100", verified="verified",
        pending=["the F&O eligibility rule is not checked in the backtests (no past F&O lists here): DATA PENDING",
                 "today's Nifty 100 list stands for every past review: the trial's replication carries survivorship bias; the index's "
                 "own total-return series (NSE) is the backtest result shown"],
        rules={"buy_when": "at each review, effective the last trading day of March, June, September and December: the 30 Nifty 100 "
                           "stocks with the lowest standard deviation of daily log returns over the year to the last trading day of "
                           "February, May, August or November (a year's listing needed); a stock already held stays while it ranks in "
                           "the top 60",
               "exit_long_when": "at a review, when it is out of the 30", "stop": "none", "target": "none", "trailing": "none",
               "entry": "at the effective day's close; the book starts with the index's own 30 of the day it starts",
               "hold": "a quarter at least",
               "book": "its own paper book: Rs 10 lakh across the 30, each weighted by 1 / its volatility; a stock whose 6-month average "
                       "turnover is under the lowest in the Nifty 50 is capped at 3% (the excess goes to the others in proportion); "
                       "weights reset at each review; delivery charges"}),
    "web-supertrend": _d(
        "Supertrend 10, 3 (weekly)", "positional", "supertrend_weekly",
        "Buy when the weekly Supertrend (ATR 10, multiplier 3) turns up; sell when it turns down, at the week's last close.",
        "Olivier Seban's Supertrend, 10 and 3, as Quantified Strategies tested it on weekly S&P 500 bars", "68% of 41 trades won on weekly "
        "S&P 500 bars since 1960 (25% largest fall, 63% of the time invested)", verified="partly",
        pending=["Quantified Strategies' trading rules are behind a paywall: long or flat ('invested 63% of the time') and the week's "
                 "close (its example's buy and sell prices are the S&P 500's Friday closes) are read from its free text, the rest is "
                 "not: SOURCE VERIFICATION PENDING"],
        rules={"buy_when": "the Supertrend (ATR 10, multiplier 3) of the finished weekly bars turns up: bought at the next week's first "
                           "open (as published: at the week's last close)",
               "exit_long_when": "it turns down: sold at the next week's first open (as published: at the week's last close)",
               "stop": "none (the weekly Supertrend only)", "target": "none", "trailing": "none",
               "entry": "the signal at the week's last close; filled at the next session's open (as published: at that close)",
               "hold": "until the weekly Supertrend turns down", "book": BOOK_50 + RANK_50}),
    "web-nse-momentum": _d(
        "Nifty200 Momentum 30 (half-yearly)", "allocation", "momentum_30",
        "NSE's Nifty200 Momentum 30: the 30 Nifty 200 stocks with the best normalised momentum score (6- and 12-month returns, each "
        "divided by the year's volatility, as z-scores), rebalanced in June and December.",
        "NSE Indices, Nifty Indices Methodology Document (November 2026), section 18, Nifty200 Momentum 30",
        "19.19% a year from April 2005 to February 2026 against 15.08% for the Nifty 200 (NSE's 2026 whitepaper)", universe="nifty200",
        verified="partly",
        pending=["free-float market value is not available here: the weights are the momentum score alone (capped at 5%), not free-float "
                 "value times the score, DATA PENDING",
                 "the F&O eligibility rule is not checked in the backtests (no past F&O lists here): DATA PENDING",
                 "today's Nifty 200 list stands for every past review: the trial's replication carries survivorship bias (it made 28% a "
                 "year over ten years against the index's 17%); the index's own total-return series (NSE) is the backtest result shown"],
        rules={"buy_when": "at each review, effective the last trading day of June and December: of the Nifty 200 stocks with a year's "
                           "listing, the 30 with the highest normalised momentum score. Score: the 12- and 6-month price returns to the "
                           "end of May or November, each divided by the stock's annualised volatility of daily log returns over a year, "
                           "as z-scores across the stocks, averaged 50/50; 1 + z when z >= 0, 1 / (1 - z) when below. The top 15 always "
                           "come in; a stock held stays while it ranks in the top 45",
               "exit_long_when": "at a review, when it is out (ranked over 45, or not among the 30)", "stop": "none", "target": "none",
               "trailing": "none", "entry": "at the effective day's close; the book starts with the index's own 30 of the day it starts",
               "hold": "six months at least",
               "book": "its own paper book: Rs 10 lakh across the 30, weighted by the score (capped at 5%), reset at each review; "
                       "delivery charges"}),
    "web-ema-20-50": _d(
        "EMA 20 / 50 crossover (daily)", "swing", "close_rules",
        "Buy when the 20-day EMA crosses above the 50-day EMA; sell when it is back under.",
        "the classic moving-average crossover", "a trend-follower (no single published test)",
        "the signal at the close, filled at the next session's open (as published: at that close)",
        long_entry=C(I("ema", period=20), "cross_above", I("ema", period=50)), long_exit=C(I("ema", period=20), "lt", I("ema", period=50)), rank_by=ROC20),
    "web-williams-r2": _d(
        "Williams %R(2) under -90 (daily)", "swing", "close_rules",
        "Buy at the close when the 2-day Williams %R is under -90 (a sharp short-term drop); sell at the first close above the previous day's "
        "high, or when the Williams %R closes above -30.", "Quantified Strategies, Williams %R trading strategy (its Substack copy of 21 Aug "
        "2024): 'Entry is at the close when the Williams %R is below -90 and exit ... when today's close is higher than yesterday's high or "
        "when the Williams %R closes above -30'; 'the best result is by using a two-day lookback period' (tested on SPY)",
        "a 5-day version won 72% of its trades on the Nasdaq 100 (QQQ)",
        "Nifty 50 stocks instead of SPY (an index fund); the signal at the close, filled at the next session's open (as published: at "
        "that close)",
        long_entry=C(I("willr", period=2), "lt", -90),
        long_exit=ANY(C("close", "gt", F("prev(high, 1)")), C(I("willr", period=2), "gt", -30)), rank_by=I("willr", period=2), rank_low_first=True),
    "web-below-sma20": _d(
        "Buy the 10 furthest below the 20-day average (weekly)", "experimental", "rotation",
        "Each week hold the 10 Nifty 50 stocks furthest below their 20-day average: large caps rarely stay down for long.",
        "a popular Indian buy-the-dip idea (asked for on Zerodha's TradingQnA; no published rules or backtest)",
        "Nifty 50 leaders bounce back", "decided at the week's last close, filled at the next session's open (the earlier reading: at the "
        "close of the week's first session)", verified="pending",
        pending=["no published rules: Experimental, the trial's own reading of the idea"],
        rotation={"score": "below_sma20", "top": 10, "rebalance": "weekly"}),
    "web-bollinger": _d(
        "Bollinger mean reversion (5-minute, intraday)", "intraday", "bollinger_5m",
        "CrossTrade's Bollinger mean reversion on 5-minute bars: in a market that is not trending, a bar that tags the outer band and "
        "rejects it is faded back to the middle band, long or short, out by the end of the day.",
        "CrossTrade, Bollinger Mean Reversion (crosstrade.io, 2026) and its Pine Script: BB(20, 2), skip when ADX(14) > 25 or the last 20 "
        "bars make higher highs and higher lows (or the reverse), the rejection bar, the next bar's open, a 1 ATR stop, the middle band, "
        "a 15-bar time stop", "58-65% of trades won on ES futures in quiet sessions, 0.8R wins to 1R losses, profit factor 1.3-1.6 "
        "(CrossTrade's estimate, not a backtest)",
        "Nifty 50 stocks instead of ES futures; flat at 15:25 IST (the Pine Script flattens at 15:55 New York)",
        verified="partly",
        pending=["'higher highs and higher lows over the last 20 bars' has no formula on the page or in its Pine Script: the trial "
                 "compares the last 10 bars' high and low with the 10 before (its own reading): SOURCE VERIFICATION PENDING",
                 "'a long lower wick' has no number on the page: the trial takes the Pine Script's (the wick over 1.5 times the body); "
                 "where the page's description and its Pine Script differ, the Pine Script is followed: SOURCE VERIFICATION PENDING"],
        timeframe="5m", holding="intraday", direction="both", max_hold_minutes=80, session_start="09:15", session_end="15:25",
        rules={"buy_when": "a 5-minute bar touches or pierces the lower band (20, 2) and rejects it: a lower wick over 1.5 times the body, "
                           "or a bullish engulfing bar, closing back inside the band; not when ADX(14) is over 25 or the last 20 bars "
                           "trend (higher highs and higher lows, or lower highs and lower lows)",
               "sell_short_when": "the same at the upper band: an upper wick over 1.5 times the body, or a bearish engulfing bar, "
                                  "closing back inside",
               "exit_long_when": "the middle band (the 20-bar average of the signal bar), the stop, 15 bars, or 15:25",
               "exit_short_when": "the same, the other way",
               "stop": "1 ATR(14) beyond the rejection bar's low (a buy) or high (a short)", "target": "the middle band of the signal bar",
               "trailing": "none", "entry": "a market order at the next bar's open",
               "hold": "at most 15 bars, never overnight (flat at the close of the 15:20 bar)",
               "book": "its own paper book: Rs 10 lakh, Rs 1 lakh a trade, at most 10 at once, the Nifty 50 stocks, intraday charges; "
                       "each evening the day's 5-minute bars are replayed bar by bar (a signal is only acted on at the next bar)"}),
}
IDS = list(DEFINITIONS)

from . import strategy as strategies  # noqa: E402 - after DEFINITIONS (strategy.py reads them when it loads)

DAILY_KINDS = ("close_rules", "sar", "adx_di", "ichimoku", "supertrend_weekly", "rotation")
INDEX_KINDS = ("low_vol_30", "momentum_30")


def kind_of(sd: strategies.StrategyDef) -> str:
    if sd.trial is not None:
        return sd.trial.kind
    return "rotation" if sd.rotation is not None else "close_rules"


def _nifty50() -> List[str]:
    from ..market import symbols

    return list(symbols.NIFTY50)


# --- the book ------------------------------------------------------------------------------------------------------------


def new_book(sid: str, name: str, day: str, rules_version: Optional[int] = None, fill: str = FILL) -> dict:
    """rules_version: the strategy's version (TradingStrategy.version) the book trades; another version gets a book of its own."""
    return {"sid": sid, "name": name, "version": VERSION, "rules_version": rules_version, "fill": fill, "started_day": day, "cash": CAPITAL,
            "positions": {}, "closed": [], "equity": [], "orders": [], "last_period": None, "actions": [], "charges": 0.0, "slippage": 0.0,
            "traded": 0.0, "last_day": None}


def period_key(d: date, rebalance: str) -> str:
    if rebalance == "weekly":
        y, w, _ = d.isocalendar()
        return f"{y}-W{w:02d}"
    if rebalance == "monthly":
        return f"{d.year}-{d.month:02d}"
    return f"{d.year}-H{1 if d.month <= 6 else 2}"


def _slip() -> float:
    return SLIPPAGE_BPS / 10000


def _fee(segment: str, side: str, value: float) -> float:
    if segment == US_SEGMENT:
        return round(value * US_COST_PCT / 100, 2)
    return costs.charges(segment, side, value)["total"]


def sell(book: dict, sym: str, price: float, day: str, why: str, qty: Optional[int] = None, segment: str = SEGMENT) -> Optional[dict]:
    """Sells `qty` (all when None) of a position at `price` less slippage; the part sold carries its share of the cost."""
    p = book["positions"].get(sym)
    if p is None or price <= 0:
        return None
    q = p["qty"] if qty is None else min(int(qty), p["qty"])
    if q < 1:
        return None
    px = price * (1 - _slip())
    val = px * q
    fee = _fee(segment, "sell", val)
    cost = p["cost"] * q / p["qty"]
    full = q == p["qty"]
    book["cash"] += val - fee
    book["charges"] += fee
    book["slippage"] = book.get("slippage", 0.0) + (price - px) * q
    book["traded"] = book.get("traded", 0.0) + val
    if full:
        book["positions"].pop(sym)
    else:
        p["qty"] -= q
        p["cost"] -= cost
    net = val - fee - cost
    row = {"symbol": sym, "side": "long", "qty": q, "entry_day": p["day"], "entry": round(p["price"], 4), "exit_day": day, "exit": round(px, 4),
           "net": round(net, 2), "ret_pct": round(net / (p["price"] * q) * 100, 3), "why": why, "full": full,
           "rules_version": book.get("rules_version")}
    book["closed"] = (book["closed"] + [row])[-book.get("keep", KEEP_CLOSED):]
    return row


def buy(book: dict, sym: str, price: float, day: str, why: str, rupees: float = SLOT_RUPEES, qty: Optional[int] = None,
        segment: str = SEGMENT, slots: Optional[int] = SLOTS, extra: Optional[dict] = None) -> Optional[dict]:
    """Buys `qty` (or `rupees` worth) at `price` plus slippage, within the cash; `slots`: at most that many positions
    and none added to (the rule strategies); None: a portfolio, which may add to a holding."""
    have = book["positions"].get(sym)
    if price <= 0 or (slots is not None and (have is not None or len(book["positions"]) >= slots)):
        return None
    px = price * (1 + _slip())
    q = int(qty) if qty is not None else int(rupees // px)
    while q > 0 and q * px + _fee(segment, "buy", q * px) > book["cash"]:
        q = int(min(q - 1, (book["cash"] * 0.998) // px))
    if q < 1:
        return None
    val = q * px
    fee = _fee(segment, "buy", val)
    book["cash"] -= val + fee
    book["charges"] += fee
    book["slippage"] = book.get("slippage", 0.0) + (px - price) * q
    book["traded"] = book.get("traded", 0.0) + val
    if have is not None:
        n = have["qty"] + q
        have["price"] = (have["price"] * have["qty"] + px * q) / n
        have["qty"], have["cost"] = n, have["cost"] + val + fee
    else:
        book["positions"][sym] = {"qty": q, "price": px, "cost": val + fee, "day": day, **(extra or {})}
    return {"symbol": sym, "qty": q, "price": round(px, 4), "why": why}


def value(book: dict, closes: Dict[str, float]) -> float:
    return book["cash"] + sum(p["qty"] * closes.get(s, p.get("last", p["price"])) for s, p in book["positions"].items())


def rebalance_to(book: dict, weights: Dict[str, float], prices: Dict[str, float], day: str, why_in: str, why_out: str,
                 segment: str = SEGMENT) -> Tuple[List[dict], List[dict], List[str]]:
    """A portfolio to these weights at these prices: sells first (what left, then what is over its weight), then buys.
    Changes under MIN_TRADE_RUPEES are left; a stock without a price today is left as it is (named in the third list)."""
    total = value(book, prices)
    sold, bought, left = [], [], []
    for s in list(book["positions"]):
        if s not in prices:
            left.append(s)
            continue
        p = book["positions"][s]
        want = int(weights.get(s, 0.0) * total // (prices[s] * (1 + _slip())))
        if want < p["qty"] and (want == 0 or (p["qty"] - want) * prices[s] >= MIN_TRADE_RUPEES):
            r = sell(book, s, prices[s], day, why_out if want == 0 else "rebalance: back to its weight", qty=p["qty"] - want, segment=segment)
            if r:
                sold.append(r)
    for s, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        if s not in prices:
            left.append(s)
            continue
        have = book["positions"].get(s, {}).get("qty", 0)
        want = int(w * total // (prices[s] * (1 + _slip())))
        if want > have and (have == 0 or (want - have) * prices[s] >= MIN_TRADE_RUPEES):
            r = buy(book, s, prices[s], day, why_in if have == 0 else "rebalance: up to its weight", qty=want - have, segment=segment, slots=None)
            if r:
                bought.append(r)
    return sold, bought, sorted(set(left))


def _record(book: dict, day: str, closes: Dict[str, float], sells: List[dict], buys: List[dict], note: str, **more: Any) -> dict:
    for s, p in book["positions"].items():
        if s in closes:
            p["last"] = round(float(closes[s]), 4)
    eq = value(book, closes)
    invested = eq - book["cash"]
    book["equity"] = [e for e in book["equity"] if e[0] != day] + [[day, round(eq, 2), round(invested, 2)]]
    book["closes"] = {s: p.get("last", p["price"]) for s, p in book["positions"].items()}  # what its positions were valued at
    book["actions"] = {"day": day, "sold": sells, "bought": buys, "note": note, **more}
    book["last_day"] = day
    return book["actions"]


# --- Wilder's Parabolic SAR, bar by bar -------------------------------------------------------------------------------------


def sar_path(high: np.ndarray, low: np.ndarray, step: float = SAR_STEP, max_step: float = SAR_MAX):
    """The engine's psar (indicators._psar, as TA-Lib computes it) with the stop in force during each bar: level[i] =
    the SAR bar i was checked against, up[i] = the trend before bar i (True: the SAR is below the price, a long),
    turned[i] = the bar touched it (the trend turns on it); and the SAR and trend for the bar after the last."""
    n = len(high)
    level, up_a, turned = np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, bool)
    if n < 2:
        return level, up_a, turned, math.nan, False
    hi, lo = [float(x) for x in high], [float(x) for x in low]
    fell, rose = lo[0] - lo[1], hi[1] - hi[0]
    up = not (fell > 0 and rose < fell)
    ep, sar = (hi[1], lo[0]) if up else (lo[1], hi[0])
    af = step
    new_h, new_l = hi[1], lo[1]
    for i in range(1, n):
        prev_h, prev_l, new_h, new_l = new_h, new_l, hi[i], lo[i]
        level[i], up_a[i] = sar, up
        if up:
            if new_l <= sar:
                turned[i] = True
                up, sar = False, max(ep, prev_h, new_h)
                af, ep = step, new_l
                sar = max(sar + af * (ep - sar), prev_h, new_h)
                continue
            if new_h > ep:
                ep, af = new_h, min(af + step, max_step)
            sar = min(sar + af * (ep - sar), prev_l, new_l)
        else:
            if new_h >= sar:
                turned[i] = True
                up, sar = True, min(ep, prev_l, new_l)
                af, ep = step, new_h
                sar = min(sar + af * (ep - sar), prev_l, new_l)
                continue
            if new_l < ep:
                ep, af = new_l, min(af + step, max_step)
            sar = max(sar + af * (ep - sar), prev_h, new_h)
    return level, up_a, turned, sar, up


def ichimoku_signals(f: Frame) -> Tuple[np.ndarray, np.ndarray]:
    """StockCharts' Ichimoku strategy, bar by bar: the bias (the close above the cloud's lower line), the pullback (a close
    under the base line while the bias holds), the signal (a later close above the conversion line). Returns the signal
    bars and each one's stop (the pullback's lowest low, the signal bar's included)."""
    tk, kj, cb = (f.get("ichimoku", {}, k).tolist() for k in ("tenkan", "kijun", "cloud_bottom"))
    c, lo = f.close.tolist(), f.low.tolist()
    entry, stop = np.zeros(f.n, bool), np.full(f.n, np.nan)
    armed, lowest = False, math.inf
    for i in range(f.n):
        if not (math.isfinite(tk[i]) and math.isfinite(kj[i]) and math.isfinite(cb[i])) or c[i] <= cb[i]:
            armed = False
            continue
        if armed:
            lowest = min(lowest, lo[i])
            if c[i] > tk[i]:
                entry[i], stop[i], armed = True, lowest, False
            continue
        if c[i] < kj[i]:
            armed, lowest = True, lo[i]
    return entry, stop


def weekly_bars(f: Frame) -> Tuple[Frame, np.ndarray]:
    """Daily bars as weekly ones (Monday to Friday) and each daily bar's week (its index)."""
    key = (f.day + 3) // 7  # IST day numbers: day 0 (1 Jan 1970) was a Thursday, so weeks start on Mondays
    new = np.r_[True, key[1:] != key[:-1]] if f.n else np.zeros(0, bool)
    starts = np.flatnonzero(new)
    if not len(starts):
        return Frame([], DAY_MINUTES * 5, f.symbol), np.zeros(0, np.int64)
    ends = np.r_[starts[1:], f.n] - 1
    bars = np.column_stack([f.t[starts].astype(float), f.open[starts], np.fmax.reduceat(f.high, starts), np.fmin.reduceat(f.low, starts),
                            f.close[ends], np.add.reduceat(np.nan_to_num(f.volume), starts)])
    return Frame(bars, DAY_MINUTES * 5, f.symbol), (np.cumsum(new) - 1).astype(np.int64)


class Prepared:
    """One strategy's arrays on one stock's daily bars (computed once; read at any bar)."""

    def __init__(self, sd: strategies.StrategyDef, f: Frame) -> None:
        self.kind = kind = kind_of(sd)
        self.f, self.close = f, f.close
        self.entry = self.exit = self.rank = self.init_stop = None
        self.entry_px = self.exit_px = f.close
        self.level = self.up = None
        self.next_level, self.next_up = math.nan, False
        if kind == "rotation":
            return
        rk = strategies.operand_values(sd.rank_by, f, None) if sd.rank_by is not None else f.get("roc", {"period": 20})
        self.rank = -rk if sd.rank_low_first else rk
        with np.errstate(invalid="ignore"):
            if kind == "close_rules":
                self.entry, self.exit = sd.signals(f)["long"], sd.exit_signal(f, "long")
            elif kind in ("sar", "adx_di", "ichimoku"):
                self.level, self.up, turned, self.next_level, self.next_up = sar_path(f.high, f.low)
                if kind == "sar":
                    self.entry, self.entry_px = turned & ~self.up, np.fmax(f.open, self.level)
                    self.exit, self.exit_px = turned & self.up, np.fmin(f.open, self.level)
                elif kind == "adx_di":
                    a, p, m = (f.get("adx", {"period": 14}, k) for k in ("adx", "plus_di", "minus_di"))
                    self.entry = (a > 25) & (p > m) & (shift(p) <= shift(m))
                    self.init_stop = f.low.copy()
                else:
                    self.entry, self.init_stop = ichimoku_signals(f)
            elif kind == "supertrend_weekly":
                wf, wk = weekly_bars(f)
                d = wf.get("supertrend", {"period": 10, "multiplier": 3.0}, "direction")
                self.entry, self.exit = ((d > 0) & (shift(d) < 0))[wk], (d < 0)[wk]

    def stop_at(self, i: int, pos: dict) -> float:
        """The stop of an ADX or Ichimoku position during bar i: its first stop, or the SAR when that is higher (and
        below the price)."""
        stop = float(pos.get("init_stop") or 0.0)
        if self.up is not None and self.up[i] and np.isfinite(self.level[i]):
            stop = max(stop, float(self.level[i]))
        return stop

    def next_stop(self, i: int, pos: dict) -> float:
        """The same for the bar after bar i (shown with the position)."""
        stop = float(pos.get("init_stop") or 0.0)
        if i + 1 < self.f.n:
            lv, u = self.level[i + 1], bool(self.up[i + 1])
        else:
            lv, u = self.next_level, bool(self.next_up)
        return max(stop, float(lv)) if u and math.isfinite(lv) else stop

    def exit_at(self, i: int, pos: dict, week_end: bool) -> Optional[Tuple[float, str]]:
        k, f = self.kind, self.f
        if k == "close_rules":
            return (float(f.close[i]), "exit rule") if self.exit[i] else None
        if k == "sar":
            return (float(self.exit_px[i]), f"the low touched the SAR ({self.level[i]:.2f})") if self.exit[i] else None
        if k in ("adx_di", "ichimoku"):
            stop = self.stop_at(i, pos)
            if f.low[i] <= stop:
                return float(min(f.open[i], stop)), f"the stop ({stop:.2f}) was touched"
            return None
        if k == "supertrend_weekly":
            return (float(f.close[i]), "the weekly Supertrend turned down") if week_end and self.exit[i] else None
        return None

    def entry_at(self, i: int, week_end: bool) -> bool:
        if self.kind == "supertrend_weekly" and not week_end:
            return False
        return bool(self.entry[i])


def _score(rot: strategies.Rotation, c: np.ndarray, i: int) -> float:
    """A stock's rotation score at bar i (NaN: too few bars); for nse_momentum the raw parts (normalised across stocks later)."""
    def ret(n: int) -> float:
        return float(c[i] / c[i - n] - 1) if i - n >= 0 and c[i - n] > 0 else float("nan")

    def vol() -> float:
        if i < 252:
            return float("nan")
        lr = np.diff(np.log(c[i - 252:i + 1]))
        return float(np.std(lr) * math.sqrt(252))

    if rot.score == "momentum_12_1":
        return float(c[i - 21] / c[i - 252] - 1) if i >= 252 and c[i - 252] > 0 else float("nan")
    if rot.score == "momentum_6m":
        r = ret(126)
        return r if r > 0 else float("nan")
    if rot.score == "low_volatility":
        return -vol()
    if rot.score == "below_sma20":
        if i < 19:
            return float("nan")
        return -float(c[i] / np.mean(c[i - 19:i + 1]) - 1)
    return float("nan")  # nse_momentum: picks() normalises its parts


def picks(rot: strategies.Rotation, closes: Dict[str, Tuple[np.ndarray, int]], nifty: Optional[Tuple[np.ndarray, int]]) -> Tuple[Optional[List[str]], str]:
    """The stocks a rotation holds from this rebalance, best first, and why. [] = hold nothing (the gate is shut); None =
    cannot tell today (too few bars): the book is left as it is and the rebalance waits for the next day."""
    if rot.gate == "nifty_above_sma200":
        if nifty is None or nifty[1] < 199:
            return None, "the Nifty 50's 200-day average is not known"
        nc, ni = nifty
        avg = float(np.mean(nc[ni - 199:ni + 1]))
        if nc[ni] <= avg:
            return [], f"the Nifty 50 ({nc[ni]:,.0f}) is under its 200-day average ({avg:,.0f}): hold nothing"
    if rot.score == "nse_momentum":
        parts = {}
        for s, (c, i) in closes.items():
            if i < 252 or c[i - 126] <= 0 or c[i - 252] <= 0:
                continue
            v = float(np.std(np.diff(np.log(c[i - 252:i + 1]))) * math.sqrt(252))
            if v > 0:
                parts[s] = ((c[i] / c[i - 126] - 1) / v, (c[i] / c[i - 252] - 1) / v)
        if len(parts) < 2:
            return None, "too few stocks with a year of bars"
        a = np.array([p[0] for p in parts.values()])
        b = np.array([p[1] for p in parts.values()])
        z = ((a - a.mean()) / (a.std() or 1) + (b - b.mean()) / (b.std() or 1)) / 2
        sc = dict(zip(parts, z))
    else:
        sc = {s: _score(rot, c, i) for s, (c, i) in closes.items()}
        sc = {s: v for s, v in sc.items() if np.isfinite(v)}
        if not sc and rot.score != "momentum_6m":  # momentum_6m: none up over 6 months is an answer (hold nothing)
            return None, "too few stocks with enough bars"
    best = sorted(sc, key=lambda s: -sc[s])[: rot.top]
    return best, f"the top {rot.top} by its score ({len(sc)} stocks scored)"


def _boundary(rebalance: str, day: date, week_end: bool, month_end: bool) -> bool:
    """Is this session the last of a rotation's period (its decision is made at this close, filled at the next open)?"""
    if rebalance == "weekly":
        return week_end
    if rebalance == "monthly":
        return month_end
    return month_end and day.month in (6, 12)


def _fill_orders(book: dict, prep: Dict[str, Prepared], idx: Dict[str, int], ds: str, sells: List[dict], buys: List[dict]) -> List[str]:
    """The orders placed at the last close, filled at this session's open (sells first, for their cash and slots; then
    the buys, best first). A buy whose stock has no bar today is not made; a stock that opens at or under the buy's
    stop is not bought (the signal is undone before the order fills); a sell waits for the stock's next bar."""
    orders, keep, notes = book.get("orders") or [], [], []
    for o in sorted(orders, key=lambda o: o["side"] != "sell"):
        s, i = o["symbol"], idx.get(o["symbol"])
        if i is None:
            if o["side"] == "sell" and s in book["positions"]:
                keep.append(o)
            else:
                notes.append(f"{s}: no price today, the buy of {o['placed']} was not made")
            continue
        px = float(prep[s].f.open[i])
        why = f"{o['why']} (the {o['placed']} close's signal, at the next open)"
        if o["side"] == "sell":
            r = sell(book, s, px, ds, why)
            if r:
                sells.append(r)
            continue
        stop = o.get("init_stop")
        if stop is not None and px <= stop:
            notes.append(f"{s} opened at {px:.2f}, at or under its stop ({stop:.2f}): not bought")
            continue
        r = buy(book, s, px, ds, why, extra={"init_stop": stop} if stop is not None else None)
        if r:
            buys.append(r)
    book["orders"] = keep
    return notes


def step(book: dict, sd: strategies.StrategyDef, prep: Dict[str, Prepared], idx: Dict[str, int], nifty: Optional[Tuple[np.ndarray, int]],
         day: date, entries_allowed: bool = True, week_end: bool = False, month_end: bool = False, members: Optional[set] = None) -> dict:
    """One day for a rule or rotation book, at the day's end. idx: each stock's bar of this day (a stock without one is
    left alone). week_end / month_end: this is the week's / month's last session. members: the stocks it may buy today
    (the index's members that day; None: any); what it holds it sells on its own rules whether a member or not.

    The book's fill (book["fill"]):
      next_open (the realistic one, the default): a signal at a close becomes an order filled at the next session's open
        (plus slippage); the stops (ADX, Ichimoku) are touched during the day, the entry day's too, at the stop or at
        the open when the day opens past it; the SAR's entries and exits are stop orders resting from the evening
        before, at the SAR or the open past it; a rotation decides at its period's last close, filled at the next open.
      close (as the sources publish them): filled at the signal's own close; a rotation at the close of its period's
        first session."""
    ds = day.isoformat()
    closes = {s: float(prep[s].close[i]) for s, i in idx.items()}
    sells, buys, notes = [], [], []
    nxt = book.get("fill", "close") == "next_open"
    if nxt and not entries_allowed and any(o["side"] == "buy" for o in book.get("orders") or []):
        book["orders"] = [o for o in book["orders"] if o["side"] != "buy"]
        notes.append("switched off: its buy orders were cancelled")
    if nxt and book.get("orders"):
        notes += _fill_orders(book, prep, idx, ds, sells, buys)
    member = (lambda s: True) if members is None else (lambda s: s in members)
    if sd.rotation is not None:
        key = period_key(day, sd.rotation.rebalance)
        due = (_boundary(sd.rotation.rebalance, day, week_end, month_end) or bool(book.get("rebalance_due")) or book["last_period"] is None) \
            if nxt else book["last_period"] != key  # next_open: at the period's last close (a new book: its first evening)
        if due and (entries_allowed or book["positions"]):
            want, note = picks(sd.rotation, {s: (prep[s].close, i) for s, i in idx.items() if member(s)}, nifty)
            if not entries_allowed:
                want, note = [], "switched off: sold at the rebalance"
            if want is not None:
                book.pop("rebalance_due", None)
                if nxt:
                    out = [s for s in book["positions"] if s not in want]
                    book["orders"] = [{"symbol": s, "side": "sell", "why": "rebalance: out of the top" if want else note, "placed": ds} for s in out] + \
                        [{"symbol": s, "side": "buy", "why": "rebalance: in the top", "placed": ds} for s in want if s not in book["positions"]]
                    notes.append(f"{note}; orders for the next open: {len(out)} to sell, {len(want) - (len(book['positions']) - len(out))} to buy")
                else:
                    for s in list(book["positions"]):
                        if s not in want and s in closes:
                            r = sell(book, s, closes[s], ds, "rebalance: out of the top" if want else note)
                            if r:
                                sells.append(r)
                    for s in want:
                        if s in closes and s not in book["positions"]:
                            r = buy(book, s, closes[s], ds, "rebalance: in the top")
                            if r:
                                buys.append(r)
                    notes.append(note)
                book["last_period"] = key
            else:
                book["rebalance_due"] = True if nxt else None
                notes.append(f"rebalance waits: {note}")
        return _record(book, ds, closes, sells, buys, "; ".join(n for n in notes if n))
    kind = kind_of(sd)
    at_open = nxt and kind in ("close_rules", "adx_di", "ichimoku", "supertrend_weekly")  # close signals -> the next open
    orders = book.setdefault("orders", []) if nxt else []
    for s in list(book["positions"]):
        i = idx.get(s)
        pos = book["positions"][s]
        if i is None or (not nxt and pos["day"] == ds):  # bought at today's close (at the open, it has had the day)
            continue
        out = prep[s].exit_at(i, pos, week_end)
        if not out:
            continue
        if at_open and kind in ("close_rules", "supertrend_weekly"):
            if not any(o["symbol"] == s and o["side"] == "sell" for o in orders):
                orders.append({"symbol": s, "side": "sell", "why": out[1], "placed": ds})
            continue
        r = sell(book, s, out[0], ds, out[1])
        if r:
            sells.append(r)
    if entries_allowed:
        pending = {o["symbol"] for o in orders}
        cands = [s for s, i in idx.items() if s not in book["positions"] and s not in pending and member(s) and prep[s].entry_at(i, week_end)]

        def rank(s: str) -> float:
            i = idx[s] - (1 if kind == "sar" else 0)  # a stop order fills during the day: ranked on the evening before
            v = float(prep[s].rank[i]) if i >= 0 else math.nan
            return v if np.isfinite(v) else -1e18

        cands.sort(key=lambda s: -rank(s))
        if at_open:
            free = SLOTS - len(book["positions"]) + sum(o["side"] == "sell" for o in orders) - sum(o["side"] == "buy" for o in orders)
            for s in cands[:max(free, 0)]:
                p, i = prep[s], idx[s]
                o = {"symbol": s, "side": "buy", "why": "entry rule", "placed": ds}
                if p.init_stop is not None and np.isfinite(p.init_stop[i]):
                    o["init_stop"] = round(float(p.init_stop[i]), 4)
                orders.append(o)
            if len(cands) > max(free, 0):
                notes.append(f"{len(cands) - max(free, 0)} signal(s) left: all {SLOTS} positions held or ordered")
        else:
            for s in cands:
                if len(book["positions"]) >= SLOTS:
                    notes.append(f"{len(cands) - len([b for b in buys if b['why'] == 'entry rule'])} signal(s) left: all {SLOTS} positions held")
                    break
                p, i = prep[s], idx[s]
                extra = {"init_stop": round(float(p.init_stop[i]), 4)} if p.init_stop is not None and np.isfinite(p.init_stop[i]) else None
                r = buy(book, s, float(p.entry_px[i]), ds, "entry rule", extra=extra)
                if r:
                    buys.append(r)
    for s, pos in book["positions"].items():  # the stop for the next session (ADX, Ichimoku, SAR)
        i, p = idx.get(s), prep.get(s)
        if i is None or p is None or p.level is None:
            continue
        pos["stop"] = round(p.next_stop(i, pos), 2) if p.kind != "sar" else round(float(p.next_level if i + 1 >= p.f.n else p.level[i + 1]), 2)
    if orders:
        notes.append(f"orders for the next open: {sum(o['side'] == 'buy' for o in orders)} to buy, {sum(o['side'] == 'sell' for o in orders)} to sell")
    return _record(book, ds, closes, sells, buys, "; ".join(n for n in notes if n), orders=[dict(o) for o in orders] or None)


# --- Bollinger mean reversion, 5-minute bars ----------------------------------------------------------------------------------


class Intraday:
    """CrossTrade's Bollinger mean reversion on one stock's 5-minute bars (indicators over the days before as well)."""

    def __init__(self, f: Frame) -> None:
        self.f = f
        o, h, l, c = f.open, f.high, f.low, f.close
        up, mid, lo_b = (f.get("bbands", {"period": BB_PERIOD, "mult": BB_MULT}, k) for k in ("upper", "middle", "lower"))
        adx = f.get("adx", {"period": 14}, "adx")
        a = atr(f, BB_ATR)
        with np.errstate(invalid="ignore"):
            body = np.abs(c - o)
            lw, uw = np.minimum(c, o) - l, h - np.maximum(c, o)
            po, pc = shift(o), shift(c)
            bull_eng = (c > o) & (pc < po) & (o <= pc) & (c >= po)
            bear_eng = (c < o) & (pc > po) & (o >= pc) & (c <= po)
            half = BB_STRUCTURE // 2
            hi_now, lo_now = hh(h, half), ll(l, half)
            hi_before, lo_before = shift(hi_now, half), shift(lo_now, half)
            known = np.isfinite(hi_before) & np.isfinite(lo_before)
            trending = ((hi_now > hi_before) & (lo_now > lo_before)) | ((hi_now < hi_before) & (lo_now < lo_before))
            ok = (adx <= BB_ADX_MAX) & known & ~trending & np.isfinite(a)
            self.long = ok & (l <= lo_b) & (((lw > BB_WICK_BODY * body) & (c > l)) | bull_eng) & (c > lo_b)
            self.short = ok & (h >= up) & (((uw > BB_WICK_BODY * body) & (c < h)) | bear_eng) & (c < up)
            self.stop_long, self.stop_short, self.target = l - BB_STOP_ATR * a, h + BB_STOP_ATR * a, mid
            self.reward = np.abs(mid - c) / a


def _hhmm(t: int) -> str:
    return datetime.fromtimestamp(int(t), IST).strftime("%H:%M")


def intraday_day(preps: Dict[str, "Intraday"], day: date, slots: int = SLOTS) -> Tuple[List[dict], int]:
    """One session's trades, replayed bar by bar across the stocks in time order: at each bar's open the entries
    signalled at the bar before (the best reward in ATRs first, while one of `slots` positions is free), then the exits
    within the bar (the stop before the target when a bar holds both), then the bar's own signals. As the Pine Script
    does, an entry whose open is already past the target is closed at that open. Returns the trades (prices before
    slippage) and the signals left for want of a free position."""
    dn = day.toordinal() - EPOCH_ORD
    bars: Dict[int, Dict[str, int]] = {}
    for s, p in preps.items():
        for j in np.flatnonzero(p.f.day == dn):
            bars.setdefault(int(p.f.t[j]), {})[s] = int(j)
    pos: Dict[str, dict] = {}
    pending: Dict[str, dict] = {}
    trades: List[dict] = []
    missed = 0
    last_j: Dict[str, int] = {}

    def close(s: str, j: int, px: float, why: str) -> None:
        ps = pos.pop(s)
        trades.append({"symbol": s, "side": ps["side"], "qty": ps["qty"], "entry": ps["entry"], "exit": float(px), "entry_time": _hhmm(ps["t"]),
                       "exit_time": _hhmm(preps[s].f.t[j]), "why": why})

    for t in sorted(bars):
        at = bars[t]
        ready = sorted((s for s in pending if s in at), key=lambda s: -pending[s]["reward"])
        for s in ready:
            pd_ = pending.pop(s)
            if len(pos) >= slots:
                missed += 1
                continue
            j = at[s]
            px = float(preps[s].f.open[j])
            q = int(SLOT_RUPEES // px) if px > 0 else 0
            if q >= 1:
                pos[s] = {**pd_, "qty": q, "entry": px, "j": j, "t": t}
        for s in list(pos):
            j = at.get(s)
            if j is None:
                continue
            ps, f = pos[s], preps[s].f
            o, hi, lo, c = float(f.open[j]), float(f.high[j]), float(f.low[j]), float(f.close[j])
            if ps["side"] == "long":
                if lo <= ps["stop"]:
                    close(s, j, min(o, ps["stop"]), "the stop")
                elif hi >= ps["target"]:
                    close(s, j, max(o, ps["target"]), "the middle band (target)")
            else:
                if hi >= ps["stop"]:
                    close(s, j, max(o, ps["stop"]), "the stop")
                elif lo <= ps["target"]:
                    close(s, j, min(o, ps["target"]), "the middle band (target)")
            if s in pos and j - ps["j"] >= BB_TIME_BARS:
                close(s, j, c, f"the time stop ({BB_TIME_BARS} bars)")
            elif s in pos and f.minute[j] >= FLAT_MIN:
                close(s, j, c, "the end of the day (15:25)")
        for s, j in at.items():
            last_j[s] = j
            p = preps[s]
            if s in pos or s in pending or p.f.minute[j] >= LAST_SIGNAL_MIN:
                continue
            if p.long[j]:
                pending[s] = {"side": "long", "stop": float(p.stop_long[j]), "target": float(p.target[j]), "reward": float(p.reward[j])}
            elif p.short[j]:
                pending[s] = {"side": "short", "stop": float(p.stop_short[j]), "target": float(p.target[j]), "reward": float(p.reward[j])}
    for s in list(pos):  # a stock whose last bars are missing: out at its last close of the day
        j = last_j[s]
        close(s, j, float(preps[s].f.close[j]), "the end of the day (its last bar)")
    return trades, missed


def intraday_slots(book: dict) -> int:
    """Positions of Rs 1 lakh the book's cash allows at once today (at most SLOTS): a book that lost its money stops."""
    return max(0, min(SLOTS, int(book["cash"] // SLOT_RUPEES)))


def step_intraday(book: dict, trades: List[dict], missed: int, day: date, note: str = "") -> dict:
    """A day's intraday trades into the book: slippage and intraday charges each side; no position is left open."""
    ds = day.isoformat()
    rows = []
    for tr in trades:
        q, long_ = tr["qty"], tr["side"] == "long"
        e = tr["entry"] * (1 + _slip() if long_ else 1 - _slip())
        x = tr["exit"] * (1 - _slip() if long_ else 1 + _slip())
        buy_v, sell_v = (e * q, x * q) if long_ else (x * q, e * q)
        fee = _fee(INTRADAY_SEGMENT, "buy", buy_v) + _fee(INTRADAY_SEGMENT, "sell", sell_v)
        net = ((x - e) if long_ else (e - x)) * q - fee
        book["cash"] += net
        book["charges"] += fee
        book["slippage"] = book.get("slippage", 0.0) + (abs(e - tr["entry"]) + abs(x - tr["exit"])) * q
        book["traded"] = book.get("traded", 0.0) + buy_v + sell_v
        rows.append({"symbol": tr["symbol"], "side": tr["side"], "qty": q, "entry_day": ds, "entry": round(e, 4), "exit_day": ds, "exit": round(x, 4),
                     "entry_time": tr["entry_time"], "exit_time": tr["exit_time"], "net": round(net, 2), "ret_pct": round(net / (e * q) * 100, 3),
                     "why": tr["why"]})
    book["closed"] = (book["closed"] + rows)[-book.get("keep", KEEP_CLOSED):]
    if missed:
        note = (note + "; " if note else "") + f"{missed} signal(s) left: no free position"
    return _record(book, ds, {}, [], [], note or (f"{len(rows)} trade(s)" if rows else "no signal today"), trades=rows)


# --- Dual momentum GEM -----------------------------------------------------------------------------------------------------


def _ords(f: Frame) -> np.ndarray:
    return f.day.astype(np.int64) + EPOCH_ORD


def _last_at(ords: np.ndarray, o: int) -> int:
    """Index of the last bar on or before day ordinal o (-1: none)."""
    return int(np.searchsorted(ords, o, side="right")) - 1


def _month_end_ord(y: int, m: int) -> int:
    return (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1)).toordinal()


def gem_choice(us: Dict[str, Frame], k: int) -> Tuple[Optional[str], str]:
    """GEM's fund for the month after bar k of IVV (a month's last close): the 12-month total returns to that close."""
    master = us[GEM["us"]]
    d = date.fromordinal(int(_ords(master)[k]))
    back = _month_end_ord(d.year - 1, d.month)
    r = {}
    for key, sym in GEM.items():
        f = us[sym]
        o = _ords(f)
        a, b = _last_at(o, d.toordinal()), _last_at(o, back)
        if a < 0 or b < 0 or d.toordinal() - o[a] > 7 or back - o[b] > 7 or f.close[b] <= 0:
            return None, f"{sym} has no price for {d.isoformat()} or a year before"
        r[key] = float(f.close[a] / f.close[b] - 1)
    pct = {k_: f"{v * 100:+.1f}%" for k_, v in r.items()}
    if r["us"] > r["bills"]:
        pick = GEM["us"] if r["us"] >= r["world"] else GEM["world"]
        why = f"12 months to {d.isoformat()}: IVV {pct['us']} beat T-bills {pct['bills']}; IVV {pct['us']} against VEU {pct['world']}"
    else:
        pick = GEM["bonds"]
        why = f"12 months to {d.isoformat()}: IVV {pct['us']} did not beat T-bills {pct['bills']}: bonds"
    return pick, why


def step_gem(book: dict, us: Dict[str, Frame], day: date, entries_allowed: bool = True) -> dict:
    """One evening for the GEM book: each US session finished since the last run (US bars dated before today, IST),
    in order. A choice is made on a month's last close (seen when the next month's first bar is in) and traded at the
    next session's close; a new book takes the current month's choice at the next session's close."""
    ds = day.isoformat()
    missing = [s for s in GEM.values() if s not in us or us[s].n < 260]
    if missing:
        return _record(book, ds, {}, [], [], f"data unavailable: no daily prices for {', '.join(missing)} (nothing is traded or made up)")
    master = us[GEM["us"]]
    o = _ords(master)
    k_last = _last_at(o, day.toordinal() - 1)
    sells, buys, notes = [], [], []

    def prices_at(k: int) -> Dict[str, float]:
        d = int(o[k])
        out = {}
        for s in GEM.values():
            fo = _ords(us[s])
            j = _last_at(fo, d)
            if j >= 0:
                out[s] = float(us[s].close[j])
        return out

    def trade(k: int, want: Optional[str], why: str) -> None:
        held = list(book["positions"])
        if want is not None and held == [want]:
            notes.append(f"{why}: keeps {GEM_NAMES.get(want, want)}")
            return
        px = prices_at(k)
        s_, b_, _ = rebalance_to(book, {want: 1.0} if want else {}, px, date.fromordinal(int(o[k])).isoformat(), "GEM: this month's fund",
                                 "GEM: another fund this month" if want else "switched off: sold at the month's turn", segment=US_SEGMENT)
        sells.extend(s_)
        buys.extend(b_)
        notes.append(why + (f": {GEM_NAMES.get(want, want)}" if want else ""))

    last = book.get("us_last")
    if last is None:
        if k_last < 1:
            return _record(book, ds, {}, [], [], "data unavailable: no finished US session yet")
        m_end = _last_at(o, date.fromordinal(int(o[k_last])).replace(day=1).toordinal() - 1)  # the last month's last close
        want, why = gem_choice(us, m_end) if m_end >= 0 else (None, "no month-end close yet")
        book["us_last"] = int(o[k_last])
        if entries_allowed and want:
            book["pending"] = {"want": want, "why": why}
            notes.append(f"{why}: {GEM_NAMES.get(want, want)}, bought at the next US close")
        elif not want:
            notes.append(f"waits: {why}")
    else:
        for k in range(_last_at(o, last) + 1, k_last + 1):
            pend = book.pop("pending", None)
            if pend:
                trade(k, pend["want"] if entries_allowed else None, pend["why"])
            d, prev = date.fromordinal(int(o[k])), date.fromordinal(int(o[k - 1]))
            if k > 0 and d.month != prev.month and (entries_allowed or book["positions"]):
                want, why = gem_choice(us, k - 1)
                if want is not None or not entries_allowed:
                    trade(k, want if entries_allowed else None, why)
                else:
                    notes.append(f"waits: {why}")
            book["us_last"] = int(o[k])
    closes = prices_at(k_last) if k_last >= 0 else {}
    return _record(book, ds, closes, sells, buys, "; ".join(notes))


# --- the NSE indices: Nifty100 Low Volatility 30, Nifty200 Momentum 30 --------------------------------------------------------


class Hist:
    """One stock's daily closes and volumes by date (for the index reviews)."""

    def __init__(self, f: Frame) -> None:
        self.f, self.ords, self.close, self.volume = f, _ords(f), f.close, f.volume

    def at(self, o: int) -> int:
        return _last_at(self.ords, o)


def _add_months(y: int, m: int, k: int) -> Tuple[int, int]:
    n = y * 12 + (m - 1) + k
    return n // 12, n % 12 + 1


def month_last(cal: np.ndarray, y: int, m: int) -> Optional[int]:
    """The last session (date ordinal) of month m in the session calendar, None if it has none."""
    lo, hi = date(y, m, 1).toordinal(), _month_end_ord(y, m)
    k = _last_at(cal, hi)
    return int(cal[k]) if k >= 0 and cal[k] >= lo else None


def _year_vol(h: Hist, cut: int, annualise: bool = False) -> Optional[float]:
    """The standard deviation of daily log returns over the year to `cut` (None: under a year of listing, or stale)."""
    k = h.at(cut)
    if k < 0 or cut - h.ords[k] > 10 or h.ords[0] > cut - 365:
        return None
    a = h.at(cut - 365)
    c = h.close[a + 1:k + 1] if a >= 0 else h.close[:k + 1]
    if len(c) < 200 or np.any(c <= 0):
        return None
    v = float(np.std(np.diff(np.log(c)), ddof=1))
    return v * math.sqrt(252) if annualise else v


def _cap(w: Dict[str, float], cap_of: Dict[str, float]) -> Dict[str, float]:
    """Weights with each one held to its cap, the excess shared by the others in proportion (repeated while needed)."""
    w = dict(w)
    for _ in range(50):
        over = {s: v - cap_of[s] for s, v in w.items() if s in cap_of and v > cap_of[s] + 1e-12}
        if not over:
            break
        free = [s for s in w if s not in over and (s not in cap_of or w[s] < cap_of[s] - 1e-12)]
        tot = sum(w[s] for s in free)
        for s in over:
            w[s] = cap_of[s]
        if tot <= 0:
            break
        extra = sum(over.values())
        for s in free:
            w[s] += extra * w[s] / tot
    return w


def low_vol_review(hist: Dict[str, Hist], cal: np.ndarray, y: int, m: int, prev: Optional[List[str]], nifty50: List[str],
                   members: Optional[List[str]] = None) -> Optional[dict]:
    """NSE's review effective month (y, m): volatility over the year to the last session of the month before; the 30
    lowest, a holding kept while in the top 60; weights 1 / volatility, the low-turnover ones capped at 3%. members:
    these 30 as given (the index's own list), only weighted."""
    cy, cm = _add_months(y, m, -1)
    cut = month_last(cal, cy, cm)
    if cut is None:
        return None
    vols, turn = {}, {}
    for s, h in hist.items():
        v = _year_vol(h, cut)
        if v is None or v <= 0:
            continue
        vols[s] = v
        k, a = h.at(cut), h.at(cut - 182)
        turn[s] = float(np.mean(h.close[a + 1:k + 1] * h.volume[a + 1:k + 1])) if k > a + 1 else 0.0
    if members is None:
        if len(vols) < INDEX_SIZE:
            return None
        rank = sorted(vols, key=vols.get)
        pos = {s: r + 1 for r, s in enumerate(rank)}
        keep = [s for s in rank if s in (prev or []) and pos[s] <= LOW_VOL_KEEP]
        members = keep + [s for s in rank if s not in keep][: INDEX_SIZE - len(keep)]
        ranks = {s: pos[s] for s in members}
    else:
        members = [s for s in members if s in vols]
        if not members:
            return None
        ranks = {}
    inv = {s: 1 / vols[s] for s in members}
    tot = sum(inv.values())
    w = {s: v / tot for s, v in inv.items()}
    n50 = [turn[s] for s in nifty50 if s in turn and turn[s] > 0]
    floor = min(n50) if n50 else None
    low = {s for s in members if floor is not None and turn.get(s, 0.0) < floor}
    w = _cap(w, {s: LOW_VOL_CAP for s in low})
    return {"members": members, "weights": w, "review": f"{y}-{m:02d}", "cutoff": date.fromordinal(cut).isoformat(), "ranks": ranks,
            "capped": sorted(low), "why": f"volatility over the year to {date.fromordinal(cut).isoformat()}, {len(vols)} stocks ranked"}


def momentum_review(hist: Dict[str, Hist], cal: np.ndarray, y: int, m: int, prev: Optional[List[str]], members: Optional[List[str]] = None) -> Optional[dict]:
    """NSE's review effective month (y, m): momentum ratios to the last sessions of months m-1, m-7 and m-13, z-scores,
    the normalised score; the top 15 in, holdings out past 45; weights by the score (free-float value not known), at
    most 5% each. members: these 30 as given (the index's own list), only weighted."""
    ends = [month_last(cal, *_add_months(y, m, k)) for k in (-1, -7, -13)]
    if any(e is None for e in ends):
        return None
    e1, e7, e13 = ends
    mr12, mr6 = {}, {}
    for s, h in hist.items():
        sig = _year_vol(h, e1, annualise=True)
        k1, k7, k13 = h.at(e1), h.at(e7), h.at(e13)
        if sig is None or sig <= 0 or k13 < 0 or e7 - h.ords[k7] > 10 or e13 - h.ords[k13] > 10:
            continue
        c1, c7, c13 = float(h.close[k1]), float(h.close[k7]), float(h.close[k13])
        if c7 <= 0 or c13 <= 0:
            continue
        mr12[s], mr6[s] = (c1 / c13 - 1) / sig, (c1 / c7 - 1) / sig
    if len(mr12) < (2 if members is not None else INDEX_SIZE):
        return None
    names = list(mr12)
    a12, a6 = np.array([mr12[s] for s in names]), np.array([mr6[s] for s in names])
    z = 0.5 * (a12 - a12.mean()) / (a12.std() or 1) + 0.5 * (a6 - a6.mean()) / (a6.std() or 1)
    score = {s: float(1 + zz if zz >= 0 else 1 / (1 - zz)) for s, zz in zip(names, z)}
    rank = sorted(names, key=lambda s: -score[s])
    pos = {s: r + 1 for r, s in enumerate(rank)}
    if members is None:
        chosen = rank[:MOM_IN]
        chosen += [s for s in rank if s in (prev or []) and s not in chosen and pos[s] <= MOM_OUT]
        chosen = sorted(chosen, key=lambda s: pos[s])[:INDEX_SIZE]
        chosen += [s for s in rank if s not in chosen][: INDEX_SIZE - len(chosen)]
        members = chosen
    else:
        members = [s for s in members if s in score]
    tot = sum(score[s] for s in members)
    w = _cap({s: score[s] / tot for s in members}, {s: MOM_CAP for s in members})
    return {"members": members, "weights": w, "review": f"{y}-{m:02d}", "cutoff": date.fromordinal(e1).isoformat(),
            "ranks": {s: pos[s] for s in members}, "scores": {s: round(score[s], 4) for s in members},
            "why": f"momentum to {date.fromordinal(e1).isoformat()}, {len(names)} stocks scored"}


def index_review(kind: str, hist: Dict[str, Hist], cal: np.ndarray, y: int, m: int, prev: Optional[List[str]],
                 members: Optional[List[str]] = None) -> Optional[dict]:
    if kind == "low_vol_30":
        return low_vol_review(hist, cal, y, m, prev, _nifty50(), members)
    return momentum_review(hist, cal, y, m, prev, members)


def last_effective(kind: str, cal: np.ndarray, today: int, effective_today: bool) -> Optional[Tuple[int, int]]:
    """The latest review effective on or before today: (year, month). Today counts only when it is the month's last
    session (effective_today); earlier months' last sessions come from the calendar."""
    d = date.fromordinal(today)
    y, m = d.year, d.month
    for k in range(0, 24):
        yy, mm = _add_months(y, m, -k)
        if mm not in INDEX_MONTHS[kind]:
            continue
        if k == 0:
            if effective_today:
                return yy, mm
            continue
        if month_last(cal, yy, mm) is not None:
            return yy, mm
    return None


def index_start(kind: str, hist: Dict[str, Hist], cal: np.ndarray, today: int, effective_today: bool,
                snapshot: Optional[List[str]] = None) -> Optional[dict]:
    """Where a new index book starts: the index's members after its latest review (the published list of trial_lists
    when that is the review it comes from; otherwise the reviews worked out in turn from the first one the data allows,
    each with the buffer of the one before), weighted at that review."""
    last = last_effective(kind, cal, today, effective_today)
    if last is None:
        return None
    if snapshot and last == SNAPSHOT_REVIEW[kind]:
        res = index_review(kind, hist, cal, *last, None, members=list(snapshot))
        if res:
            res["why"] = f"the index's own members ({trial_lists.AS_OF} list), " + res["why"]
        return res
    first = date.fromordinal(int(cal[0]))
    y, m = first.year, first.month
    prev, res = None, None
    while (y, m) <= last:
        if m in INDEX_MONTHS[kind]:
            r = index_review(kind, hist, cal, y, m, prev)
            if r is not None:
                prev, res = r["members"], r
        y, m = _add_months(y, m, 1)
    return res


def step_index(book: dict, sd: strategies.StrategyDef, hist: Dict[str, Hist], day: date, cal: np.ndarray, effective_today: bool,
               entries_allowed: bool = True, snapshot: Optional[List[str]] = None, eligible: Optional[set] = None,
               review_hist: Optional[Dict[str, Hist]] = None) -> dict:
    """One day for an index book: a new book buys the index's current members; on a review's effective day (the
    month's last session) the review is made and the book rebalanced at the close; a review that could not be made
    (too few stocks with data) is made on the next run. Every day: the value at the close. eligible: the F&O stocks
    (bare NSE symbols; None = not known, not checked); review_hist: the prices the reviews read (NSE's are price
    returns), when not the ones the book is valued at (a backtest's total returns)."""
    kind = kind_of(sd)
    ds, o = day.isoformat(), day.toordinal()
    rh = {s: h for s, h in (review_hist or hist).items() if eligible is None or s[:-3] in eligible or s in (book.get("members") or ())}
    prices = {s: float(h.close[k]) for s, h in hist.items() if (k := h.at(o)) >= 0 and h.ords[k] == o}
    sells, buys, notes = [], [], []
    if effective_today and day.month in INDEX_MONTHS[kind]:
        book["due"] = f"{day.year}-{day.month:02d}"
    res = None
    if book.get("members") is None and entries_allowed:
        res = index_start(kind, rh, cal, o, effective_today, snapshot)
        if res is None:
            notes.append("waits: too few stocks with a year of prices for the index's review")
    elif book.get("due") and book.get("review") != book["due"] and (entries_allowed or book["positions"]):
        y, m = (int(x) for x in book["due"].split("-"))
        res = index_review(kind, {s: h for s, h in rh.items() if eligible is None or s[:-3] in eligible}, cal, y, m, book.get("members")) \
            if entries_allowed else {"members": [], "weights": {}, "review": book["due"],
                                                                                              "why": "switched off: sold at the review"}
        if res is None:
            notes.append(f"the {book['due']} review waits: too few stocks with prices")
    if res is not None:
        s_, b_, left = rebalance_to(book, res["weights"], prices, ds, f"the {res['review']} review: in the index", "the review: out of the index")
        sells += s_
        buys += b_
        book.update(members=res["members"], weights={k: round(v, 6) for k, v in res["weights"].items()}, review=res["review"],
                    review_why=res["why"], ranks=res.get("ranks"))
        if book.get("due") == res["review"]:
            book.pop("due", None)
        notes.append(f"{res['review']} review: {res['why']}" + (f"; no price today for {', '.join(left)}" if left else ""))
    return _record(book, ds, prices, sells, buys, "; ".join(notes))


# --- the record ------------------------------------------------------------------------------------------------------------


def round_trips(closed: List[dict]) -> List[dict]:
    """The closed rows put together by position: a portfolio's trims ("back to its weight") and its last sale are one
    trade, from its first buy to its full exit. Each finished position: its net, what its shares cost, its return.
    (A trim is a part sold, not a trade: counted as one, a portfolio that trims its winners shows a win rate near 100%.)"""
    open_: Dict[Tuple[str, Any, str], dict] = {}
    done: List[dict] = []
    for c in closed:
        k = (c["symbol"], c.get("entry_day"), c.get("side", "long"))
        g = open_.setdefault(k, {"symbol": c["symbol"], "side": k[2], "entry_day": k[1], "net": 0.0, "cost": 0.0, "parts": 0})
        g["net"] += float(c["net"])
        g["cost"] += float(c["entry"]) * float(c["qty"])
        g["parts"] += 1
        if c.get("full", True):
            g.update(exit_day=c.get("exit_day"), ret_pct=g["net"] / g["cost"] * 100 if g["cost"] else 0.0)
            done.append(open_.pop(k))
    return done


def summary(book: dict, closes: Optional[Dict[str, float]] = None, nifty_change: Optional[float] = None) -> dict:
    """A book's record: value, return, its finished trades' win rate and payoff (by position, round_trips), open positions."""
    eq = book["equity"]
    last = eq[-1][1] if eq else CAPITAL
    curve = np.array([CAPITAL] + [e[1] for e in eq], float)
    dd = float((curve / np.maximum.accumulate(curve) - 1).min() * 100) if len(curve) else 0.0
    trips = round_trips(book["closed"])
    rets = np.array([t["ret_pct"] for t in trips], float)
    w, l_ = rets[rets > 0], rets[rets <= 0]
    opens = []
    for s, p in book["positions"].items():
        px = (closes or {}).get(s) or p.get("last")
        opens.append({"symbol": s, "qty": p["qty"], "entry": round(p["price"], 2), "day": p["day"], "last": round(px, 2) if px else None,
                      "pnl": round((px - p["price"]) * p["qty"], 2) if px else None, "stop": p.get("stop"),
                      "weight_pct": round(p["qty"] * px / last * 100, 2) if px and last else None})
    opens.sort(key=lambda x: -(x["weight_pct"] or 0))
    return {"sid": book["sid"], "name": book["name"], "started_day": book["started_day"], "days": len(eq), "value": round(last, 2),
            "return_pct": round((last / CAPITAL - 1) * 100, 3), "max_drawdown_pct": round(dd, 2), "cash": round(book["cash"], 2),
            "open": len(book["positions"]), "positions": opens, "closed": len(rets), "sells": len(book["closed"]),
            "win_rate": round(len(w) / len(rets) * 100, 1) if len(rets) else None,
            "avg_win_pct": round(float(w.mean()), 2) if len(w) else None, "avg_loss_pct": round(float(l_.mean()), 2) if len(l_) else None,
            "payoff": round(float(w.mean() / -l_.mean()), 2) if len(w) and len(l_) and l_.mean() < 0 else None,
            "charges": round(book["charges"], 2), "slippage": round(book.get("slippage", 0.0), 2), "fill": book.get("fill", "close"),
            "rules_version": book.get("rules_version"), "orders": book.get("orders") or [],
            "last_day": book["last_day"], "last_actions": book["actions"] or None,
            "nifty_change_pct": None if nifty_change is None else round(nifty_change, 3), "review": book.get("review"),
            "review_why": book.get("review_why"), "recent": book["closed"][-20:][::-1]}


def performance(book: dict) -> dict:
    """The full figures of a book's run (the reference backtests): CAGR, the largest fall, Sharpe and Sortino (daily
    values, no risk-free rate, 252 days a year), profit factor, holding days, turnover, the share of the money invested."""
    eq = book["equity"]
    if not eq:
        return {}
    vals = np.array([CAPITAL] + [e[1] for e in eq], float)
    inv = np.array([e[2] if len(e) > 2 else 0.0 for e in eq], float)
    d0, d1 = date.fromisoformat(eq[0][0]), date.fromisoformat(eq[-1][0])
    years = max((d1 - d0).days / 365.25, 1 / 365.25)
    r = np.diff(vals) / vals[:-1]
    sd, down = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0, r[r < 0]
    dsd = float(np.sqrt(np.mean(down ** 2))) if len(down) else 0.0
    trips = round_trips(book["closed"])
    nets = np.array([t["net"] for t in trips], float)
    gains, losses = float(nets[nets > 0].sum()), float(-nets[nets < 0].sum())
    hold = [(date.fromisoformat(t["exit_day"]) - date.fromisoformat(t["entry_day"])).days for t in trips if t.get("entry_day") and t.get("exit_day")]
    out = {
        "cagr_pct": round(((vals[-1] / CAPITAL) ** (1 / years) - 1) * 100, 2) if vals[-1] > 0 else -100.0,
        "sharpe": round(float(r.mean() / sd * math.sqrt(252)), 2) if sd > 0 else None,
        "sortino": round(float(r.mean() / dsd * math.sqrt(252)), 2) if dsd > 0 else None,
        "profit_factor": round(gains / losses, 2) if losses > 0 else None,
        "avg_hold_days": round(float(np.mean(hold)), 1) if hold else None,
        "turnover_x_year": round(book.get("traded", 0.0) / float(np.mean(vals)) / years, 2),
        "invested_pct": round(float(np.mean(inv / vals[1:])) * 100, 1),
        "charges": round(book["charges"], 2), "slippage": round(book.get("slippage", 0.0), 2), "years": round(years, 2),
        "realized": round(float(sum(c["net"] for c in book["closed"])), 2),
    }
    return out


def _day_of(t: float) -> date:
    return datetime.fromtimestamp(float(t), IST).date()


# --- the backtest (the same steps over past days) ---------------------------------------------------------------------------


@dataclass
class Data:
    """What a backtest reads: daily frames of its stocks, the Nifty 50 (its sessions are the calendar), 5-minute frames
    (the Bollinger strategy), the GEM funds (daily, in rupees)."""

    frames: Dict[str, Frame]
    nifty: Frame
    frames5: Dict[str, Frame] = field(default_factory=dict)
    us: Dict[str, Frame] = field(default_factory=dict)
    review: Dict[str, Frame] = field(default_factory=dict)  # the index reviews' prices (price returns), when not `frames`
    # The index's members over time (point in time, no survivorship): (from this date ordinal, its members), oldest
    # first. Empty: every stock with prices may be bought (today's list stands for the past: survivorship bias).
    members: List[Tuple[int, frozenset]] = field(default_factory=list)
    # The exchange's sessions (date ordinals, sorted), when the Nifty's bars miss some (Yahoo's ^NSEI lacks a few days);
    # None: the Nifty's own bars are the calendar.
    calendar: Optional[np.ndarray] = None

    def members_on(self, o: int) -> Optional[set]:
        if not self.members:
            return None
        k = bisect.bisect_right([m[0] for m in self.members], o) - 1
        return set(self.members[max(k, 0)][1])


def _flags(cal: np.ndarray) -> Tuple[set, set]:
    """The week's and the month's last sessions of a calendar (date ordinals); the calendar's last day is neither (the
    next session is not known)."""
    wk, mo = set(), set()
    for a, b in zip(cal[:-1], cal[1:]):
        da, db = date.fromordinal(int(a)), date.fromordinal(int(b))
        if (int(a) + 3 - EPOCH_ORD) // 7 != (int(b) + 3 - EPOCH_ORD) // 7:
            wk.add(int(a))
        if (da.year, da.month) != (db.year, db.month):
            mo.add(int(a))
    return wk, mo


def backtest(sd: strategies.StrategyDef, data: Data, start: date, end: date, sid: str = "test", fill: str = FILL,
             book_out: Optional[list] = None) -> dict:
    """The book's steps over every session from `start` to `end` (the Nifty 50's sessions). The positions still open at
    the end are valued at the last close. fill: next_open (realistic) or close (as published), see step(). A stock
    whose prices end while held (delisted, merged, renamed) is sold at its last close the session after. book_out: a
    list the finished book is appended to (the accounting checks read it)."""
    kind = kind_of(sd)
    nords = _ords(data.nifty)
    cal = np.asarray(data.calendar, dtype=np.int64) if data.calendar is not None else nords
    sessions = [int(o) for o in cal if start.toordinal() <= o <= end.toordinal()]
    book = new_book(sid, sd.name, date.fromordinal(sessions[0]).isoformat() if sessions else start.isoformat(), fill=fill)
    book["keep"] = 10 ** 9  # every trade counts in a backtest's figures (a live book keeps the last KEEP_CLOSED)
    wk, mo = _flags(cal)
    if kind in DAILY_KINDS:
        prep = {s: Prepared(sd, f) for s, f in data.frames.items()}
        days = {s: {int(o): k for k, o in enumerate(_ords(f))} for s, f in data.frames.items()}
        last = {s: max(m) for s, m in days.items() if m}
        for o in sessions:
            ds = date.fromordinal(o).isoformat()
            for s in [s for s in book["positions"] if last.get(s, o) < o]:
                p = book["positions"][s]
                sell(book, s, float(p.get("last", p["price"])), ds, f"its prices end on {date.fromordinal(last[s]).isoformat()} "
                                                                    "(delisted, merged or renamed): sold at its last close")
            book["orders"] = [x for x in book.get("orders") or [] if last.get(x["symbol"], o) >= o]
            idx = {s: m[o] for s, m in days.items() if o in m and m[o] >= MIN_BARS - 1}
            step(book, sd, prep, idx, (data.nifty.close, _last_at(nords, o)), date.fromordinal(o), week_end=o in wk, month_end=o in mo,
                 members=data.members_on(o))
    elif kind == "bollinger_5m":
        preps = {s: Intraday(f) for s, f in data.frames5.items()}
        have = {int(d) + EPOCH_ORD for p in preps.values() for d in np.unique(p.f.day)}
        for o in sessions:
            if o in have:
                m = data.members_on(o)
                trades, missed = intraday_day({s: p for s, p in preps.items() if m is None or s in m}, date.fromordinal(o), intraday_slots(book))
                step_intraday(book, trades, missed, date.fromordinal(o))
    elif kind == "gem":
        for o in sessions:
            step_gem(book, data.us, date.fromordinal(o))
    else:
        hist = {s: Hist(f) for s, f in data.frames.items()}
        rhist = {s: Hist(f) for s, f in data.review.items()} or None
        for o in sessions:
            step_index(book, sd, hist, date.fromordinal(o), cal[cal <= o], effective_today=o in mo, review_hist=rhist)
    out = summary(book)
    out.pop("recent", None)
    out.update(performance(book))
    if sessions:
        a, b = _last_at(nords, sessions[0]), _last_at(nords, sessions[-1])
        out["nifty_change_pct"] = round(float(data.nifty.close[b] / data.nifty.close[a] - 1) * 100, 3) if a >= 0 and b >= 0 else None
        out["from"], out["to"] = date.fromordinal(sessions[0]).isoformat(), date.fromordinal(sessions[-1]).isoformat()
    out["trades_bought"] = len(book["closed"]) + len(book["positions"])
    out["positions"] = out["positions"][:30]
    out["fill"] = fill if kind in DAILY_KINDS else {"bollinger_5m": "next_bar_open", "gem": "next_us_close"}.get(kind, "effective_day_close")
    if book_out is not None:
        book_out.append(book)
    return out


def reference() -> Dict[str, dict]:
    """The backtests made before the trial (trial_reference.json), by strategy."""
    try:
        return json.loads(REFERENCE.read_text()).get("strategies", {})
    except (OSError, ValueError):
        return {}


def reference_note() -> Optional[str]:
    try:
        return json.loads(REFERENCE.read_text()).get("note")
    except (OSError, ValueError):
        return None


# --- live: the evening run ------------------------------------------------------------------------------------------------


def due(now: float) -> bool:
    d = datetime.fromtimestamp(now, IST)
    m = d.hour * 60 + d.minute
    return d.weekday() < 5 and RUN_AFTER_MIN <= m < RUN_UNTIL_MIN


async def daily_frame(market, sym: str, today: date) -> Optional[Frame]:
    """Years of daily bars ending with today's finished bar; None when today's bar is not there (a holiday, or not in yet)."""
    from .swing import daily_bars

    c = await market.candles(sym)
    bars = daily_bars(c)
    if hasattr(market, "today_bar"):
        tb = await market.today_bar(sym)
        if tb and bars and tb[0] > bars[-1][0]:
            bars.append([float(x) for x in tb[:6]])
    if len(bars) < MIN_BARS or _day_of(bars[-1][0]) != today:
        return None
    return Frame(bars, DAY_MINUTES, sym)


class Trial:
    """The evening run of every switched-on trial strategy (one task in the backend; the books in the trading cache)."""

    PACE_SECONDS = 0.25  # between one stock's requests and the next (the evening run shares Upstox's budget)

    def __init__(self, market, cache, universe: Optional[List[str]] = None) -> None:
        self.market, self.cache = market, cache
        self.universe = list(universe or _nifty50())
        self._task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
        self._next_try = 0.0
        self.last: dict = {}

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def _loop(self) -> None:
        while True:
            try:
                now = time.time()
                if due(now) and now >= self._next_try:
                    day = datetime.fromtimestamp(now, IST).date()
                    if not await self.cache.get(DONE_KEY + day.isoformat()):
                        res = await self.run(now)
                        if not res.get("ran"):
                            self._next_try = now + RETRY_SECONDS
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - tried again later; the trial never stops on one failure
                logger.warning("strategy trial: %s", exc)
                self.last = {"error": f"{type(exc).__name__}: {exc}"[:300], "at": time.time()}
                self._next_try = time.time() + RETRY_SECONDS
            await asyncio.sleep(60)

    async def _rows(self) -> Dict[str, Any]:
        from . import store

        return await store.load_strategies(IDS)

    async def _calendar(self, day: date) -> Tuple[bool, bool]:
        """Is today the week's last session, the month's? (NSE's calendar for the days left; weekdays without it.)"""
        async def open_on(d: date) -> bool:
            if d.weekday() >= 5:
                return False
            if hasattr(self.market, "timings"):
                try:
                    return await self.market.timings(d) is not None
                except Exception:  # noqa: BLE001 - the calendar unread: a weekday is a session
                    return True
            return True

        week_end = month_end = True
        iso = day.isocalendar()[:2]
        d = day + timedelta(days=1)
        while (week_end and d.isocalendar()[:2] == iso) or (month_end and d.month == day.month):
            if await open_on(d):
                if d.isocalendar()[:2] == iso:
                    week_end = False
                if d.month == day.month:
                    month_end = False
            d += timedelta(days=1)
        return week_end, month_end

    async def run(self, now: float, force: bool = False) -> dict:
        """Today's run (after the close): every book a step on today's bars. Once a day: a second call is a no-op."""
        from . import store

        day = datetime.fromtimestamp(now, IST).date()
        ds = day.isoformat()
        async with self._lock:
            if await self.cache.get(DONE_KEY + ds):
                return {"ran": False, "why": f"already run for {ds}", "day": ds}
            if not force and not due(now):
                return {"ran": False, "why": "the trial runs after 15:45 IST on a trading day, on the day's finished bars", "day": ds}
            rows = await self._rows()
            books: Dict[str, dict] = await self.cache.get(BOOKS_KEY) or {}
            for sid in list(books):  # a book of other rules is archived (kept with its trades); the new rules get a book of their own
                why = stale(books[sid], rows.get(sid))
                if why:
                    await archive(self.cache, books.pop(sid), why)
                    await self.cache.put(BOOKS_KEY, books)
            active = {sid: r for sid, r in rows.items() if store.is_on(r) or (books.get(sid) or {}).get("positions")}
            if not active:
                out = {"ran": False, "why": "no trial strategy is switched on", "day": ds, "at": now}
                self.last = out
                return out
            frames, problems = await self._frames(day, self.universe + [NIFTY])
            nifty = frames.pop(NIFTY, None)
            if nifty is None or len(frames) < len(self.universe) // 2:
                out = {"ran": False, "day": ds, "at": now, "why": ("no Nifty 50 bar for today: a holiday, or the day's bars are not in yet"
                                                                    if nifty is None else f"only {len(frames)} of {len(self.universe)} stocks have today's bar"),
                       "problems": problems[:10]}
                self.last = out
                return out
            week_end, month_end = await self._calendar(day)
            cal = _ords(nifty)
            idx = {s: f.n - 1 for s, f in frames.items()}
            acted, five, us = {}, None, None
            for sid, r in active.items():
                try:
                    sd = strategies.parse(r.definition)
                except strategies.StrategyError as exc:
                    acted[sid] = {"error": f"its rules do not read ({exc})"}
                    continue
                on = store.is_on(r)
                book = books.get(sid)
                if book is None or (on and book.get("stopped") and not book.get("positions")):
                    if book is not None and book.get("closed"):
                        await archive(self.cache, book, "switched off with nothing held, then on again: a new book")
                    book = books[sid] = new_book(sid, r.name, ds, rules_version=getattr(r, "version", None))
                book["on"], book["stopped"] = on, not on
                kind = kind_of(sd)
                try:
                    if kind in DAILY_KINDS:
                        prep = {s: Prepared(sd, f) for s, f in frames.items()}
                        acted[sid] = step(book, sd, prep, idx, (nifty.close, nifty.n - 1), day, entries_allowed=on, week_end=week_end,
                                          month_end=month_end)
                    elif kind == "bollinger_5m":
                        if five is None:
                            five, p5 = await self._five(day)
                            problems += p5
                        if len(five) < len(self.universe) // 2:
                            acted[sid] = _record(book, ds, {}, [], [], f"waits: only {len(five)} stocks have today's 5-minute bars")
                        else:
                            trades, missed = intraday_day({s: Intraday(f) for s, f in five.items()}, day, intraday_slots(book)) if on else ([], 0)
                            acted[sid] = step_intraday(book, trades, missed, day, "" if on else "switched off")
                    elif kind == "gem":
                        if us is None:
                            us, pu = await self._us()
                            problems += pu
                        acted[sid] = step_gem(book, us, day, entries_allowed=on)
                    else:
                        acted[sid] = await self._index_step(book, sd, kind, frames, day, cal, month_end, on, problems)
                except Exception as exc:  # noqa: BLE001 - one book's failure leaves the others
                    logger.warning("strategy trial %s: %s", sid, exc)
                    acted[sid] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
                book.setdefault("nifty_start", float(nifty.close[-1]))  # the book starts at today's close, as its first buys
                book["nifty_last"] = float(nifty.close[-1])
            await self.cache.put(BOOKS_KEY, books)
            run = {"ran": True, "day": ds, "at": now, "stocks": len(frames), "books": len(acted), "problems": problems[:10],
                   "week_end": week_end, "month_end": month_end,
                   "bought": sum(len(a.get("bought") or []) + len(a.get("trades") or []) for a in acted.values()),
                   "sold": sum(len(a.get("sold") or []) for a in acted.values())}
            runs = (await self.cache.get(RUNS_KEY) or [])[-(KEEP_RUNS - 1):] + [run]
            await self.cache.put(RUNS_KEY, runs)
            await self.cache.put(DONE_KEY + ds, {"at": now})
            self.last = run
            return run

    async def _index_step(self, book: dict, sd, kind: str, frames: Dict[str, Frame], day: date, cal: np.ndarray, month_end: bool, on: bool,
                          problems: List[str]) -> dict:
        """An index book's day: the whole list on a review day or a new book's first day (the published members only
        when they are the latest review's), else its holdings."""
        listed = trial_lists.NIFTY100 if kind == "low_vol_30" else trial_lists.NIFTY200
        snap = trial_lists.LOW_VOL_30 if kind == "low_vol_30" else trial_lists.MOMENTUM_30
        review_day = month_end and day.month in INDEX_MONTHS[kind]
        new = book.get("members") is None
        if review_day or book.get("due") or (new and last_effective(kind, cal, day.toordinal(), False) != SNAPSHOT_REVIEW[kind]):
            want = list(listed)
        elif new:  # the published members: Low Volatility weights need them and the Nifty 50 (its turnover sets the 3% cap);
            want = list(snap) + list(self.universe) if kind == "low_vol_30" else list(listed)  # momentum's z-scores need all 200
        else:
            want = list(book["positions"])
        missing = [s for s in dict.fromkeys(want) if s not in frames]
        more, p = await self._frames(day, missing) if missing else ({}, [])
        problems += p
        got = {**{s: frames[s] for s in want if s in frames}, **more}
        if (review_day or new) and len(got) < 0.9 * len(set(want)):
            return _record(book, day.isoformat(), {}, [], [], f"waits: only {len(got)} of {len(set(want))} stocks have prices today")
        fo = None
        if hasattr(self.market, "fo_stocks"):  # NSE's F&O rule: the day's stock futures (Upstox's instrument file)
            try:
                fo = await self.market.fo_stocks() or None
            except Exception as exc:  # noqa: BLE001 - not known today: not checked (said in the note)
                problems.append(f"F&O list: {str(exc)[:80]}")
        out = step_index(book, sd, {s: Hist(f) for s, f in got.items()}, day, cal, review_day, entries_allowed=on, snapshot=snap, eligible=fo)
        if fo is None and (review_day or new):
            out["note"] = (out.get("note") or "") + "; the F&O rule could not be checked today"
        return out

    async def _frames(self, day: date, syms: List[str]) -> Tuple[Dict[str, Frame], List[str]]:
        frames: Dict[str, Frame] = {}
        problems: List[str] = []
        sem = asyncio.Semaphore(3)

        async def one(sym: str) -> None:
            async with sem:
                try:
                    f = await daily_frame(self.market, sym, day)
                except Exception as exc:  # noqa: BLE001 - one stock's failure leaves it out today
                    problems.append(f"{sym}: {str(exc)[:80]}")
                    return
                finally:
                    await asyncio.sleep(self.PACE_SECONDS)
                if f is None:
                    problems.append(f"{sym}: no bar for {day.isoformat()}")
                else:
                    frames[sym] = f

        await asyncio.gather(*(one(s) for s in dict.fromkeys(syms)))
        return frames, problems

    async def _five(self, day: date) -> Tuple[Dict[str, Frame], List[str]]:
        """The Nifty 50 stocks' 5-minute bars of the last days (the indicators' warm-up) and today's whole session."""
        out: Dict[str, Frame] = {}
        problems: List[str] = []
        if not hasattr(self.market, "intraday_bars"):
            return out, ["no 5-minute bars here"]
        sem = asyncio.Semaphore(3)
        dn = day.toordinal() - EPOCH_ORD

        async def one(sym: str) -> None:
            async with sem:
                try:
                    _, bars = await self.market.intraday_bars(sym, "5m", 4)
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"{sym} 5m: {str(exc)[:80]}")
                    return
                finally:
                    await asyncio.sleep(self.PACE_SECONDS)
                f = Frame(bars, 5, sym)
                if f.n and int(f.day[-1]) == dn:
                    out[sym] = f
                else:
                    problems.append(f"{sym}: no 5-minute bars for {day.isoformat()}")

        await asyncio.gather(*(one(s) for s in self.universe))
        return out, problems

    async def _us(self) -> Tuple[Dict[str, Frame], List[str]]:
        """GEM's funds, daily, in rupees (from Yahoo through the server's market data; nothing made up when missing)."""
        from .swing import daily_bars

        src = getattr(self.market, "yahoo", None) or self.market
        out: Dict[str, Frame] = {}
        problems: List[str] = []
        for sym in GEM.values():
            try:
                c = await src.candles(sym)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{sym}: {str(exc)[:80]}")
                continue
            if getattr(c, "currency", "INR") not in ("INR", ""):
                problems.append(f"{sym}: no rupee rate (prices in {c.currency})")
                continue
            out[sym] = Frame(daily_bars(c), DAY_MINUTES, sym)
        return out, problems


async def overview(cache, trial: Optional[Trial] = None) -> dict:
    """Every trial strategy: its switch, its book (live since it started), its reference backtest, and the owner's other
    strategies' paper record over the same days."""
    from sqlalchemy import select

    from .. import db
    from . import store

    rows = await store.load_strategies(IDS)
    books: Dict[str, dict] = await cache.get(BOOKS_KEY) or {}
    runs = await cache.get(RUNS_KEY) or []
    ref = reference()
    items = []
    for sid in IDS:
        r = rows.get(sid)
        b = books.get(sid)
        archiving = stale(b, r) if b is not None else None
        if archiving:
            b = None  # archived at the next run (listed with the archived books until then)
        nifty = (b["nifty_last"] / b["nifty_start"] - 1) * 100 if b and b.get("nifty_start") else None
        sd = None
        try:
            sd = strategies.parse(r.definition) if r else strategies.builtin(sid)
        except strategies.StrategyError:
            pass
        spec = (sd.trial.model_dump() if sd is not None and sd.trial is not None else DEFINITIONS[sid]["trial"])
        items.append({"id": sid, "name": r.name if r else DEFINITIONS[sid]["name"], "on": bool(r and store.is_on(r)),
                      "kind": spec["kind"], "category": spec["category"], "category_label": strategies.TRIAL_CATEGORIES.get(spec["category"], spec["category"]),
                      "verified": spec.get("verified"), "pending": spec.get("pending") or [], "source": spec.get("source"),
                      "description": (r.definition if r else DEFINITIONS[sid]).get("description", ""), "rules": sd.rules_text() if sd else None,
                      "book": summary(b, _last_closes(b), nifty) if b else None, "archiving": archiving, "reference": ref.get(sid)})
    started = [b["started_day"] for k, b in books.items() if b.get("started_day") and not stale(b, rows.get(k))]
    since = min(started) if started else None
    compare = []
    if since:
        t0 = datetime.combine(date.fromisoformat(since), datetime.min.time(), IST)
        async with db.sessions()() as s:
            trades = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.strategy_id.in_(list(COMPARE)), db.TradingTrade.status == "closed",
                                                                     db.TradingTrade.mode == "live"))).scalars().all()
        other = await store.load_strategies(list(COMPARE))
        for k in COMPARE:
            mine = [t for t in trades if t.strategy_id == k and t.entry_time is not None and db.aware(t.entry_time) >= t0]
            nets = [float(t.net or 0) for t in mine]
            compare.append({"id": k, "name": other[k].name if k in other else k, "on": bool(k in other and store.is_on(other[k])),
                            "trades": len(mine), "net": round(sum(nets), 2), "win_rate": round(sum(1 for x in nets if x > 0) / len(nets) * 100, 1) if nets else None})
    return {"strategies": items, "since": since, "runs": runs[-10:][::-1], "last": (trial.last if trial else None) or (runs[-1] if runs else None),
            "rules": {"capital": CAPITAL, "slots": SLOTS, "slot_rupees": SLOT_RUPEES, "slippage_bps": SLIPPAGE_BPS,
                      "universe": "the Nifty 50 stocks (the index strategies: the Nifty 100 / 200; GEM: US funds)",
                      "runs_after": "15:45 IST on trading days", "orders": "paper only: no order is ever sent",
                      "fill": FILL, "fill_text": FILL_TEXT, "engine": VERSION},
            "categories": strategies.TRIAL_CATEGORIES, "compare": compare, "reference_note": reference_note()}


def _last_closes(book: dict) -> Dict[str, float]:
    """The last closes the book was valued at (from its last step): the positions' values in its equity."""
    return dict(book.get("closes") or {})


def stale(book: dict, row: Any) -> Optional[str]:
    """Why a book is no longer its strategy's (it is then archived): another engine, or other rules (the strategy's
    version). None: it is."""
    if book.get("version") != VERSION:
        return f"the trial's engine changed: {ENGINE_NOTE}"
    rv = getattr(row, "version", None) if row is not None else None
    if rv is not None and book.get("rules_version") is not None and book["rules_version"] != rv:
        return f"the strategy's rules changed (version {book['rules_version']} -> {rv})"
    return None


async def archive(cache, book: dict, why: str) -> str:
    """Keeps a book as it was (its trades, positions, cash and value each day) under its own key; never deleted."""
    now = time.time()
    key = f"{ARCHIVE_KEY}{book['sid']}:{int(now * 1000)}"
    await cache.put(key, {**book, "archived_at": now, "archived_day": datetime.fromtimestamp(now, IST).date().isoformat(), "archived_why": why})
    return key


async def archived(cache, sid: str) -> List[dict]:
    """A strategy's archived books, newest first: each one's record (summary) and why it was archived."""
    rows = await cache.prefix(f"{ARCHIVE_KEY}{sid}:")
    return [_archived_out(b, key, b.get("archived_why"), b.get("archived_at"), b.get("archived_day"))
            for key, b in sorted(rows.items(), key=lambda kv: -(kv[1].get("archived_at") or 0))]


def waiting(book: dict, why: str) -> dict:
    """A book of another engine or other rules that the next run archives: shown with the archived ones from now on, so
    a change of rules never looks like a reset."""
    return _archived_out(book, None, why, None, None, waiting=True)


def _archived_out(b: dict, key: Optional[str], why: Optional[str], at: Optional[float], day: Optional[str], waiting: bool = False) -> dict:
    sm = summary(b, _last_closes(b))
    sm.pop("recent", None)
    return {"key": key, "archived_at": at, "archived_day": day, "why": why, "waiting": waiting,
            "engine": b.get("version"), "rules_version": b.get("rules_version"), "fill": b.get("fill", "close"), **sm}


async def reset(cache, sid: str) -> Optional[str]:
    """Starts a strategy's book again from Rs 10 lakh at the next run; the book so far is archived (kept), not dropped."""
    books: Dict[str, dict] = await cache.get(BOOKS_KEY) or {}
    b = books.pop(sid, None)
    key = await archive(cache, b, "reset by the owner") if b is not None else None
    await cache.put(BOOKS_KEY, books)
    return key


def to_builtins() -> Dict[str, dict]:
    return {k: dict(v) for k, v in DEFINITIONS.items()}
