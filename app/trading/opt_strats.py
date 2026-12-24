"""
The NIFTY options trial's sixteen configurations (opt_trial.py runs them): each one's rules, where they come from and
how far they could be checked.

verified:
  verified      every material rule read from its published source (none is, yet: each one has a rule its source does
                not show)
  partly        published rules (a named source), coded as published; what the source does not show, or could not be
                read, is listed in `pending` (SOURCE VERIFICATION PENDING) and never made up as the source's
  experimental  no published rules were found: the trial's own rules (version 1), named as such, never as a published
                strategy; no experimental strategy is called verified

Published: PDH/PDL, Swing Structure, ORB 30, the EMA 9/21 + VWAP scalp, the iron condor and the iron fly (Quantsapp's
pages, read); the three straddles (Candleback: its site is blocked from here, so the owner's research summary of it).
Experimental: Supertrend + EMA, Sweep + CHoCH, SMC + FVG, Volume Profile, VWAP Rejection, Bull Call and Bear Put
spreads.

No AI filter is added to any of them: each trades its own rules only. Signals are read on NIFTY's front-month futures
(Ctx: finished 1-minute bars grouped into 5 and 15 minutes from 09:15, the daily bars before today, the last trade).
A 'breakout' on the last trade needs the latest finished bar to have closed on the other side of the level, so a level
already crossed before the look is not chased.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .indicators import atr, ema, rsi_of
from .opt_trial import EXIT_MIN, TICK, Ctx, day_of, ist, minute_of, strike_step

QUANTSAPP = "Quantsapp backtesting library"
CANDLEBACK = "Candleback backtests (candleback.com/backtesting/9-20-straddle)"
OWN = "the trial's own rules (no published rules found)"
EXPERIMENTAL_NOTE = "No published rules were found for it: these are the trial's own rules (version 1), not a published strategy."


class Strategy:
    sid = ""
    name = ""
    short = ""
    kind = "buy"  # buy (CE/PE bought), sell (options sold), spread (a defined-risk structure)
    category = "Option buying"
    verified = "experimental"
    source: Optional[str] = None
    source_url: Optional[str] = None
    pending: List[str] = []
    rules: Dict[str, str] = {}
    published: Optional[dict] = None
    max_trades = 1
    exit_min = EXIT_MIN
    version = 1

    def decide(self, c: Ctx, st: dict) -> Optional[dict]:
        return None

    def manage(self, c: Ctx, pos: dict) -> Optional[str]:
        return None

    blocked_label = "Blocked"

    def blocked(self, inputs: dict) -> Optional[str]:
        """Why the strategy cannot trade at all yet: one of its own rules needs data that is not there (it is never
        traded without that rule). None: it can trade."""
        return None

    def source_status(self) -> str:
        """VERIFIED (every material rule read from the source), SOURCE VERIFICATION PENDING (a rule not shown by the source
        or the source not readable), or NO PUBLISHED SOURCE (experimental)."""
        if self.verified == "experimental":
            return "NO PUBLISHED SOURCE"
        return "SOURCE VERIFICATION PENDING" if self.pending else "VERIFIED"

    def describe(self) -> dict:
        return {"id": self.sid, "name": self.name, "short": self.short, "kind": self.kind, "category": self.category, "verified": self.verified,
                "source_status": self.source_status(), "source": self.source, "source_url": self.source_url, "pending": list(self.pending),
                "rules": dict(self.rules), "published": self.published, "max_trades": self.max_trades,
                "exit_time": "%02d:%02d" % divmod(self.exit_min, 60), "version": self.version}


# --- helpers ---------------------------------------------------------------------------------------------------------


def _ema(f, n: int) -> np.ndarray:
    return f.get("ema", {"period": n})


def _vwap(f) -> np.ndarray:
    return f.get("vwap", {}, out="vwap")


def today_idx(c: Ctx, f) -> np.ndarray:
    """Indices of today's bars in frame f."""
    if not f.n:
        return np.zeros(0, int)
    days = np.array([day_of(float(t)) for t in f.t[-200:]])
    base = f.n - len(days)
    return base + np.where(days == c.day)[0]


def prev_session(c: Ctx) -> List[list]:
    """The last session's finished 1-minute bars before today."""
    days = sorted({day_of(r[0]) for r in c.rows1 if day_of(r[0]) < c.day})
    if not days:
        return []
    d = days[-1]
    return [r for r in c.rows1 if day_of(r[0]) == d]


def swings(high: np.ndarray, low: np.ndarray, close: np.ndarray, opn: np.ndarray, n: int, upto: Optional[int] = None) -> List[Tuple[int, str, float]]:
    """Fractal swings ('H' a high above the n highs on each side, 'L' a low below the n lows on each side), known only
    once the n later bars have closed; two of a kind in a row keep the more extreme, so highs and lows alternate."""
    last = (len(high) - 1) if upto is None else upto
    raw: List[Tuple[int, str, float]] = []
    for i in range(n, last - n + 1):
        hi = high[i] > high[i - n:i].max() and high[i] > high[i + 1:i + n + 1].max()
        lo = low[i] < low[i - n:i].min() and low[i] < low[i + 1:i + n + 1].min()
        marks = []
        if hi:
            marks.append((i, "H", float(high[i])))
        if lo:
            marks.append((i, "L", float(low[i])))
        if len(marks) == 2 and close[i] < opn[i]:
            marks.reverse()  # a falling bar: its high came first
        raw.extend(marks)
    out: List[Tuple[int, str, float]] = []
    for s in raw:
        if out and out[-1][1] == s[1]:
            if (s[1] == "H" and s[2] > out[-1][2]) or (s[1] == "L" and s[2] < out[-1][2]):
                out[-1] = s
        else:
            out.append(s)
    return out


def crossed_now(c: Ctx, level: float, d: int, f=None) -> bool:
    """The last trade is beyond `level` (d=+1 above, -1 below) and the latest finished bar closed on the other side (or at it)."""
    f = f if f is not None else c.f1
    if not f.n:
        return False
    prev_close = float(f.close[-1])
    return (c.ltp - level) * d > 0 and (prev_close - level) * d <= 0


def window(c: Ctx, a: int, b: int) -> bool:
    return a <= c.minute <= b


def _buy(t: str, delta: float = 0.5) -> List[dict]:
    return [{"type": t, "side": "buy", "strike": {"delta": delta}}]


def m(h: int, mi: int) -> int:
    return h * 60 + mi


# --- 1. Previous Day High / Low Breakout (Quantsapp) ---------------------------------------------------------------


class PdhPdl(Strategy):
    sid, name, short = "opt-pdh-pdl", "Previous Day High/Low Breakout", "PDH/PDL Breakout"
    kind, category, verified = "buy", "Option buying", "partly"
    source = QUANTSAPP
    source_url = "https://www.quantsapp.com/backtesting/strategies/prior-day-high-break-ema-rsi-atr-option-buy"
    rules = {
        "Data": "NIFTY's near-month future: its daily bars (EMA 9, EMA 20, RSI 14, ATR 14 of yesterday) and its last trade",
        "Buy CE": "yesterday's close above yesterday's EMA(9), today's open above yesterday's EMA(20), yesterday's RSI(14) at or above 50: the first trade above yesterday's high x 1.001",
        "Buy PE": "the mirror: close below EMA(9), open below EMA(20), RSI at or below 50: the first trade below yesterday's low x 0.999",
        "Entries": "09:16-14:30; a gap open already beyond the level buys at the first look from 09:16; one trade a day",
        "Contract": "the at-the-money option, about 0.5 delta, nearest weekly expiry, 1 lot",
        "Stop": "the future 0.25 x yesterday's ATR(14) against the entry",
        "Target": "the future 0.5 x yesterday's ATR(14) in favour",
        "Exit": "anything still open at 15:15",
    }
    pending = [
        "SOURCE VERIFICATION PENDING: the page's setting values (EMA, RSI, ATR) are not visible in its text; 9 / 20 / 14 / RSI 50 / ATR 14 are from its own description",
        "Not stated: whether 'at the money' is set from the future or the spot (here the strike nearest 0.5 delta) and what is bought on an expiry day (here the nearest expiry, on its day too)",
        "A summary of the page says the session after a futures expiry is skipped: not confirmed in its text, not applied",
        "Its published figures are before statutory charges (brokerage and slippage only); here every charge is counted",
    ]
    published = {"period": "1 Oct 2025 - 30 Sep 2026", "trades": 93, "win_rate": 40, "profit_factor": 1.04, "pnl": 4830, "max_drawdown": -47141,
                 "basis": "1 lot, before costs (a summary of the page gives -598 after Rs 20 an order and slippage: not confirmed)"}
    BREAK, SL_ATR, TGT_ATR = 0.001, 0.25, 0.5

    def levels(self, c: Ctx) -> Optional[dict]:
        d = c.d1
        if d.n < 25 or c.day_open is None:
            return None
        cl = d.close
        e9, e20, r14, a14 = ema(cl, 9)[-1], ema(cl, 20)[-1], rsi_of(cl, 14)[-1], atr(d, 14)[-1]
        if not all(math.isfinite(x) for x in (e9, e20, r14, a14)):
            return None
        y = {"high": float(d.high[-1]), "low": float(d.low[-1]), "close": float(cl[-1]), "ema9": float(e9), "ema20": float(e20), "rsi": float(r14), "atr": float(a14)}
        y["bull"] = y["close"] > y["ema9"] and c.day_open > y["ema20"] and y["rsi"] >= 50
        y["bear"] = y["close"] < y["ema9"] and c.day_open < y["ema20"] and y["rsi"] <= 50
        return y

    def decide(self, c: Ctx, st: dict) -> Optional[dict]:
        if not window(c, m(9, 16), m(14, 30)) or st.get("done"):
            return None
        y = st.get("y")
        if y is None:
            y = self.levels(c)
            if y is None:
                return None
            st["y"], st["_dirty"] = y, True
        for d, ok, lvl, t in ((1, y["bull"], y["high"] * (1 + self.BREAK), "CE"), (-1, y["bear"], y["low"] * (1 - self.BREAK), "PE")):
            if ok and (c.ltp - lvl) * d > 0:
                e = c.ltp
                st["done"] = True
                return {"why": f"{'above yesterday high' if d > 0 else 'below yesterday low'} {lvl:.2f}", "legs": _buy(t), "expiry": "nearest", "dir": d,
                        "under_stop": e - d * self.SL_ATR * y["atr"], "under_target": e + d * self.TGT_ATR * y["atr"],
                        "plan": f"stop {self.SL_ATR} x ATR {y['atr']:.1f}, target {self.TGT_ATR} x ATR on the future; out 15:15"}
        return None


# --- 2. Swing Structure Breakout (Quantsapp) -----------------------------------------------------------------------


class SwingStructure(Strategy):
    sid, name, short = "opt-swing-structure", "Swing Structure Breakout", "Swing Structure"
    kind, category, verified = "buy", "Option buying", "partly"
    source = QUANTSAPP
    source_url = "https://www.quantsapp.com/backtesting/strategies/swing-structure-breakout-call-buy"
    rules = {
        "Data": "NIFTY's near-month future, 5-minute bars",
        "Swings": "a bar is a swing high when its high is above the highs of the 2 bars on each side (a swing low likewise), known once those later bars have closed; two of a kind in a row keep the more extreme",
        "Setup": "the last six swings L1, H1, A, B, C, D (low, high, ...): A above L1, B above H1, C above A (a rising structure); the bar that confirmed D closed at or below D",
        "Entry": "09:45-14:30, the first trade of the future above D buys the call nearest 0.5 delta (nearest weekly; the next one on an expiry day), 1 lot; one trade a day; calls only",
        "Stop": "the future trades below C (the last higher low)",
        "Target": "the future reaches entry + 2 x (entry - C)",
        "Exit": "anything still open at 15:15",
    }
    pending = [
        "SOURCE VERIFICATION PENDING: the fractal's size is not visible in the page's text (2 bars each side, from a summary of the page)",
        "Not clear on the page: its 'Avoid 0dte' setting (here the next expiry on an expiry day, as its legs say) and how many past sessions' swings count (here the last three sessions' 5-minute bars)",
        "Its published figures are before costs; here every charge is counted",
    ]
    published = {"period": "1 Oct 2025 - 30 Sep 2026", "trades": 54, "win_rate": 44, "profit_factor": 0.88, "pnl": -6591, "max_drawdown": -22710,
                 "basis": "1 lot, before costs; 5 of 12 months profitable, typical hold 2 hours"}
    FRACTAL, RR = 2, 2.0

    def setup(self, c: Ctx) -> Optional[dict]:
        f = c.f5
        if f.n < 30:
            return None
        k = max(0, f.n - 225)  # about three sessions of 5-minute bars
        sw = swings(f.high[k:], f.low[k:], f.close[k:], f.open[k:], self.FRACTAL)
        if len(sw) < 6 or sw[-1][1] != "H":
            return None
        L1, H1, A, B, C, D = sw[-6:]
        if not (L1[1] == "L" and A[2] > L1[2] and B[2] > H1[2] and C[2] > A[2]):
            return None
        confirm = D[0] + self.FRACTAL
        if float(f.close[k + confirm]) > D[2]:
            return None
        return {"D": D[2], "C": C[2], "d_at": int(f.t[k + D[0]])}

    def decide(self, c: Ctx, st: dict) -> Optional[dict]:
        if c.new_bar(st, 5) is not None:
            st["setup"], st["_dirty"] = self.setup(c), True
        s = st.get("setup")
        if not s or not window(c, m(9, 45), m(14, 30)) or st.get("done"):
            return None
        if crossed_now(c, s["D"], 1) and c.ltp > s["C"]:
            risk = c.ltp - s["C"]
            st["done"] = True
            return {"why": f"above the swing high D {s['D']:.2f} of a rising structure", "legs": _buy("CE"), "expiry": "next_on_expiry_day", "dir": 1,
                    "under_stop": s["C"], "under_target": c.ltp + self.RR * risk, "plan": f"stop under C {s['C']:.2f}, target 2 x risk on the future; out 15:15"}
        return None


# --- 3. 30-minute Opening Range Breakout with filters (Quantsapp) -------------------------------------------------


class Orb30(Strategy):
    sid, name, short = "opt-orb-30", "30-Minute Opening Range Breakout", "ORB 30-min"
    kind, category, verified = "buy", "Option buying", "partly"
    source = QUANTSAPP
    source_url = "https://www.quantsapp.com/backtesting/strategies/orb-option-buying-30min-filtered"
    rules = {
        "Range": "the near-month future's high and low 09:15-09:45",
        "Entry": "the first 5-minute close more than 5 points above the range buys a call, below it a put, until 13:30; one trade a day",
        "Chase guard": "no trade that day when the signal's close is already more than 0.3% beyond the level",
        "Filters (the day is skipped)": "a Budget / RBI policy day; an opening gap over 1%; a range under 0.25% or over 0.9% of the price; India VIX (previous close) outside 10-24; at-the-money IV rank over 80 over the last 252 daily samples (the strategy waits, blocked, until 252 are recorded)",
        "Contract": "the best modelled reward/risk with |delta| 0.45-0.72 within 6 strikes of the money, the nearest expiry at least 2 days away, 1 lot; reward/risk at least 1",
        "Stop": "the future back to the range's middle, or the premium down 35%",
        "Target": "the future one range width beyond the breakout level",
        "Trail": "once up 1R (35% of the premium), the stop goes to breakeven, then trails 1R behind the best",
        "Exit": "anything still open at 15:15",
    }
    pending = [
        "SOURCE VERIFICATION PENDING: the filters' numbers (gap 1%, range 0.25-0.9%, VIX 10-24, IV rank 80 over 252 samples), the chase guard's 0.3%, the least reward/risk of 1 and the trail's trigger are from a summary of the page, not its visible text",
        "Not on the page: its IV-over-VIX and 2-hour theta limits (not applied), its full event-day list (here the server's Budget and RBI policy days; election results are not in it)",
        "WAITING_FOR_IV_HISTORY: the server has recorded the at-the-money IV only since 22 Dec 2026; the rank filter needs 252 daily samples (about a year), so this strategy is blocked (no trades) until they exist. Its rules are not changed and the filter is never skipped",
        "Its published figures are before costs; here every charge is counted",
    ]
    published = {"period": "1 Oct 2025 - 30 Sep 2026", "trades": 146, "win_rate": 38, "profit_factor": 0.69, "pnl": -70512, "max_drawdown": -85090,
                 "basis": "1 lot, before costs; 1 of 12 months profitable (a summary of the page gives -81,760 after costs: not confirmed)"}
    BUFFER, CHASE, GAP, RANGE, VIX, IVR, IVR_N, SL, MIN_RR = 5.0, 0.003, 0.01, (0.0025, 0.009), (10.0, 24.0), 0.80, 252, 0.35, 1.0

    def day_filter(self, c: Ctx, rng: dict) -> Optional[str]:
        if getattr(c, "event_today", None):
            return f"an event day ({c.event_today})"
        d = c.d1
        if d.n and c.day_open is not None:
            gap = abs(c.day_open / float(d.close[-1]) - 1)
            if gap > self.GAP:
                return f"an opening gap of {gap:.2%}"
        w = (rng["high"] - rng["low"]) / rng["mid"]
        if not (self.RANGE[0] <= w <= self.RANGE[1]):
            return f"the opening range is {w:.2%} of the price"
        if c.vix_prev is not None and not (self.VIX[0] <= c.vix_prev <= self.VIX[1]):
            return f"India VIX closed at {c.vix_prev:.2f} yesterday"
        return None

    blocked_label = "Waiting for IV history"

    def blocked(self, inputs: dict) -> Optional[str]:
        n = int((inputs or {}).get("iv_days") or 0)
        if n < self.IVR_N:
            return (f"WAITING_FOR_IV_HISTORY: its IV-rank filter needs {self.IVR_N} days of at-the-money IV and {n} are recorded; "
                    "it does not trade until they are (its rule is never skipped)")
        return None

    def iv_rank(self, c: Ctx, atm_iv: Optional[float]) -> Optional[float]:
        """The at-the-money IV's rank over the last IVR_N recorded days (None until that many exist)."""
        hist = [x for x in (c.iv_hist or []) if x]
        if len(hist) < self.IVR_N or not atm_iv:
            return None
        h = hist[-self.IVR_N:]
        lo, hi = min(h), max(h)
        return (atm_iv - lo) / (hi - lo) if hi > lo else 0.0

    def decide(self, c: Ctx, st: dict) -> Optional[dict]:
        if c.minute < m(9, 45) or st.get("done"):
            return None
        if "range" not in st:
            orb = [r for r in c.today if m(9, 15) <= (ist(r[0]).hour * 60 + ist(r[0]).minute) < m(9, 45)]
            if len(orb) < 25:
                return None
            hi, lo = max(r[2] for r in orb), min(r[3] for r in orb)
            st["range"] = {"high": hi, "low": lo, "mid": (hi + lo) / 2, "width": hi - lo}
            st["_dirty"] = True
            why = self.day_filter(c, st["range"])
            if why:
                st["done"], st["skipped"] = True, f"day skipped: {why}"
                return None
        if c.minute > m(13, 30):
            return None
        i = c.new_bar(st, 5)
        if i is None:
            return None
        f, r = c.f5, st["range"]
        close = float(f.close[i])
        for d, lvl, t in ((1, r["high"] + self.BUFFER, "CE"), (-1, r["low"] - self.BUFFER, "PE")):
            if (close - lvl) * d > 0:
                st["done"], st["_dirty"] = True, True
                if abs(close / lvl - 1) > self.CHASE:
                    st["skipped"] = f"chase guard: the close {close:.2f} is {abs(close / lvl - 1):.2%} beyond the level"
                    return None
                brk = r["high"] if d > 0 else r["low"]
                target = brk + d * r["width"]
                return {"why": f"a 5-minute close {close:.2f} {'above' if d > 0 else 'below'} the opening range", "expiry": "min_dte:2", "dir": d,
                        "pick": self.picker(t, d, target, r["mid"]), "under_stop": r["mid"], "under_target": target,
                        "prem_stop_pct": self.SL, "trail_pct": self.SL, "plan": f"stop at the range's middle {r['mid']:.2f} or the premium -35%, target {target:.2f}; trail 1R"}
        return None

    def picker(self, t: str, d: int, target: float, mid: float):
        def pick(chain: dict, c: Ctx) -> Tuple[List[dict], str]:
            rows = chain.get("rows") or []
            atm = (chain.get("summary") or {}).get("atm_strike")
            side = "ce" if t == "CE" else "pe"
            if atm is None or not rows:
                return [], "the option chain is empty"
            rank = self.iv_rank(c, (chain.get("summary") or {}).get("atm_iv"))
            if rank is None:  # never traded without its filter
                return [], "the IV-rank filter cannot be applied (no at-the-money IV in the chain, or fewer than 252 recorded days)"
            if rank > self.IVR:
                return [], f"day skipped: the at-the-money IV rank is {rank:.0%}"
            ks = sorted(r["strike"] for r in rows)
            step = min((b - a for a, b in zip(ks, ks[1:]) if b > a), default=50.0)
            best, best_rr = None, 0.0
            for r in rows:
                o = r.get(side) or {}
                dl, prem = abs(o.get("delta") or 0.0), o.get("ask") or o.get("ltp") or 0.0
                if abs(r["strike"] - atm) > 6 * step or not (0.45 <= dl <= 0.72) or prem <= 0:
                    continue
                rr = dl * abs(target - c.ltp) / max(1e-9, min(prem * self.SL, dl * abs(c.ltp - mid)))
                if rr > best_rr:
                    best, best_rr = r["strike"], rr
            if best is None or best_rr < self.MIN_RR:
                return [], f"no contract with delta 0.45-0.72 reaches reward/risk {self.MIN_RR:g} (best {best_rr:.2f})"
            return [{"type": t, "side": "buy", "strike": {"strike": best}}], ""
        return pick


# --- 4-6. ATM short straddles (Candleback) ---------------------------------------------------------------------------


class Straddle(Strategy):
    kind, category, verified = "sell", "Option selling", "partly"
    source = CANDLEBACK
    source_url = "https://candleback.com/backtesting/9-20-straddle"
    pending = [
        "SOURCE VERIFICATION PENDING: candleback.com refused every connection from here (connection reset), so these rules are the owner's research summary of its page, not read from it",
        "Not confirmed: how 'at the money' is set (here the chain's at-the-money strike, from the spot), the expiry (here the nearest), whether a stop is on a touch or a close (here the offer touching it, looked at every 5 seconds), re-entries (none)",
        "Selling options carries large losses on big moves; the margin here is an approximation of NSE's",
    ]
    entry_min = m(9, 20)
    sl = 0.25

    def __init__(self) -> None:
        h, mi = divmod(self.entry_min, 60)
        self.rules = {
            "Entry": f"at {h:02d}:{mi:02d}: sell the at-the-money call and put of the nearest expiry, 1 lot each",
            "Stop": f"each leg on its own: bought back when its premium is {self.sl:.0%} above where it was sold; the other leg stays",
            "Target": "none: the time exit",
            "Exit": "anything still open at 15:15",
        }

    def decide(self, c: Ctx, st: dict) -> Optional[dict]:
        if c.minute < self.entry_min or st.get("done"):
            return None
        st["done"], st["_dirty"] = True, True
        if c.minute > self.entry_min + 5:
            st["skipped"] = f"the entry time was missed (first look at {c.minute // 60:02d}:{c.minute % 60:02d})"
            return None
        legs = [{"type": "CE", "side": "sell", "strike": {"atm": 0}}, {"type": "PE", "side": "sell", "strike": {"atm": 0}}]
        return {"why": f"{self.entry_min // 60:02d}:{self.entry_min % 60:02d} at-the-money straddle", "legs": legs, "expiry": "nearest",
                "leg_stop_pct": self.sl, "plan": f"each leg's stop {self.sl:.0%} over its premium; out 15:15"}


class Straddle920SL25(Straddle):
    sid, name, short = "opt-straddle-920-sl25", "9:20 AM ATM Short Straddle (25% SL)", "9:20 Straddle 25%"
    entry_min, sl = m(9, 20), 0.25
    published = {"period": "Apr 2019 - Aug 2026", "trades": 1831, "pnl": 274000, "gross": 491000, "charges": 217000, "max_drawdown": -44057,
                 "basis": "the owner's research summary of Candleback's page (not read from it)"}


class Straddle920SL40(Straddle):
    sid, name, short = "opt-straddle-920-sl40", "9:20 AM ATM Short Straddle (40% SL)", "9:20 Straddle 40%"
    entry_min, sl = m(9, 20), 0.40
    published = {"period": "Apr 2019 - Aug 2026", "pnl": 327000, "basis": "the owner's research summary of Candleback's page (not read from it)"}


class Straddle1200SL25(Straddle):
    sid, name, short = "opt-straddle-1200-sl25", "12 PM ATM Short Straddle (25% SL)", "12 PM Straddle"
    entry_min, sl = m(12, 0), 0.25
    published = {"period": "Apr 2019 - Aug 2026", "pnl": 361000, "gross": 575000, "max_drawdown": -24817,
                 "basis": "the owner's research summary of Candleback's page (not read from it)"}


# --- 7-12. Option buying: the EMA + VWAP scalp (Quantsapp); the rest the trial's own rules (Experimental) ---------


class Own(Strategy):
    """An experimental buying rule: 5-minute signals on the future, a stop on the future, a target 2 x the risk, out
    after 30 minutes at most (the owner's holding limit) or at 15:15."""

    kind, category, verified, source = "buy", "Option buying", "experimental", OWN
    pending = [EXPERIMENTAL_NOTE]
    max_trades = 2
    RR, HOLD = 2.0, 30
    start, last = m(9, 30), m(14, 30)

    def signal(self, c: Ctx, i: int, st: dict) -> Optional[Tuple[int, float, str]]:
        """(+1 call / -1 put, the stop on the future, why) at the finished 5-minute bar i, or None."""
        return None

    def decide(self, c: Ctx, st: dict) -> Optional[dict]:
        i = c.new_bar(st, 5)
        if i is None or not window(c, self.start, self.last) or c.f5.n < 60:
            return None
        sig = self.signal(c, i, st)
        st["_dirty"] = True
        if not sig:
            return None
        d, stop, why = sig
        risk = (c.ltp - stop) * d
        if risk <= 0:
            return None
        return {"why": why, "legs": _buy("CE" if d > 0 else "PE"), "expiry": "next_on_expiry_day", "dir": d, "under_stop": stop,
                "under_target": c.ltp + d * self.RR * risk, "max_hold_min": self.HOLD,
                "plan": f"stop {stop:.2f} on the future, target {self.RR:g} x risk, out after {self.HOLD} minutes or at 15:15"}


class EmaVwapScalp(Strategy):
    """Quantsapp's 'VWAP + EMA 9/21 Crossover Scalp', its default (crossover) mode: the owner's list calls it EMA + VWAP
    Pullback; the page's pullback mode has no published result, so its default mode is the one traded."""

    sid, name, short = "opt-ema-vwap", "VWAP + EMA 9/21 Crossover Scalp", "EMA + VWAP"
    kind, category, verified = "buy", "Option buying", "partly"
    source = QUANTSAPP
    source_url = "https://www.quantsapp.com/backtesting/strategies/vwap-ema-crossover-and-vwap-pullback-scalp"
    max_trades = 3
    START, LAST, SIGNAL_AGE = m(9, 20), m(14, 45), 60.0
    rules = {
        "Data": "NIFTY's near-month future: 1-minute candles, the EMA 9 and EMA 21 (carried over from earlier sessions) and the session VWAP",
        "Buy CE": "the EMA 9 crosses above the EMA 21 and the candle closes above both EMAs and above VWAP",
        "Buy PE": "the mirror: the EMA 9 crosses below the EMA 21 and the candle closes below both EMAs and below VWAP",
        "Entries": "on a 1-minute close 09:20-14:45, at the signal candle's close (here the first look after it, within a minute); one trade at a time, up to 3 a day",
        "Contract": "the at-the-money option, about 0.5 delta, nearest weekly expiry, 1 lot",
        "Stop": "the future trades beyond the signal candle's low (its high for a put)",
        "Exit": "the first 1-minute close back across VWAP, or anything still open at 15:15",
    }
    pending = [
        "SOURCE VERIFICATION PENDING: the page's setting boxes show no values; EMA 9 / 21, 3 trades a day and 15:15 are from its title and text; that the VWAP exit (not the reward/risk exit) is the default is from a summary of the page",
        "Not stated: what 'nearest weekly' is on an expiry day (here the nearest, the one expiring that day), and whether 'at the money' is set from the future or the spot (here the strike nearest 0.5 delta)",
        "The owner's list names it EMA + VWAP Pullback: the page's pullback mode (5-minute candles; its EMA's length seen only in a summary) has no published result and is not traded here",
        "Its published figures are before costs (a summary of the page gives -74,205 after Rs 20 an order and slippage: not confirmed); here every charge is counted",
    ]
    published = {"period": "1 Oct 2025 - 30 Sep 2026", "trades": 687, "win_rate": 16, "profit_factor": 0.83, "pnl": -37536, "max_drawdown": -49854,
                 "basis": "1 lot, default settings, before costs; typical hold 3 minutes, 5 of 12 months profitable"}

    def decide(self, c: Ctx, st: dict) -> Optional[dict]:
        i = c.new_bar(st, 1)
        if i is None:
            return None
        f = c.f1
        t = float(f.t[i])
        close_min = minute_of(t) + 1  # the candle closes at the end of its minute
        if not (self.START <= close_min <= self.LAST) or c.now - (t + 60) > self.SIGNAL_AGE or i < 1:
            return None
        e9, e21, vw = _ema(f, 9), _ema(f, 21), _vwap(f)
        if not all(np.isfinite([e9[i], e21[i], e9[i - 1], e21[i - 1], vw[i]])):
            return None
        cl = float(f.close[i])
        for d, t_ in ((1, "CE"), (-1, "PE")):
            crossed = (e9[i - 1] - e21[i - 1]) * d <= 0 < (e9[i] - e21[i]) * d
            beyond = (cl - e9[i]) * d > 0 and (cl - e21[i]) * d > 0 and (cl - vw[i]) * d > 0
            if crossed and beyond:
                stop = float(f.low[i]) - TICK if d > 0 else float(f.high[i]) + TICK
                if (c.ltp - stop) * d <= 0:
                    return None  # already through the stop
                return {"why": f"EMA 9 crossed {'above' if d > 0 else 'below'} EMA 21, the 1-minute close {cl:.2f} {'above' if d > 0 else 'below'} both and VWAP {vw[i]:.2f}",
                        "legs": _buy(t_), "expiry": "nearest", "dir": d, "under_stop": stop, "meta": {"sig_t": int(t)},
                        "plan": f"stop {stop:.2f} on the future (the signal candle's {'low' if d > 0 else 'high'}), out at the first 1-minute close back across VWAP or 15:15"}
        return None

    def manage(self, c: Ctx, pos: dict) -> Optional[str]:
        f = c.f1
        after = (pos.get("meta") or {}).get("sig_t")
        if not f.n or after is None:
            return None
        vw = _vwap(f)
        d = pos.get("dir", 1)
        for j in np.where(f.t > after)[0]:
            if np.isfinite(vw[j]) and (float(f.close[j]) - float(vw[j])) * d < 0:
                return f"a 1-minute close {float(f.close[j]):.2f} back across VWAP {float(vw[j]):.2f}"
        return None


class SupertrendEma(Own):
    sid, name, short = "opt-supertrend-ema", "Supertrend + EMA", "Supertrend + EMA"
    rules = {
        "Entry": "the 5-minute Supertrend (10, 3) turns up with the close above the EMA 20: a call; turns down under the EMA 20: a put",
        "Stop": "the Supertrend line at the signal",
        "Target / exit": "2 x the risk on the future; out after 30 minutes or at 15:15; 09:30-14:30, two trades a day at most",
    }

    def signal(self, c, i, st):
        f = c.f5
        line = f.get("supertrend", {"period": 10, "multiplier": 3.0}, out="value")
        dr = f.get("supertrend", {"period": 10, "multiplier": 3.0}, out="direction")
        e20 = _ema(f, 20)
        if not all(np.isfinite([dr[i], dr[i - 1], line[i], e20[i]])):
            return None
        if dr[i] > 0 >= dr[i - 1] and f.close[i] > e20[i]:
            return 1, float(line[i]), "the 5-minute Supertrend turned up over the EMA 20"
        if dr[i] < 0 <= dr[i - 1] and f.close[i] < e20[i]:
            return -1, float(line[i]), "the 5-minute Supertrend turned down under the EMA 20"
        return None


def _levels(c: Ctx) -> Dict[str, float]:
    """Yesterday's high / low and today's 09:15-09:45 range (on the future)."""
    out = {}
    prev = prev_session(c)
    if prev:
        out["yesterday's high"], out["yesterday's low"] = max(r[2] for r in prev), min(r[3] for r in prev)
    orb = [r for r in c.today if (ist(r[0]).hour * 60 + ist(r[0]).minute) < m(9, 45)]
    if len(orb) >= 25:
        out["the opening range's high"], out["the opening range's low"] = max(r[2] for r in orb), min(r[3] for r in orb)
    return out


class SweepChoch(Own):
    sid, name, short = "opt-sweep-choch", "Liquidity Sweep + CHoCH", "Sweep + CHoCH"
    start = m(9, 45)
    rules = {
        "Sweep": "a 5-minute bar trades under yesterday's low or the 09:15-09:45 range's low and closes back above it (the mirror at the highs for a put)",
        "CHoCH": "within 6 bars of the sweep, a 5-minute close above the last swing high (2 bars each side) before it: a call (below the last swing low: a put)",
        "Stop": "the sweep's extreme",
        "Target / exit": "2 x the risk on the future; out after 30 minutes or at 15:15; 09:45-14:30, two trades a day at most",
    }

    def signal(self, c, i, st):
        f = c.f5
        lv = _levels(c)
        for name, lvl in lv.items():
            low_side = name.endswith("low")
            if low_side and f.low[i] < lvl < f.close[i]:
                st["sweep"] = {"d": 1, "at": i, "t": int(f.t[i]), "x": float(f.low[i]), "level": name}
            if not low_side and f.high[i] > lvl > f.close[i]:
                st["sweep"] = {"d": -1, "at": i, "t": int(f.t[i]), "x": float(f.high[i]), "level": name}
        sw = st.get("sweep")
        if not sw:
            return None
        j = int(np.searchsorted(f.t, sw["t"]))
        if j >= f.n or int(f.t[j]) != sw["t"] or i - j > 6:
            st.pop("sweep", None)
            return None
        piv = swings(f.high, f.low, f.close, f.open, 2, upto=j)
        last = next((p for p in reversed(piv) if p[1] == ("H" if sw["d"] > 0 else "L")), None)
        if last is None or i == j:
            return None
        if (f.close[i] - last[2]) * sw["d"] > 0:
            st.pop("sweep", None)
            return sw["d"], sw["x"] - sw["d"] * 0.05, f"{sw['level']} swept, then a change of character beyond {last[2]:.2f}"
        return None


class SmcFvg(Own):
    sid, name, short = "opt-smc-fvg", "SMC + FVG Retest", "SMC + FVG"
    rules = {
        "Structure": "the 5-minute close above its EMA 50 (a call; below it: a put)",
        "Gap": "a fair value gap: a bar whose low is above the high two bars before it, the middle bar's body at least 1.5 x the last 20 bars' average body (the mirror for a put)",
        "Retest": "within 12 bars, a bar trades back into the gap and closes above its bottom (below its top for a put)",
        "Stop": "just beyond the gap's far side",
        "Target / exit": "2 x the risk on the future; out after 30 minutes or at 15:15; 09:30-14:30, two trades a day at most",
    }

    def signal(self, c, i, st):
        f = c.f5
        e50 = _ema(f, 50)
        body = np.abs(f.close - f.open)
        avg = float(np.mean(body[max(0, i - 20):i])) if i > 5 else 0.0
        if i >= 2 and avg > 0 and body[i - 1] >= 1.5 * avg:
            if f.low[i] > f.high[i - 2] and f.close[i] > e50[i]:
                st["gap"] = {"d": 1, "t": int(f.t[i]), "top": float(f.low[i]), "bottom": float(f.high[i - 2])}
                return None
            if f.high[i] < f.low[i - 2] and f.close[i] < e50[i]:
                st["gap"] = {"d": -1, "t": int(f.t[i]), "top": float(f.low[i - 2]), "bottom": float(f.high[i])}
                return None
        g = st.get("gap")
        if not g:
            return None
        j = int(np.searchsorted(f.t, g["t"]))
        if i - j > 12 or j >= f.n:
            st.pop("gap", None)
            return None
        if g["d"] > 0 and f.low[i] <= g["top"] and f.close[i] > g["bottom"] and f.close[i] > e50[i]:
            st.pop("gap", None)
            return 1, g["bottom"] - 0.05, f"a retest of the bullish gap {g['bottom']:.2f}-{g['top']:.2f}"
        if g["d"] < 0 and f.high[i] >= g["bottom"] and f.close[i] < g["top"] and f.close[i] < e50[i]:
            st.pop("gap", None)
            return -1, g["top"] + 0.05, f"a retest of the bearish gap {g['bottom']:.2f}-{g['top']:.2f}"
        if (g["d"] > 0 and f.close[i] < g["bottom"]) or (g["d"] < 0 and f.close[i] > g["top"]):
            st.pop("gap", None)  # filled through: no longer a gap
        return None


def profile(rows: List[list], step: float = 5.0, share: float = 0.70) -> Optional[dict]:
    """A session's volume profile from its 1-minute bars (each bar's volume spread evenly over its range, `step`-point
    bins): the point of control and the value area holding `share` of the volume."""
    if not rows:
        return None
    lo, hi = min(r[3] for r in rows), max(r[2] for r in rows)
    bins = np.arange(math.floor(lo / step) * step, math.ceil(hi / step) * step + step, step)
    vol = np.zeros(len(bins))
    for r in rows:
        a, b = int((r[3] - bins[0]) // step), int((r[2] - bins[0]) // step)
        if r[5] > 0:
            vol[a:b + 1] += r[5] / (b - a + 1)
    if vol.sum() <= 0:
        return None
    poc = int(vol.argmax())
    lo_i = hi_i = poc
    tot = vol[poc]
    while tot < share * vol.sum():
        up = vol[hi_i + 1] if hi_i + 1 < len(vol) else -1
        dn = vol[lo_i - 1] if lo_i - 1 >= 0 else -1
        if up < 0 and dn < 0:
            break
        if up >= dn:
            hi_i += 1
            tot += up
        else:
            lo_i -= 1
            tot += dn
    return {"poc": float(bins[poc] + step / 2), "vah": float(bins[hi_i] + step), "val": float(bins[lo_i])}


class VolumeProfileBreakout(Own):
    sid, name, short = "opt-volume-profile", "Volume Profile Breakout", "Volume Profile"
    max_trades = 1
    rules = {
        "Profile": "yesterday's volume profile of the future (5-point bins): its point of control and 70% value area (VAH / VAL)",
        "Entry": "today opened inside yesterday's value area; a 5-minute close above VAH buys a call, below VAL a put",
        "Stop": "the breakout bar's other end",
        "Target / exit": "2 x the risk on the future; out after 30 minutes or at 15:15; 09:30-14:30, one trade a day",
    }

    def signal(self, c, i, st):
        if "vp" not in st:
            st["vp"] = profile(prev_session(c)) or {}
        vp = st["vp"]
        if not vp or c.day_open is None or not (vp["val"] <= c.day_open <= vp["vah"]):
            return None
        f = c.f5
        if f.close[i] > vp["vah"] >= f.close[i - 1]:
            return 1, float(f.low[i]) - 0.05, f"a 5-minute close above yesterday's value area high {vp['vah']:.2f}"
        if f.close[i] < vp["val"] <= f.close[i - 1]:
            return -1, float(f.high[i]) + 0.05, f"a 5-minute close below yesterday's value area low {vp['val']:.2f}"
        return None


class VwapRejection(Own):
    sid, name, short = "opt-vwap-rejection", "VWAP Rejection", "VWAP Rejection"
    rules = {
        "Put": "5-minute EMA 9 under EMA 21, a bar trades up to the session VWAP and closes under it, lower than it opened",
        "Call": "the mirror: EMA 9 over EMA 21, a bar trades down to VWAP and closes over it, higher than it opened",
        "Stop": "the rejection bar's extreme",
        "Target / exit": "2 x the risk on the future; out after 30 minutes or at 15:15; 09:30-14:30, two trades a day at most",
    }

    def signal(self, c, i, st):
        f = c.f5
        e9, e21, vw = _ema(f, 9), _ema(f, 21), _vwap(f)
        if not all(np.isfinite([e9[i], e21[i], vw[i]])):
            return None
        if e9[i] < e21[i] and f.high[i] >= vw[i] > f.close[i] and f.close[i] < f.open[i]:
            return -1, float(f.high[i]) + 0.05, f"rejected at VWAP {vw[i]:.2f} in a downtrend"
        if e9[i] > e21[i] and f.low[i] <= vw[i] < f.close[i] and f.close[i] > f.open[i]:
            return 1, float(f.low[i]) - 0.05, f"held at VWAP {vw[i]:.2f} in an uptrend"
        return None


# --- 13-14. Debit spreads, the trial's own rules (Experimental) ----------------------------------------------------


def trend(c: Ctx) -> int:
    """+1 / -1 when the 15-minute close is beyond its EMA 20, the 5-minute EMA 9 beyond the EMA 21 and the future beyond
    VWAP, all the same way; else 0."""
    f15, f5 = c.f15, c.f5
    if f15.n < 25 or f5.n < 30:
        return 0
    e20, e9, e21, vw = _ema(f15, 20)[-1], _ema(f5, 9)[-1], _ema(f5, 21)[-1], _vwap(f5)[-1]
    if not all(np.isfinite([e20, e9, e21, vw])):
        return 0
    if f15.close[-1] > e20 and e9 > e21 and c.ltp > vw:
        return 1
    if f15.close[-1] < e20 and e9 < e21 and c.ltp < vw:
        return -1
    return 0


class Structure(Strategy):
    kind, category, verified, source = "spread", "Defined-risk spread", "experimental", OWN
    pending = [EXPERIMENTAL_NOTE]
    WIDTH = 4  # strikes between the bought and the sold legs (200 points at NIFTY's 50-point strikes)
    start, last = m(10, 0), m(13, 0)


class BullCallSpread(Structure):
    sid, name, short = "opt-bull-call-spread", "Bull Call Spread", "Bull Call Spread"
    rules = {
        "Entry": "10:00-13:00, when the 15-minute close is over its EMA 20, the 5-minute EMA 9 over the EMA 21 and the future over VWAP: buy the at-the-money call, sell the call 4 strikes higher (nearest expiry; the next one on an expiry day), 1 lot each",
        "Target": "half the spread's largest gain", "Stop": "half the debit paid", "Exit": "anything still open at 15:15; one a day",
    }

    def decide(self, c, st):
        if not window(c, self.start, self.last) or st.get("done") or trend(c) <= 0:
            return None
        st["done"] = True
        return {"why": "an uptrend on 15 and 5 minutes over VWAP", "expiry": "next_on_expiry_day",
                "legs": [{"type": "CE", "side": "buy", "strike": {"atm": 0}}, {"type": "CE", "side": "sell", "strike": {"from_leg": [0, self.WIDTH]}}],
                "target": {"of": "max_gain", "pct": 0.5}, "stop": {"of": "debit", "pct": 0.5}, "plan": "target half the largest gain, stop half the debit; out 15:15"}


class BearPutSpread(Structure):
    sid, name, short = "opt-bear-put-spread", "Bear Put Spread", "Bear Put Spread"
    rules = {
        "Entry": "10:00-13:00, when the 15-minute close is under its EMA 20, the 5-minute EMA 9 under the EMA 21 and the future under VWAP: buy the at-the-money put, sell the put 4 strikes lower (nearest expiry; the next one on an expiry day), 1 lot each",
        "Target": "half the spread's largest gain", "Stop": "half the debit paid", "Exit": "anything still open at 15:15; one a day",
    }

    def decide(self, c, st):
        if not window(c, self.start, self.last) or st.get("done") or trend(c) >= 0:
            return None
        st["done"] = True
        return {"why": "a downtrend on 15 and 5 minutes under VWAP", "expiry": "next_on_expiry_day",
                "legs": [{"type": "PE", "side": "buy", "strike": {"atm": 0}}, {"type": "PE", "side": "sell", "strike": {"from_leg": [0, -self.WIDTH]}}],
                "target": {"of": "max_gain", "pct": 0.5}, "stop": {"of": "debit", "pct": 0.5}, "plan": "target half the largest gain, stop half the debit; out 15:15"}


# --- 15-16. Iron condor and iron fly (Quantsapp) -------------------------------------------------------------------


def _mid(o: dict) -> Optional[float]:
    bid, ask, ltp = o.get("bid") or 0.0, o.get("ask") or 0.0, o.get("ltp") or 0.0
    if bid > 0 and ask > 0:
        return (bid + ask) / 2
    return ltp if ltp > 0 else None


def parity(chain: dict) -> Optional[Tuple[float, float, float]]:
    """(the at-the-money strike, the expiry's forward, the at-the-money straddle's price) by put-call parity: the strike
    near the spot where the call and the put cost the closest (mid prices), forward = strike + call - put."""
    rows = chain.get("rows") or []
    if not rows:
        return None
    atm0 = (chain.get("summary") or {}).get("atm_strike")
    step = strike_step(rows)
    best = None
    for r in rows:
        if atm0 is not None and abs(r["strike"] - atm0) > 6 * step:
            continue
        c, p = _mid(r.get("ce") or {}), _mid(r.get("pe") or {})
        if c is None or p is None:
            continue
        if best is None or abs(c - p) < best[0]:
            best = (abs(c - p), float(r["strike"]), c, p)
    if best is None:
        return None
    _, k, c, p = best
    return k, k + c - p, c + p


def _pcr(chain: dict) -> Optional[float]:
    s = chain.get("summary") or {}
    if s.get("pcr_oi"):
        return float(s["pcr_oi"])
    ce = sum(float((r.get("ce") or {}).get("oi") or 0) for r in chain.get("rows") or [])
    pe = sum(float((r.get("pe") or {}).get("oi") or 0) for r in chain.get("rows") or [])
    return pe / ce if ce > 0 else None


class MorningRangeIronCondor(Strategy):
    sid, name, short = "opt-iron-condor", "Expiry Day Morning Range Iron Condor", "Iron Condor"
    kind, category, verified = "spread", "Defined-risk selling", "partly"
    source = QUANTSAPP
    source_url = "https://www.quantsapp.com/backtesting/strategies/expiry-day-morning-range-iron-condor"
    exit_min = m(14, 30)
    ENTRY, BUFFER, WING, PCR, TP = m(9, 45), 50.0, 100.0, (0.7, 1.4), 0.60
    rules = {
        "Days": "only the NIFTY weekly expiry day (from the exchange's expiry list), the options expiring that day; one condor a day, no re-entry",
        "Range": "the near-month future's high and low 09:15-09:45, shifted onto the expiring options' price level by the carry measured at entry",
        "Filters (the day is skipped)": "today's open outside yesterday's high-low range (the future's); the expiry's put/call open-interest ratio outside 0.7-1.4",
        "Entry": "at 09:45: sell the call at the range high rounded to the strike step + 50 points, the put at the range low rounded - 50 points; buy the call 100 points above the short call and the put 100 points below the short put; 1 lot each",
        "Target": "close everything once the condor has lost 60% of its sold value (60% of the net credit kept)",
        "Stop": "none: the wings cap the loss",
        "Exit": "everything still open at 14:30",
    }
    pending = [
        "SOURCE VERIFICATION PENDING: the rounding of the range to a strike is not stated (here the nearest strike, then the 50 points)",
        "The page says 'the index's high and low' in one place and 'the near-month future's own high/low/open, shifted onto the weekly's forward by the carry measured at entry' in its notes: here the notes (carry = the future's last trade - the expiry's put-call-parity forward)",
        "Not stated: whether 60% is of the net credit (wings counted) or the short legs' premium (here the net credit), how the ratio's strikes are chosen (here the whole chain's open interest), what happens when the expiry is moved (here the exchange's list decides)",
        "Its published figures are before costs (+10,037 after Rs 20 an order and slippage, statutory charges extra); here every charge is counted",
    ]
    published = {"period": "1 Oct 2025 - 30 Sep 2026", "trades": 25, "win_rate": 80, "profit_factor": 3.4, "pnl": 14308, "max_drawdown": -2554,
                 "pnl_after_costs": 10037, "basis": "1 lot a leg, default settings, before costs; 15 exits at the target, 10 at 14:30"}

    def decide(self, c: Ctx, st: dict) -> Optional[dict]:
        if c.minute < self.ENTRY or st.get("done"):
            return None
        st["done"], st["_dirty"] = True, True
        if c.minute > self.ENTRY + 5:
            st["skipped"] = f"the entry time was missed (first look at {c.minute // 60:02d}:{c.minute % 60:02d})"
            return None
        rows = [r for r in c.today if minute_of(r[0]) < self.ENTRY]
        if len(rows) < 25:
            st["skipped"] = f"the 09:15-09:45 range has only {len(rows)} of its 30 minutes"
            return None
        hi, lo = max(r[2] for r in rows), min(r[3] for r in rows)
        return {"why": f"expiry-day iron condor on the morning range {lo:.2f}-{hi:.2f} (future)", "expiry": "today", "pick": self.picker(hi, lo),
                "target": {"of": "credit", "pct": self.TP}, "plan": "target 60% of the credit kept, no stop (the wings cap the loss); out 14:30"}

    def picker(self, hi: float, lo: float):
        def pick(chain: dict, c: Ctx) -> Tuple[List[dict], str]:
            d = c.d1
            if not d.n or c.day_open is None:
                return [], "yesterday's range is not known"
            y_hi, y_lo = float(d.high[-1]), float(d.low[-1])
            if not (y_lo <= c.day_open <= y_hi):
                return [], f"day skipped: it opened at {c.day_open:.2f}, outside yesterday's range {y_lo:.2f}-{y_hi:.2f}"
            pcr = _pcr(chain)
            if pcr is None:
                return [], "the expiry's put/call open-interest ratio could not be read"
            if not (self.PCR[0] <= pcr <= self.PCR[1]):
                return [], f"day skipped: the put/call open-interest ratio is {pcr:.2f} (outside {self.PCR[0]}-{self.PCR[1]})"
            par = parity(chain)
            if par is None:
                return [], "the expiry's forward could not be measured (no call and put prices at the money)"
            carry = c.ltp - par[1]
            step = strike_step(chain.get("rows") or [])
            sc = round((hi - carry) / step) * step + self.BUFFER
            sp = round((lo - carry) / step) * step - self.BUFFER
            return [{"type": "CE", "side": "sell", "strike": {"strike": sc}}, {"type": "PE", "side": "sell", "strike": {"strike": sp}},
                    {"type": "CE", "side": "buy", "strike": {"strike": sc + self.WING}}, {"type": "PE", "side": "buy", "strike": {"strike": sp - self.WING}}], ""
        return pick


class StraddleWidthIronFly(Strategy):
    sid, name, short = "opt-iron-fly", "Straddle-Width Iron Fly (Dynamic Wings)", "Iron Fly"
    kind, category, verified = "spread", "Defined-risk selling", "partly"
    source = QUANTSAPP
    source_url = "https://www.quantsapp.com/backtesting/strategies/intraday-iron-condor-straddle-width-wings"
    ENTRY, SL = m(9, 35), 0.30
    rules = {
        "Entry": "09:35 every trading day: sell the at-the-money call and put of the nearest weekly expiry, buy a call one at-the-money straddle price above and a put one straddle price below, each snapped to the nearest listed strike; 1 lot each",
        "Straddle price": "the at-the-money call + put of that expiry at 09:35",
        "Stop": "each short leg on its own: bought back when its premium is 30% above its sale price; the wings and the other short ride on",
        "Target": "none",
        "Exit": "everything still open at 15:15; one iron fly a day, no re-entry",
    }
    pending = [
        "SOURCE VERIFICATION PENDING: not stated whether 'at the money' is set from the future or the spot (a summary of the page says the future, or put-call parity when the expiry has none: here put-call parity), nor mid or last price for the straddle (here mid)",
        "From a summary of the page, not its visible text: a wing that snaps onto or inside its short strike moves one strike further out (applied, or the fly would have no wing)",
        "Not stated: what 'nearest weekly' is on an expiry day (here the one expiring that day; the page reports expiry-day trades), whether a stop acts on a touch or a close (here the offer touching it, looked at every 5 seconds)",
        "Its published figures are before costs (a summary of the page gives -43,012 after Rs 20 an order and slippage: not confirmed); here every charge is counted",
    ]
    published = {"period": "1 Oct 2025 - 30 Sep 2026", "trades": 246, "win_rate": 54, "profit_factor": 1.08, "pnl": 22534, "max_drawdown": -38836,
                 "basis": "1 lot a leg, default settings, before costs; typical hold 5.7 hours, 6 of 12 months profitable"}

    def decide(self, c: Ctx, st: dict) -> Optional[dict]:
        if c.minute < self.ENTRY or st.get("done"):
            return None
        st["done"], st["_dirty"] = True, True
        if c.minute > self.ENTRY + 5:
            st["skipped"] = f"the entry time was missed (first look at {c.minute // 60:02d}:{c.minute % 60:02d})"
            return None
        return {"why": "09:35 straddle-width iron fly", "expiry": "nearest", "pick": self.pick, "leg_stop_pct": self.SL,
                "plan": "each short leg's stop 30% over its premium (the wings stay); no target; out 15:15"}

    def pick(self, chain: dict, c: Ctx) -> Tuple[List[dict], str]:
        par = parity(chain)
        if par is None:
            return [], "no call and put prices at the money"
        atm, _, straddle = par
        ks = sorted(float(r["strike"]) for r in chain.get("rows") or [])
        up = min(ks, key=lambda k: (abs(k - (atm + straddle)), k))
        dn = min(ks, key=lambda k: (abs(k - (atm - straddle)), -k))
        if up <= atm:
            up = next((k for k in ks if k > atm), None)
        if dn >= atm:
            dn = next((k for k in reversed(ks) if k < atm), None)
        if up is None or dn is None:
            return [], "the chain has no strike for a wing"
        return [{"type": "CE", "side": "sell", "strike": {"strike": atm}}, {"type": "PE", "side": "sell", "strike": {"strike": atm}},
                {"type": "CE", "side": "buy", "strike": {"strike": up}}, {"type": "PE", "side": "buy", "strike": {"strike": dn}}], ""


ORDER = [PdhPdl, SwingStructure, Orb30, Straddle920SL25, Straddle920SL40, Straddle1200SL25, EmaVwapScalp, SupertrendEma, SweepChoch,
         SmcFvg, VolumeProfileBreakout, VwapRejection, BullCallSpread, BearPutSpread, MorningRangeIronCondor, StraddleWidthIronFly]
ALL: Dict[str, Strategy] = {cls.sid: cls() for cls in ORDER}
IDS = list(ALL)
