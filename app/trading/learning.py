"""
Learning from every trade. After a trade closes:

1. Review: what went right (a win) or wrong (a loss), from what was true when it was taken (the indicator snapshot,
   the market regime, the models' views, the spread) and how it went (how far it ran for and against, how fast the stop
   came, what the charges took). Plain sentences, each backed by the trade's own numbers.
2. Setups: every trade is filed under its conditions (strategy, regime, volume, distance from VWAP, RSI zone, trend,
   time of day, the models' agreement...). Each condition's average result (in R, after charges) is shrunk toward the
   overall average until it has enough trades, so one lucky trade teaches nothing. Before a new trade the agent looks up
   its conditions: setups that have reliably lost are skipped, weaker ones get a smaller size (never a bigger one).
3. Models: each model's call at entry is scored against what happened. The agent trusts each model, per bar size, by
   its record on these trades (a Beta posterior of its hit rate); a model reliably worse than a coin toss is ignored.
   The forecasting models (Kronos, Chronos-2) are not retrained on a handful of trades, which would only fit noise:
   what changes is how much the agent listens to them. LightGBM and XGBoost also learn a model of the trade outcomes
   on the ML server (meta.py), used only once it beats the base rate out of sample.
4. Proposals: from each trade's path, what another stop or target would have done. A change is proposed with its
   evidence and is applied only after it passes a backtest and you accept it. A strategy that keeps losing live is
   paused by itself (a protective change).

Backtest, replay and shadow trades (signals not taken, followed to their outcome) teach too, with less weight than live
paper trades (0.3, 0.7 and 0.5 against 1.0).
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

from .backtest import bucket, hindsight

WEIGHT = {"live": 1.0, "replay": 0.7, "shadow": 0.5, "backtest": 0.3}  # shadow = a signal not taken, followed to its outcome
PRIOR = 10.0  # trades' worth of pull toward the overall average
MIN_EVIDENCE = 15  # weighted trades before a condition may block a trade
MIN_DAYS = 3  # ... seen on at least this many trading days (trades of one day move together: one day is one bad market)
MAX_SHARE = 0.6  # a condition in most trades is the record itself, not something to avoid
WORSE_BY = 0.15  # R a trade worse than the trades without it
FACTOR_LABELS = {
    "strategy": "Strategy", "strategy_regime": "Strategy in this market", "alignment": "With or against the market", "time": "Time of day",
    "volume": "Volume", "vwap": "Distance from VWAP", "rsi": "RSI zone", "adx": "Trend strength (ADX)", "trend50": "Side of the 50 EMA",
    "supertrend": "Supertrend", "models": "The models", "chop": "Choppiness", "side": "Direction", "symbol": "Stock", "sector": "Sector",
    "day_move": "Day's move so far", "structure": "Market structure", "ribbon": "EMA ribbon",
}


# --- conditions of a trade ------------------------------------------------------------------------------------------------


def _v(s: dict, k: str) -> Optional[float]:
    x = (s or {}).get(k)
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def factors(t: dict) -> Dict[str, str]:
    """A trade's conditions as named buckets. `t` has strategy, side, regime, snapshot, models (optional), symbol, sector."""
    s, side = t.get("snapshot") or {}, t.get("side", "long")
    sg = 1 if side == "long" else -1
    out: Dict[str, str] = {"strategy": str(t.get("strategy") or "?"), "side": side}
    reg = t.get("regime") or "uncertain"
    out["strategy_regime"] = f"{out['strategy']} · {reg}"
    out["alignment"] = (
        "with the market" if (side == "long" and reg == "bullish") or (side == "short" and reg == "bearish")
        else "against the market" if (side == "long" and reg == "bearish") or (side == "short" and reg == "bullish")
        else f"{reg} market"
    )
    em = t.get("entry_minute")
    if em is None and _v(s, "minutes_since_open") is not None:
        em = 555 + _v(s, "minutes_since_open")
    if em is not None:
        out["time"] = bucket(int(em))
    rv = _v(s, "rvol_tod") if _v(s, "rvol_tod") is not None else _v(s, "rvol")
    if rv is not None:
        out["volume"] = "below normal (<1×)" if rv < 1 else "normal (1–1.5×)" if rv < 1.5 else "high (1.5–3×)" if rv < 3 else "spike (>3×)"
    vd = _v(s, "vwap_dist_atr")
    if vd is not None:
        d = sg * vd
        out["vwap"] = "wrong side of VWAP" if d < 0 else "near VWAP (<1 ATR)" if d < 1 else "stretched (1–2 ATR)" if d < 2 else "very stretched (>2 ATR)"
    r = _v(s, "rsi")
    if r is not None:
        x = r if side == "long" else 100 - r
        out["rsi"] = "against (RSI weak)" if x < 40 else "neutral (40–60)" if x < 60 else "strong (60–70)" if x < 70 else "overextended (>70)"
    a = _v(s, "adx")
    if a is not None:
        out["adx"] = "no trend (<20)" if a < 20 else "trend (20–30)" if a < 30 else "strong trend (>30)"
    e50 = _v(s, "ema50_dist_atr")
    if e50 is not None:
        out["trend50"] = "with the 50 EMA" if sg * e50 > 0 else "against the 50 EMA"
    st = _v(s, "supertrend_dir")
    if st is not None:
        out["supertrend"] = "with Supertrend" if st * sg > 0 else "against Supertrend"
    ms = _v(s, "structure_trend")
    if ms is not None:
        out["structure"] = "with the structure (higher highs / lower lows)" if ms * sg > 0 else "against the structure" if ms * sg < 0 else "no clear structure"
    rb = _v(s, "ribbon_aligned")
    if rb is not None:
        out["ribbon"] = "ribbon aligned with it" if rb * sg > 0 else "ribbon aligned against it" if rb * sg < 0 else "ribbon tangled"
    ch = _v(s, "chop")
    if ch is not None:
        out["chop"] = "trending (<38)" if ch < 38.2 else "choppy (>62)" if ch > 61.8 else "mixed"
    mv = t.get("models") or {}
    p = mv.get("prob_up")
    if p is not None:
        pa = p if side == "long" else 1 - p
        out["models"] = "agreed (≥55%)" if pa >= 0.55 else "disagreed (≤45%)" if pa <= 0.45 else "undecided"
    else:
        out["models"] = "not asked"
    dc = _v(s, "day_change_pct")
    if dc is not None:
        d = sg * dc
        out["day_move"] = "against the day's move" if d < -0.5 else "flat day" if d < 0.5 else "with the day's move" if d < 3 else "chasing a big day (>3%)"
    if t.get("symbol"):
        out["symbol"] = str(t["symbol"])
    if t.get("sector"):
        out["sector"] = str(t["sector"])
    return out


# --- statistics ---------------------------------------------------------------------------------------------------------


# Conditions that may block a trade when reliably worse (symbol and sector are too thin; models only when asked).
AVOIDABLE = ("strategy", "strategy_regime", "alignment", "volume", "vwap", "rsi", "day_move", "time", "chop", "trend50", "structure", "ribbon", "adx", "supertrend", "models")

INSTRUMENT_TEXT = {"equity": "stock", "future": "index futures", "option": "index options"}


class Agg:
    __slots__ = ("w", "wins", "sr", "sr2", "n")

    def __init__(self) -> None:
        self.w = self.wins = self.sr = self.sr2 = 0.0
        self.n = 0

    def add(self, r: float, w: float) -> None:
        self.w += w
        self.wins += w * (r > 0)
        self.sr += w * r
        self.sr2 += w * r * r
        self.n += 1

    @property
    def mean(self) -> float:
        return self.sr / self.w if self.w else 0.0

    @property
    def sd(self) -> float:
        if self.w < 2:
            return 1.0
        return math.sqrt(max(self.sr2 / self.w - self.mean ** 2, 1e-6))

    def shrunk(self, prior: float) -> float:
        return (self.sr + PRIOR * prior) / (self.w + PRIOR)

    def upper(self) -> float:
        """One-sided 95% upper bound of the mean R."""
        return self.mean + 1.645 * self.sd / math.sqrt(max(self.w, 1))

    def lower(self) -> float:
        return self.mean - 1.645 * self.sd / math.sqrt(max(self.w, 1))

    def out(self, prior: float) -> dict:
        return {"trades": self.n, "weight": round(self.w, 1), "win_rate": round(self.wins / self.w, 3) if self.w else None,
                "avg_r": round(self.mean, 3), "learned_r": round(self.shrunk(prior), 3)}


class Learner:
    """Built from closed trades (live, replay) and backtest samples; rebuilt after each close (fast for thousands)."""

    def __init__(self, samples: Iterable[dict]) -> None:
        self.total = Agg()
        self.by: Dict[Tuple[str, str], Agg] = defaultdict(Agg)
        self.models: Dict[Tuple[str, str], List[float]] = defaultdict(lambda: [1.0, 1.0])  # (model, timeframe) -> Beta(a, b)
        self.sources: Dict[str, int] = defaultdict(int)
        # Results and model calls split by market regime, instrument and source: where each works, where it does not.
        self.dims: Dict[Tuple[str, str], Agg] = defaultdict(Agg)
        self.days: Dict[Tuple[str, str], set] = defaultdict(set)
        self.all_days: set = set()
        self.model_dims: Dict[Tuple[str, str, str], List[float]] = defaultdict(lambda: [1.0, 1.0])
        self.n = 0
        for t in samples:
            self.add(t)

    def add(self, t: dict) -> None:
        """One more closed trade (a walk through the past adds each day's trades after deciding on them: versus.py)."""
        r = t.get("r")
        if r is not None:
            w = WEIGHT.get(t.get("source", "live"), 1.0)
            self.total.add(r, w)
            self.sources[t.get("source", "live")] += 1
            day = t.get("day")
            if day:
                self.all_days.add(day)
            for k, v in factors(t).items():
                self.by[(k, v)].add(r, w)
                if day:
                    self.days[(k, v)].add(day)
            dims = {"regime": t.get("regime") or "unknown", "instrument": INSTRUMENT_TEXT.get(t.get("instrument") or "", "stock"), "source": t.get("source", "live")}
            for d, v in dims.items():
                self.dims[(d, v)].add(r, w)
            for name, call in ((t.get("models") or {}).get("calls") or {}).items():
                moved = t.get("moved")  # +1 the price went the model's way...: +1 up, -1 down over the holding time
                if call is None or moved is None or moved == 0:
                    continue
                said_up = call >= 0.5
                hit = (moved > 0) == said_up
                ab = self.models[(name, t.get("timeframe") or "?")]
                ab[0 if hit else 1] += w
                for d in ("regime", "instrument"):
                    self.model_dims[(name, d, dims[d])][0 if hit else 1] += w
            self.n += 1

    def reliable(self, k: str, v: str, a: "Agg") -> Optional[str]:
        """'losing' / 'winning' when a condition reliably does worse / better than the trades without it: enough trades,
        on enough different days, not in most trades, and a 90% bound past zero. A record that loses everywhere has
        no condition to avoid: that is for the strategy's pause and the daily loss limit."""
        if a.w < MIN_EVIDENCE or len(self.days.get((k, v), ())) < MIN_DAYS or a.w > MAX_SHARE * self.total.w:
            return None
        rest_w = self.total.w - a.w
        rest = (self.total.sr - a.sr) / rest_w if rest_w > 0 else 0.0
        g = self.prior
        if a.upper() < -0.05 and a.shrunk(g) < rest - WORSE_BY:
            return "losing"
        if a.lower() > 0.05 and a.shrunk(g) > rest + WORSE_BY:
            return "winning"
        return None

    @property
    def prior(self) -> float:
        return self.total.mean if self.total.w else 0.0

    def estimate(self, t: dict) -> dict:
        """What the record says about a candidate trade with these conditions."""
        fs = factors(t)
        g = self.prior
        evidence, effect = [], 0.0
        avoid = []
        for k, v in fs.items():
            a = self.by.get((k, v))
            if a is None or a.n == 0:
                continue
            e = a.shrunk(g) - g
            row = {"factor": k, "label": FACTOR_LABELS.get(k, k), "value": v, **a.out(g), "effect_r": round(e, 3)}
            evidence.append(row)
            if k not in ("symbol", "sector"):
                effect += e
            if k in AVOIDABLE and v != "not asked" and self.reliable(k, v, a) == "losing":
                avoid.append(row)
        est = g + 0.5 * effect
        evidence.sort(key=lambda x: -abs(x["effect_r"]))
        if avoid:
            worst = min(avoid, key=lambda x: x["avg_r"])
            verdict = "avoid"
            why = (f"learned: trades with {worst['label'].lower()} = {worst['value']} averaged {worst['avg_r']:+.2f}R over {worst['trades']} trades "
                   f"(win rate {worst['win_rate']:.0%}), reliably worse than the others")
            size = 0.0
        elif self.total.w < MIN_EVIDENCE:
            verdict, why, size = "learning", f"too few closed trades to judge yet ({self.total.n})", 1.0
        elif est < -0.15:
            verdict, why, size = "weak", f"similar setups averaged {est:+.2f}R: half size", 0.5
        elif est < 0:
            verdict, why, size = "weak", f"similar setups averaged {est:+.2f}R: three-quarter size", 0.75
        else:
            verdict, why, size = "ok", f"similar setups averaged {est:+.2f}R", 1.0
        return {"verdict": verdict, "estimate_r": round(est, 3), "size_factor": size, "why": why, "evidence": evidence[:8], "factors": fs}

    def trust(self, name: str, timeframe: str) -> dict:
        a, b = self.models.get((name, timeframe), [1.0, 1.0])
        mean = a / (a + b)
        sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        hits, misses = a - 1, b - 1
        muted = hits + misses >= 20 and mean + 1.645 * sd < 0.5
        return {"model": name, "timeframe": timeframe, "hits": round(hits, 1), "misses": round(misses, 1), "hit_rate": round(mean, 3),
                "weight": 0.0 if muted else round(max(0.1, min(2.0, 1 + (mean - 0.5) * 4)) if hits + misses >= 10 else 1.0, 2), "muted": muted}

    def trust_in(self, name: str, dim: str, value: str) -> dict:
        """How right a model has been in one market regime (or instrument kind): intelligent model selection uses this,
        so a model that is reliably wrong in this regime is left out of the vote there, whatever its overall record."""
        a, b = self.model_dims.get((name, dim, value), [1.0, 1.0])
        mean = a / (a + b)
        sd = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
        n = a + b - 2
        muted = n >= 15 and mean + 1.645 * sd < 0.5
        weight = 0.0 if muted else (round(max(0.25, min(2.0, 1 + (mean - 0.5) * 4)), 2) if n >= 10 else 1.0)
        return {"model": name, dim: value, "hits": round(a - 1, 1), "misses": round(b - 1, 1), "hit_rate": round(mean, 3), "weight": weight, "muted": muted}

    def model_table(self) -> List[dict]:
        return sorted((self.trust(m, tf) for (m, tf) in self.models), key=lambda x: (x["timeframe"], -x["hit_rate"]))

    def factor_table(self, min_trades: int = 3) -> List[dict]:
        g = self.prior
        rows = []
        for (k, v), a in self.by.items():
            if a.n < min_trades or k in ("symbol",):
                continue
            rows.append({"factor": k, "label": FACTOR_LABELS.get(k, k), "value": v, **a.out(g), "effect_r": round(a.shrunk(g) - g, 3),
                         "reliable": self.reliable(k, v, a), "days": len(self.days.get((k, v), ()))})
        rows.sort(key=lambda x: (x["factor"], -x["learned_r"]))
        return rows

    def breakdown(self) -> Dict[str, List[dict]]:
        """Trades by regime, instrument and source, and each model's hit rate by regime and instrument."""
        g = self.prior
        out: Dict[str, List[dict]] = {"regime": [], "instrument": [], "source": [], "models": []}
        for (d, v), a in self.dims.items():
            out[d].append({"value": v, **a.out(g)})
        for k in ("regime", "instrument", "source"):
            out[k].sort(key=lambda x: -x["trades"])
        for (name, d, v), (a, b) in self.model_dims.items():
            hits, misses = a - 1, b - 1
            if hits + misses < 1:
                continue
            out["models"].append({"model": name, "by": d, "value": v, "hits": round(hits, 1), "misses": round(misses, 1), "hit_rate": round(a / (a + b), 3)})
        out["models"].sort(key=lambda x: (x["model"], x["by"], -x["hits"] - x["misses"]))
        return out

    def summary(self) -> dict:
        return {"trades": self.total.n, "days": len(self.all_days), "by_source": dict(self.sources), "avg_r": round(self.total.mean, 3) if self.total.w else None,
                "win_rate": round(self.total.wins / self.total.w, 3) if self.total.w else None}


def combine_models(calls: Dict[str, Optional[float]], learner: Optional[Learner], timeframe: str, regime: Optional[str] = None) -> Optional[float]:
    """The models' chance of a rise, weighted by how much each has earned on these trades: on this bar size, and (with
    enough evidence) in this market regime, where a model reliably wrong is left out."""
    num = den = 0.0
    for name, p in calls.items():
        if p is None:
            continue
        w = learner.trust(name, timeframe)["weight"] if learner else 1.0
        if learner and regime:
            w *= learner.trust_in(name, "regime", regime)["weight"]
        num += w * p
        den += w
    return num / den if den else None


def model_choice(calls: Dict[str, Optional[float]], learner: Optional[Learner], timeframe: str, regime: Optional[str]) -> List[dict]:
    """Each model's weight in the vote now and why (shown with the decision)."""
    out = []
    for name in calls:
        t = learner.trust(name, timeframe) if learner else {"weight": 1.0, "hit_rate": None}
        g = learner.trust_in(name, "regime", regime) if learner and regime else {"weight": 1.0, "hit_rate": None, "muted": False}
        out.append({"model": name, "weight": round(t["weight"] * g["weight"], 2), "hit_rate_timeframe": t.get("hit_rate"), "hit_rate_regime": g.get("hit_rate"),
                    "left_out": t["weight"] * g["weight"] == 0})
    return out


# --- the review of one trade --------------------------------------------------------------------------------------------


def review(t: dict, learner: Optional[Learner] = None) -> dict:
    """What went right or wrong, from the trade's own record. `t`: side, r, exit_reason, mfe_r, mae_r, minutes, snapshot,
    regime, models, charges, risk_rupees, path, strategy, max_hold_minutes, stop_atr."""
    r = float(t.get("r") or 0)
    win = r > 0.05
    loss = r < -0.05
    side = t.get("side", "long")
    fs = factors(t)
    s = t.get("snapshot") or {}
    right: List[str] = []
    wrong: List[str] = []
    lessons: List[str] = []
    mfe, mae = float(t.get("mfe_r") or 0), float(t.get("mae_r") or 0)
    reason = t.get("exit_reason") or ""
    path = t.get("path") or []
    bars_to_exit = len(path)
    costs_r = (t.get("charges") or 0) / t["risk_rupees"] if t.get("risk_rupees") else None

    good = {
        "alignment": ("with the market", "Traded with the market ({regime})"),
        "volume": (("high (1.5–3×)", "spike (>3×)"), "Volume confirmed the move ({rv})"),
        "vwap": ("near VWAP (<1 ATR)", "Entered near VWAP, not chasing ({vd} ATR away)"),
        "models": ("agreed (≥55%)", "The models agreed ({pm})"),
        "trend50": ("with the 50 EMA", "With the bigger trend (the 50 EMA)"),
        "supertrend": ("with Supertrend", "Supertrend pointed the same way"),
        "adx": (("trend (20–30)", "strong trend (>30)"), "There was a trend to ride (ADX {adx})"),
    }
    bad = {
        "alignment": ("against the market", "Traded against the market ({regime})"),
        "volume": ("below normal (<1×)", "Weak volume ({rv}): the move had little behind it"),
        "vwap": (("stretched (1–2 ATR)", "very stretched (>2 ATR)", "wrong side of VWAP"), "Entry was {vwap_text}"),
        "models": ("disagreed (≤45%)", "The models pointed the other way ({pm})"),
        "trend50": ("against the 50 EMA", "Against the bigger trend (the 50 EMA)"),
        "supertrend": ("against Supertrend", "Supertrend pointed the other way"),
        "chop": ("choppy (>62)", "The market was choppy (choppiness {chop})"),
        "rsi": ("overextended (>70)", "RSI was already overextended ({rsi})"),
        "day_move": ("chasing a big day (>3%)", "Chased a stock already up/down over 3% today"),
    }

    def fmt(text: str) -> str:
        p = (t.get("models") or {}).get("prob_up")
        pm = None if p is None else (p if side == "long" else 1 - p)
        vd = _v(s, "vwap_dist_atr")
        return text.format(
            regime=t.get("regime") or "?", rv=f"RVOL {(_v(s, 'rvol_tod') or _v(s, 'rvol') or 0):.1f}×", vd=f"{abs(vd or 0):.1f}",
            pm="?" if pm is None else f"{pm:.0%} for this direction", adx=f"{_v(s, 'adx') or 0:.0f}", chop=f"{_v(s, 'chop') or 0:.0f}",
            rsi=f"{_v(s, 'rsi') or 0:.0f}",
            vwap_text=("on the wrong side of VWAP" if fs.get("vwap") == "wrong side of VWAP" else f"stretched: {abs(vd or 0):.1f} ATR from VWAP"),
        )

    for k, (want, text) in good.items():
        if fs.get(k) in (want if isinstance(want, tuple) else (want,)):
            right.append(fmt(text))
    for k, (want, text) in bad.items():
        if fs.get(k) in (want if isinstance(want, tuple) else (want,)):
            wrong.append(fmt(text))

    # How it played out.
    if win:
        if reason.startswith("target"):
            right.insert(0, f"Reached the target in {t.get('minutes') or '?'} min")
        elif "trailing" in reason:
            right.insert(0, f"The trailing stop locked in {r:+.2f}R after the trade ran to {mfe:+.1f}R")
        elif reason.startswith("early exit"):
            right.insert(0, f"Closed early when the plan stopped working ({reason[len('early exit: '):]}), keeping {r:+.2f}R")
        if path and reason.startswith("target"):
            after = t.get("after_exit_r")
            if after is not None and after > 1:
                lessons.append(f"The move went on another {after:.1f}R after the target: a trailing exit would have kept more")
    if loss:
        if reason.startswith("stop") and bars_to_exit <= 2:
            wrong.insert(0, f"Stopped out within {bars_to_exit} bar{'s' if bars_to_exit != 1 else ''}: the stop sat inside normal noise")
            lessons.append("A stop this tight gets hit by noise; the stop/target proposals below test a wider one")
        elif reason.startswith("stop") and mfe >= 1.0:
            wrong.insert(0, f"Was {mfe:+.1f}R in profit before it reversed to the stop")
            lessons.append("Taking part profit or trailing from +1R would have kept this one")
        elif reason.startswith("stop"):
            wrong.insert(0, f"The move failed: best {mfe:+.1f}R before the stop")
        elif reason.startswith("early exit"):
            at = f", at {path[-1][2]:+.2f}R on the price instead of waiting for the stop at −1R" if path and len(path[-1]) > 2 else ""
            right.insert(0, f"Closed early when the plan stopped working ({reason[len('early exit: '):]}){at}")
        elif reason == "time":
            wrong.insert(0, f"Nothing happened within {t.get('max_hold_minutes') or '?'} minutes: closed at the time limit")
        elif reason == "session end":
            wrong.insert(0, "Closed at 15:20 without reaching the target")
        if t.get("entry_minute") and int(t["entry_minute"]) >= 14 * 60 + 30:
            wrong.append("Late entry: under an hour of the session was left")
    if costs_r is not None and costs_r >= 0.2:
        (wrong if not win else lessons).append(f"Charges and spread took {costs_r:.2f}R of this trade")
    if not win and not loss:
        right.append("Closed about flat: the stop and costs kept the damage small")

    # What the record says now about these conditions.
    if learner is not None and learner.total.w >= 5:
        est = learner.estimate(t)
        for ev in est["evidence"][:3]:
            if abs(ev["effect_r"]) >= 0.1 and ev["trades"] >= 5:
                lessons.append(f"So far, {ev['label'].lower()} = {ev['value']}: {ev['trades']} trades, {ev['win_rate']:.0%} won, {ev['avg_r']:+.2f}R on average")
    if win and mae <= -0.7:
        lessons.append(f"It came within {1 + mae:.1f}R of the stop ({mae:+.1f}R) before winning: the entry was early or the stop tight")
    if not right and win:
        right.append("The setup worked as the strategy intended")
    outcome = "win" if win else "loss" if loss else "flat"
    q = quality(t, fs, len(right), len(wrong))
    return {"outcome": outcome, "right": right[:6], "wrong": wrong[:6], "lessons": lessons[:5], "factors": fs, "quality": q["quality"],
            "verdict": q["verdict"], "quality_points": q["points"]}


def quality(t: dict, fs: Dict[str, str], n_right: int, n_wrong: int) -> dict:
    """The decision judged apart from its result: was it a good trade to take with what was known at entry? A
    profitable trade can be a poor decision (lucky) and a losing one a good decision (the odds simply went the other
    way); only the decision is something to repeat or fix."""
    pts: List[dict] = []

    def add(ok: bool, text: str) -> None:
        pts.append({"ok": bool(ok), "text": text})

    est = t.get("entry_estimate_r")
    if est is not None:
        add(est >= 0, f"what the record expected of such setups at entry: {est:+.2f}R")
    p = (t.get("models") or {}).get("prob_up")
    if p is not None:
        pa = p if t.get("side", "long") == "long" else 1 - p
        add(pa > 0.45, f"the models gave this direction {pa:.0%}")
    if fs.get("alignment") in ("with the market", "against the market"):
        add(fs["alignment"] == "with the market", f"traded {fs['alignment']}")
    if "volume" in fs:
        add(fs["volume"] != "below normal (<1×)", f"volume {fs['volume']}")
    if fs.get("vwap") in ("near VWAP (<1 ATR)", "very stretched (>2 ATR)", "wrong side of VWAP"):
        add(fs["vwap"] == "near VWAP (<1 ATR)", f"entry {fs['vwap']}")
    if fs.get("rsi") in ("neutral (40–60)", "strong (60–70)", "overextended (>70)"):
        add(fs["rsi"] != "overextended (>70)", f"RSI {fs['rsi']}")
    if "trend50" in fs:
        add(fs["trend50"] == "with the 50 EMA", fs["trend50"])
    if fs.get("structure") in ("with the structure (higher highs / lower lows)", "against the structure"):
        add(fs["structure"].startswith("with"), fs["structure"])
    if fs.get("chop") in ("trending (<38)", "choppy (>62)"):
        add(fs["chop"] == "trending (<38)", f"market {fs['chop']}")
    # Checked only when they went wrong: the risk rules already require them, so passing says nothing about the decision.
    sl = t.get("slippage_r")
    if sl is not None and sl > 0.15:
        add(False, f"entry slippage {sl:.2f}R")
    rr = t.get("rr")
    if rr is not None and rr < 1.5:
        add(False, f"planned reward to risk only 1:{rr:.1f}")
    good = sum(x["ok"] for x in pts)
    bad = len(pts) - good
    q = "good" if pts and good >= 0.7 * len(pts) else "poor" if pts and bad >= 0.5 * len(pts) else "mixed"
    r = float(t.get("r") or 0)
    won = r > 0.05
    lost = r < -0.05
    verdict = {
        ("good", True): "a good decision that paid off",
        ("good", False): "a good decision with a bad outcome: the odds went the other way; nothing to fix" if lost else "a good decision, about flat",
        ("poor", True): "a lucky win: the setup was weak; not one to repeat",
        ("poor", False): "an avoidable loss: the warning signs were there at entry" if lost else "a weak setup that came out about flat",
        ("mixed", True): "a mixed setup that worked",
        ("mixed", False): "a mixed setup that did not work" if lost else "a mixed setup, about flat",
    }[(q, won)]
    return {"quality": q, "verdict": verdict, "points": pts}


# --- proposals ------------------------------------------------------------------------------------------------------------


def proposals(trades_by_strategy: Dict[str, List[dict]], min_trades: int = 15) -> List[dict]:
    """Stop/target changes the trades' paths support, and strategies to pause. Each has its evidence; none is applied here."""
    out = []
    for key, trades in trades_by_strategy.items():
        live = [t for t in trades if t.get("path")]
        if len(live) >= min_trades:
            h = hindsight(live)
            cur, best = h.get("current"), h.get("best")
            if cur and best and best["avg_r"] - cur["avg_r"] >= 0.15 and (best["stop"], best["target"]) != (1.0, 2.0):
                out.append({
                    "strategy": key, "kind": "stop_target", "trades": h["trades"],
                    "change": {"stop_multiple": best["stop"], "target_rr": best["target"]},
                    "text": f"On its last {h['trades']} trades, a stop {best['stop']:g}× as far and a target of {best['target']:g}R would have averaged "
                            f"{best['avg_r']:+.2f}R instead of {cur['avg_r']:+.2f}R. Test it in a backtest before applying.",
                    "evidence": {"current": cur, "best": best},
                })
        rs = [t["r"] for t in trades if t.get("source", "live") in ("live", "replay") and t.get("r") is not None]
        if len(rs) >= 20:
            a = Agg()
            for r in rs:
                a.add(r, 1)
            if a.upper() < 0:
                out.append({"strategy": key, "kind": "pause", "trades": len(rs), "change": {"status": "paused"},
                            "text": f"Lost in paper trading: {len(rs)} trades averaging {a.mean:+.2f}R, reliably below zero. Paused until it is changed and re-tested."})
    return out
