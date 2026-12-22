"""
Backtests a strategy on past intraday bars, the way the agent would have traded it: the signal at a bar's close, the
entry at the next bar's open plus slippage, the stop and target checked inside every later bar (when both fall in one
bar the stop is assumed hit first), a gap through the stop filled at the open, the trailing stop moved at closes, and
every position closed by 15:20. Charges are those of an intraday trade (costs.py). Each trade keeps its path in R, so
the learner can ask afterwards what another stop or target would have done.

Intraday backtests follow the agent's trade plan (plan.py) as the live trader does: each trade's own target and holding
time, the trade checked against its plan at every bar (an early exit, a tighter stop, a cut or longer time, a target
moved further while the trend is strong), and a stock in its own clear trend traded against the market at 0.6× size.
The past has no model answers, so a target never goes under the least reward to risk in a backtest. An experiment can
hand them in (BtConfig.p_dir: the models' chance for the trade's direction at each signal, worked out walk-forward), as
the AI-vs-traditional comparison does (versus.py).

The market is read as the live trader reads it (Tape): at each moment the regime, tags and day change of the Nifty's
last bar finished by then (intraday: its 5-minute bars, as live), India VIX up 8% or more on its previous close making it
volatile, and day changes measured from the official previous close (the 1-minute bars end before the closing price is
set). Market breadth is not known for the past.

The verdict is strict: a strategy is "validated" only when it has enough trades, its average trade after costs is above
zero with 90% confidence, its profit factor is at least 1.1, the later (out-of-sample) part also made money, and no
sampled signal changes when later bars are removed (no look-ahead).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from . import atps, costs, plan as planner, regime as regimes
from .indicators import Frame, snapshot
from .strategy import StrategyDef
from ..intelligence import stop_check

EOD_MINUTE = 15 * 60 + 20  # positions are closed by 15:20 IST
IST_OFFSET = 19800
VIX_VOLATILE_PCT = 8.0  # India VIX up this much on its previous close: a volatile market (regime.now)
LAST_ENTRY_MINUTE = 15 * 60 + 10
MAX_PATH = 400
_EPOCH = date(1970, 1, 1)


@dataclass
class BtConfig:
    capital: float = 1_000_000
    risk_pct: float = 0.5  # of capital per trade
    max_position_pct: float = 10.0  # of capital per position
    slippage_bps: float = 3.0  # per side, includes half the spread
    segment: str = "equity_intraday"
    lot_size: int = 1
    seed: int = 7
    plan: Optional[planner.PlanSettings] = field(default_factory=planner.PlanSettings)  # None = the strategy's fixed stop, target and time
    min_rr: float = 2.0  # the agent's least reward to risk (its risk settings' default)
    hold_cap: int = 120  # the agent's longest planned hold, minutes (index futures: 30)
    start_ts: int = 0  # entries only from here (epoch s): the bars before it only warm the indicators up
    max_cost_share: float = 0.25  # as the live risk check: charges at most this share of the reward at the target (intraday)
    # The models' chance for the trade's direction at a signal (symbol, the signal bar's start, side), as live asks them;
    # None = no answer. Only an experiment has them for the past (versus.py): they reach the plan as live (p_dir).
    p_dir: Optional[Callable[[str, int, str], Optional[float]]] = None
    models_confirm: bool = False  # refuse a signal the models give 45% or less for its direction (as live, a strategy set to confirm)


def day_change(f: Frame, closes: Optional[Dict[int, float]] = None) -> np.ndarray:
    """Each bar's change from the previous session's close, % (NaN on the first session). closes: the official close
    by IST day number (daily candles); without it, the previous session's last bar. The 1-minute bars end at 15:29,
    before the closing price is set: their last close is 17 bps off it at the median (measured 16 Dec, up to 43)."""
    out = np.full(f.n, np.nan)
    if not f.n:
        return out
    starts = np.flatnonzero(np.r_[True, f.day[1:] != f.day[:-1]])
    prev = np.full(f.n, np.nan)
    for a, b in zip(starts, list(starts[1:]) + [f.n]):
        if a > 0:
            prev[a:b] = (closes or {}).get(int(f.day[a - 1]), f.close[a - 1])
    with np.errstate(invalid="ignore", divide="ignore"):
        return (f.close / prev - 1) * 100


def closes_by_day(c) -> Dict[int, float]:
    """A Candles object (daily) as {IST day number: close}."""
    out: Dict[int, float] = {}
    for d, x in zip(c.dates, c.close):
        if x is not None and np.isfinite(x):
            out[(d - _EPOCH).days] = float(x)
    return out


class Tape:
    """The market through a backtest's period, read as the live trader reads it at a moment: the regime, tags and day
    change of the Nifty's last bar finished by then (live: its 5-minute bars), and India VIX up VIX_VOLATILE_PCT or
    more on its previous close making the market volatile (regime.now). Breadth is not known for the past."""

    def __init__(self, f: Frame, closes: Optional[Dict[int, float]] = None, vix: Optional[Frame] = None,
                 vix_closes: Optional[Dict[int, float]] = None) -> None:
        self.ends = f.t.astype(np.int64) + f.interval * 60
        self.labels = regimes.series(f)
        self.tag_rows = regimes.tag_series(f)
        self.chg = day_change(f, closes)
        self.vix_volatile = 0
        if vix is not None and vix.n:
            v_chg = day_change(vix, vix_closes)
            k = np.searchsorted(vix.t.astype(np.int64) + vix.interval * 60, self.ends, side="right") - 1
            for i, kk in enumerate(k):
                if kk >= 0 and np.isfinite(v_chg[kk]) and v_chg[kk] >= VIX_VOLATILE_PCT:
                    self.labels[i] = "volatile"
                    self.vix_volatile += 1

    def _at(self, t: int) -> int:
        return int(np.searchsorted(self.ends, t, side="right")) - 1

    def regime(self, t: int, default: str = "uncertain") -> str:
        k = self._at(t)
        return self.labels[k] if k >= 0 else default

    def tags(self, t: int) -> List[str]:
        k = self._at(t)
        return list(self.tag_rows[k]) if k >= 0 else []

    def change(self, t: int) -> Optional[float]:
        k = self._at(t)
        return float(self.chg[k]) if k >= 0 and np.isfinite(self.chg[k]) else None


def _f(x: float, d: int = 4) -> float:
    return round(float(x), d)


def _size(cfg: BtConfig, entry: float, risk_per_unit: float) -> int:
    by_risk = cfg.capital * cfg.risk_pct / 100 / risk_per_unit
    by_cap = cfg.capital * cfg.max_position_pct / 100 / entry
    q = int(min(by_risk, by_cap) // cfg.lot_size * cfg.lot_size)
    return max(q, 0)


def simulate(sd: StrategyDef, f: Frame, cfg: BtConfig, tape: Optional[Tape] = None, counts: Optional[dict] = None,
             closes: Optional[Dict[int, float]] = None, signals: Optional[Dict[str, np.ndarray]] = None) -> List[dict]:
    """All trades of one strategy on one instrument's bars. Intraday strategies: entries before 15:10, every position
    closed by 15:20. Swing strategies (daily bars): held up to max_hold_days, delivery charges. tape: the market (its
    regime, tags and day change at each moment); closes: this instrument's official closes by day."""
    trades: List[dict] = []
    if f.n < 60:
        return trades
    counts = counts if counts is not None else {}
    intraday = not sd.swing
    segment = cfg.segment if intraday else "equity_delivery"
    sig = signals if signals is not None else sd.signals(f)  # signals: given entries (the random-entry baseline: discovery.py)
    exits = {s: sd.exit_signal(f, s) for s in sd.sides()}
    atr = f.get("atr", {"period": 14})
    slip = cfg.slippage_bps / 10000
    so = sd.scale_out
    pc = cfg.plan if intraday else None
    if pc is not None and sd.quality is not None:  # the single strategy trades its own plan (atps.enforce): 2R, its hold, no early exits
        pc = pc.model_copy(update={"adaptive": False, "manage": False, "with_stock_trend": False})
    adaptive, manage = bool(pc and pc.adaptive), bool(pc and pc.manage)
    adx = f.get("adx", {"period": 14}, "adx") if adaptive else None
    rvol = f.get("rvol", {"period": 20}) if adaptive and f.has_volume else None
    stock = cfg.segment == "equity_intraday"
    own_reg = regimes.series(f) if pc and pc.with_stock_trend and stock and tape is not None else None
    chg = day_change(f, closes) if own_reg is not None or adaptive else None
    i = int(np.searchsorted(f.t, cfg.start_ts)) if cfg.start_ts else 0
    n = f.n
    while i < n - 1:
        side = next((s for s in sd.sides() if sig[s][i]), None)
        if side is None:
            i += 1
            continue
        e = i + 1
        if intraday and (f.day[e] != f.day[i] or f.minute[e] >= LAST_ENTRY_MINUTE):
            i += 1
            continue
        t_end = int(f.t[i]) + f.interval * 60  # the signal bar's close: the market as it was then
        reg = tape.regime(t_end) if tape is not None else None
        side_sgn = 1 if side == "long" else -1
        mc = tape.change(t_end) if tape is not None else None
        rs = side_sgn * (float(chg[i]) - mc) if chg is not None and mc is not None and np.isfinite(chg[i]) else None
        size_factor, against = 1.0, False
        if reg is not None and regimes.allows(reg, side, list(sd.regimes), sd.counter_trend):
            if (own_reg is not None and planner.counter_market(reg, side) and not sd.counter_trend and not (sd.regimes and reg not in sd.regimes)
                    and planner.stock_trend_ok(own_reg[i], side, rs)):
                size_factor, against = 0.6, True  # the stock's own trend, against the market: smaller
                counts["against the market on its own trend"] = counts.get("against the market on its own trend", 0) + 1
            else:
                i += 1
                continue
        if tape is not None and (sd.require_tags or sd.avoid_tags):
            tags = tape.tags(t_end)
            # Live-only tags (turbulent, anomaly, event) are unknown in the past: a rule needing one is not held against it.
            req = [t for t in sd.require_tags if t in regimes.COMPUTED_TAGS]
            if any(t not in tags for t in req) or any(t in tags for t in sd.avoid_tags if t in regimes.COMPUTED_TAGS):
                i += 1
                continue
        sgn = 1 if side == "long" else -1
        pd_ = cfg.p_dir(f.symbol, int(f.t[i]), side) if cfg.p_dir is not None else None
        if cfg.models_confirm and pd_ is not None and pd_ <= 0.45:
            counts["the models point the other way"] = counts.get("the models point the other way", 0) + 1
            i += 1
            continue
        if sd.entry.type == "limit":
            limit = f.close[i] - sgn * sd.entry.offset_atr * float(atr[i] if np.isfinite(atr[i]) else 0)
            k = None
            for jj in range(e, min(n, e + sd.entry.expire_bars)):
                if intraday and (f.day[jj] != f.day[i] or f.minute[jj] >= LAST_ENTRY_MINUTE):
                    break
                if (f.low[jj] <= limit) if side == "long" else (f.high[jj] >= limit):
                    k = jj
                    break
            if k is None:
                counts["limit not filled"] = counts.get("limit not filled", 0) + 1
                i += 1
                continue
            e = k
            entry = min(limit, f.open[k]) if side == "long" else max(limit, f.open[k])  # a gap through the limit fills at the open
        elif sd.entry.type == "stop":
            # In once a later bar crosses the confirmation candle's high (breaks its low), at that price or at the open
            # when the bar opened beyond it; then it is a market order (slippage).
            trig = sd.entry_trigger(f, i, side)
            k = None
            for jj in range(e, min(n, e + sd.entry.expire_bars)):
                if trig is None or (intraday and (f.day[jj] != f.day[i] or f.minute[jj] >= LAST_ENTRY_MINUTE)):
                    break
                if (f.high[jj] >= trig) if side == "long" else (f.low[jj] <= trig):
                    k = jj
                    break
            if k is None:
                counts["stop entry not reached"] = counts.get("stop entry not reached", 0) + 1
                i += 1
                continue
            e = k
            entry = (max(trig, f.open[k]) if side == "long" else min(trig, f.open[k])) * (1 + sgn * slip)
        else:
            entry = f.open[e] * (1 + sgn * slip)
        stop, target, why = sd.levels(f, i, side, entry)
        if stop is None:
            i += 1
            continue
        # A stop entry is decided before it fills, as live decides it (engine.decide): the quality score and the
        # charges check on the levels from its trigger. The trade is then the fill's: the same stop, the target 2R of
        # the risk actually taken (engine._open re-anchors it so).
        pre, pstop, ptarget = entry, stop, target
        if sd.entry.type == "stop":
            ps, ptg, _ = sd.levels(f, i, side, trig)
            if ps is not None and sgn * (trig - ps) > 0:
                pre, pstop, ptarget = trig, ps, ptg
        blocked = sd.level_block(f, i, side, pre, pstop, ptarget) if sd.mandatory else []
        if blocked:  # a mandatory engine that judges the levels (support / resistance before the target), as live
            counts["intelligence: levels"] = counts.get("intelligence: levels", 0) + 1
            i += 1
            continue
        qscore = None
        if sd.quality is not None:
            # The single strategy's quality score, as live; the AI part only when the models' past answers are known
            # (else left out and the rest scaled to 100).
            q = atps.assess(sd, f, i, side, pre, pstop, ptarget, None if pd_ is None else {"p": pd_, "agree": None, "news": None})
            qscore = q["score"]
            if q["failed"] or q["score"] < sd.quality.min_score:
                why_q = "quality: a mandatory condition failed" if q["failed"] else ("quality: watchlist only (70-79)" if q["band"] == "watchlist" else "quality: under 70")
                counts[why_q] = counts.get(why_q, 0) + 1
                i += 1
                continue
        risk = sgn * (entry - stop)
        hold = sd.max_hold_minutes
        tp = None
        if adaptive:
            base_k = sgn * (target - entry) / risk
            q_est = max(1, _size(cfg, entry, risk))
            cost_r = costs.round_trip(segment, side, entry * q_est, target * q_est) / (risk * q_est)
            wm = -1 if against else (1 if (side == "long" and reg == "bullish") or (side == "short" and reg == "bearish") else 0)
            tp = planner.choose({
                "side": side, "tf": f.interval, "risk": risk, "atr": float(atr[i]) if np.isfinite(atr[i]) else 0.0, "base_k": base_k,
                "target_kind": sd.target.type, "min_k": max(sd.min_rr, cfg.min_rr), "floor_k": 1.0, "base_hold": min(sd.max_hold_minutes, cfg.hold_cap),
                "hold_cap": cfg.hold_cap, "minutes_left": EOD_MINUTE - int(f.minute[e]),
                "adx": float(adx[i]) if np.isfinite(adx[i]) else None, "rvol": float(rvol[i]) if rvol is not None and np.isfinite(rvol[i]) else None,
                "counter_trend": sd.counter_trend, "market": reg or "uncertain", "tags": tape.tags(t_end) if tape is not None else [], "with_market": wm,
                "rs": rs, "p_dir": pd_, "record": None, "cost_r": cost_r, "min_edge": 0.1}, pc)
            if tp["reject"]:
                counts["no room for the plan's target"] = counts.get("no room for the plan's target", 0) + 1
                i += 1
                continue
            if sd.target.type != "indicator":
                target = entry + sgn * tp["target_r"] * risk
            hold = tp["hold"]
        if sgn * (target - entry) < sd.min_rr * risk * 0.999:
            i += 1
            continue
        qty = _size(cfg, entry, risk)
        if size_factor < 1:
            qty = int(qty * size_factor // cfg.lot_size * cfg.lot_size)
        if qty <= 0:
            i += 1
            continue
        # The live risk check refuses it ("Charges vs reward"): a stop of a few points on 1-minute bars once traded here
        # at charges of 1R a trade, trades the live trader never takes. Counted as live counts it: on the size the risk
        # budget alone gives (q0, before the position cap), in lots.
        # (A stop entry: on its trigger's levels, as live; the plan's reward to risk, when it set one, kept.)
        prisk = sgn * (pre - pstop)
        pt = target if pre == entry or sd.target.type == "indicator" else pre + sgn * (sgn * (target - entry) / risk) * prisk
        q0 = max(cfg.lot_size, int(cfg.capital * cfg.risk_pct / 100 / prisk // cfg.lot_size * cfg.lot_size))
        if intraday and cfg.max_cost_share and costs.round_trip(segment, side, pre * q0, max(pt, 0.05) * q0) > cfg.max_cost_share * sgn * (pt - pre) * q0:
            counts["charges too high for the reward"] = counts.get("charges too high for the reward", 0) + 1
            i += 1
            continue
        k0 = sgn * (target - entry) / risk
        hold0 = hold
        pl = {"ext": 0, "hold_ext": 0, "cut": False}
        changes: List[dict] = []
        other = "short" if side == "long" else "long"
        atr_e = float(atr[i]) if np.isfinite(atr[i]) else 0.0
        be_cost = costs.round_trip(segment, side, entry * qty, entry * qty) / (risk * qty) if qty else 0.0

        def state(j_: int, r_now: float, bar: dict) -> dict:
            elapsed = f.minute[j_] + f.interval - entry_min
            return {"side": side, "r": r_now, "mfe": max((p_[0] for p_ in path), default=0.0), "mae": min((p_[1] for p_ in path), default=0.0),
                    "elapsed": float(elapsed), "hold": float(hold), "hold0": float(hold0), "target_r": sgn * (target - entry) / risk,
                    "stop_r": sgn * (cur_stop - entry) / risk, "ext": pl["ext"], "hold_ext": pl["hold_ext"], "cut": pl["cut"], "tf": f.interval,
                    "minutes_left": EOD_MINUTE - int(f.minute[j_] + f.interval), "cost_r": be_cost, "bar": bar,
                    "market_entry": reg, "market_now": tape.regime(int(f.t[j_]) + f.interval * 60, reg) if tape is not None else reg}
        qty0 = qty
        partials: List[dict] = []
        best, worst = entry, entry
        cur_stop = stop
        exit_px, reason, j = None, "", e
        path: List[List[float]] = []
        entry_min = f.minute[e]
        for j in range(e, n):
            if intraday and f.day[j] != f.day[e]:
                j -= 1
                exit_px, reason = f.close[j] * (1 - sgn * slip), "session end"
                break
            o, h, l_, c = f.open[j], f.high[j], f.low[j], f.close[j]
            if j > e:  # the entry bar opened at the entry price; later bars can gap
                if sgn * (o - cur_stop) <= 0:
                    exit_px, reason = o * (1 - sgn * slip), "stop (gap)"
                    break
                if sgn * (o - target) >= 0:
                    exit_px, reason = o * (1 - sgn * slip), "target (gap)"
                    break
            hit_stop = (l_ <= cur_stop) if side == "long" else (h >= cur_stop)
            hit_target = (h >= target) if side == "long" else (l_ <= target)
            hi_r, lo_r = (h - entry) / risk * sgn, (l_ - entry) / risk * sgn
            if side == "short":
                hi_r, lo_r = (entry - l_) / risk, (entry - h) / risk
            if len(path) < MAX_PATH:
                path.append([_f(hi_r, 3), _f(lo_r, 3), _f(sgn * (c - entry) / risk, 3)])
            if hit_stop:
                exit_px, reason = cur_stop * (1 - sgn * slip), "trailing stop" if cur_stop != stop else "stop"
                break
            if so.enabled and not partials and hi_r >= so.at_r:
                part = int(qty * so.fraction // cfg.lot_size * cfg.lot_size)
                if part >= cfg.lot_size and qty - part >= cfg.lot_size:
                    px = (entry + sgn * so.at_r * risk) * (1 - sgn * slip)
                    partials.append({"qty": part, "price": px, "gross": sgn * (px - entry) * part})
                    qty -= part
            if hit_target and manage and j > e:
                ext = planner.extend_at_target(state(j - 1, sgn * (target - entry) / risk, planner.bar_view(f, side, atr_e, bool(sig[other][j - 1]) if other in sig else None, at=j - 1)), pc)
                if ext:
                    target = entry + sgn * ext["target_r"] * risk
                    cur_stop = max(cur_stop, entry + sgn * ext["stop_r"] * risk) if side == "long" else min(cur_stop, entry + sgn * ext["stop_r"] * risk)
                    hold = max(hold, ext["minutes"])
                    pl["ext"] += 1
                    changes.append({"t": int(f.t[j]), "do": "extend", "why": ext["why"]})
                    hit_target = False
                    # The rest of this bar came after the old target: a close past the new (locked) stop crossed it, a
                    # close past the new target reached it.
                    if sgn * (c - cur_stop) <= 0:
                        exit_px, reason = cur_stop * (1 - sgn * slip), "trailing stop"
                        break
                    if sgn * (c - target) >= 0:
                        exit_px, reason = target * (1 - sgn * slip), "target"
                        break
            if hit_target:
                exit_px, reason = target * (1 - sgn * slip), "target"
                break
            if partials and so.move_stop == "entry" and sgn * (entry - cur_stop) > 0:
                cur_stop = entry  # from the next bar on
            best = max(best, h) if side == "long" else min(best, l_)
            worst = min(worst, l_) if side == "long" else max(worst, h)
            if intraday:
                held = f.minute[j] + f.interval - entry_min
                if f.minute[j] + f.interval >= EOD_MINUTE:
                    exit_px, reason = c * (1 - sgn * slip), "session end"
                    break
            else:
                held = j - e + 1  # trading days
            ex = exits.get(side)
            if ex is not None and ex[j] and j + 1 < n and (not intraday or f.day[j + 1] == f.day[j]):
                j += 1
                exit_px, reason = f.open[j] * (1 - sgn * slip), "exit rule"
                break
            if manage:
                bar = planner.bar_view(f, side, atr_e, bool(sig[other][j]) if other in sig else None, at=j)
                st = state(j, sgn * (c - entry) / risk, bar)
                acts = planner.review(st, pc)
                if acts and acts[0]["do"] == "exit":
                    changes.append({"t": int(f.t[j]), "do": "exit", "why": acts[0]["why"]})
                    exit_px, reason = c * (1 - sgn * slip), f"early exit: {acts[0]['code']}"
                    break
                for a in acts:
                    if a.get("stop_r") is not None:
                        new = entry + sgn * a["stop_r"] * risk
                        if sgn * (new - cur_stop) > 0 and sgn * (c - new) > 0.05 * risk:
                            cur_stop = new
                            changes.append({"t": int(f.t[j]), "do": "stop", "why": a["why"]})
                    if a.get("minutes") is not None and int(a["minutes"]) < hold:
                        hold = int(a["minutes"])
                        pl["cut"] = True
                        changes.append({"t": int(f.t[j]), "do": "hold", "why": a["why"]})
            if intraday and held >= hold and manage:
                ext = planner.extend_at_time(state(j, sgn * (c - entry) / risk, planner.bar_view(f, side, atr_e, None, at=j)), pc)
                if ext:
                    hold = max(hold, ext["minutes"])
                    pl["hold_ext"] += 1
                    if ext.get("stop_r") is not None:
                        new = entry + sgn * ext["stop_r"] * risk
                        if sgn * (new - cur_stop) > 0:
                            cur_stop = new
                    changes.append({"t": int(f.t[j]), "do": "extend", "why": ext["why"]})
            if (intraday and held >= hold) or (not intraday and held >= sd.max_hold_days):
                exit_px, reason = c * (1 - sgn * slip), "time"
                break
            cur_stop = sd.trail(f, j, side, entry, cur_stop, risk, best, float(atr[i]))
        else:
            j = n - 1
            exit_px, reason = f.close[j] * (1 - sgn * slip), "data end"
        gross = sgn * (exit_px - entry) * qty + sum(x["gross"] for x in partials)
        fees = costs.round_trip_orders(segment, side, entry * qty0, [x["price"] * x["qty"] for x in partials] + [exit_px * qty])
        net = gross - fees
        risk_rupees = risk * qty0
        mfe = max((p_[0] for p_ in path), default=0.0)
        mae = min((p_[1] for p_ in path), default=0.0)
        sc = stop_check.check(f, i, side, entry, stop)  # report only: the stop against the structure (never moved)
        trades.append({
            "stop_check": {"verdict": sc["verdict"], "inside_atr": sc["inside_atr"]},
            "symbol": f.symbol, "side": side, "signal_time": int(f.t[i]), "entry_time": int(f.t[e]), "exit_time": int(f.t[j]) + f.interval * 60,
            "entry": _f(entry), "stop": _f(stop), "target": _f(target), "exit": _f(exit_px), "reason": reason, "qty": int(qty0),
            "gross": _f(gross, 2), "charges": _f(fees, 2), "net": _f(net, 2), "r": _f(net / risk_rupees), "risk_rupees": _f(risk_rupees, 2),
            "mfe_r": _f(mfe, 3), "mae_r": _f(mae, 3),
            "minutes": (int(f.minute[j] + f.interval - entry_min) if f.day[j] == f.day[e] else None) if intraday else None,
            "days": None if intraday else int(j - e + 1), "partial": bool(partials),
            "regime": reg, "entry_minute": int(entry_min), "snapshot": snapshot(f, i), "path": path, "cost_r": _f(fees / risk_rupees),
            "entry_type": sd.entry.type, "rr": _f(k0, 2), "label_target_first": _target_first(path, k0), "p_dir": _f(pd_, 4) if pd_ is not None else None,
            "quality": qscore, "bar_volume": float(f.volume[e]),  # the portfolio simulation ranks signals by the one and caps size by the other (research.py)
            "plan": {"target_r0": _f(k0, 2), "target_r": _f(sgn * (target - entry) / risk, 2), "hold0": hold0, "hold": hold,
                     "grade": (tp or {}).get("grade"), "against_market": against, "changes": changes[:12]} if pc else None,
        })
        i = max(j, i + 1)  # one position at a time per instrument
    return trades


def _target_first(path: List[List[float]], k: float) -> int:
    """1 when the first target was reached before the stop (a bar touching both counts as the stop)."""
    for hi_r, lo_r, _ in path:
        if lo_r <= -1:
            return 0
        if hi_r >= k - 1e-9:
            return 1
    return 0


# --- the scores -----------------------------------------------------------------------------------------------------------


def _bootstrap(r: np.ndarray, seed: int = 7, n: int = 2000) -> List[Optional[float]]:
    if len(r) < 5:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = rng.choice(r, size=(n, len(r)), replace=True).mean(axis=1)
    return [round(float(np.percentile(means, 5)), 4), round(float(np.percentile(means, 95)), 4)]


def _group(trades: List[dict], key) -> Dict[str, dict]:
    out: Dict[str, List[float]] = {}
    for t in trades:
        k = key(t)
        if k is None:
            continue
        out.setdefault(str(k), []).append(t["r"])
    return {k: {"trades": len(v), "win_rate": round(sum(x > 0 for x in v) / len(v), 3), "avg_r": round(float(np.mean(v)), 3)} for k, v in sorted(out.items())}


def bucket(minute: int) -> str:
    if minute < 10 * 60 + 15:
        return "09:15–10:15"
    if minute < 12 * 60:
        return "10:15–12:00"
    if minute < 14 * 60:
        return "12:00–14:00"
    return "14:00–15:30"


def risk_metrics(trades: List[dict], capital: float = 1_000_000, sessions: Optional[Sequence[int]] = None) -> dict:
    """Risk-adjusted returns from the day-by-day P&L (by exit day): Sharpe, Sortino, expectancy, win/loss sizes. Every
    session of the test counts (sessions: their IST day numbers), a day without a trade as 0: counting only the days
    that traded made the Sharpe look better. Sortino divides by the downside deviation over all days."""
    r = np.array([t["r"] for t in trades])
    net = np.array([t["net"] for t in trades])
    days: Dict[int, float] = {int(d): 0.0 for d in (sessions or [])}
    traded = set()
    for t in trades:
        d = int((t["exit_time"] + IST_OFFSET) // 86400)
        days[d] = days.get(d, 0.0) + t["net"]
        traded.add(d)
    daily = np.array([days[d] for d in sorted(days)]) / capital
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    dsd = float(np.sqrt((np.minimum(daily, 0.0) ** 2).mean())) if len(daily) else 0.0
    wins, losses = r[r > 0], r[r <= 0]
    avg_win = float(wins.mean()) if len(wins) else None
    avg_loss = float(losses.mean()) if len(losses) else None
    return {
        "sharpe": round(float(daily.mean() / sd * math.sqrt(252)), 2) if sd > 0 else None,
        "sortino": round(float(daily.mean() / dsd * math.sqrt(252)), 2) if dsd > 0 else None,
        "days_traded": len(traded), "days": len(daily), "worst_day_rupees": round(float(min(days.values())), 2) if days else None,
        "expectancy_r": round(float(r.mean()), 4), "expectancy_rupees": round(float(net.mean()), 2),
        "avg_win_r": round(avg_win, 3) if avg_win is not None else None, "avg_loss_r": round(avg_loss, 3) if avg_loss is not None else None,
        "payoff_ratio": round(avg_win / abs(avg_loss), 3) if avg_win is not None and avg_loss else None,
        "partial_exits": sum(1 for t in trades if t.get("partial")),
    }


def walk_forward(r: np.ndarray, folds: int = 4) -> dict:
    """The trades in time order cut into consecutive periods, each scored on its own: an edge that is real shows up in
    most periods, not in one lucky stretch."""
    if len(r) < folds * 5:
        return {"folds": [], "positive": None, "note": f"needs at least {folds * 5} trades"}
    parts = np.array_split(r, folds)
    rows = [{"fold": k + 1, "trades": len(x), "avg_r": round(float(x.mean()), 4), "win_rate": round(float((x > 0).mean()), 3)} for k, x in enumerate(parts)]
    pos = sum(1 for x in rows if x["avg_r"] > 0)
    return {"folds": rows, "positive": pos, "consistent": pos >= folds - 1,
            "note": f"{pos} of {folds} periods made money" + (" (consistent)" if pos >= folds - 1 else " (not consistent)")}


def stress(trades: List[dict], seed: int = 7, runs: int = 1000) -> dict:
    """The same trades under worse conditions: charges doubled, 5 bps more slippage a side, the best 5% of trades
    removed, a Monte Carlo of the trade order (the drawdown: the order changes it, not the total) and a bootstrap
    (the same number of trades drawn again from these, with repeats: the chance of ending down)."""
    r = np.array([t["r"] for t in trades])
    cost = np.array([t.get("cost_r") or 0.0 for t in trades])
    entry = np.array([t["entry"] for t in trades])
    per_unit_risk = np.array([t["risk_rupees"] / max(t["qty"], 1) for t in trades])
    extra_slip = 2 * 0.0005 * entry / np.maximum(per_unit_risk, 1e-9)
    k = max(1, int(len(r) * 0.05))
    trimmed = np.sort(r)[:-k] if len(r) > k else r
    rng = np.random.default_rng(seed)
    dds, ends = [], []
    for _ in range(runs):
        x = rng.permutation(r)
        eq = np.cumsum(x)
        dds.append(float((eq - np.maximum.accumulate(np.r_[0, eq])[1:]).min()))
    if len(r):
        ends = list(rng.choice(r, size=(runs, len(r)), replace=True).sum(axis=1))
    return {
        "costs_doubled": {"avg_r": round(float((r - cost).mean()), 4)},
        "slippage_plus_5bps": {"avg_r": round(float((r - extra_slip).mean()), 4)},
        "without_best_5pct": {"avg_r": round(float(trimmed.mean()), 4), "removed": k},
        "monte_carlo": {"runs": runs, "drawdown_r_95": round(float(np.percentile(dds, 5)), 3), "drawdown_r_median": round(float(np.median(dds)), 3),
                        "chance_of_ending_down": round(float(np.mean(np.array(ends) < 0)), 3)},
    }


def leakage_check(sd: StrategyDef, frames: Dict[str, Frame], samples: int = 25, seed: int = 7, start_ts: int = 0) -> dict:
    """Point-in-time check against look-ahead: for a sample of past signals (from start_ts on: the test's own days),
    the strategy is run again on the bars up to the signal bar ONLY; the same signal (and the same stop and target)
    must appear. A difference means some rule used a later bar."""
    rng = np.random.default_rng(seed)
    cands = []
    for sym, f in frames.items():
        if f.n < 80:
            continue
        sig = sd.signals(f)
        for side in sd.sides():
            for i in np.flatnonzero(sig[side]):
                if i >= 60 and f.t[i] >= start_ts:
                    cands.append((sym, int(i), side))
    if not cands:
        return {"checked": 0, "leaks": [], "ok": None, "note": "no signal to check"}
    pick = [cands[k] for k in rng.choice(len(cands), size=min(samples, len(cands)), replace=False)]
    leaks = []
    for sym, i, side in pick:
        f = frames[sym]
        bars = np.column_stack([f.t, f.open, f.high, f.low, f.close, f.volume])[: i + 1]
        g = Frame(bars, f.interval, sym)
        again = bool(sd.signals(g)[side][-1])
        entry = float(f.close[i])
        a = sd.levels(f, i, side, entry)
        b = sd.levels(g, g.n - 1, side, entry)
        same_levels = (a[0] is None and b[0] is None) or (a[0] is not None and b[0] is not None and abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6)
        if not again or not same_levels:
            leaks.append({"symbol": sym, "bar": int(f.t[i]), "side": side, "signal_again": again, "same_levels": bool(same_levels)})
    return {"checked": len(pick), "leaks": leaks[:10], "ok": not leaks,
            "note": "no look-ahead found: every sampled signal appears again from the bars up to it" if not leaks
            else f"{len(leaks)} of {len(pick)} sampled signals change when later bars are removed: a rule looks ahead"}


def sessions_of(frames: Dict[str, Frame], start_ts: int = 0) -> List[int]:
    """The IST day numbers of every session in these bars (from start_ts on: not the warm-up's)."""
    days: set = set()
    for f in frames.values():
        if f.n:
            days.update(int(d) for d in np.unique(f.day[f.t >= start_ts]))
    return sorted(days)


def judge_leakage(res: dict) -> dict:
    """A look-ahead found in the sampled signals: the backtest cannot vouch for the rules, so they are not validated."""
    lk = res.get("leakage") or {}
    if lk.get("ok") is False and res.get("verdict") == "validated":
        res["verdict"] = "unproven"
        res["why"] = f"Not validated: {lk.get('note')}, so these results may use prices the rules could not have known. " + (res.get("why") or "")
    elif lk.get("ok") is False and res.get("why"):
        res["why"] = f"{res['why']} Also: {lk.get('note')}."
    return res


def score(trades: List[dict], seed: int = 7, capital: float = 1_000_000, sessions: Optional[Sequence[int]] = None) -> dict:
    if not trades:
        return {"trades": 0, "verdict": "too_few", "why": "No trade in this period: the rules never all held together."}
    trades = sorted(trades, key=lambda t: t["entry_time"])
    r = np.array([t["r"] for t in trades])
    net = np.array([t["net"] for t in trades])
    wins = net > 0
    gains, losses = net[net > 0].sum(), -net[net < 0].sum()
    pf = float(gains / losses) if losses > 0 else (math.inf if gains > 0 else 0.0)
    eq = np.cumsum(r)
    dd = float((eq - np.maximum.accumulate(np.r_[0, eq])[1:]).min()) if len(eq) else 0.0
    cut = int(len(trades) * 0.6)
    first, later = r[:cut], r[cut:]
    ci = _bootstrap(r, seed)
    n = len(trades)
    out = {
        "trades": n, "wins": int(wins.sum()), "win_rate": round(float(wins.mean()), 3), "avg_r": round(float(r.mean()), 4),
        "median_r": round(float(np.median(r)), 4), "avg_r_ci90": ci, "profit_factor": None if math.isinf(pf) else round(pf, 3),
        "net_rupees": round(float(net.sum()), 2), "avg_net_rupees": round(float(net.mean()), 2), "charges_rupees": round(sum(t["charges"] for t in trades), 2),
        "max_drawdown_r": round(dd, 3), "avg_minutes": round(float(np.mean([t["minutes"] for t in trades if t["minutes"] is not None])), 1) if any(t["minutes"] is not None for t in trades) else None,
        "avg_days": round(float(np.mean([t["days"] for t in trades if t.get("days") is not None])), 1) if any(t.get("days") is not None for t in trades) else None,
        "in_sample": {"trades": len(first), "avg_r": round(float(first.mean()), 4) if len(first) else None},
        "out_of_sample": {"trades": len(later), "avg_r": round(float(later.mean()), 4) if len(later) else None},
        "by_side": _group(trades, lambda t: t["side"]), "by_regime": _group(trades, lambda t: t.get("regime")),
        "by_time": _group(trades, lambda t: bucket(t["entry_minute"])), "by_exit": _group(trades, lambda t: t["reason"]),
        "by_symbol": dict(sorted(_group(trades, lambda t: t["symbol"]).items(), key=lambda kv: -kv[1]["trades"])[:30]),
    }
    out.update(risk_metrics(trades, capital, sessions))
    out["walk_forward"] = walk_forward(r)
    out["stress"] = stress(trades, seed)
    lo, hi = ci
    oos = out["out_of_sample"]["avg_r"]
    doubled = out["stress"]["costs_doubled"]["avg_r"]
    wf = out["walk_forward"]
    best_out = (out["stress"].get("without_best_5pct") or {}).get("avg_r")
    made = n >= 30 and lo is not None and lo > 0 and pf >= 1.1 and (oos or 0) > 0
    if n < 20:
        verdict, why = "too_few", f"Only {n} trades: too few to judge. Test more instruments or a longer period, or paper-test it live."
    elif hi is not None and hi < 0:
        verdict, why = "losing", f"Loses after charges: the average trade is {r.mean():+.2f}R and even its 90% best case ({hi:+.2f}R) is below zero."
    elif made and (doubled or 0) <= 0:
        verdict, why = "unproven", f"Made money after charges ({r.mean():+.2f}R a trade) but not with charges doubled ({doubled:+.2f}R): too thin an edge to trust."
    elif made and not wf.get("consistent"):
        # Phase 6: the walk-forward periods and the best trades were shown but did not count; one lucky stretch or a few
        # big wins could validate a strategy.
        verdict, why = "unproven", (f"Made money after charges ({r.mean():+.2f}R a trade) but in only {wf.get('positive')} of {len(wf.get('folds') or [])} "
                                    "periods: one good stretch, not a steady edge.")
    elif made and (best_out or 0) <= 0:
        verdict, why = "unproven", f"Made money after charges ({r.mean():+.2f}R a trade) but not without its best 5% of trades ({best_out:+.2f}R): a few big wins carry it."
    elif made:
        verdict, why = "validated", (f"Made money after charges with 90% confidence ({lo:+.2f}R to {hi:+.2f}R a trade), profit factor {pf:.2f}, "
                                     f"the later part also made money, it still did with charges doubled ({doubled:+.2f}R) and without its best 5% "
                                     f"of trades ({best_out:+.2f}R), and {wf.get('positive')} of {len(wf.get('folds') or [])} periods made money.")
    else:
        verdict, why = "unproven", f"Average trade {r.mean():+.2f}R after charges (90%: {lo:+.2f}R to {hi:+.2f}R): not reliably above zero."
    out["verdict"], out["why"] = verdict, why
    return out


def hindsight(trades: List[dict], stops=(0.5, 0.75, 1.0, 1.25, 1.5, 2.0), targets=(1.0, 1.5, 2.0, 2.5, 3.0)) -> dict:
    """What other stops (in units of the original risk) and targets (in multiples of the new risk) would have made on the
    same trades, from each trade's path. Trailing stops and exit rules are not replayed: the comparison is between
    plain stop/target pairs, with the original time exits."""
    rows = []
    usable = [t for t in trades if t.get("path")]
    if not usable:
        return {"trades": 0, "grid": [], "best": None}
    for s in stops:
        for tg in targets:
            res = []
            for t in usable:
                out = None
                for hi_r, lo_r, close_r in t["path"]:
                    if lo_r <= -s:
                        out = -s
                        break
                    if hi_r >= tg * s:
                        out = tg * s
                        break
                if out is None:
                    out = t["path"][-1][2]
                res.append(out / s - t.get("cost_r", 0) / s)
            rows.append({"stop": s, "target": tg, "avg_r": round(float(np.mean(res)), 4), "win_rate": round(float(np.mean([x > 0 for x in res])), 3)})
    base = next((r for r in rows if r["stop"] == 1.0 and r["target"] == 2.0), None)
    best = max(rows, key=lambda r: r["avg_r"])
    return {"trades": len(usable), "grid": rows, "current": base, "best": best}


def tape_of(regime_frame: Optional[Frame], vix: Optional[Frame] = None, closes: Optional[Dict[str, Dict[int, float]]] = None) -> Optional[Tape]:
    if regime_frame is None or not regime_frame.n:
        return None
    closes = closes or {}
    return Tape(regime_frame, closes.get(regime_frame.symbol), vix, closes.get(vix.symbol) if vix is not None else None)


def run(sd: StrategyDef, frames: Dict[str, Frame], cfg: Optional[BtConfig] = None, regime_frame: Optional[Frame] = None, leakage: bool = True,
        vix: Optional[Frame] = None, closes: Optional[Dict[str, Dict[int, float]]] = None, tape: Optional[Tape] = None,
        sessions: Optional[Sequence[int]] = None) -> dict:
    """regime_frame: the Nifty's bars (intraday: 5-minute, as live); vix: India VIX's bars; closes: official closes
    by symbol and IST day (daily candles)."""
    cfg = cfg or BtConfig()
    tape = tape or tape_of(regime_frame, vix, closes)
    trades: List[dict] = []
    counts: dict = {}
    for f in frames.values():
        trades += simulate(sd, f, cfg, tape, counts, (closes or {}).get(f.symbol))
    trades.sort(key=lambda t: t["entry_time"])
    res = score(trades, cfg.seed, cfg.capital, sessions if sessions is not None else sessions_of(frames, cfg.start_ts))
    res["counts"] = counts
    if leakage:
        res["leakage"] = leakage_check(sd, frames, start_ts=cfg.start_ts)
        judge_leakage(res)
    if sd.live_only or any(t in regimes.LIVE_TAGS for t in sd.require_tags):
        res["note"] = "uses live-only facts or tags: the past cannot show them, so this backtest ignores those parts"
    res["hindsight"] = hindsight(trades)
    res["sample"] = [{k: v for k, v in t.items() if k not in ("path", "snapshot")} for t in trades[-200:]]
    res["_trades"] = trades  # full records (with snapshots and paths) for the learner; not sent to the dashboard
    return res
