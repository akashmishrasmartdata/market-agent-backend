"""
Backtests a strategy on past intraday bars, the way the agent would have traded it: the signal at a bar's close, the
entry at the next bar's open plus slippage, the stop and target checked inside every later bar (when both fall in one
bar the stop is assumed hit first), a gap through the stop filled at the open, the trailing stop moved at closes, and
every position closed by 15:20. Charges are those of an intraday trade (costs.py). Each trade keeps its path in R, so
the learner can ask afterwards what another stop or target would have done.

The verdict is strict: a strategy is "validated" only when it has enough trades, its average trade after costs is above
zero with 90% confidence, its profit factor is at least 1.1 and the later (out-of-sample) part also made money.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from . import costs, regime as regimes
from .indicators import Frame, snapshot
from .strategy import StrategyDef

EOD_MINUTE = 15 * 60 + 20  # positions are closed by 15:20 IST
LAST_ENTRY_MINUTE = 15 * 60 + 10
MAX_PATH = 400


@dataclass
class BtConfig:
    capital: float = 1_000_000
    risk_pct: float = 0.5  # of capital per trade
    max_position_pct: float = 10.0  # of capital per position
    slippage_bps: float = 3.0  # per side, includes half the spread
    segment: str = "equity_intraday"
    lot_size: int = 1
    seed: int = 7


def _f(x: float, d: int = 4) -> float:
    return round(float(x), d)


def _size(cfg: BtConfig, entry: float, risk_per_unit: float) -> int:
    by_risk = cfg.capital * cfg.risk_pct / 100 / risk_per_unit
    by_cap = cfg.capital * cfg.max_position_pct / 100 / entry
    q = int(min(by_risk, by_cap) // cfg.lot_size * cfg.lot_size)
    return max(q, 0)


def simulate(sd: StrategyDef, f: Frame, cfg: BtConfig, regime_at: Optional[Dict[int, str]] = None, tags_at: Optional[Dict[int, List[str]]] = None,
             counts: Optional[dict] = None) -> List[dict]:
    """All trades of one strategy on one instrument's bars. Intraday strategies: entries before 15:10, every position
    closed by 15:20. Swing strategies (daily bars): held up to max_hold_days, delivery charges."""
    trades: List[dict] = []
    if f.n < 60:
        return trades
    counts = counts if counts is not None else {}
    intraday = not sd.swing
    segment = cfg.segment if intraday else "equity_delivery"
    sig = sd.signals(f)
    exits = {s: sd.exit_signal(f, s) for s in sd.sides()}
    atr = f.get("atr", {"period": 14})
    slip = cfg.slippage_bps / 10000
    so = sd.scale_out
    i = 0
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
        reg = (regime_at or {}).get(int(f.t[i]), "uncertain") if regime_at is not None else None
        if reg is not None and regimes.allows(reg, side, list(sd.regimes), sd.counter_trend):
            i += 1
            continue
        if tags_at is not None and (sd.require_tags or sd.avoid_tags):
            tags = tags_at.get(int(f.t[i]), [])
            # Live-only tags (turbulent, anomaly, event) are unknown in the past: a rule needing one is not held against it.
            req = [t for t in sd.require_tags if t in regimes.COMPUTED_TAGS]
            if any(t not in tags for t in req) or any(t in tags for t in sd.avoid_tags if t in regimes.COMPUTED_TAGS):
                i += 1
                continue
        sgn = 1 if side == "long" else -1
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
        else:
            entry = f.open[e] * (1 + sgn * slip)
        stop, target, why = sd.levels(f, i, side, entry)
        if stop is None:
            i += 1
            continue
        risk = sgn * (entry - stop)
        if sgn * (target - entry) < sd.min_rr * risk * 0.999:
            i += 1
            continue
        qty = _size(cfg, entry, risk)
        if qty <= 0:
            i += 1
            continue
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
            if (intraday and held >= sd.max_hold_minutes) or (not intraday and held >= sd.max_hold_days):
                exit_px, reason = c * (1 - sgn * slip), "time"
                break
            cur_stop = sd.trail(f, j, side, entry, cur_stop, risk, best, float(atr[i]))
        else:
            j = n - 1
            exit_px, reason = f.close[j] * (1 - sgn * slip), "data end"
        gross = sgn * (exit_px - entry) * qty + sum(x["gross"] for x in partials)
        fees = costs.round_trip(segment, side, entry * qty0, exit_px * qty + sum(x["price"] * x["qty"] for x in partials))
        net = gross - fees
        risk_rupees = risk * qty0
        mfe = max((p_[0] for p_ in path), default=0.0)
        mae = min((p_[1] for p_ in path), default=0.0)
        trades.append({
            "symbol": f.symbol, "side": side, "signal_time": int(f.t[i]), "entry_time": int(f.t[e]), "exit_time": int(f.t[j]) + f.interval * 60,
            "entry": _f(entry), "stop": _f(stop), "target": _f(target), "exit": _f(exit_px), "reason": reason, "qty": int(qty0),
            "gross": _f(gross, 2), "charges": _f(fees, 2), "net": _f(net, 2), "r": _f(net / risk_rupees), "risk_rupees": _f(risk_rupees, 2),
            "mfe_r": _f(mfe, 3), "mae_r": _f(mae, 3),
            "minutes": (int(f.minute[j] + f.interval - entry_min) if f.day[j] == f.day[e] else None) if intraday else None,
            "days": None if intraday else int(j - e + 1), "partial": bool(partials),
            "regime": reg, "entry_minute": int(entry_min), "snapshot": snapshot(f, i), "path": path, "cost_r": _f(fees / risk_rupees),
            "entry_type": sd.entry.type,
        })
        i = max(j, i + 1)  # one position at a time per instrument
    return trades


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


def risk_metrics(trades: List[dict], capital: float = 1_000_000) -> dict:
    """Risk-adjusted returns from the day-by-day P&L (by exit day): Sharpe, Sortino, expectancy, win/loss sizes."""
    r = np.array([t["r"] for t in trades])
    net = np.array([t["net"] for t in trades])
    days: Dict[int, float] = {}
    for t in trades:
        d = int((t["exit_time"] + 19800) // 86400)
        days[d] = days.get(d, 0.0) + t["net"]
    daily = np.array(list(days.values())) / capital
    sd = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    down = daily[daily < 0]
    dsd = float(np.sqrt((down ** 2).mean())) if len(down) else 0.0
    wins, losses = r[r > 0], r[r <= 0]
    avg_win = float(wins.mean()) if len(wins) else None
    avg_loss = float(losses.mean()) if len(losses) else None
    return {
        "sharpe": round(float(daily.mean() / sd * math.sqrt(252)), 2) if sd > 0 else None,
        "sortino": round(float(daily.mean() / dsd * math.sqrt(252)), 2) if dsd > 0 else None,
        "days_traded": len(daily), "worst_day_rupees": round(float(min(days.values())), 2) if days else None,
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
    removed, and a Monte Carlo of the trade order (drawdown and the chance of ending down)."""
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
        ends.append(float(eq[-1]))
    return {
        "costs_doubled": {"avg_r": round(float((r - cost).mean()), 4)},
        "slippage_plus_5bps": {"avg_r": round(float((r - extra_slip).mean()), 4)},
        "without_best_5pct": {"avg_r": round(float(trimmed.mean()), 4), "removed": k},
        "monte_carlo": {"runs": runs, "drawdown_r_95": round(float(np.percentile(dds, 5)), 3), "drawdown_r_median": round(float(np.median(dds)), 3),
                        "chance_of_ending_down": round(float(np.mean(np.array(ends) < 0)), 3)},
    }


def leakage_check(sd: StrategyDef, frames: Dict[str, Frame], samples: int = 25, seed: int = 7) -> dict:
    """Point-in-time check against look-ahead: for a sample of past signals, the strategy is run again on the bars up
    to the signal bar ONLY; the same signal (and the same stop and target) must appear. A difference means some rule
    used a later bar."""
    rng = np.random.default_rng(seed)
    cands = []
    for sym, f in frames.items():
        if f.n < 80:
            continue
        sig = sd.signals(f)
        for side in sd.sides():
            for i in np.flatnonzero(sig[side]):
                if i >= 60:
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


def score(trades: List[dict], seed: int = 7, capital: float = 1_000_000) -> dict:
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
    out.update(risk_metrics(trades, capital))
    out["walk_forward"] = walk_forward(r)
    out["stress"] = stress(trades, seed)
    lo, hi = ci
    oos = out["out_of_sample"]["avg_r"]
    doubled = out["stress"]["costs_doubled"]["avg_r"]
    if n < 20:
        verdict, why = "too_few", f"Only {n} trades: too few to judge. Test more instruments or a longer period, or paper-test it live."
    elif hi is not None and hi < 0:
        verdict, why = "losing", f"Loses after charges: the average trade is {r.mean():+.2f}R and even its 90% best case ({hi:+.2f}R) is below zero."
    elif n >= 30 and lo is not None and lo > 0 and pf >= 1.1 and (oos or 0) > 0 and (doubled or 0) > 0:
        verdict, why = "validated", (f"Made money after charges with 90% confidence ({lo:+.2f}R to {hi:+.2f}R a trade), profit factor {pf:.2f}, "
                                     f"the later part also made money, and it still did with charges doubled ({doubled:+.2f}R).")
    elif n >= 30 and lo is not None and lo > 0 and pf >= 1.1 and (oos or 0) > 0:
        verdict, why = "unproven", f"Made money after charges ({r.mean():+.2f}R a trade) but not with charges doubled ({doubled:+.2f}R): too thin an edge to trust."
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


def run(sd: StrategyDef, frames: Dict[str, Frame], cfg: Optional[BtConfig] = None, regime_frame: Optional[Frame] = None, leakage: bool = True) -> dict:
    cfg = cfg or BtConfig()
    regime_at = regimes.by_time(regime_frame) if regime_frame is not None else None
    tags_at = regimes.tags_by_time(regime_frame) if regime_frame is not None else None
    trades: List[dict] = []
    counts: dict = {}
    for f in frames.values():
        trades += simulate(sd, f, cfg, regime_at, tags_at, counts)
    trades.sort(key=lambda t: t["entry_time"])
    res = score(trades, cfg.seed, cfg.capital)
    res["counts"] = counts
    if leakage:
        res["leakage"] = leakage_check(sd, frames)
    if sd.live_only or any(t in regimes.LIVE_TAGS for t in sd.require_tags):
        res["note"] = "uses live-only facts or tags: the past cannot show them, so this backtest ignores those parts"
    res["hindsight"] = hindsight(trades)
    res["sample"] = [{k: v for k, v in t.items() if k not in ("path", "snapshot")} for t in trades[-200:]]
    res["_trades"] = trades  # full records (with snapshots and paths) for the learner; not sent to the dashboard
    return res
