"""
The trade history: every trade the auto traders took, grouped by Indian trading day with each day's totals, and one
trade's full report in plain words: why it was taken, why it was closed, what it made or lost, and its timeline
(the decision, the orders and their fills, the entries and exits the trader logged).

Everything here is read from what the trader already saved with the trade (decision, review, track); nothing is
recomputed or guessed.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def aware(dt: Optional[datetime]) -> Optional[datetime]:
    """A time with its zone (MongoDB gives UTC times back without one)."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def ist_day(dt: Optional[datetime]) -> Optional[date]:
    dt = aware(dt)
    return None if dt is None else dt.astimezone(IST).date()


def ist_start(d: date) -> datetime:
    """Midnight IST of that day, in UTC."""
    return datetime.combine(d, time(0, 0), tzinfo=IST).astimezone(timezone.utc)


def _r(x: Optional[float], n: int = 2) -> Optional[float]:
    return None if x is None else round(float(x), n)


def summary(trades: Iterable[dict]) -> dict:
    """Totals of trade rows (as the API gives them): counts, win rate, money, best and worst."""
    rows = list(trades)
    closed = [t for t in rows if t["status"] == "closed"]
    nets = [t["net"] or 0.0 for t in closed]
    wins = [x for x in nets if x > 0]
    losses = [x for x in nets if x < 0]
    rs = [t["r"] for t in closed if t.get("r") is not None]
    return {
        "trades": len(rows),
        "closed": len(closed),
        "open": len(rows) - len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": _r(len(wins) / len(closed), 3) if closed else None,
        "net": _r(sum(nets)),
        "gross": _r(sum((t["gross"] or 0.0) for t in closed)),
        "charges": _r(sum((t["charges"] or 0.0) for t in closed)),
        "avg_win": _r(sum(wins) / len(wins)) if wins else None,
        "avg_loss": _r(sum(losses) / len(losses)) if losses else None,
        "best": _r(max(nets)) if nets else None,
        "worst": _r(min(nets)) if nets else None,
        "avg_r": _r(sum(rs) / len(rs)) if rs else None,
    }


def by_day(trades: List[dict]) -> List[dict]:
    """Trade rows grouped by the IST day they were entered, newest day first, trades in time order within a day."""
    days: Dict[str, List[dict]] = {}
    for t in trades:
        days.setdefault(t["day"], []).append(t)
    out = []
    for d in sorted(days, reverse=True):
        rows = sorted(days[d], key=lambda t: t["entry_time"] or "")
        out.append({"day": d, "summary": summary(rows), "trades": rows})
    return out


# --- one trade in words -----------------------------------------------------------------------------------------------


def _rs(x: Optional[float], d: int = 2) -> str:
    if x is None:
        return "—"
    sign = "−" if x < 0 else ""
    return f"{sign}₹{abs(x):,.{d}f}"


def _signed_rs(x: float, d: int = 0) -> str:
    return ("+" if x > 0 else "") + _rs(x, d)


def _px(x: Optional[float]) -> str:
    return "—" if x is None else f"{x:,.2f}"


def _clock(epoch: Any) -> Optional[str]:
    try:
        return datetime.fromtimestamp(float(epoch), IST).strftime("%H:%M")
    except (TypeError, ValueError, OSError):
        return None


def _first_up(text: str) -> str:
    """Capital first letter, the rest as it is (str.capitalize would turn NIFTY into nifty)."""
    return text[:1].upper() + text[1:]


def _watched(t) -> str:
    """Whose price the stop and target are on (an option's are on its futures or index)."""
    if t.instrument == "option" and t.underlying:
        return f"the {t.underlying} price"
    return "the price"


def _held_minutes(t) -> Optional[int]:
    if t.entry_time is None or t.exit_time is None:
        return None
    return max(0, round((aware(t.exit_time) - aware(t.entry_time)).total_seconds() / 60))


def explain_exit(t) -> str:
    """Why the trade was closed, from its exit reason and the levels it had."""
    d, rules = t.decision or {}, (t.decision or {}).get("rules") or {}
    reason = (t.exit_reason or "").strip()
    who = _watched(t)
    down = t.side == "long"  # a long is stopped when the price falls, a short when it rises
    track = t.track or {}
    if t.status != "closed":
        return f"Still open: the stop is at {_px(t.cur_stop)} and the target at {_px(t.target)} on {who}."
    if reason.startswith("early exit"):
        last = next((x for x in reversed(track.get("manage") or []) if x.get("do") == "exit"), None)
        why = (last or {}).get("why") or reason[len("early exit: "):]
        return (f"The trade was checked against its plan every minute and closed early, before the stop at {_px(t.cur_stop)}: {why}. "
                f"Waiting for the stop would have risked the full {_rs(t.risk_rupees, 0)}.")
    if reason == "stop":
        how = f" ({rules['stop']})" if rules.get("stop") else ""
        return (
            f"{_first_up(who)} {'fell' if down else 'rose'} to the stop at {_px(t.cur_stop)}, set at entry{how}, so the trade "
            f"was closed. The stop is there to keep a loss near the planned risk of {_rs(t.risk_rupees, 0)}."
        )
    if reason == "stop (gap)":
        return (
            f"{_first_up(who)} jumped past the stop at {_px(t.cur_stop)} from one minute to the next, so the trade was closed at "
            f"the first price after it ({_px(t.exit_price)}), a little worse than the stop."
        )
    if reason == "trailing stop":
        how = f" ({rules['trailing']})" if rules.get("trailing") else ""
        best = track.get("mfe_r")
        moved = f" (at best {best:+.2f}R)" if isinstance(best, (int, float)) else ""
        return (
            f"The trade first moved its way{moved}, so the stop was moved behind the price to protect the gain{how}: from "
            f"{_px(t.stop)} to {_px(t.cur_stop)}. {_first_up(who)} then came back to the moved stop and the trade was closed."
        )
    if reason == "target":
        ext = int((track.get("plan") or {}).get("ext") or 0)
        if ext:
            return (f"{_first_up(who)} reached its first target and the trend was still strong, so the target was moved further "
                    f"{ext} time{'s' if ext > 1 else ''} (the stop locking profit each time); it then reached the final target at {_px(t.target)}.")
        how = f" ({rules['target']})" if rules.get("target") and not d.get("plan") else f" (1:{d['rr']:g}, chosen by the trade plan)" if d.get("plan") and isinstance(d.get("rr"), (int, float)) else ""
        return f"{_first_up(who)} reached the target at {_px(t.target)}{how}, so the profit was taken."
    if reason == "target (gap)":
        return f"{_first_up(who)} jumped past the target at {_px(t.target)}, so the trade was closed at {_px(t.exit_price)}, a little better than the target."
    if reason == "exit rule":
        rule = rules.get("exit_long_when" if t.side == "long" else "exit_short_when")
        return f"The strategy's own exit rule fired{': ' + rule if rule else ''}. The trade was closed before the stop or the target was reached."
    if reason == "time":
        hold = (track.get("plan") or {}).get("hold") or d.get("max_hold")
        within = f" within the planned holding time ({hold:g} minutes)" if isinstance(hold, (int, float)) else " in the time the strategy allows"
        return f"Neither the stop nor the target was reached{within}, so the trade was closed at the market price."
    if "backend was down" in reason:
        return ("The backend was not running at the 15:20 square-off, so the trade was closed at the square-off's price from Upstox's "
                "1-minute bars of that day (a stop or target the bars show before it would have come first).")
    if reason.startswith("square-off"):
        return "Intraday trades are all closed before the market closes (the 15:20 square-off), and this one was still open then."
    if reason == "kill switch":
        return "The kill switch was turned on, which closes every open trade at once."
    if reason == "closed by hand":
        return "It was closed by hand from the dashboard."
    if reason.startswith("closed late"):
        return "The backend was not running at the 15:20 square-off, so the trade was closed as soon as it was back."
    return f"Closed: {reason}." if reason else "Closed."


def explain_result(t) -> Optional[str]:
    if t.status != "closed" or t.net is None:
        return None
    word = "made" if t.net > 0 else "lost" if t.net < 0 else "came out flat:"
    money = _rs(abs(t.net), 0) if t.net else "₹0"
    charges = f" after {_rs(t.charges, 0)} of charges (brokerage, taxes, exchange fees)" if t.charges else ""
    text = f"It {word} {money}{charges}."
    if t.r is not None and t.risk_rupees:
        text += f" That is {t.r:+.2f}R: {abs(t.r):.2f} times the planned risk of {_rs(t.risk_rupees, 0)}."
    track = t.track or {}
    best, worst = track.get("mfe_r"), track.get("mae_r")
    if isinstance(best, (int, float)) and isinstance(worst, (int, float)):
        text += f" While open it was at best {best:+.2f}R and at worst {worst:+.2f}R."
    held = _held_minutes(t)
    if held is not None:
        text += f" Held {held} minute{'s' if held != 1 else ''}."
    return text


def explain_entry(t) -> List[str]:
    """Why it was taken: the signal, the scan, the market, the models and the learning, the size, the checks."""
    d = t.decision or {}
    rules = d.get("rules") or {}
    out: List[str] = []
    at = _clock(d.get("at"))
    rule = rules.get("buy_when" if t.side == "long" else "sell_short_when")
    action = "buy" if t.side == "long" else "sell short"
    held = ""
    if t.instrument == "option":
        held = f" It bought the {'call' if t.side == 'long' else 'put'} option {t.symbol} for it."
    elif t.instrument == "future":
        held = f" It traded the future {t.symbol} for it."
    out.append(
        f"The strategy \"{t.strategy_name}\" ({t.timeframe} candles) said {action} {t.underlying or t.symbol}"
        f"{' at ' + at if at else ''}{': ' + rule if rule else ''}.{held}"
    )
    sc = d.get("scanner") or {}
    if isinstance(sc, dict) and sc.get("score") is not None:
        parts = sc.get("parts") or {}
        top = ", ".join(f"{k} {v:g}" for k, v in sorted(parts.items(), key=lambda kv: -float(kv[1] or 0))[:3] if isinstance(v, (int, float)))
        extra = []
        if isinstance(sc.get("change_pct"), (int, float)):
            extra.append(f"{sc['change_pct']:+.2f}% on the day")
        if isinstance(sc.get("rvol_day"), (int, float)):
            extra.append(f"volume {sc['rvol_day']:.2f}× normal")
        out.append(f"The Nifty 500 scan scored it {sc['score']:g} out of 100{' (strongest: ' + top + ')' if top else ''}{'; ' + ', '.join(extra) if extra else ''}.")
    rd = d.get("regime_detail") or {}
    regime = rd.get("regime") or d.get("regime")
    if regime:
        bits = [f"The market looked {regime}"]
        vix = rd.get("vix") or {}
        if isinstance(vix.get("value"), (int, float)):
            bits.append(f"India VIX {vix['value']:g}" + (f" ({vix['change_pct']:+.1f}%)" if isinstance(vix.get("change_pct"), (int, float)) else ""))
        out.append(", ".join(bits) + ".")
        if rd.get("event"):
            out.append(f"Event nearby: {rd['event']}.")
    models = d.get("models") or {}
    if isinstance(models.get("prob_up"), (int, float)):
        p = models["prob_up"]
        out.append(f"The AI models gave a {round(p * 100)}% chance of the price going up{' (for a long that is support)' if (p >= 0.5) == (t.side == 'long') else ' (against the trade; the rules decided)'}.")
    lr = d.get("learner") or {}
    if lr.get("why"):
        out.append(f"Past trades like it: {lr['why']}.")
    al = d.get("allocation") or {}
    if al.get("why"):
        out.append(f"This strategy's record: {al['why']}.")
    size = f"It took {t.qty}"
    if t.lot and t.lot > 1:
        lots = round(t.qty / t.lot)
        size += f" ({lots} lot{'s' if lots != 1 else ''} of {t.lot})"
    size += f" at {_rs(t.entry_price)}, risking {_rs(t.risk_rupees, 0)} if the stop at {_px(t.stop)} was hit; target {_px(t.target)}"
    if isinstance(d.get("rr"), (int, float)):
        size += f" (reward to risk 1:{d['rr']:.2f})"
    out.append(size + ".")
    st = d.get("stock_trend") or {}
    if st.get("own"):
        out.append(f"The market was moving the other way, but {t.underlying or t.symbol} was in its own {st['own']} trend"
                   + (f" ({abs(st['rs']):.1f}% {'weaker' if t.side == 'short' else 'stronger'} than the Nifty)" if isinstance(st.get("rs"), (int, float)) else "")
                   + ", so it was traded on that at smaller size.")
    pl = d.get("plan") or {}
    if pl.get("target_r"):
        why = "; ".join(pl.get("reasons") or []) or "nothing stood out either way"
        out.append(f"The trade plan set a 1:{pl['target_r']:g} target and up to {pl.get('hold')} minutes (setup grade {pl.get('grade')}: {why})."
                   + (f" Win chance at that target: {pl['p_win']:.0%} from {pl['p_source']}." if isinstance(pl.get("p_win"), (int, float)) else ""))
    checks = d.get("checks") or []
    if checks:
        failed = [c for c in checks if not c.get("ok")]
        out.append(f"All {len(checks)} risk checks passed." if not failed else f"{len(checks) - len(failed)} of {len(checks)} risk checks passed ({', '.join(c.get('check', '') for c in failed)} did not).")
    return out


def timeline(t, orders: List[Any], events: List[Any]) -> List[dict]:
    """The trade's moments in time order: the decision, each order and its fill, what the trader logged."""
    items: List[dict] = []
    d = t.decision or {}
    try:
        at = datetime.fromtimestamp(float(d["at"]), timezone.utc)
    except (KeyError, TypeError, ValueError, OSError):
        at = None
    if at is not None:
        items.append({"at": at, "kind": "signal", "text": f"{t.strategy_name}: {'buy' if t.side == 'long' else 'sell short'} signal on {t.underlying or t.symbol}"})
    for o in orders:
        filled = f", filled {o.filled_qty} at {_px(o.avg_price)}" if o.filled_qty else ""
        why = f" ({o.reason})" if o.reason else ""
        items.append({"at": aware(o.created_at), "kind": "order", "text": f"{o.purpose.capitalize()} order: {o.side} {o.qty} {o.symbol}, {o.order_type}: {o.status}{filled}{why}"})
    for e in events:
        items.append({"at": aware(e.at), "kind": e.kind, "text": e.message})
    if t.status == "closed" and t.exit_time is not None and not any(i["kind"] == "exit" for i in items):
        items.append({"at": aware(t.exit_time), "kind": "exit", "text": f"Closed at {_px(t.exit_price)} ({t.exit_reason or 'closed'})"})
    items.sort(key=lambda i: (i["at"] is None, i["at"] or datetime.min.replace(tzinfo=timezone.utc)))
    for i in items:
        i["at"] = i["at"].astimezone(timezone.utc).isoformat() if i["at"] else None
    return items


def money(t) -> dict:
    """The P&L split: gross, the charges on each side, net, and the return on the money it used."""
    entry_charges = t.entry_charges or 0.0
    exit_charges = (t.charges - entry_charges) if t.charges is not None else None
    used = t.margin or (t.entry_price * t.qty if t.entry_price and t.qty else 0.0)
    return {
        "gross": _r(t.gross),
        "entry_charges": _r(entry_charges),
        "exit_charges": _r(exit_charges),
        "charges": _r(t.charges),
        "net": _r(t.net),
        "capital_used": _r(used),
        "return_pct": _r(t.net / used * 100, 3) if t.net is not None and used else None,
        "r": _r(t.r),
        "risk_rupees": _r(t.risk_rupees),
    }


def plan_story(t) -> Optional[dict]:
    """The trade plan set at entry and every change made to it while the trade was open."""
    d, track = t.decision or {}, t.track or {}
    p, now = d.get("plan") or {}, track.get("plan") or {}
    changes = []
    for x in track.get("manage") or []:
        try:
            at = datetime.fromtimestamp(float(x.get("at")), timezone.utc).isoformat()
        except (TypeError, ValueError, OSError):
            at = None
        changes.append({"at": at, "do": x.get("do"), "why": x.get("why"), "r": x.get("r"), "stop": x.get("stop"), "target": x.get("target"), "hold": x.get("hold")})
    if not p and not changes:
        return None
    keys = ("target_r", "base_r", "hold", "base_hold", "grade", "score", "reasons", "notes", "p_win", "p_source", "ev_r", "reach_r")
    return {**{k: p.get(k) for k in keys}, "final": {"target_r": now.get("target_r"), "hold": now.get("hold"), "extended": now.get("ext"), "hold_extended": now.get("hold_ext"),
            "cut": now.get("cut")}, "changes": changes, "stock_trend": d.get("stock_trend")}


def data_gap_story(t) -> Optional[str]:
    """What a data gap (no price while it was open, app/trading/gaps.py) did to the trade, if one came."""
    track = t.track or {}
    spans = track.get("gaps") or []
    if not spans and not track.get("price_pending") and not track.get("repriced"):
        return None
    mins = sum(float(g.get("minutes") or 0) for g in spans)
    parts = []
    if spans:
        when = ", ".join(f"{_clock(g.get('from'))}–{_clock(g.get('to'))}" for g in spans[:3])
        parts.append(f"No price could be read for {mins:g} minutes while it was open ({when}): its plan, trailing stop and exit rules did not "
                     "run then, so its result is kept apart from the clean trades in the paper-run results.")
    if track.get("price_pending"):
        parts.append(f"Its exit price is pending: booked for now at {_px(t.exit_price)}, the last price seen, and priced again from Upstox's "
                     "1-minute bars when they can be read. It does not teach the learning until then.")
    elif track.get("repriced"):
        rp = track["repriced"]
        parts.append(f"Its exit was priced from Upstox's 1-minute bars after the gap: {_px(rp.get('price'))} ({rp.get('reason')}) instead of "
                     f"{_px(rp.get('provisional'))}, the last price seen.")
    return " ".join(parts)


def story(t) -> dict:
    return {"taken": explain_entry(t), "exit": explain_exit(t), "result": explain_result(t), "plan": plan_story(t), "data_gap": data_gap_story(t)}


def window(t, pad_minutes: int = 5) -> tuple:
    """The time span to look for the trade's logged events in."""
    start = aware(t.entry_time) - timedelta(minutes=pad_minutes)
    end = (aware(t.exit_time) or datetime.now(timezone.utc)) + timedelta(minutes=pad_minutes)
    return start, end
