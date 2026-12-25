"""
Whether the backtests and replays can be trusted, from what really happened in paper trading:

- live vs backtest: each strategy's paper trades (and replayed ones) of its current rules against the backtest of
  those rules. A backtest that paper trading keeps falling short of is too hopeful (fills, charges, or a market it
  did not see), and says so.
- replay vs live: a replayed day against the live trades of that day, trade by trade (same strategy, stock and side,
  entered within one bar plus two minutes of each other): how far apart the entries were, the results in R and the
  exits, and the trades only one of them took.

Paper trades only: nothing here places or changes an order.
"""

from __future__ import annotations

import statistics
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional

import numpy as np
from sqlalchemy import select

from .. import db
from .backtest import _bootstrap
from .history import aware, ist_start

MIN_TRADES = 10  # paper trades of a strategy's current rules needed before they are compared with its backtest
MATCH_SLACK_S = 120  # a replayed and a live entry within one bar plus this are the same trade
TF_MINUTES = {"1m": 1, "3m": 3, "5m": 5, "10m": 10, "15m": 15, "30m": 30, "1h": 60, "1d": 375}


def outcome(rs: List[float], seed: int = 7) -> dict:
    """Trades, average R, win rate and the 90% range of the average (bootstrap) of a list of results in R."""
    if not rs:
        return {"trades": 0, "avg_r": None, "win_rate": None, "ci90": [None, None]}
    a = np.asarray(rs, dtype=float)
    return {"trades": len(rs), "avg_r": round(float(a.mean()), 4), "win_rate": round(float((a > 0).mean()), 3), "ci90": _bootstrap(a, seed)}


def judge(got: dict, bt_avg: Optional[float], what: str = "Paper trading") -> tuple:
    """(verdict, why) of paper results against the backtest's average trade."""
    n = got["trades"]
    if bt_avg is None:
        return "no_backtest", "Not backtested since its rules last changed: run its backtest to compare."
    if n < MIN_TRADES:
        return "too_few", f"{n} trade{'s' if n != 1 else ''} of these rules so far; {MIN_TRADES} are needed to compare with the backtest."
    lo, hi = got["ci90"]
    avg = got["avg_r"]
    if hi is not None and hi < bt_avg:
        return "worse", (f"{what} is doing worse than the backtest: even its 90% best case ({hi:+.2f}R a trade) is below the backtest's "
                         f"{bt_avg:+.2f}R. The backtest is too hopeful for these rules: trust its numbers less and size them down.")
    if lo is not None and lo > bt_avg:
        return "better", f"{what} is doing better than the backtest ({avg:+.2f}R a trade, 90%: {lo:+.2f}R to {hi:+.2f}R, against {bt_avg:+.2f}R)."
    return "in_line", f"In line with the backtest: {avg:+.2f}R a trade (90%: {lo:+.2f}R to {hi:+.2f}R) against the backtest's {bt_avg:+.2f}R."


APART = ("option", "future")  # a backtest runs on the underlying's bars: an option's or a future's result is never compared with it


def live_vs_backtest(strategies: Iterable[dict], samples: Iterable[dict]) -> List[dict]:
    """strategies: {id, name, version, backtest}; samples: the learning samples (source, strategy, strategy_version, r,
    instrument). Only samples of each strategy's current version count (older rules are another strategy); as the
    engine's own check (Trader._maybe_pause), a sample from before versions were kept counts as version 1. The backtest
    is of the underlying (a stock's or the index's bars): only the samples traded on it (instrument equity, or not
    recorded) are compared with it; the options' and the futures' results are shown apart (by_instrument), never
    compared (an underlying's result is no evidence of an option's)."""
    by: Dict[tuple, List[float]] = {}
    apart: Dict[tuple, List[float]] = {}
    for s in samples:
        if s.get("source") in ("live", "replay") and s.get("r") is not None:
            v = s.get("strategy_version")
            k = (s.get("strategy"), "1" if v is None else str(v), s["source"])
            if s.get("instrument") in APART:
                apart.setdefault(k + (s["instrument"],), []).append(float(s["r"]))
            else:
                by.setdefault(k, []).append(float(s["r"]))
    out = []
    for st in strategies:
        cur = "1" if st.get("version") is None else str(st["version"])
        bt = st.get("backtest") or {}
        bt_avg = bt.get("avg_r") if bt.get("trades") else None
        row = {"strategy": st["id"], "name": st.get("name") or st["id"], "version": st.get("version"),
               "backtest": {"verdict": bt.get("verdict"), "trades": bt.get("trades"), "avg_r": bt_avg, "win_rate": bt.get("win_rate"),
                            "ci90": bt.get("avg_r_ci90"), "at": bt.get("at")} if bt else None}
        for src, what in (("live", "Paper trading"), ("replay", "Replay")):
            got = outcome(by.get((st["id"], cur, src), []))
            got["verdict"], got["why"] = judge(got, bt_avg, what)
            row[src] = got
        row["by_instrument"] = {}
        for inst in APART:
            for src in ("live", "replay"):
                rs = apart.get((st["id"], cur, src, inst))
                if rs:
                    got = outcome(rs)
                    got["verdict"] = "not_compared"
                    got["why"] = (f"{len(rs)} {inst} trade{'s' if len(rs) != 1 else ''} ({src}): shown apart, never compared with the backtest of "
                                  "the underlying (its result is no evidence of the " + inst + "'s)")
                    row["by_instrument"].setdefault(inst, {})[src] = got
        out.append(row)
    rank = {"worse": 0, "better": 1, "in_line": 2, "too_few": 3, "no_backtest": 4}
    return sorted(out, key=lambda r: (rank.get(r["live"]["verdict"], 5), -r["live"]["trades"], r["name"]))


def trade_row(t: db.TradingTrade) -> dict:
    e = aware(t.entry_time)
    return {"id": t.id, "strategy": t.strategy_id, "strategy_name": t.strategy_name, "underlying": t.underlying, "side": t.side,
            "instrument": t.instrument, "timeframe": t.timeframe, "entry_ts": e.timestamp() if e else None, "watch_entry": t.watch_entry,
            "r": t.r, "net": t.net, "exit_reason": t.exit_reason, "status": t.status}


def match_day(live: List[dict], replay: List[dict]) -> dict:
    """Pairs each replayed trade with the nearest unmatched live trade of the same strategy, stock and side entered
    within one bar plus MATCH_SLACK_S; what is left took a trade only one of them did."""
    pairs = []
    used: set = set()
    for rt in sorted(replay, key=lambda t: t["entry_ts"] or 0):
        slack = TF_MINUTES.get(rt["timeframe"], 5) * 60 + MATCH_SLACK_S
        best = None
        for lt in live:
            if lt["id"] in used or (lt["strategy"], lt["underlying"], lt["side"]) != (rt["strategy"], rt["underlying"], rt["side"]):
                continue
            gap = abs((rt["entry_ts"] or 0) - (lt["entry_ts"] or 0))
            if gap <= slack and (best is None or gap < best[0]):
                best = (gap, lt)
        if best is None:
            continue
        lt = best[1]
        used.add(lt["id"])
        same_kind = lt["instrument"] == rt["instrument"]
        bps = (rt["watch_entry"] / lt["watch_entry"] - 1) * 1e4 if lt["watch_entry"] else None
        r_diff = rt["r"] - lt["r"] if same_kind and rt["r"] is not None and lt["r"] is not None else None
        pairs.append({"strategy": rt["strategy_name"], "symbol": rt["underlying"], "side": rt["side"], "live_id": lt["id"], "replay_id": rt["id"],
                      "entry_gap_s": round((rt["entry_ts"] or 0) - (lt["entry_ts"] or 0)), "entry_diff_bps": None if bps is None else round(bps, 1),
                      "live_r": lt["r"], "replay_r": rt["r"], "r_diff": None if r_diff is None else round(r_diff, 3),
                      "live_exit": lt["exit_reason"], "replay_exit": rt["exit_reason"], "same_exit": lt["exit_reason"] == rt["exit_reason"],
                      "instruments": None if same_kind else f"live {lt['instrument']}, replay {rt['instrument']}"})
    matched_replay = {p["replay_id"] for p in pairs}
    only_live = [t for t in live if t["id"] not in used]
    only_replay = [t for t in replay if t["id"] not in matched_replay]
    bps = [abs(p["entry_diff_bps"]) for p in pairs if p["entry_diff_bps"] is not None]
    diffs = [p["r_diff"] for p in pairs if p["r_diff"] is not None]
    total = len(pairs) + len(only_live) + len(only_replay)
    agree = len(pairs) / total if total else None
    summary = {
        "live_trades": len(live), "replay_trades": len(replay), "matched": len(pairs), "only_live": len(only_live), "only_replay": len(only_replay),
        "agreement": None if agree is None else round(agree, 3),
        "median_entry_diff_bps": round(statistics.median(bps), 1) if bps else None,
        "avg_r_diff": round(sum(diffs) / len(diffs), 3) if diffs else None,
        "same_exit": round(sum(p["same_exit"] for p in pairs) / len(pairs), 3) if pairs else None,
        "live_r": round(sum(t["r"] for t in live if t["r"] is not None), 3), "replay_r": round(sum(t["r"] for t in replay if t["r"] is not None), 3),
    }
    if not live:
        verdict, why = "no_live", "This agent took no live paper trade that day, so there is nothing to compare the replay with."
    elif not replay:
        verdict, why = "differs", f"Live took {len(live)} trades that day; the replay took none."
    elif agree >= 0.7 and (summary["avg_r_diff"] is None or abs(summary["avg_r_diff"]) <= 0.3):
        verdict, why = "close", (f"The replay took {len(pairs)} of the same trades as live ({agree:.0%} agree)"
                                 + (f", entries {summary['median_entry_diff_bps']:.1f} bps apart at the median" if bps else "")
                                 + (f", results {summary['avg_r_diff']:+.2f}R apart on average" if diffs else "") + ".")
    else:
        verdict, why = "differs", (f"Only {len(pairs)} trades matched ({agree:.0%} agree): live alone took {len(only_live)}, the replay alone {len(only_replay)}"
                                   + (f"; matched results {summary['avg_r_diff']:+.2f}R apart on average" if diffs else "") + ".")
    return {"verdict": verdict, "why": why, "summary": summary, "pairs": pairs,
            "only_live": [_brief(t) for t in only_live], "only_replay": [_brief(t) for t in only_replay],
            "limits": ("A replay cannot know that day's market breadth, the LLM's notes or news as they came; it trades index futures "
                       "where live may have bought options, and its fills come from 1-minute bars, not the order book.")}


def _brief(t: dict) -> dict:
    return {k: t[k] for k in ("strategy_name", "underlying", "side", "instrument", "entry_ts", "watch_entry", "r", "exit_reason")}


async def replay_vs_live(agent_id: str, run: dict) -> dict:
    """match_day for a finished replay run (manager.replay_runs) and the agent's live trades of the same day."""
    day = date.fromisoformat(run["day"])
    start = ist_start(day)
    async with db.sessions()() as s:
        rep = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.agent_id == agent_id, db.TradingTrade.mode == f"replay:{run['id']}"))).scalars().all()
        live = (await s.execute(select(db.TradingTrade).where(db.TradingTrade.agent_id == agent_id, db.TradingTrade.mode == "live",
                                                              db.TradingTrade.entry_time >= start, db.TradingTrade.entry_time < start + timedelta(days=1)))).scalars().all()
    out = match_day([trade_row(t) for t in live], [trade_row(t) for t in rep])
    out.update({"run": run["id"], "day": run["day"]})
    return out
