"""Continuous optimisation from measured performance (review Phase 10, app/trading/optimize.py): the menu the strategy
language can carry, choosing on the older sessions and checking on the newest only, never taking fewer trades for better
ones, applying a passed change as the next version (or proposing it), following it live and rolling it back, the
evening schedule, and the routes."""

from __future__ import annotations

import time
from datetime import datetime
from types import SimpleNamespace

import pytest

from app import config, db
from app.trading import optimize as opt
from app.trading import store
from app.trading import strategy as strategies
from app.trading.views import IST

from .conftest import KEY, run
from .test_versus import _Mkt, _t

SAT_NOON = datetime(2026, 12, 12, 12, 0, tzinfo=IST).timestamp()  # a Saturday: runs may start
MON_10 = datetime(2026, 12, 14, 10, 0, tzinfo=IST).timestamp()  # the busy hours
MON_1630 = datetime(2026, 12, 14, 16, 30, tzinfo=IST).timestamp()  # after the close


def _days(n: int) -> list:
    return sorted({opt.day_of(_t(d, 0)["entry_time"]) for d in range(n)})


def _trades(days: range, r: float, per_day: int = 3) -> list:
    return [_t(d, r, minute=600 + k) for d in days for k in range(per_day)]


# --- the decision ----------------------------------------------------------------------------------------------------------


def test_a_change_is_chosen_on_the_older_sessions_and_must_hold_up_on_the_newest():
    n = 45  # 30 choose, 15 check
    sessions = _days(n)
    base = _trades(range(n), -0.5)
    holds = _trades(range(n), -0.2)  # better trades every day
    fades = _trades(range(30), -0.1) + _trades(range(30, n), -0.8)  # best while choosing, worse on the newest
    res = opt.decide(base, {"holds": holds, "fades": fades}, sessions)
    assert res["chosen"] == "fades" and res["decision"] == "failed_check"  # the best on the older sessions is the one checked
    assert res["check_sessions"] == 15 and res["check_period"][0] == sessions[30]
    assert res["check"]["avg_r"] == [-0.5, -0.8] and res["check"]["trades"] == [45, 45]  # only the newest sessions
    res = opt.decide(base, {"holds": holds}, sessions)
    assert res["decision"] == "passed" and res["check"]["ok"] and "newest 15 sessions" in res["why"]


def test_fewer_trades_are_not_better_trades():
    sessions = _days(45)
    base = _trades(range(45), -0.5, per_day=4)
    fewer = _trades(range(45), -0.5, per_day=2)  # better days (half the losses), each trade no better
    res = opt.decide(base, {"fewer": fewer}, sessions)
    a = res["candidates"][0]["choose"]
    assert a["paired"]["ci90"][0] > 0 and not a["ok"] and "only fewer trades" in a["why"]
    assert res["decision"] == "nothing_better" and res["chosen"] is None


def test_dropping_trades_at_random_improves_the_days_of_a_losing_strategy_but_not_its_trades():
    import random

    rnd = random.Random(4)
    sessions = _days(45)
    base = [_t(d, rnd.gauss(-0.5, 1.0), minute=600 + k) for d in range(45) for k in range(6)]
    half = [t for t in base if rnd.random() < 0.5]  # any cut of a losing strategy's trades makes its days better
    late = [t for t in base if t["r"] > -1.2]  # the worst trades dropped: better trades
    res = opt.decide(base, {"half": half, "late": late}, sessions)
    by = {c["key"]: c["choose"] for c in res["candidates"]}
    assert by["half"]["paired"]["ci90"][0] > 0 and not by["half"]["ok"] and "only fewer trades" in by["half"]["why"]
    assert by["half"]["per_trade"]["ci90"][0] <= 0 <= by["half"]["per_trade"]["ci90"][1]
    assert by["late"]["ok"] and by["late"]["per_trade"]["ci90"][0] > 0
    assert res["base"]["choose"]["trades"] == 6 * 30 and res["base"]["check"]["trades"] == 6 * 15  # each part its own trades


def test_too_few_sessions_or_trades_decide_nothing():
    res = opt.decide(_trades(range(20), -0.5), {"x": _trades(range(20), 0.5)}, _days(20))
    assert res["decision"] == "too_few_sessions"
    sessions = _days(45)
    rare = [_t(d, 1.0) for d in range(0, 45, 3)]  # 10 trades while choosing
    res = opt.decide(_trades(range(45), -0.5), {"rare": rare}, sessions)
    assert res["decision"] == "nothing_better" and "at least 20" in res["candidates"][0]["choose"]["why"]


def test_an_applied_change_is_judged_on_its_live_trades_against_the_rules_before():
    assert opt.follow_verdict([0.1] * 10, [0.0] * 40, None)[0] == "waiting"
    worse = [-0.6 + 0.01 * (i % 5) for i in range(40)]
    before = [-0.1 + 0.01 * (i % 5) for i in range(40)]
    assert opt.follow_verdict(worse, before, None)[0] == "rollback"
    assert opt.follow_verdict(before, before, None)[0] == "kept"
    # too few trades of the rules before: against what they made in the backtest's checking sessions
    assert opt.follow_verdict(worse, before[:5], -0.2)[0] == "rollback"
    assert opt.follow_verdict(before, before[:5], -0.2)[0] == "kept"


# --- the menu --------------------------------------------------------------------------------------------------------------


def test_the_menu_only_offers_changes_the_strategy_language_carries():
    for key in strategies.BUILTINS:
        sd = strategies.builtin(key)
        if sd.swing or sd.live_only:
            continue
        for k, text, d in opt.menu(sd.model_dump(mode="json")):
            assert strategies.parse(d).model_dump(mode="json") == d, k
    ema = {k: d for k, _, d in opt.menu(strategies.builtin("ema-crossover").model_dump(mode="json"))}
    assert "with_vwap" not in ema  # it already trades on VWAP's side
    assert ema["end_1400"]["session_end"] == "14:00" and ema["stop_x1.5"]["stop"]["value"] == 2.25
    gated = ema["with_supertrend"]["long_entry"]["all"][-1]
    assert gated["left"]["ind"] == "supertrend" and gated["op"] == "gt"
    orb = {k for k, _, _ in opt.menu(strategies.builtin("opening-range-breakout").model_dump(mode="json"))}
    assert not any(k.startswith("end_") or k.startswith("start_") for k in orb)  # 09:30-11:00 already


def test_a_run_backtests_every_change_on_the_same_bars():
    sd = strategies.builtin("ema-crossover")
    res = run(opt.optimize(_Mkt(), sd.model_dump(mode="json"), ["AAA.NS", "BBB.NS"], 60))
    keys = [k for k, _, _ in opt.menu(sd.model_dump(mode="json"))]
    assert res["decision"] in ("passed", "nothing_better", "failed_check", "too_few_sessions")
    if res["decision"] != "too_few_sessions":
        assert sorted(c["key"] for c in res["candidates"]) == sorted(keys)
    assert res["symbols"] == 2


# --- the job ---------------------------------------------------------------------------------------------------------------


def _passed(sid: str, version: int, definition: dict) -> dict:
    return {"decision": "passed", "chosen": "end_1400", "chosen_label": "no new entries after 14:00", "sessions": 45, "check_sessions": 15,
            "check": {"ok": True, "why": "better", "avg_r": [-0.4, -0.2]}, "definitions": {"end_1400": {**definition, "session_end": "14:00"}},
            "at": time.time(), "candidates": []}


@pytest.fixture
def auto_apply(monkeypatch):
    """These tests are about a passing change applied by itself: the server's switch on (OPTIMIZER_AUTO_APPLY). The
    default (off: proposed only) is tested at the end of this file."""
    monkeypatch.setattr(config, "OPTIMIZER_AUTO_APPLY", True, raising=False)


def _job(monkeypatch, busy=None, live_enabled=False):
    async def fake(market, definition, symbols, days, plan, progress):
        return _passed("ema-crossover", 1, definition)

    async def no_run(sid):
        return busy

    monkeypatch.setattr(opt, "optimize", fake)
    monkeypatch.setattr(config, "LIVE_TRADING_ENABLED", live_enabled)
    return opt.Optimizer(SimpleNamespace(market=None), store.Cache(), in_use=lambda: ["ema-crossover", "momentum"], busy=no_run, plan=lambda: None, clock=lambda: SAT_NOON)


async def _version(sid: str) -> tuple:
    async with db.sessions()() as s:
        row = await s.get(db.TradingStrategy, sid)
        return row.version, row.definition


def test_a_passed_change_becomes_the_next_version_and_is_rolled_back_when_live_does_worse(monkeypatch, auto_apply):
    async def go():
        await store.ensure_builtins()
        o = _job(monkeypatch)
        v0, d0 = await _version("ema-crossover")
        await o.start("ema-crossover")
        await o.task
        v1, d1 = await _version("ema-crossover")
        rec = await o.record("ema-crossover")
        # live: the new rules' trades reliably worse than the rules before
        samples = ([{"strategy": "ema-crossover", "strategy_version": v1, "source": "live", "r": -0.6 + 0.01 * (i % 5)} for i in range(35)]
                   + [{"strategy": "ema-crossover", "strategy_version": v0, "source": "replay", "r": -0.1 + 0.01 * (i % 5)} for i in range(35)])
        followed = await o.follow(samples)
        v2, d2 = await _version("ema-crossover")
        return v0, d0, v1, d1, rec, followed, v2, d2, await o.record("ema-crossover")

    v0, d0, v1, d1, rec, followed, v2, d2, after = run(go())
    assert v1 == v0 + 1 and d1["session_end"] == "14:00" and d0["session_end"] != "14:00"
    assert rec["runs"][-1]["applied"] == {"from": v0, "to": v1} and rec["applied"][-1]["state"] == "waiting"
    assert followed[0]["verdict"] == "rollback" and v2 == v1 + 1 and d2["session_end"] == d0["session_end"]
    assert after["applied"][-1]["state"] == "rolled back" and after["applied"][-1]["back_to"] == v2


def test_a_change_is_only_proposed_during_a_paper_run_or_on_a_real_orders_server_then_applied_by_hand(monkeypatch, auto_apply):
    async def go():
        await store.ensure_builtins()
        o = _job(monkeypatch, busy="a paper run of Desk uses it")
        v0, _ = await _version("ema-crossover")
        await o.start("ema-crossover")
        await o.task
        proposed = (await o.record("ema-crossover"))["runs"][-1]
        same, _ = await _version("ema-crossover")
        await o.apply("ema-crossover")
        v1, _ = await _version("ema-crossover")
        with pytest.raises(opt.OptimizeError):
            await o.apply("ema-crossover")  # nothing waiting any more
        await o.undo("ema-crossover")
        v2, d2 = await _version("ema-crossover")
        o2 = _job(monkeypatch, live_enabled=True)
        await o2.start("momentum")
        await o2.task
        real = (await o2.record("momentum"))["runs"][-1]
        return v0, proposed, same, v1, v2, d2, real

    v0, proposed, same, v1, v2, d2, real = run(go())
    assert same == v0 and proposed["applied"] is False and "paper run" in proposed["proposed"]
    assert v1 == v0 + 1 and v2 == v1 + 1 and d2["session_end"] != "14:00"
    assert real["applied"] is False and "real orders" in real["proposed"]


def test_the_evening_schedule_takes_the_strategy_in_use_waiting_longest_one_at_a_time(monkeypatch):
    async def go():
        await store.ensure_builtins()
        o = _job(monkeypatch)
        o.clock = lambda: MON_10
        busy = await o.tick(MON_10)
        await o.cache.put(opt.KEY + "ema-crossover", {"runs": [], "applied": [], "last_run": MON_1630 - 86400})  # ran yesterday
        first = await o.tick(MON_1630)
        await o.task
        again = await o.tick(MON_1630 + 600)
        await o.task if o.task else None
        third = await o.tick(MON_1630 + 1200)
        return busy, first, again, third

    busy, first, again, third = run(go())
    assert busy is None  # never in the busy hours
    assert first == "momentum"  # never run, the oldest
    assert again is None and third is None  # ema-crossover ran a day ago (every 7 days), momentum just now


def test_the_optimizer_routes(client, monkeypatch, auto_apply):
    v = client.get("/v1/trading/optimizer", headers=KEY)
    assert v.status_code == 200 and v.json()["settings"]["auto_apply"] is True and v.json()["settings"]["every_days"] == 7
    r = client.put("/v1/trading/optimizer/settings", json={"auto_apply": False, "days": 250}, headers=KEY)
    assert r.status_code == 200 and r.json()["auto_apply"] is False and r.json()["days"] == 250
    assert client.put("/v1/trading/optimizer/settings", json={"days": 10}, headers=KEY).status_code == 422
    monkeypatch.setattr(opt, "quiet_hours", lambda now: True)
    r = client.post("/v1/trading/optimizer/ema-crossover/run", headers=KEY)
    assert r.status_code == 409 and "15:45" in r.json()["detail"]
    monkeypatch.setattr(opt, "quiet_hours", lambda now: False)
    assert client.post("/v1/trading/optimizer/nope/run", headers=KEY).status_code == 404
    assert client.post("/v1/trading/optimizer/swing-breakout/run", headers=KEY).status_code == 400
    assert client.post("/v1/trading/optimizer/ema-crossover/apply", headers=KEY).status_code == 404
    assert client.post("/v1/trading/optimizer/ema-crossover/undo", headers=KEY).status_code == 404
    assert client.get("/v1/trading/optimizer").status_code == 401


# --- OPTIMIZER_AUTO_APPLY: off unless the server says exactly 1 / on / true / yes ---------------------------------------------


@pytest.mark.parametrize("value,on", [(None, False), ("", False), ("0", False), ("enabled", False), ("2", False), ("of", False),
                                      ("1", True), ("on", True), ("TRUE", True), ("yes", True)])
def test_optimizer_auto_apply_is_off_by_default_and_parsed_strictly(value, on):
    import os
    import subprocess
    import sys

    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}  # a clean environment: nothing else read
    if value is not None:
        env["OPTIMIZER_AUTO_APPLY"] = value
    out = subprocess.run([sys.executable, "-c", "from app import config; print(config.OPTIMIZER_AUTO_APPLY)"], env=env, cwd=os.path.dirname(os.path.dirname(__file__)),
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-500:]
    assert out.stdout.strip() == str(on)
    assert config.OPTIMIZER_AUTO_APPLY is False  # the tests' environment does not set it


def test_with_auto_apply_off_a_passing_change_is_only_proposed_and_the_rules_in_use_stay(monkeypatch):
    monkeypatch.setattr(config, "OPTIMIZER_AUTO_APPLY", False, raising=False)

    async def go():
        await store.ensure_builtins()
        o = _job(monkeypatch)
        await o.set_settings(auto_apply=True)  # the optimizer's own setting on: still nothing applied by itself
        v0, d0 = await _version("ema-crossover")
        await o.start("ema-crossover")
        await o.task
        v1, d1 = await _version("ema-crossover")
        rec = await o.record("ema-crossover")
        st = await o.settings()
        await o.apply("ema-crossover")  # the owner applies it by hand
        v2, d2 = await _version("ema-crossover")
        return v0, d0, v1, d1, rec, st, v2, d2

    v0, d0, v1, d1, rec, st, v2, d2 = run(go())
    run_ = rec["runs"][-1]
    assert run_["decision"] == "passed" and run_["applied"] is False and "OPTIMIZER_AUTO_APPLY" in run_["proposed"]
    assert v1 == v0 and d1 == d0 and rec.get("applied", []) == []  # nothing applied: the parameters in use stay
    assert st["auto_apply"] is False and st["auto_apply_setting"] is True and st["auto_apply_allowed"] is False
    assert v2 == v0 + 1 and d2["session_end"] == "14:00"  # applied only by the owner's hand


def test_with_auto_apply_on_a_passing_change_is_applied_as_today(monkeypatch, auto_apply):
    async def go():
        await store.ensure_builtins()
        o = _job(monkeypatch)
        v0, _ = await _version("ema-crossover")
        await o.start("ema-crossover")
        await o.task
        v1, d1 = await _version("ema-crossover")
        return v0, v1, d1, (await o.record("ema-crossover"))["runs"][-1], await o.settings()

    v0, v1, d1, run_, st = run(go())
    assert v1 == v0 + 1 and d1["session_end"] == "14:00" and run_["applied"] == {"from": v0, "to": v1} and "proposed" not in run_
    assert st["auto_apply"] is True and st["auto_apply_allowed"] is True


def test_a_switch_off_on_the_server_never_overwrites_the_owners_saved_auto_apply(client, monkeypatch):
    monkeypatch.setattr(config, "OPTIMIZER_AUTO_APPLY", False, raising=False)
    s = client.get("/v1/trading/optimizer", headers=KEY).json()["settings"]
    assert s["auto_apply"] is False and s["auto_apply_setting"] is True and s["auto_apply_allowed"] is False
    r = client.put("/v1/trading/optimizer/settings", json={"days": 250}, headers=KEY)
    assert r.status_code == 200 and r.json()["auto_apply_setting"] is True and r.json()["auto_apply"] is False  # kept as saved
    monkeypatch.setattr(config, "OPTIMIZER_AUTO_APPLY", True)
    s = client.get("/v1/trading/optimizer", headers=KEY).json()["settings"]
    assert s["auto_apply"] is True and s["days"] == 250
