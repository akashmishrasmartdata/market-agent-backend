"""Strategy research for ATPS v1.1 (app/trading/discovery.py, the owner's P2 of 17 Dec 2026): v1.0 kept as the unchanged
baseline, the candidates' rules, the portfolio with the trader's risk limits, the search on the training sessions only,
the untouched out-of-sample sessions, the gates and NO VALID STRATEGY, the shadow paper test, the owner's approval and
rollback, the edit lock, the validated-version gate on the trader, and replays pricing fills as the backtest does."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app import config as app_config
from app.trading import atps, discovery as D, execution, store
from app.trading import backtest as bt
from app.trading import strategy as strategies
from app.trading.broker import OrderRequest, PaperBroker
from app.trading.indicators import IST_OFFSET, Frame
from app.trading.meta import MetaModel
from app.trading.risk import RiskConfig
from app.trading.engine import Trader
from app.trading.views import ist_minute

from . import fakes
from .conftest import KEY, run
from .test_trading import DAY, STOCK, _open, _strategy, _trades, config, make_view, replay_day

V10 = json.loads((Path(__file__).parent / "data" / "atps_v1_0.json").read_text())
DAY0 = 20_500  # an IST day number


# --- v1.0 and the candidates' rules --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["stocks", "index"])
def test_v1_0_stays_the_unchanged_baseline(kind):
    sid = D.KINDS[kind]
    assert json.loads(json.dumps(strategies.BUILTINS[sid], sort_keys=True)) == V10[sid]  # the built-in rules: as on 17 Dec 2026
    assert json.loads(json.dumps(D.definition(kind, {}), sort_keys=True)) == V10[sid]  # the research's "no change" is exactly them
    assert D.is_v1_0(sid, strategies.parse(V10[sid]).model_dump(mode="json")) and D.changes(kind, {}) == []


def test_candidate_parameters_are_made_consistent():
    assert (D.normal("stocks", {"tf": "10m", "confirm": "15m"})["confirm"], D.normal("index", {"tf": "3m", "confirm": "5m"})["confirm"]) == ("30m", "15m")
    q = D.normal("stocks", {"tf": "15m", "confirm": "15m", "trend": "15m", "slow": 50, "fast": 9})
    assert q["confirm"] == "30m" and q["trend"] == "30m"  # the confirmation chart longer than the entry chart, the trend chart not shorter
    assert q["mid"] == 100 and q["quality"] is None  # the middle EMA beyond the slow one; the score reads v1.0's EMAs only
    sd = strategies.parse(D.definition("stocks", {"stop_atr": 1.5, "rr": 3.0, "trail": False, "adx": None, "vwap": False}))
    assert sd.stop.type == "atr" and sd.stop.value == 1.5 and sd.target.value == 3 and sd.trailing.type == "none"
    assert "adx" not in json.dumps(sd.long_entry) and "vwap" not in json.dumps(sd.long_entry)
    assert D.changes("stocks", {"rr": 3.0, "vwap": False}) == ["VWAP filter: on -> off", "target (R): 2 -> 3"]
    assert all(rr >= 2 for rr in dict(D.SPACE["stocks"])["rr"])  # the spec's least reward to risk is 1:2: no candidate below it


# --- the portfolio and the numbers ------------------------------------------------------------------------------------------


def _t(minute: int, sym: str = "AAA.NS", r: float = 1.0, hold: int = 30, day: int = DAY0, quality=None, risk: float = 5000.0, entry: float = 100.0, qty: int = 100) -> dict:
    t0 = day * 86400 - IST_OFFSET + minute * 60
    return {"symbol": sym, "side": "long", "entry_time": t0, "signal_time": t0 - 300, "exit_time": t0 + hold * 60, "r": r, "net": r * risk,
            "gross": r * risk + 50, "charges": 50.0, "risk_rupees": risk, "entry": entry, "stop": entry - 1, "qty": qty, "quality": quality,
            "regime": "bullish", "entry_minute": minute, "reason": "target" if r > 0 else "stop"}


def test_the_portfolio_keeps_the_traders_risk_limits():
    # four signals at 10:00 (three positions at most: the best quality first), then losses, then more signals
    ts = [_t(600, f"S{k}.NS", quality=q) for k, q in enumerate((80, 95, 85, 90))]
    book = D.portfolio(ts)
    assert [t["symbol"] for t in book["trades"]] == ["S1.NS", "S3.NS", "S2.NS"] and book["refused"] == {"open positions": 1}
    # three losses in a row stop the day's new trades; the next day starts again
    losses = [_t(600 + 40 * k, f"L{k}.NS", r=-1.0) for k in range(3)] + [_t(800, "L9.NS"), _t(600, "N.NS", day=DAY0 + 1)]
    book = D.portfolio(losses)
    assert [t["symbol"] for t in book["trades"]] == ["L0.NS", "L1.NS", "L2.NS", "N.NS"] and book["refused"] == {"losses in a row": 1}
    # five trades a day at most; a stock that lost waits 30 minutes; the daily loss limit (1.5% of the day's equity)
    many = [_t(560 + 35 * k, f"M{k}.NS") for k in range(6)]
    assert len(D.portfolio(many)["trades"]) == 5
    cool = [_t(600, "C.NS", r=-1.0, hold=10), _t(620, "C.NS"), _t(650, "C.NS")]
    assert [t["entry_time"] for t in D.portfolio(cool)["trades"]] == [cool[0]["entry_time"], cool[2]["entry_time"]]
    big = [_t(600, "B1.NS", r=-1.0, risk=16_000.0), _t(700, "B2.NS")]
    assert D.portfolio(big)["refused"] == {"daily loss limit": 1}
    # a position is paid in full (no leverage): a second 60% position finds no cash
    cash = [_t(600, "X.NS", entry=6000.0), _t(601, "Y.NS", entry=6000.0)]
    assert D.portfolio(cash, sectors={"X.NS": "A", "Y.NS": "B"})["refused"] == {"sector limit": 2}  # 60% in one sector: over its 25%
    assert D.portfolio(cash, rules={"sector_pct": 100}, sectors={"X.NS": "A", "Y.NS": "B"})["refused"] == {"cash": 1}
    assert D.violations(D.portfolio(ts + losses + many)["trades"]) == []


def test_violations_are_checked_apart_from_the_simulation():
    six = [_t(560 + 35 * k, f"M{k}.NS") for k in range(6)]
    assert any("6 trades" in v for v in D.violations(six))
    assert any("risked" in v for v in D.violations([_t(600, risk=9000.0)]))


def test_the_numbers_are_in_percent_of_the_capital_and_count_every_session():
    ts = [_t(600, r=1.0, day=DAY0), _t(600, r=-1.0, day=DAY0 + 1), _t(600, r=-1.0, day=DAY0 + 2)]
    m = D.metrics(ts, [DAY0, DAY0 + 1, DAY0 + 2, DAY0 + 3])
    assert m["trades"] == 3 and m["sessions"] == 4 and m["avg_r"] == pytest.approx(-1 / 3, abs=1e-4)
    assert m["max_dd_pct"] == pytest.approx(-10000 / 1_005_000 * 100, abs=0.01)  # ₹5,000 up then ₹10,000 down from the peak
    assert m["profit_factor"] == pytest.approx(0.5) and m["return_pct"] == pytest.approx(-0.5)


# --- the search and the research ------------------------------------------------------------------------------------------------


def _fake_metrics(score: float, trades: int = 60) -> dict:
    return {"trades": trades, "avg_r": score / 10, "sharpe": score, "daily_sharpe": score / 16, "profit_factor": 1 + score / 2, "win_rate": 0.5,
            "max_dd_pct": -2.0, "avg_r_ci90": [score / 20, score / 5], "return_pct": score, "avg_gross_r": score / 10, "sessions": 50}


def test_the_search_is_seeded_and_keeps_every_trial():
    seen = []

    def run_(jobs):
        seen.extend(jobs)
        return [_fake_metrics(p["rr"] - p["fast"] / 10) for p, _, _ in jobs]

    a = D.search("stocks", run_, 0, 10, 24, seed=3, batch=4)
    b = D.search("stocks", lambda jobs: [_fake_metrics(p["rr"] - p["fast"] / 10) for p, _, _ in jobs], 0, 10, 24, seed=3, batch=4)
    assert len(a["trials"]) == 24 and [r["key"] for r in a["trials"]] == [r["key"] for r in b["trials"]]
    assert len(seen) == a["distinct"] <= 24 and all((s, e) == (0, 10) for _, s, e in seen)
    assert D.best(a["trials"], 3)[0]["objective"] == max(r["objective"] for r in a["trials"])


def test_without_optuna_a_seeded_random_search_runs(monkeypatch):
    import builtins
    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda name, *a, **kw: (_ for _ in ()).throw(ImportError()) if name == "optuna" else real(name, *a, **kw))
    out = D.search("index", lambda jobs: [_fake_metrics(1.0) for _ in jobs], 0, 10, 8, seed=1)
    assert out["sampler"].startswith("seeded random") and len(out["trials"]) == 8


def _data(n: int = 100) -> D.Data:
    f = Frame([[DAY0 * 86400 - IST_OFFSET + 9 * 3600, 1, 1, 1, 1, 1]], 5, "AAA.NS")
    return D.Data("stocks", {"5m": {"AAA.NS": f}}, {"start_ts": DAY0 * 86400 - IST_OFFSET}, {}, list(range(DAY0, DAY0 + n)))


def _wire(monkeypatch, valid_score: float, oos_score: float, rnd_p95: float = 0.0):
    """A research with every backtest faked: the training favours a high rr; validation and out-of-sample give the
    scores asked for. Records every stretch each rule set was run on."""
    data = _data()
    oos = data.split()["oos"]["start"]
    log = []

    def score(p, s, e):
        if s >= oos:
            return oos_score
        if s >= data.split()["valid"]["start"]:
            return valid_score
        return p.get("rr", 2.0)

    def trades_for(p, s, e, sc):
        days = [d for d in data.sessions if data.day_ts(d) >= s and (e is None or data.day_ts(d) < e)]
        return [_t(600, f"T{k % 3}.NS", r=sc / 4 if k % 2 else sc / 8, day=d) for k, d in enumerate(days)]

    def run_(jobs):
        log.extend(("run", D.key_of("stocks", p), s, e) for p, s, e in jobs)
        return [_fake_metrics(score(p, s, e)) for p, s, e in jobs]

    def run_full(jobs):
        log.extend(("full", D.key_of("stocks", p), s, e) for p, s, e in jobs)
        out = []
        for p, s, e in jobs:
            ts = trades_for(p, s, e, score(p, s, e))
            out.append({"metrics": {**_fake_metrics(score(p, s, e)), "avg_r_ci90": [oos_score / 20, oos_score / 5]}, "trades": ts, "raw": ts})
        return out

    monkeypatch.setattr(D, "random_baseline", lambda *a, **kw: {"avg_r_p95": rnd_p95, "avg_r_median": 0.0, "rows": [], "runs": 0, "sharpe_p95": 0.0})
    monkeypatch.setattr(D, "evaluate", lambda kind, p, data_, s, e, keep=False, **kw: {"metrics": _fake_metrics(oos_score)})
    monkeypatch.setattr(bt, "leakage_check", lambda *a, **kw: {"ok": True, "checked": 1, "leaks": []})
    monkeypatch.setattr(D, "deflated_sharpe", lambda *a, **kw: {"probability": 0.99, "trials": 10})
    return data, oos, log, run_, run_full


def test_no_candidate_is_chosen_when_validation_fails_and_the_untouched_sessions_stay_untouched(monkeypatch):
    data, oos, log, run_, run_full = _wire(monkeypatch, valid_score=-1.0, oos_score=5.0)
    monkeypatch.setattr(D, "ai_report", lambda kind, data_, tables, ahead, train_end, end_ts=None: {"ran": True, "until": end_ts})
    rep = D.research("stocks", data, trials=12, wf_trials=6, run=run_, run_full=run_full, ai_tables={"m": {}})
    assert rep["verdict"] == "no_valid_strategy" and rep["candidate"] is None and "NO VALID STRATEGY" in rep["summary"][0]
    assert rep["ai"] == {"ran": True, "until": oos}  # the AI models are reported whatever the verdict, up to the untouched sessions
    v10 = D.key_of("stocks", {})
    touched = {k for _, k, s, e in log if s >= oos}
    assert touched == {v10}  # only v1.0's baseline was ever run on the out-of-sample sessions
    assert all(e is not None and e <= oos for _, k, s, e in log if s < oos)  # nothing else held a bar of them
    assert all(not c["passed"] for c in rep["validation"]) and rep["ablation"]["tests"][0]["key"] == "ema"
    # a filter is taken out with the quality score off (a score of 80 re-checks the same conditions); the score out of v1.0
    loo = {r["without"]: r for r in rep["ablation"]["leave_one_out"]}
    assert loo["adx"]["params"] == {"adx": None, "quality": None} and loo["adx"]["against"] == "full_no_quality"
    assert loo["quality score"]["params"] == {"quality": None} and loo["quality score"]["against"] == "v1_0"


def test_a_candidate_passes_only_when_every_gate_does(monkeypatch):
    data, oos, log, run_, run_full = _wire(monkeypatch, valid_score=2.0, oos_score=4.0, rnd_p95=0.1)
    rep = D.research("stocks", data, trials=12, wf_trials=6, run=run_, run_full=run_full)
    chosen = D.key_of("stocks", rep["candidate"]["params"])
    assert rep["verdict"] == "candidate" and all(g["passed"] for g in rep["gates"]), [g for g in rep["gates"] if not g["passed"]]
    shown = {g["key"]: g["value_text"] for g in rep["gates"]}
    assert shown["random"] == "+0.400R against random's +0.100R" and shown["credible"] == "+0.200R to +0.800R" and shown["leakage"] == "none found"
    assert rep["validation"][0]["trial"] in {r["trial"] for r in rep["search"]["all"]} and rep["search"]["minimum_trades"]["oos"] == D.MIN_OOS_TRADES
    assert {k for _, k, s, e in log if s >= oos} == {D.key_of("stocks", {}), chosen}  # the chosen one, once chosen
    first_oos = next(i for i, (_, k, s, e) in enumerate(log) if s >= oos and k == chosen)
    assert all(not (s >= oos) for _, k, s, e in log[:first_oos] if k == chosen)
    # the same research with random entries doing better: NO VALID STRATEGY, and it says which gate failed
    data, oos, log, run_, run_full = _wire(monkeypatch, valid_score=2.0, oos_score=4.0, rnd_p95=9.0)
    rep = D.research("stocks", data, trials=12, wf_trials=6, run=run_, run_full=run_full)
    assert rep["verdict"] == "no_valid_strategy" and [g["key"] for g in rep["gates"] if not g["passed"]] == ["random"]
    assert "Beats random entries" in rep["summary"][0]


def test_the_research_tests_the_nifty_50_unless_told_otherwise(monkeypatch):
    from app.market import symbols as symbols_mod
    asked = []

    async def frames_for(market, sd, symbols, days):
        asked.append(list(symbols))
        return {}, {}, {}, ["no bars"]
    monkeypatch.setattr(D.lab, "frames_for", frames_for)
    with pytest.raises(D.DiscoveryError):
        run(D.load(None, "stocks"))
    assert asked[0] == list(symbols_mod.NIFTY50)  # not the trader's 10 default stocks
    assert len(D.universe_of("nifty500")) > 400 and D.universe_of("reliance, TCS.NS") == ["RELIANCE.NS", "TCS.NS"]


def test_too_few_sessions_is_no_valid_strategy():
    rep = D.research("index", _data(20), trials=4, wf_trials=2, run=lambda j: [], run_full=lambda j: [])
    assert rep["verdict"] == "no_valid_strategy" and "sessions" in rep["summary"][0]


def test_the_deflated_sharpe_asks_more_of_a_result_found_among_more_trials():
    rng = np.random.default_rng(1)
    rets = rng.normal(0.001, 0.01, 200)
    few = D.deflated_sharpe(0.1, rets, list(rng.normal(0, 0.03, 5)))
    many = D.deflated_sharpe(0.1, rets, list(rng.normal(0, 0.03, 500)))
    assert few["probability"] > many["probability"] and many["expected_best_by_luck"] > few["expected_best_by_luck"]


def test_each_ai_model_is_judged_before_the_untouched_sessions(monkeypatch):
    # v1.0's trades, one a session: the even ones rise (and win), the odd ones fall (and lose)
    data = _data(200)
    t10 = [data.day_ts(d) + 10 * 3600 for d in data.sessions]
    rows = []
    for k, t in enumerate(t10):
        rows += [[t + 300 * j, 100, 102, 98, 100 if j == 0 else (101 if k % 2 == 0 else 99), 1000] for j in range(7)]
    data.frames["5m"] = {"AAA.NS": Frame(rows, 5, "AAA.NS")}
    every = [{"symbol": "AAA.NS", "side": "long", "signal_time": t, "entry_time": t + 300, "r": 1.0 if k % 2 == 0 else -1.0} for k, t in enumerate(t10)]
    asked = []

    def fake_trades(sd, data_, s, e, *a, **kw):
        asked.append((s, e))
        return [t for t in every if t["entry_time"] >= s and (e is None or t["entry_time"] < e)]
    monkeypatch.setattr(D, "trades", fake_trades)
    sp = data.split()
    knows = {f"AAA|{t}": (0.8 if k % 2 == 0 else 0.2) for k, t in enumerate(t10)}  # right every time
    coin = {f"AAA|{t}": 0.6 for t in t10}  # always "up": keeps every trade, says nothing
    rep = D.ai_report("stocks", data, {"knows": knows, "coin": coin}, {"5m": 6}, sp["valid"]["start"], sp["oos"]["start"])
    assert asked == [(data.start_ts, sp["oos"]["start"])] and rep["base_trades"] == sp["train"]["count"] + sp["valid"]["count"]
    by = {r["model"]: r for r in rep["models"]}
    assert by["knows"]["direction_hit_rate"] == 1.0 and by["knows"]["verdict"].startswith("helps")
    assert by["coin"]["dropped"] == 0 and by["coin"]["verdict"].startswith("no measurable help")
    c = rep["consensus"]  # weighted by the training sessions' hit rate, judged on the validation sessions only
    assert c["weights"]["knows"] > c["weights"]["coin"] and c["trades"] == sp["valid"]["count"] and c["verdict"] == "helps"
    assert rep["equal_weights"]["trades"] == sp["valid"]["count"] and rep["equal_weights"]["verdict"] == "helps"  # (0.8 + 0.6) / 2 up, (0.2 + 0.6) / 2 down
    assert D.ai_report("stocks", data, None, {}, 0)["ran"] is False
    coins = D.ai_report("stocks", data, {"coin": coin}, {"5m": 6}, sp["valid"]["start"], sp["oos"]["start"])["consensus"]
    assert coins["train_hit_rates"] == {"coin": 0.5} and coins["verdict"].startswith("no model's direction")  # said, not left empty
    few = [{"r": 1.0}] * 12
    assert D.effect(few, [{"r": -1.0}] * 12)["verdict"] == "too few trades to tell"  # 12 a side: not enough to keep or drop a part
    assert D.effect(few * 2, [{"r": -1.0}] * 24)["verdict"] == "adds value"


def test_random_entries_keep_the_count_and_the_window():
    sd = strategies.parse(D.definition("stocks", {}))
    n = 4 * 75
    t0 = DAY0 * 86400 - IST_OFFSET + 9 * 3600 + 15 * 60
    f = Frame([[t0 + 300 * (i % 75) + 86400 * (i // 75), 100, 101, 99, 100, 1000] for i in range(n)], 5, "AAA.NS")
    real = {"long": np.zeros(n, bool), "short": np.zeros(n, bool)}
    real["long"][[10, 90, 200]] = True
    sd2 = SimpleNamespace(session_start=sd.session_start, session_end=sd.session_end, signals=lambda f_: real)
    got = D.random_signals(sd2, None, t0, None, 3)(f)
    assert got["long"].sum() == 3 and got["short"].sum() == 0
    mins = f.minute[got["long"]]
    assert ((mins >= 9 * 60 + 30) & (mins < 14 * 60 + 45)).all()


# --- the way to trading: shadow paper, approval, rollback ---------------------------------------------------------------------


def _report(kind: str = "stocks") -> dict:
    return {"kind": kind, "verdict": "candidate", "summary": ["candidate"], "gates": [{"passed": True}],
            "candidate": {"definition": D.definition(kind, {"rr": 3.0}), "changes": ["target (R): 2 -> 3"], "oos": {"avg_r": 0.3, "avg_r_ci90": [0.05, 0.5]}}}


def test_a_candidate_goes_through_shadow_paper_and_the_owners_approval_and_can_be_rolled_back():
    days = iter([f"2027-01-{d:02d}" for d in range(1, 32)])

    async def shadow(sid, defs, day):
        assert set(defs) == {"active", "candidate"} and defs["candidate"]["target"]["value"] == 3
        return {"candidate": [{"symbol": "A", "side": "long", "r": 0.5, "net": 500.0}, {"symbol": "B", "side": "long", "r": -0.2, "net": -200.0}],
                "active": [{"symbol": "A", "side": "long", "r": -0.3, "net": -300.0}]}

    async def go():
        dis = D.Discovery(None, store.Cache(), shadow_day=shadow)
        sid = D.KINDS["stocks"]
        rows = await store.load_strategies([sid])
        before = rows[sid].version
        rep = await dis.save(_report(), "test")
        assert (await dis.pipeline(sid))["stage"] == "shadow"
        with pytest.raises(D.DiscoveryError):  # not before the shadow paper test
            await dis.approve(sid, "owner")
        for _ in range(D.SHADOW_MIN_SESSIONS):
            await dis.tick(next(days))
        await dis.tick("2027-01-15")  # the same day again: not run twice
        pipe = await dis.pipeline(sid)
        approved = await dis.approve(sid, "owner", "looks right")
        rows = await store.load_strategies([sid])
        state = await dis.state()
        back = await dis.rollback(sid, "owner", "testing rollback")
        after = (await store.load_strategies([sid]))[sid]
        audit = await dis.audit()
        await dis.save(_report(), "test")  # the next candidate, after a 1.1 that went live (and was rolled back)
        return rep, pipe, approved, rows[sid], before, state, back, after, audit, (await dis.pipeline(sid))["label"]

    rep, pipe, approved, row, before, state, back, after, audit, next_label = run(go())
    assert len(pipe["shadow"]["days"]) == D.SHADOW_MIN_SESSIONS and pipe["stage"] == "awaiting_approval"
    assert pipe["shadow"]["verdict"]["state"] == "passed" and pipe["shadow"]["verdict"]["trades"] == 2 * D.SHADOW_MIN_SESSIONS
    assert approved["stage"] == "approved" and row.version == approved["approved"]["version"] and strategies.parse(row.definition).target.value == 3
    stocks = next(s for s in state["strategies"] if s["kind"] == "stocks")
    assert stocks["validated"] and stocks["label"] == "1.1" and state["autonomous"]["any_validated"]
    assert back["validated"] is False and D.is_v1_0(D.KINDS["stocks"], after.definition) and after.version == row.version + 1
    whats = [a["what"] for a in audit]
    assert any("activated" in w for w in whats) and any("rolled back" in w for w in whats) and any("shadow paper passed" in w for w in whats)
    assert next_label == "1.2" and (D.next_label(), D.next_label("1.1"), D.next_label(None, "1.3", "1.1"), D.next_label("x")) == ("1.1", "1.2", "1.4", "1.1")


def test_a_candidate_that_loses_in_shadow_paper_fails_and_cannot_be_approved():
    async def shadow(sid, defs, day):
        return {"candidate": [{"r": -0.5, "net": -500.0}, {"r": -0.4, "net": -400.0}], "active": []}

    async def go():
        dis = D.Discovery(None, store.Cache(), shadow_day=shadow)
        await dis.save(_report(), "test")
        for d in range(D.SHADOW_MIN_SESSIONS):
            await dis.tick(f"2027-02-{d + 1:02d}")
        pipe = await dis.pipeline(D.KINDS["stocks"])
        with pytest.raises(D.DiscoveryError) as err:
            await dis.approve(D.KINDS["stocks"], "owner")
        rej = await dis.reject(D.KINDS["stocks"], "owner", "lost")
        return pipe, err.value, rej

    pipe, err, rej = run(go())
    assert pipe["stage"] == "failed_shadow" and err.status == 409 and rej["stage"] == "rejected"


def test_atps_rules_change_only_through_the_research_on_a_single_strategy_server(client, monkeypatch):
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)
    sid = D.KINDS["stocks"]
    cur = client.get(f"/v1/trading/strategies/{sid}", headers=KEY).json()
    r = client.put(f"/v1/trading/strategies/{sid}", headers=KEY, json={"definition": {**cur["definition"], "min_rr": 3}})
    assert r.status_code == 409 and "strategy research" in r.json()["detail"]
    vs = client.get(f"/v1/trading/strategies/{sid}/versions", headers=KEY).json()["versions"]
    assert client.post(f"/v1/trading/strategies/{sid}/versions/{vs[-1]['version']}/restore", headers=KEY).status_code == 200  # a rollback stays open
    page = client.get("/v1/trading/research", headers=KEY).json()
    assert {s["strategy"] for s in page["strategies"]} == set(atps.IDS) and "acceptance" in page
    assert client.post("/v1/trading/research/atps-stocks/approve", headers=KEY, json={}).status_code == 409


# --- the trader: only a validated version trades ----------------------------------------------------------------------------


def test_a_live_trader_trades_only_a_switched_on_strategy(monkeypatch):
    async def go():
        sid = await _strategy()
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        await replay_day(tr, view, until=_open(DAY) + 140 * 60)  # a replay: never gated
        first = await _trades()
        assert first, "the replay should have traded"
        d0 = first[0].decision
        tr2 = Trader("agent-2", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr2.load()
        tr2.replay = False  # as a live paper trader
        monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)
        monkeypatch.setattr(app_config, "REQUIRE_VALIDATED_STRATEGY", True)
        monkeypatch.setattr(atps, "IDS", (*atps.IDS, sid))
        row, sd = tr2._strats[sid]
        row.version = 7  # (the test strategy was made without versions; ATPS always has them)
        view.advance(d0["at"])
        tr2._bars[STOCK.key] = await view.bars(STOCK.key)
        tr2._quotes = await view.quotes([STOCK.key])
        f = tr2._frame(STOCK.key, 1, d0["at"])
        tg = {"kind": "stock", "symbol": "AAA", "underlying": "AAA", "sector": STOCK.industry, "row": None, "member": STOCK}
        args = (row, sd, STOCK.key, tg, f, "long", None, d0["signal_bar"])
        out0 = await tr2.decide(*args, now=d0["at"], minute=ist_minute(d0["at"]))
        dec0 = tr2.decisions[0]  # the newest first
        row.trading = True  # the owner switches it on (Strategies page): no approval, so it is watched in shadow only
        out1 = await tr2.decide(*args, now=d0["at"], minute=ist_minute(d0["at"]))
        dec1 = tr2.decisions[0]  # the newest first
        shadows = list(tr2._shadows)
        tr2._approved = {row.id: {"version": row.version, "label": "1.1"}}  # the owner approved this version
        out2 = await tr2.decide(*args, now=d0["at"], minute=ist_minute(d0["at"]))
        dec2 = tr2.decisions[0]  # the newest first
        return out0, dec0, out1, dec1, out2, dec2, shadows, tr2, row

    out0, dec0, out1, dec1, out2, dec2, shadows, tr2, row = run(go())
    assert out0 is None and dec0["stage"] == "settings" and "switched off on the Strategies page" in dec0["reason"]
    # Switched on without approval: every check ran, no trade, the would-be trade is followed as a shadow.
    assert out1 is None and dec1["stage"] == "shadow" and "shadow monitoring only" in dec1["reason"] and dec1["checks"]
    assert dec1["governance"]["mode"] == "shadow" and dec1["governance"]["status"] == "unvalidated" and dec1["size_factor"] == 1.0
    assert [sh["stage"] for sh in shadows] == ["shadow"] and shadows[0]["version"] == row.version
    # Approved: every check passed and the plan goes to the best-signal selection (which notes the decision then).
    assert out2 is not None and out2["d"]["governance"] == {"status": "approved", "mode": "paper", "why": D.GOVERNANCE_TEXT["approved"]}
    assert dec2 is dec1
    off = SimpleNamespace(id=row.id, version=row.version, trading=None)
    assert not tr2.needs_validation(row) and not tr2.needs_validation(off)
    assert tr2.needs_validation(SimpleNamespace(id=row.id, version=(row.version or 0) + 1, trading=True))  # another version: not approved
    tr2.replay = True
    assert not tr2.needs_validation(SimpleNamespace(id=row.id, version=999, trading=None))  # replays (and the shadow paper test) trade


def test_the_gate_is_off_only_when_switched_off_in_the_settings(monkeypatch):
    tr = SimpleNamespace(replay=False, _approved={})
    tr.governance = lambda r: Trader.governance(tr, r)
    row = SimpleNamespace(id="atps-stocks", version=3, trading=True)
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)
    monkeypatch.setattr(app_config, "REQUIRE_VALIDATED_STRATEGY", True)
    assert Trader.needs_validation(tr, row)
    monkeypatch.setattr(app_config, "REQUIRE_VALIDATED_STRATEGY", False)
    assert not Trader.needs_validation(tr, row)
    monkeypatch.setattr(app_config, "REQUIRE_VALIDATED_STRATEGY", True)
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", False)
    assert Trader.needs_validation(tr, row)  # the gate no longer depends on the single-strategy setting
    tr._approved = {"atps-stocks": {"version": 3}}
    assert not Trader.needs_validation(tr, row)


# --- a replay prices fills as the backtest does ---------------------------------------------------------------------------------


def test_a_replay_prices_fills_as_the_backtest_does():
    q = SimpleNamespace(asks=[], bids=[], ltp=1000.0)
    assert execution.fill("buy", 10, q, 3.0, half_spread_bps=0.0).price == pytest.approx(1000.3)  # the replay's: 3 bps in all
    assert execution.fill("buy", 10, q, 2.0).price == pytest.approx(1000 * (1 + 5 / 10000))  # live paper without a book: as before
    assert bt.BtConfig.slippage_bps == pytest.approx(RiskConfig().slippage_bps + execution.REPLAY_HALF_SPREAD_BPS)  # the backtest = a replay

    async def go():
        b = PaperBroker(3.0, 0.0)
        return await b.place(OrderRequest(idem="x", purpose="entry", symbol="A", instrument_key="K", side="buy", qty=10, lot=1, product="I"), q)

    assert run(go()).avg_price == pytest.approx(1000.3)
