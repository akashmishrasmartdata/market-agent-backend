"""The strategy trial (app/trading/trial.py, the owner's requests of 23 Dec 2026): the eleven published strategies on
their published rules (the SAR as a stop order, the ADX and Ichimoku stops, the weekly Supertrend, CrossTrade's
5-minute Bollinger fade, Antonacci's GEM, NSE's Low Volatility 30 and Momentum 30 methods), each in a paper book of its
own; the old strategies retired (ATPS stocks, ATPS index and NIFTY Options 5-Layer kept); the evening run and its routes."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from app import config as app_config
from app import db
from app.trading import costs, store
from app.trading import strategy as strategies
from app.trading import trial as T
from app.trading import trial_lists as L
from app.trading.indicators import DAY_MINUTES, Frame
from app.trading.strategy import C
from app.trading.views import IST

from . import fakes
from .conftest import KEY, run


@pytest.fixture
def single(monkeypatch):
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)


@pytest.fixture
def retire(monkeypatch):
    monkeypatch.setattr(app_config, "RETIRE_OLD_STRATEGIES", True)


def _days(n: int, start: date = date(2024, 1, 1)) -> list:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def _ep(d: date) -> float:
    return float(datetime(d.year, d.month, d.day, tzinfo=IST).timestamp())


def _frame(closes, sym="AAA.NS", start=date(2024, 1, 1), spread=0.002, days=None) -> Frame:
    days = days or _days(len(closes), start)
    return Frame([[_ep(d), c, c * (1 + spread), c * (1 - spread), c, 1e6] for d, c in zip(days, closes)], DAY_MINUTES, sym)


def _walk(n=700, seed=1, drift=0.0004, vol=0.015, sym="AAA.NS", start=date(2023, 1, 2)) -> Frame:
    """A random walk with gaps at the open and wicks: the bars the stop orders are tested on."""
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, vol / 3, n))
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    return Frame([[_ep(d), *map(float, x), 1e6] for d, x in zip(_days(n, start), zip(o, hi, lo, c))], DAY_MINUTES, sym)


def _cut(f: Frame, k: int) -> Frame:
    """The first k bars only: what was known then."""
    return Frame(np.column_stack([f.t, f.open, f.high, f.low, f.close, f.volume])[:k].tolist(), f.interval, f.symbol)


def _day(f: Frame, i: int) -> date:
    return datetime.fromtimestamp(float(f.t[i]), IST).date()


# --- the eleven ----------------------------------------------------------------------------------------------------------------


def test_the_eleven_follow_their_published_rules_in_their_own_books():
    assert len(T.IDS) == 11 and len(strategies.TRIAL_IDS) == 11
    assert strategies.KEPT_IDS[:3] == ["atps-stocks", "atps-index", "nifty-options-5layer"]
    assert set(strategies.KEPT_IDS) & set(strategies.RETIRED_IDS) == set() and set(strategies.KEPT_IDS) | set(strategies.RETIRED_IDS) == set(strategies.BUILTINS)
    kinds, cats = {}, {}
    for sid in T.IDS:
        sd = strategies.builtin(sid)
        assert sd.own_book and sd.trial is not None and sd.instruments == "stocks" and sd.trial.source, sid
        assert "Source:" in sd.description and "Published claim:" in sd.description
        kinds[sid], cats[sid] = sd.trial.kind, sd.trial.category
        if sd.trial.verified != "verified":
            assert sd.trial.pending, sid  # what could not be checked is named
        text = sd.rules_text()
        assert text["buy_when"] and text["book"] and text["stop"], sid
        if sd.trial.rules:
            assert all(text[k] == v for k, v in sd.trial.rules.items())
        if sd.trial.kind == "bollinger_5m":
            assert sd.timeframe == "5m" and not sd.swing and sd.direction == "both" and text["sell_short_when"]
        else:
            assert sd.swing and sd.timeframe == "1d" and sd.direction == "long"
    assert kinds == {"web-parabolic-sar": "sar", "web-adx-di": "adx_di", "web-dual-momentum": "gem", "web-ichimoku": "ichimoku",
                     "web-low-volatility": "low_vol_30", "web-supertrend": "supertrend_weekly", "web-nse-momentum": "momentum_30",
                     "web-ema-20-50": "close_rules", "web-williams-r2": "close_rules", "web-below-sma20": "rotation", "web-bollinger": "bollinger_5m"}
    assert cats["web-bollinger"] == "intraday" and cats["web-below-sma20"] == "experimental" and cats["web-supertrend"] == "positional"
    assert {cats[k] for k in ("web-dual-momentum", "web-low-volatility", "web-nse-momentum")} == {"allocation"}
    assert {k for k in T.IDS if strategies.builtin(k).coded} == {k for k, v in kinds.items() if v not in ("close_rules", "rotation")}
    ver = {k: strategies.builtin(k).trial.verified for k in T.IDS}
    assert ver["web-williams-r2"] == "verified" and "Substack copy of 21 Aug 2024" in strategies.builtin("web-williams-r2").trial.source
    for k in ("web-parabolic-sar", "web-adx-di", "web-dual-momentum", "web-supertrend", "web-nse-momentum", "web-bollinger"):
        assert ver[k] == "partly" and "PENDING" in " ".join(strategies.builtin(k).trial.pending), k  # a rule unconfirmed: never "verified"
    assert ver["web-below-sma20"] == "pending" and cats["web-below-sma20"] == "experimental"
    assert "long only" in " ".join(strategies.builtin("web-parabolic-sar").trial.pending)  # Wilder's reversal to a short: left out, said
    assert "DATA PENDING" in " ".join(strategies.builtin("web-nse-momentum").trial.pending)
    assert "survivorship" in " ".join(strategies.builtin("web-low-volatility").trial.pending)
    for k in ("web-adx-di", "web-ichimoku", "web-supertrend", "web-ema-20-50", "web-williams-r2"):
        assert "next session's open" in strategies.builtin(k).rules_text()["entry"] + strategies.builtin(k).rules_text()["buy_when"], k
    for lst in (strategies.SWING_BUILTINS, strategies.INTRADAY_BUILTINS, strategies.DEFAULT_INTRADAY):
        assert not set(T.IDS) & set(lst)  # never the swing desk's or an auto trader's


def test_own_book_rules_are_checked():
    base = dict(T._ON_CLOSE)
    with pytest.raises(strategies.StrategyError):  # a rotation trades in its own book only
        strategies.parse({**base, "name": "x", "own_book": False, "rotation": {"score": "momentum_6m"}, "stop": {"type": "pct", "value": 2},
                          "target": {"type": "pct", "value": 4}, "long_entry": C("close", "gt", 1)})
    with pytest.raises(strategies.StrategyError):  # its rules have no stop and no target: an exit rule is needed
        strategies.parse({**base, "name": "x", "long_entry": C("close", "gt", 1)})
    with pytest.raises(strategies.StrategyError):  # daily bars, unless it is the 5-minute trial kind
        strategies.parse({**base, "name": "x", "timeframe": "5m", "holding": "intraday", "long_entry": C("close", "gt", 1), "long_exit": C("close", "lt", 1)})
    with pytest.raises(strategies.StrategyError):  # a trial spec is for its own book only
        strategies.parse({**base, "name": "x", "own_book": False, "trial": {"kind": "sar", "category": "swing"}})
    with pytest.raises(strategies.StrategyError):  # a rotation kind needs its rotation
        strategies.parse({**base, "name": "x", "trial": {"kind": "rotation", "category": "experimental"}})
    sd = strategies.parse({**base, "name": "x", "trial": {"kind": "sar", "category": "swing"}})  # coded: no rule language needed
    assert sd.coded and sd.long_entry is None and sd.long_exit is None
    sd = strategies.parse({**base, "name": "x", "rotation": {"score": "low_volatility", "rebalance": "weekly"}})
    assert sd.rotation.top == 10 and sd.long_entry is None and not sd.coded


# --- the book --------------------------------------------------------------------------------------------------------------------


def test_a_book_holds_at_most_ten_and_pays_its_charges():
    b = T.new_book("t", "T", "2026-12-01")
    for k in range(12):
        T.buy(b, f"S{k}.NS", 1000.0, "2026-12-01", "entry rule")
    assert len(b["positions"]) == T.SLOTS
    p = b["positions"]["S0.NS"]
    px = 1000 * (1 + T.SLIPPAGE_BPS / 1e4)
    assert p["qty"] == int(T.SLOT_RUPEES // px) and abs(p["price"] - px) < 1e-9
    fee = costs.charges(T.SEGMENT, "buy", p["qty"] * px)["total"]
    assert abs(p["cost"] - (p["qty"] * px + fee)) < 1e-6
    assert abs(b["cash"] - (T.CAPITAL - 10 * p["cost"])) < 1e-3
    assert T.buy(b, "S0.NS", 1000.0, "2026-12-02", "again") is None  # never twice the same stock
    row = T.sell(b, "S0.NS", 1000.0, "2026-12-02", "exit rule")
    assert row["net"] < 0 and row["ret_pct"] < 0  # out at the same price: the costs lost
    assert len(b["positions"]) == 9 and b["closed"] == [row] and b["charges"] > 0
    assert abs(T.value(b, {}) - (b["cash"] + sum(q["qty"] * q["price"] for q in b["positions"].values()))) < 1e-6


def test_a_portfolio_adds_sells_part_and_rebalances_to_its_weights():
    b = T.new_book("t", "T", "2026-12-01")
    sold, bought, left = T.rebalance_to(b, {"A.NS": 0.6, "B.NS": 0.4}, {"A.NS": 100.0, "B.NS": 50.0}, "2026-12-01", "in", "out")
    assert not sold and len(bought) == 2 and left == []
    va, vb = b["positions"]["A.NS"]["qty"] * 100, b["positions"]["B.NS"]["qty"] * 50
    assert abs(va / T.CAPITAL - 0.6) < 0.002 and abs(vb / T.CAPITAL - 0.4) < 0.002
    qty_a, cost_a = b["positions"]["A.NS"]["qty"], b["positions"]["A.NS"]["cost"]
    sold, bought, left = T.rebalance_to(b, {"A.NS": 0.3, "C.NS": 0.7}, {"A.NS": 100.0, "B.NS": 50.0}, "2026-12-02", "in", "out")
    assert left == ["C.NS"]  # no price today: not bought, and named
    assert {r["symbol"] for r in sold} == {"A.NS", "B.NS"} and "B.NS" not in b["positions"]
    assert next(r for r in sold if r["symbol"] == "B.NS")["why"] == "out"
    part = next(r for r in sold if r["symbol"] == "A.NS")
    left_a = b["positions"]["A.NS"]
    assert part["why"] == "rebalance: back to its weight" and left_a["qty"] + part["qty"] == qty_a
    assert abs(left_a["cost"] - cost_a * left_a["qty"] / qty_a) < 1e-6  # the part sold took its share of the cost
    before = left_a["price"]
    T.buy(b, "A.NS", 110.0, "2026-12-03", "more", qty=10, slots=None)  # a portfolio adds to a holding: the average price
    assert b["positions"]["A.NS"]["qty"] == left_a["qty"] and before < b["positions"]["A.NS"]["price"] < 110


def _gapped(closes, sym="AAA.NS", gap=0.01):
    """Daily bars whose open is the last close moved by `gap` (each day opens 1% up): a fill at the open is not the close."""
    days = _days(len(closes))
    rows, prev = [], closes[0]
    for d, c in zip(days, closes):
        o = prev * (1 + gap)
        rows.append([_ep(d), o, max(o, c) * 1.002, min(o, c) * 0.998, c, 1e6])
        prev = c
    return Frame(rows, DAY_MINUTES, sym)


def test_a_rule_book_as_published_buys_at_the_close_and_leaves_on_its_exit_rule():
    sd = strategies.parse({**T._ON_CLOSE, "name": "Cross 110", "long_entry": C("close", "cross_above", 110), "long_exit": C("close", "lt", 100)})
    closes = [100.0] * 300 + [115.0, 116.0, 112.0, 95.0] + [100.0] * 5
    f = _frame(closes)
    out = T.backtest(sd, T.Data(frames={"AAA.NS": f}, nifty=f), _day(f, 280), _day(f, len(closes) - 1), fill="close")
    assert out["closed"] == 1 and out["open"] == 0 and out["trades_bought"] == 1 and out["fill"] == "close"
    assert out["cagr_pct"] is not None and out["from"] == _day(f, 280).isoformat()
    b = T.new_book("t", "T", "x", fill="close")
    prep = {"AAA.NS": T.Prepared(sd, f)}
    for i in range(280, len(closes)):
        act = T.step(b, sd, prep, {"AAA.NS": i}, None, _day(f, i))
        if i == 300:
            assert [x["symbol"] for x in act["bought"]] == ["AAA.NS"] and abs(act["bought"][0]["price"] - 115 * (1 + T.SLIPPAGE_BPS / 1e4)) < 1e-6
        if i == 303:
            assert act["sold"][0]["why"] == "exit rule" and act["sold"][0]["exit"] < 95
    r = b["closed"][0]
    assert r["entry_day"] == _day(f, 300).isoformat() and r["exit_day"] == _day(f, 303).isoformat() and r["net"] < 0


def test_a_rule_book_fills_a_close_signal_at_the_next_sessions_open():
    """The realistic fill (the default): the signal at a close is an order, filled at the next open with slippage."""
    sd = strategies.parse({**T._ON_CLOSE, "name": "Cross 110", "long_entry": C("close", "cross_above", 110), "long_exit": C("close", "lt", 100)})
    closes = [100.0] * 300 + [115.0, 116.0, 112.0, 95.0] + [100.0] * 5
    f = _gapped(closes)
    b = T.new_book("t", "T", "x")
    assert b["fill"] == T.FILL == "next_open" and b["orders"] == []
    prep = {"AAA.NS": T.Prepared(sd, f)}
    acts = {i: T.step(b, sd, prep, {"AAA.NS": i}, None, _day(f, i)) for i in range(280, len(closes))}
    assert acts[300]["bought"] == [] and acts[300]["orders"] == [{"symbol": "AAA.NS", "side": "buy", "why": "entry rule", "placed": _day(f, 300).isoformat()}]
    got = acts[301]["bought"][0]
    assert abs(got["price"] - f.open[301] * (1 + T.SLIPPAGE_BPS / 1e4)) < 1e-3 and f.open[301] != f.close[300]
    assert "at the next open" in got["why"]
    assert acts[303]["sold"] == [] and acts[303]["orders"][0]["side"] == "sell"  # the exit rule at 303's close
    r = b["closed"][0]
    assert r["entry_day"] == _day(f, 301).isoformat() and r["exit_day"] == _day(f, 304).isoformat()
    assert abs(r["exit"] - f.open[304] * (1 - T.SLIPPAGE_BPS / 1e4)) < 1e-3 and r["rules_version"] is None and r["full"] is True
    assert b["slippage"] > 0
    out = T.backtest(sd, T.Data(frames={"AAA.NS": f}, nifty=f), _day(f, 280), _day(f, len(closes) - 1))
    assert out["fill"] == "next_open" and out["closed"] == 1 and out["slippage"] > 0


def test_an_order_whose_stock_opens_under_its_stop_is_not_bought():
    b = T.new_book("t", "T", "x")
    sd = strategies.builtin("web-adx-di")
    f = _walk(400, 3)
    p = T.Prepared(sd, f)
    i = 300
    b["orders"] = [{"symbol": "AAA.NS", "side": "buy", "why": "entry rule", "placed": "x", "init_stop": float(f.open[i]) + 1}]
    act = T.step(b, sd, {"AAA.NS": p}, {"AAA.NS": i}, None, _day(f, i))
    assert act["bought"] == [] and "not bought" in act["note"] and not b["positions"]
    b["orders"] = [{"symbol": "BBB.NS", "side": "buy", "why": "entry rule", "placed": "x"}]  # no bar today: not made, said
    act = T.step(b, sd, {"AAA.NS": p}, {"AAA.NS": i}, None, _day(f, i))
    assert "was not made" in act["note"] and b["orders"] == []


def test_ranked_entries_fill_the_free_positions_best_first():
    sd = strategies.builtin("web-williams-r2")  # ranked by Williams %R(2), the lowest first
    rng = np.random.default_rng(3)
    frames = {}
    for k in range(14):
        c = list(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 300))))
        c[-1] = c[-2] * (0.97 - 0.002 * k)  # all fall hard on the last day: 14 signals, the deeper ones rank first
        frames[f"S{k:02d}.NS"] = _frame(c, f"S{k:02d}.NS")
    prep = {s: T.Prepared(sd, f) for s, f in frames.items()}
    idx = {s: f.n - 1 for s, f in frames.items()}
    deep = sorted(frames, key=lambda s: float(prep[s].rank[idx[s]]), reverse=True)[:10]
    b = T.new_book("t", "T", "x", fill="close")
    act = T.step(b, sd, prep, idx, None, _day(next(iter(frames.values())), 299))
    assert len(act["bought"]) == 10 and "positions held" in act["note"]
    assert {x["symbol"] for x in act["bought"]} == set(deep)
    b = T.new_book("t", "T", "x")  # the next open: ten orders, best first
    act = T.step(b, sd, prep, idx, None, _day(next(iter(frames.values())), 299))
    assert act["bought"] == [] and [o["symbol"] for o in b["orders"]] == deep and "held or ordered" in act["note"]
    members = set(deep[5:]) | {s for s in frames if s not in deep}  # a stock out of the index that day is not bought
    b = T.new_book("t", "T", "x")
    T.step(b, sd, prep, idx, None, _day(next(iter(frames.values())), 299), members=members)
    assert {o["symbol"] for o in b["orders"]} <= members and not set(deep[:5]) & {o["symbol"] for o in b["orders"]}


def _trending(n_stocks=12, n=320, nifty_drift=0.001):
    frames = {}
    for k in range(n_stocks):
        c = 100 * np.exp(np.cumsum(np.full(n, 0.0005 + 0.0002 * k)))
        frames[f"S{k:02d}.NS"] = _frame(list(c), f"S{k:02d}.NS")
    nifty = _frame(list(10000 * np.exp(np.cumsum(np.full(n, nifty_drift)))), "^NSEI")
    return frames, nifty


def test_a_rotation_rebalances_only_in_a_new_week():
    sd = strategies.builtin("web-below-sma20")
    frames, nifty = _trending()
    f0 = next(iter(frames.values()))
    prep = {s: T.Prepared(sd, f) for s, f in frames.items()}
    b = T.new_book("t", "T", "x", fill="close")
    first = T.step(b, sd, prep, {s: 270 for s in frames}, (nifty.close, 270), _day(f0, 270))
    assert len(first["bought"]) == 10 and b["last_period"] == T.period_key(_day(f0, 270), "weekly")
    same = next(i for i in range(271, 320) if T.period_key(_day(f0, i), "weekly") == b["last_period"])
    act = T.step(b, sd, prep, {s: same for s in frames}, (nifty.close, same), _day(f0, same))
    assert act["bought"] == [] and act["sold"] == []  # the same week: nothing changes
    new = next(i for i in range(271, 320) if T.period_key(_day(f0, i), "weekly") != b["last_period"])
    T.step(b, sd, prep, {s: new for s in frames}, (nifty.close, new), _day(f0, new))
    assert b["last_period"] == T.period_key(_day(f0, new), "weekly")


def test_a_rotation_decides_at_the_weeks_last_close_and_fills_at_the_next_open():
    sd = strategies.builtin("web-below-sma20")
    frames, nifty = _trending()
    f0 = next(iter(frames.values()))
    prep = {s: T.Prepared(sd, f) for s, f in frames.items()}
    week_ends, _ = T._flags(T._ords(f0))
    b = T.new_book("t", "T", "x")
    first = T.step(b, sd, prep, {s: 270 for s in frames}, (nifty.close, 270), _day(f0, 270))  # a new book: its first evening
    assert first["bought"] == [] and len(b["orders"]) == 10
    nxt = T.step(b, sd, prep, {s: 271 for s in frames}, (nifty.close, 271), _day(f0, 271))
    assert len(nxt["bought"]) == 10 and all(abs(x["price"] - frames[x["symbol"]].open[271] * (1 + T.SLIPPAGE_BPS / 1e4)) < 1e-3 for x in nxt["bought"])
    mid = next(i for i in range(272, 320) if int(T._ords(f0)[i]) not in week_ends)
    act = T.step(b, sd, prep, {s: mid for s in frames}, (nifty.close, mid), _day(f0, mid))
    assert act["bought"] == act["sold"] == [] and not b["orders"]  # mid-week: nothing
    end = next(i for i in range(mid, 320) if int(T._ords(f0)[i]) in week_ends)
    T.step(b, sd, prep, {s: end for s in frames}, (nifty.close, end), _day(f0, end), week_end=True)
    assert b["last_period"] == T.period_key(_day(f0, end), "weekly")


def test_a_rotation_gate_under_the_200_day_average_holds_nothing():
    sd = strategies.parse({**T._ON_CLOSE, "name": "x", "rotation": {"score": "momentum_6m", "gate": "nifty_above_sma200"}})
    frames, nifty = _trending(nifty_drift=-0.001)
    want, why = T.picks(sd.rotation, {s: (f.close, 300) for s, f in frames.items()}, (nifty.close, 300))
    assert want == [] and "200-day average" in why


# --- Parabolic SAR, ADX, Ichimoku, weekly Supertrend -------------------------------------------------------------------------------


def test_the_sar_path_is_the_engines_psar_with_the_stop_in_force():
    for seed in (1, 2, 3):
        f = _walk(900, seed)
        val, dirn = (f.get("psar", {"step": 0.02, "max_step": 0.2}, k) for k in ("value", "direction"))
        lv, up, turned, nxt, nup = T.sar_path(f.high, f.low)
        assert turned.sum() > 20
        for i in range(1, f.n):
            if turned[i]:  # the bar touched the stop in force, and the trend turned on it
                assert (f.low[i] <= lv[i]) if up[i] else (f.high[i] >= lv[i])
                assert dirn[i] == (-1 if up[i] else 1)
            else:
                assert abs(val[i] - lv[i]) < 1e-9 and dirn[i] == (1 if up[i] else -1)
                assert (f.low[i] > lv[i]) if up[i] else (f.high[i] < lv[i])
        part = T.sar_path(f.high[:600], f.low[:600])  # the stop for the bar after the last: the next bar's level
        assert abs(part[3] - lv[600]) < 1e-9 and part[4] == up[600]


def test_the_sar_book_buys_on_the_touch_and_sells_at_the_stop():
    f = _walk(700, 5)
    sd = strategies.builtin("web-parabolic-sar")
    p = T.Prepared(sd, f)
    lv, up, turned, _, _ = T.sar_path(f.high, f.low)
    assert p.entry.sum() > 5 and p.exit.sum() > 5
    for i in np.flatnonzero(p.entry):  # a buy stop at the falling SAR: at the SAR, or at the open above it
        assert turned[i] and not up[i] and p.entry_px[i] == max(f.open[i], lv[i]) and p.entry_px[i] <= f.high[i] + 1e-9
    for i in np.flatnonzero(p.exit):
        assert turned[i] and up[i] and p.exit_px[i] == min(f.open[i], lv[i]) and p.exit_px[i] >= f.low[i] - 1e-9
    b = T.new_book("t", "T", "x")
    for i in range(T.MIN_BARS, f.n):
        T.step(b, sd, {"AAA.NS": p}, {"AAA.NS": i}, None, _day(f, i))
        if b["positions"]:
            assert b["positions"]["AAA.NS"]["stop"] == round(float(lv[i + 1] if i + 1 < f.n else p.next_level), 2)
    assert len(b["closed"]) >= 3
    k = {_day(f, i).isoformat(): i for i in range(f.n)}
    for c in b["closed"]:
        i, j = k[c["entry_day"]], k[c["exit_day"]]
        assert p.entry[i] and p.exit[j] and c["why"].startswith("the low touched the SAR")
        assert abs(c["entry"] - round(p.entry_px[i] * (1 + T.SLIPPAGE_BPS / 1e4), 4)) < 1e-3
        assert abs(c["exit"] - round(p.exit_px[j] * (1 - T.SLIPPAGE_BPS / 1e4), 4)) < 1e-3


@pytest.mark.parametrize("fill", ["close", "next_open"])
def test_adx_buys_the_di_cross_and_keeps_the_signal_lows_stop_trailed_by_the_sar(fill):
    f = _walk(900, 7, drift=0.001)
    sd = strategies.builtin("web-adx-di")
    p = T.Prepared(sd, f)
    a, pdi, mdi = (f.get("adx", {"period": 14}, k) for k in ("adx", "plus_di", "minus_di"))
    for i in range(1, f.n):
        assert bool(p.entry[i]) == bool(a[i] > 25 and pdi[i] > mdi[i] and pdi[i - 1] <= mdi[i - 1])
    assert p.entry.sum() >= 3
    b = T.new_book("t", "T", "x", fill=fill)
    seen_cross_back = False
    for i in range(T.MIN_BARS, f.n):
        pos = b["positions"].get("AAA.NS")
        if pos and pos["day"] != _day(f, i).isoformat():
            stop = p.stop_at(i, pos)
            assert stop >= pos["init_stop"] - 1e-9  # never under the signal day's low
            if p.up[i] and p.level[i] > pos["init_stop"]:
                assert stop == p.level[i]  # the SAR, once above that low
            hit = p.exit_at(i, pos, False)
            assert (hit is not None) == bool(f.low[i] <= stop)
            seen_cross_back |= hit is None and pdi[i] < mdi[i]  # +DI back under -DI alone: still held
            if hit:
                assert hit[0] == min(f.open[i], stop)
        act = T.step(b, sd, {"AAA.NS": p}, {"AAA.NS": i}, None, _day(f, i))
        if act["bought"] and fill == "close":
            pos = b["positions"]["AAA.NS"]
            assert pos["init_stop"] == round(float(f.low[i]), 4) and pos["stop"] == round(p.next_stop(i, pos), 2)
        if act["bought"] and fill == "next_open":  # the signal day's low, bought at this open (and stopped today, if touched)
            assert p.entry[i - 1] and abs(act["bought"][0]["price"] - f.open[i] * (1 + T.SLIPPAGE_BPS / 1e4)) < 1e-3
            pos = b["positions"].get("AAA.NS")
            if pos is not None:
                assert pos["init_stop"] == round(float(f.low[i - 1]), 4) and f.low[i] > p.stop_at(i, pos)
            else:
                assert act["sold"] and act["sold"][0]["why"].startswith("the stop")
    assert b["closed"] and all(c["why"].startswith("the stop") for c in b["closed"])
    assert seen_cross_back


def _ichimoku_reference(f: Frame):
    """StockCharts' three steps, read straight from the page: the bias (close above the cloud's lower line), the
    pullback (a close under the base line, the bias holding), the signal (the first later close above the conversion
    line); the stop: the lowest low from the pullback's first close to the signal."""
    tk, kj, cb = (f.get("ichimoku", {}, k) for k in ("tenkan", "kijun", "cloud_bottom"))
    entry, stop = np.zeros(f.n, bool), np.full(f.n, np.nan)
    start = None
    for i in range(f.n):
        if not np.isfinite(tk[i] + kj[i] + cb[i]) or f.close[i] <= cb[i]:
            start = None
        elif start is not None and f.close[i] > tk[i]:
            entry[i], stop[i], start = True, f.low[start:i + 1].min(), None
        elif start is None and f.close[i] < kj[i]:
            start = i
    return entry, stop


def test_ichimoku_buys_the_pullback_and_stops_under_its_low():
    for seed in (11, 12):
        f = _walk(900, seed, drift=0.0008)
        p = T.Prepared(strategies.builtin("web-ichimoku"), f)
        entry, stop = _ichimoku_reference(f)
        assert entry.sum() >= 3 and (p.entry == entry).all() and np.allclose(p.init_stop, stop, equal_nan=True)


@pytest.mark.parametrize("fill", ["close", "next_open"])
def test_the_weekly_supertrend_reads_the_weeks_and_acts_at_the_weeks_close(fill):
    f = _walk(1600, 16, drift=0.0002, start=date(2019, 1, 1))  # six years: a weekly trend turns a few times
    sd = strategies.builtin("web-supertrend")
    p = T.Prepared(sd, f)
    wf, wk = T.weekly_bars(f)
    assert wf.n == len(set(((f.day + 3) // 7).tolist())) and all(_day(wf, w).weekday() == 0 for w in range(1, wf.n))
    d = wf.get("supertrend", {"period": 10, "multiplier": 3.0}, "direction")
    for i in range(f.n):
        w = wk[i]
        assert bool(p.entry[i]) == bool(w > 0 and d[w] > 0 and d[w - 1] < 0) and bool(p.exit[i]) == bool(d[w] < 0)
    i = int(np.flatnonzero(p.entry)[0])
    assert p.entry_at(i, True) and not p.entry_at(i, False)  # mid-week: nothing
    week_ends, _ = T._flags(T._ords(f))
    b = T.new_book("t", "T", "x", fill=fill)
    for i in range(T.MIN_BARS, f.n):
        T.step(b, sd, {"AAA.NS": p}, {"AAA.NS": i}, None, _day(f, i), week_end=int(T._ords(f)[i]) in week_ends)
    assert len(b["closed"]) >= 2
    o = [int(x) for x in T._ords(f)]
    after = {o[k + 1] for k in range(len(o) - 1) if o[k] in week_ends}  # a week's first session
    for c in b["closed"]:
        days = {date.fromisoformat(c["entry_day"]).toordinal(), date.fromisoformat(c["exit_day"]).toordinal()}
        assert days <= (week_ends if fill == "close" else after)


@pytest.mark.parametrize("sid", ["web-parabolic-sar", "web-adx-di", "web-ichimoku", "web-supertrend", "web-ema-20-50", "web-williams-r2"])
def test_no_daily_rule_reads_a_later_bar(sid):
    """What a strategy says at a bar is the same when the bars after it are not there yet."""
    f = _walk(700, 17)
    sd = strategies.builtin(sid)
    full = T.Prepared(sd, f)
    last_of_week = np.r_[T.weekly_bars(f)[1][1:] != T.weekly_bars(f)[1][:-1], True]
    for k in (320, 451, 600, 699):
        part = T.Prepared(sd, _cut(f, k))
        rows = np.flatnonzero(last_of_week[:k]) if sd.trial.kind == "supertrend_weekly" else np.arange(k)  # a forming week: not read
        assert (part.entry[rows] == full.entry[rows]).all(), sid
        if full.exit is not None:
            assert (part.exit[rows] == full.exit[rows]).all(), sid
        assert np.allclose(part.entry_px[:k], full.entry_px[:k], equal_nan=True) and np.allclose(part.rank, full.rank[:k], equal_nan=True)
        if full.level is not None:
            assert np.allclose(part.level, full.level[:k], equal_nan=True) and abs(part.next_level - full.level[k]) < 1e-9 if k < f.n else True
        if full.init_stop is not None:
            assert np.allclose(part.init_stop, full.init_stop[:k], equal_nan=True)


# --- Bollinger mean reversion, 5-minute bars ------------------------------------------------------------------------------------------


def _five(days=3, seed=3, sym="AAA.NS", start=date(2026, 12, 14), vol=0.0015) -> Frame:
    """Quiet, ranging 5-minute sessions (09:15 to 15:25, 75 bars), pulled back towards 1000."""
    rng = np.random.default_rng(seed)
    bars, px, d, made = [], 1000.0, start, 0
    while made < days:
        if d.weekday() < 5:
            t0 = datetime(d.year, d.month, d.day, 9, 15, tzinfo=IST).timestamp()
            for k in range(75):
                o = px
                c = o * math.exp(rng.normal(0, vol)) + (1000 - o) * 0.05
                hi, lo = max(o, c) * (1 + abs(rng.normal(0, vol))), min(o, c) * (1 - abs(rng.normal(0, vol)))
                bars.append([t0 + k * 300, o, hi, lo, c, 1e5])
                px = c
            made += 1
        d += timedelta(days=1)
    return Frame(bars, 5, sym)


def test_bollinger_signals_are_its_published_conditions():
    f = _five(4)
    p = T.Intraday(f)
    up, lo = (f.get("bbands", {"period": 20, "mult": 2.0}, k) for k in ("upper", "lower"))
    adx = f.get("adx", {"period": 14}, "adx")
    o, h, l, c = f.open, f.high, f.low, f.close
    n = 0
    for i in range(20, f.n):
        if not (np.isfinite(adx[i]) and np.isfinite(lo[i])):
            assert not p.long[i] and not p.short[i]
            continue
        body, lw, uw = abs(c[i] - o[i]), min(c[i], o[i]) - l[i], h[i] - max(c[i], o[i])
        eng_up = c[i] > o[i] and c[i - 1] < o[i - 1] and o[i] <= c[i - 1] and c[i] >= o[i - 1]
        eng_dn = c[i] < o[i] and c[i - 1] > o[i - 1] and o[i] >= c[i - 1] and c[i] <= o[i - 1]
        hi_now, lo_now, hi_then, lo_then = h[i - 9:i + 1].max(), l[i - 9:i + 1].min(), h[i - 19:i - 9].max(), l[i - 19:i - 9].min()
        trend = (hi_now > hi_then and lo_now > lo_then) or (hi_now < hi_then and lo_now < lo_then)
        ok = adx[i] <= 25 and not trend
        want_l = ok and l[i] <= lo[i] and ((lw > 1.5 * body and c[i] > l[i]) or eng_up) and c[i] > lo[i]
        want_s = ok and h[i] >= up[i] and ((uw > 1.5 * body and c[i] < h[i]) or eng_dn) and c[i] < up[i]
        assert bool(p.long[i]) == want_l and bool(p.short[i]) == want_s, i
        n += want_l + want_s
    assert n >= 3
    part = T.Intraday(_cut(f, 150))  # no later bar is read
    for k in ("long", "short", "stop_long", "stop_short", "target"):
        assert np.array_equal(getattr(part, k), getattr(p, k)[:150], equal_nan=k not in ("long", "short"))


def test_a_bollinger_day_enters_at_the_next_open_and_is_flat_by_15_25():
    frames = {f"S{k}.NS": _five(3, seed=10 + k, sym=f"S{k}.NS") for k in range(8)}
    preps = {s: T.Intraday(f) for s, f in frames.items()}
    day = date(2026, 12, 16)
    trades, missed = T.intraday_day(preps, day)
    assert len(trades) >= 3
    for tr in trades:
        f, pr = frames[tr["symbol"]], preps[tr["symbol"]]
        j = int(np.flatnonzero(f.t == datetime.combine(day, datetime.strptime(tr["entry_time"], "%H:%M").time(), IST).timestamp())[0])
        x = int(np.flatnonzero(f.t == datetime.combine(day, datetime.strptime(tr["exit_time"], "%H:%M").time(), IST).timestamp())[0])
        long_ = tr["side"] == "long"
        assert tr["entry"] == f.open[j] and (pr.long[j - 1] if long_ else pr.short[j - 1])  # the bar before signalled: in at this open
        assert f.minute[j - 1] < T.LAST_SIGNAL_MIN and tr["exit_time"] <= "15:20" and x - j <= T.BB_TIME_BARS
        stop, target = (pr.stop_long if long_ else pr.stop_short)[j - 1], pr.target[j - 1]
        if tr["why"] == "the stop":
            assert tr["exit"] == (min(f.open[x], stop) if long_ else max(f.open[x], stop))
        elif tr["why"].startswith("the middle band"):
            assert tr["exit"] == (max(f.open[x], target) if long_ else min(f.open[x], target))
        else:
            assert tr["exit"] == f.close[x] and (x - j == T.BB_TIME_BARS or tr["exit_time"] == "15:20")
    one, missed1 = T.intraday_day(preps, day, slots=1)  # one position at a time: no two trades overlap
    held = sorted((tr["entry_time"], tr["exit_time"]) for tr in one)
    assert all(a[1] < b[0] for a, b in zip(held, held[1:])) and missed1 >= missed
    b = T.new_book("bb", "BB", day.isoformat())
    act = T.step_intraday(b, trades, missed, day)
    assert b["positions"] == {} and len(b["closed"]) == len(trades) == len(act["trades"]) and b["equity"][-1][1] == round(b["cash"], 2)
    assert abs(T.CAPITAL + sum(c["net"] for c in b["closed"]) - b["cash"]) < 0.01 * len(trades) and b["charges"] > 0
    shorts = [c for c in b["closed"] if c["side"] == "short"]
    for c in shorts:  # a short gains when the price falls: sold at the entry, bought back at the exit
        fee = c["entry"] * c["qty"] - c["exit"] * c["qty"] - c["net"]
        assert fee > 0
    b["cash"] = 50_000.0
    assert T.intraday_slots(b) == 0  # a book that lost its money stops


# --- dual momentum GEM ----------------------------------------------------------------------------------------------------------------


def _fund(sym: str, yearly: float, n=700, start=date(2024, 1, 1)) -> Frame:
    return _frame(list(100 * np.exp(np.arange(n) * math.log(1 + yearly) / 252)), sym, start, spread=0.0)


def test_gem_holds_the_stronger_stocks_when_the_us_beats_t_bills_else_bonds():
    us = {"IVV": _fund("IVV", 0.15), "VEU": _fund("VEU", 0.25), "BND": _fund("BND", 0.03), "BIL": _fund("BIL", 0.04)}
    k = us["IVV"].n - 30
    pick, why = T.gem_choice(us, k)
    assert pick == "VEU" and "beat T-bills" in why  # the US over T-bills, the world stronger still
    assert T.gem_choice({**us, "IVV": _fund("IVV", 0.02)}, k)[0] == "BND"  # the US under T-bills: bonds, whatever the world did
    assert T.gem_choice({**us, "IVV": _fund("IVV", 0.02), "VEU": _fund("VEU", 0.5)}, k)[0] == "BND"
    assert T.gem_choice({**us, "VEU": _fund("VEU", 0.05)}, k)[0] == "IVV"
    f0 = us["IVV"]
    out = T.backtest(strategies.builtin("web-dual-momentum"), T.Data(frames={}, nifty=_fund("^NSEI", 0.1), us=us), _day(f0, 400), _day(f0, 600))
    assert out["open"] == 1 and out["positions"][0]["symbol"] == "VEU" and out["closed"] == 0
    b = T.new_book("g", "G", "x")
    a1 = T.step_gem(b, us, _day(f0, 400))
    assert b["pending"]["want"] == "VEU" and not b["positions"] and "bought at the next US close" in a1["note"]
    T.step_gem(b, us, _day(f0, 401))  # the US bar dated the day before: the fill
    assert list(b["positions"]) == ["VEU"] and b["closed"] == [] and "pending" not in b
    assert abs(b["positions"]["VEU"]["price"] - float(us["VEU"].close[400]) * (1 + T.SLIPPAGE_BPS / 1e4)) < 1e-6
    gone = T.step_gem(T.new_book("g", "G", "x"), {k_: v for k_, v in us.items() if k_ != "BIL"}, _day(f0, 400))
    assert "data unavailable" in gone["note"] and "BIL" in gone["note"]  # nothing made up


def test_gem_switches_only_at_the_months_turn():
    n = 700
    ivv = 100 * np.exp(np.arange(n) * 0.0006)
    ivv[450:] = ivv[449] * np.exp(-np.arange(n - 450) * 0.004)  # the US falls hard from bar 450
    us = {"IVV": _frame(list(ivv), "IVV", spread=0.0), "VEU": _fund("VEU", 0.05), "BND": _fund("BND", 0.03), "BIL": _fund("BIL", 0.04)}
    f0 = us["IVV"]
    b = T.new_book("g", "G", "x")
    held = []
    for i in range(380, 640):
        T.step_gem(b, us, _day(f0, i))
        held.append(tuple(b["positions"]))
    assert ("IVV",) in held and list(b["positions"]) == ["BND"]
    assert b["closed"] and all(date.fromisoformat(c["exit_day"]).day <= 3 for c in b["closed"])  # sold on a month's first session
    fill = {date.fromisoformat(c["exit_day"]) for c in b["closed"]}
    for d in fill:  # decided on the last close of the month before (the bar before the fill)
        k = T._last_at(T._ords(f0), d.toordinal())
        assert date.fromordinal(int(T._ords(f0)[k - 1])).month != d.month


# --- the NSE indices ---------------------------------------------------------------------------------------------------------------


def _hist_set(n_stocks: int, n=800, start=date(2022, 1, 3), seed=5, volume=None):
    rng = np.random.default_rng(seed)
    out = {}
    for k in range(n_stocks):
        c = 100 * np.exp(np.cumsum(rng.normal(0.0002 * (k % 7), 0.005 + 0.0005 * k, n)))
        f = _frame(list(c), f"S{k:03d}.NS", start)
        f.volume[:] = volume(k) if volume else 1e6
        out[f.symbol] = T.Hist(f)
    return out


def test_the_yearly_volatility_is_the_std_of_daily_log_returns():
    h = _hist_set(1)["S000.NS"]
    cut = int(h.ords[600])
    c = h.close[(h.ords > cut - 365) & (h.ords <= cut)]
    assert abs(T._year_vol(h, cut) - np.std(np.diff(np.log(c)), ddof=1)) < 1e-15
    assert abs(T._year_vol(h, cut, annualise=True) - T._year_vol(h, cut) * math.sqrt(252)) < 1e-12
    assert T._year_vol(h, int(h.ords[200])) is None  # under a year of listing
    assert T._year_vol(h, int(h.ords[-1]) + 30) is None  # no price for a month: stale


def test_the_low_volatility_review_is_nses_method():
    hist = _hist_set(70, volume=lambda k: 1e6 if k == 69 else (1e9 if k % 2 == 0 else 1e3))  # odd ones trade less than "the Nifty 50"
    cal = next(iter(hist.values())).ords
    r = T.low_vol_review(hist, cal, 2024, 9, None, ["S069.NS"])
    cut = date.fromisoformat(r["cutoff"])
    assert r["review"] == "2024-09" and (cut.year, cut.month) == (2024, 8) and cut.toordinal() == T.month_last(cal, 2024, 8)
    vols = {s: T._year_vol(h, cut.toordinal()) for s, h in hist.items()}
    rank = sorted(vols, key=vols.get)
    assert set(r["members"]) == set(rank[:30])  # the 30 lowest
    inv = {s: 1 / vols[s] for s in r["members"]}
    raw = {s: v / sum(inv.values()) for s, v in inv.items()}
    assert set(r["capped"]) == {s for s in r["members"] if int(s[1:4]) % 2 == 1} and abs(sum(r["weights"].values()) - 1) < 1e-9
    assert all(r["weights"][s] <= T.LOW_VOL_CAP + 1e-9 for s in r["capped"]) and any(raw[s] > T.LOW_VOL_CAP for s in r["capped"])
    free = [s for s in r["members"] if s not in r["capped"]]
    assert all(r["weights"][s] > raw[s] for s in free)  # the excess goes to the others
    assert all(abs(r["weights"][s] / r["weights"][free[0]] - inv[s] / inv[free[0]]) < 1e-9 for s in free)  # in proportion
    plain = T.low_vol_review(hist, cal, 2024, 9, None, [])  # no Nifty 50 turnover known: 1 / volatility exactly
    assert all(abs(plain["weights"][s] - raw[s]) < 1e-12 for s in r["members"]) and plain["capped"] == []
    held = [rank[40]] + rank[:29]  # ranked 41 and held: kept (within the top 60)
    assert rank[40] in T.low_vol_review(hist, cal, 2024, 9, held, [])["members"]
    held = [rank[65]] + rank[:29]  # ranked 66: out
    r3 = T.low_vol_review(hist, cal, 2024, 9, held, [])
    assert rank[65] not in r3["members"] and set(r3["members"]) == set(rank[:30])
    given = T.low_vol_review(hist, cal, 2024, 9, None, [], members=rank[35:65])  # the index's own list: only weighted
    assert given["members"] == rank[35:65] and given["ranks"] == {}


def test_the_momentum_review_is_nses_method():
    hist = _hist_set(80, seed=9)
    cal = next(iter(hist.values())).ords
    r = T.momentum_review(hist, cal, 2024, 12, None)
    e1, e7, e13 = (T.month_last(cal, *T._add_months(2024, 12, k)) for k in (-1, -7, -13))
    assert [date.fromordinal(e).month for e in (e1, e7, e13)] == [11, 5, 11] and r["cutoff"] == date.fromordinal(e1).isoformat()
    mr12, mr6 = {}, {}
    for s, h in hist.items():  # NSE: (P(M-1) / P(M-13) - 1) / sigma and (P(M-1) / P(M-7) - 1) / sigma
        sig = T._year_vol(h, e1, annualise=True)
        c1, c7, c13 = (float(h.close[h.at(e)]) for e in (e1, e7, e13))
        mr12[s], mr6[s] = (c1 / c13 - 1) / sig, (c1 / c7 - 1) / sig
    a12, a6 = np.array(list(mr12.values())), np.array(list(mr6.values()))
    z = 0.5 * (a12 - a12.mean()) / a12.std() + 0.5 * (a6 - a6.mean()) / a6.std()
    score = {s: (1 + x if x >= 0 else 1 / (1 - x)) for s, x in zip(mr12, z)}
    rank = sorted(score, key=lambda s: -score[s])
    assert r["members"] == rank[:30] and all(abs(r["scores"][s] - round(score[s], 4)) < 1e-12 for s in r["members"])
    assert abs(sum(r["weights"].values()) - 1) < 1e-9 and max(r["weights"].values()) <= T.MOM_CAP + 1e-9
    uncapped = [s for s in r["members"] if r["weights"][s] < T.MOM_CAP - 1e-9]
    assert all(abs(r["weights"][s] / r["weights"][uncapped[0]] - score[s] / score[uncapped[0]]) < 1e-9 for s in uncapped)
    assert rank[40] in T.momentum_review(hist, cal, 2024, 12, [rank[40]] + rank[:29])["members"]  # ranked 41 and held: kept (within 45)
    r3 = T.momentum_review(hist, cal, 2024, 12, [rank[50]] + rank[15:44])
    assert rank[50] not in r3["members"] and set(rank[:15]) <= set(r3["members"])  # ranked 51: out; the top 15 always in


def test_a_new_index_book_starts_from_the_published_members_of_their_review():
    names = L.LOW_VOL_30 + [s for s in L.NIFTY100 if s not in L.LOW_VOL_30][:20]
    days = fakes.weekdays_until(fakes.END, 800)
    rng = np.random.default_rng(2)
    hist = {s: T.Hist(_frame(list(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 800)))), s, days=days)) for s in names}
    cal = next(iter(hist.values())).ords
    today = fakes.END.toordinal()
    assert T.last_effective("low_vol_30", cal, today, False) == T.SNAPSHOT_REVIEW["low_vol_30"] == (2026, 9)
    assert T.last_effective("momentum_30", cal, today, False) == T.SNAPSHOT_REVIEW["momentum_30"] == (2026, 6)
    assert T.last_effective("low_vol_30", cal, date(2026, 12, 31).toordinal(), True) == (2026, 12)  # the review day itself
    res = T.index_start("low_vol_30", hist, cal, today, False, L.LOW_VOL_30)
    assert res["members"] == L.LOW_VOL_30 and res["review"] == "2026-09" and "own members" in res["why"]
    worked = T.index_start("low_vol_30", hist, cal, today, False, None)  # without the list: the reviews in turn, from the data
    assert worked["review"] == "2026-09" and len(worked["members"]) == 30 and set(worked["members"]) <= set(names)
    sd = strategies.builtin("web-low-volatility")
    b = T.new_book("web-low-volatility", sd.name, fakes.END.isoformat())
    act = T.step_index(b, sd, hist, fakes.END, cal, False, snapshot=L.LOW_VOL_30)
    assert set(b["positions"]) == set(L.LOW_VOL_30) and b["review"] == "2026-09" and len(act["bought"]) == 30
    again = T.step_index(b, sd, hist, fakes.END + timedelta(days=1), cal, False, snapshot=L.LOW_VOL_30)
    assert again["bought"] == [] and again["sold"] == []  # no review due: held as it is
    held = set(b["positions"])
    T.step_index(b, sd, hist, fakes.END, cal, True, eligible={s[:-3] for s in names[:40]})  # a review day (the F&O list known)
    assert b["review"] == "2026-12" and "due" not in b and set(b["members"]) <= set(names[:40]) | held


# --- the backtests' figures ----------------------------------------------------------------------------------------------------------


def test_a_portfolios_trims_and_last_sale_are_one_trade():
    """Counted as trades, a portfolio's trims of its winners made a win rate near 100%: a position is one trade."""
    b = T.new_book("t", "T", "2026-01-01")
    T.rebalance_to(b, {"A.NS": 0.5, "B.NS": 0.5}, {"A.NS": 100.0, "B.NS": 100.0}, "2026-01-01", "in", "out")
    for k, pa in enumerate((110.0, 121.0, 133.0)):  # A rises: trimmed back to its weight three times
        T.rebalance_to(b, {"A.NS": 0.5, "B.NS": 0.5}, {"A.NS": pa, "B.NS": 100.0 - 5 * k}, f"2026-0{k + 2}-01", "in", "out")
    T.rebalance_to(b, {"B.NS": 1.0}, {"A.NS": 120.0, "B.NS": 85.0}, "2026-06-01", "in", "out")  # A leaves at a loss on its last buy
    T.rebalance_to(b, {}, {"B.NS": 80.0}, "2026-07-01", "in", "out")
    trims = [c for c in b["closed"] if not c["full"]]
    assert len(trims) >= 3 and all(c["net"] > 0 for c in trims if c["symbol"] == "A.NS")
    trips = T.round_trips(b["closed"])
    assert [t["symbol"] for t in trips] == ["A.NS", "B.NS"] and trips[0]["parts"] >= 4
    assert abs(sum(t["net"] for t in trips) - sum(c["net"] for c in b["closed"])) < 1e-6  # nothing lost or counted twice
    sm = T.summary(b)
    assert sm["closed"] == 2 and sm["sells"] == len(b["closed"]) and sm["win_rate"] == 50.0
    assert abs(T.CAPITAL + T.performance({**b, "equity": [["2026-07-01", b["cash"], 0.0]]})["realized"] - b["cash"]) < 0.01  # nets are kept to the paisa


def test_a_backtest_steps_on_the_exchanges_sessions_when_the_nifty_misses_a_day():
    sd = strategies.parse({**T._ON_CLOSE, "name": "Up", "long_entry": C("close", "gt", 0), "long_exit": C("close", "lt", 0)})
    a = _frame([100.0 + 0.1 * k for k in range(300)], "AAA.NS")
    nifty = Frame(np.delete(np.column_stack([a.t, a.open, a.high, a.low, a.close, a.volume]), 290, axis=0).tolist(), a.interval, "^NSEI")
    cal = T._ords(a)
    books = []
    T.backtest(sd, T.Data(frames={"AAA.NS": a}, nifty=nifty, calendar=cal), _day(a, 285), _day(a, 299), book_out=books)
    assert _day(a, 290).isoformat() in [e[0] for e in books[0]["equity"]]  # the day the Nifty's bars miss is still a session
    T.backtest(sd, T.Data(frames={"AAA.NS": a}, nifty=nifty), _day(a, 285), _day(a, 299), book_out=books)
    assert _day(a, 290).isoformat() not in [e[0] for e in books[1]["equity"]]  # without the calendar: the Nifty's days


def test_a_backtest_buys_only_that_days_members_and_sells_a_stock_whose_prices_end():
    sd = strategies.parse({**T._ON_CLOSE, "name": "Up", "long_entry": C("close", "gt", 0), "long_exit": C("close", "lt", 0)})
    n = 320
    a, bb = _frame([100.0] * n, "AAA.NS"), _frame([100.0 + 0.01 * k for k in range(300)], "BBB.NS")  # BBB's prices end at bar 299
    data = T.Data(frames={"AAA.NS": a, "BBB.NS": bb}, nifty=a,
                  members=[(_day(a, 0).toordinal(), frozenset({"BBB.NS"})), (_day(a, 305).toordinal(), frozenset({"AAA.NS"}))])
    assert data.members_on(_day(a, 300).toordinal()) == {"BBB.NS"} and data.members_on(_day(a, 310).toordinal()) == {"AAA.NS"}
    books = []
    out = T.backtest(sd, data, _day(a, 280), _day(a, n - 1), fill="close", book_out=books)
    b = books[0]
    first = {c["symbol"]: c for c in b["closed"]}
    assert "AAA.NS" not in first and b["positions"]["AAA.NS"]["day"] == _day(a, 305).isoformat()  # bought once a member
    ended = first["BBB.NS"]
    assert ended["exit_day"] == _day(a, 300).isoformat() and "prices end" in ended["why"] and abs(ended["exit"] - bb.close[299] * (1 - T.SLIPPAGE_BPS / 1e4)) < 1e-3
    assert out["trades_bought"] == 2


def test_the_reference_backtests_are_there_for_all_eleven():
    ref = T.reference()
    assert set(ref) == set(T.IDS)
    for sid, r in ref.items():
        assert r["last_year"]["from"] >= "2025-12-15" and r["last_year"]["nifty_change_pct"] is not None and "cagr_pct" in r["last_year"]
        assert r["accounting"]["ok"] is True and r["data_quality"]["status"] and r["last_year"]["benchmark"]["name"].endswith(("TRI", "rupees)"))
        assert r["last_year"]["gross_return_pct"] is not None and r["previous"]["how"]
        if sid != "web-bollinger":  # 5-minute bars of a year only
            assert {"10y", "2016_20", "2021_25", "pre_selection"} <= set(r) and r["10y"]["from"] <= "2017-01-02" and r["10y"]["sharpe"] is not None
            assert r["yearly"] and r["rolling"]["1y"] and r["drawdown"]["worst"]
        kind = strategies.builtin(sid).trial.kind
        if kind in T.DAILY_KINDS:
            assert r["10y"]["fill"] == "next_open" and r["10y"]["published_fill"]["cagr_pct"] is not None
            assert r["data_quality"]["status"] == "point_in_time" and r["10y"]["benchmark"]["name"] == "Nifty 50 TRI"
    note = T.reference_note() or ""
    assert "survivorship" in note and "Yahoo" in note and "next session's open" in note and "independent final validation" in note
    for sid in ("web-low-volatility", "web-nse-momentum"):
        assert ref[sid]["published"]["source"] and ref[sid]["published"]["five_years_pct_a_year"] is not None
        assert ref[sid]["result_basis"] == "index" and ref[sid]["data_quality"]["status"] == "biased" and ref[sid]["10y"]["index"]["cagr_pct"]
    lv = ref["web-low-volatility"]["accounting"]  # the 94% "win rate" was its trims: by position it is not
    assert lv["partial_sells"] > 0.9 * lv["sells"] and ref["web-low-volatility"]["10y"]["win_rate"] < lv["sells_win_rate"]


# --- the retiring of the old strategies, the stored rules -------------------------------------------------------------------------------


def test_the_old_strategies_are_retired_and_the_owners_once(monkeypatch):
    async def go():
        await store.ensure_builtins()  # off: every built-in as before
        async with db.sessions()() as s:
            s.add(db.TradingStrategy(id="mine-1", name="Mine", source="user", definition=strategies.builtin("ema-crossover").model_dump(mode="json"), trading=True))
            await s.commit()
        monkeypatch.setattr(app_config, "RETIRE_OLD_STRATEGIES", True)
        await store.ensure_builtins()
        rows = await store.load_strategies()
        async with db.sessions()() as s:
            s.add(db.TradingStrategy(id="mine-2", name="Later", source="user", definition=strategies.builtin("ema-crossover").model_dump(mode="json")))
            await s.commit()
        await store.ensure_builtins()
        later = (await store.load_strategies(["mine-2"]))["mine-2"]
        mark = await store.Cache().get(store.RETIRE_MARK)
        return rows, later, mark

    rows, later, mark = run(go())
    kept = {k for k, r in rows.items() if not store.is_retired(r)}
    assert kept == set(strategies.KEPT_IDS)
    assert rows["mine-1"].status == "retired" and rows["mine-1"].trading is False and rows["ema-crossover"].trading is False
    assert later.status == "active"  # a strategy of the owner's after the day is not touched
    assert mark["own"] == [{"id": "mine-1", "status": "active", "trading": True}]  # to set it back


def test_a_stored_trial_strategy_takes_the_codes_rules_as_a_new_version_switched_off(client):
    """New rules never trade on an old switch: the version is kept (restorable) and the switch goes off; a version the
    owner restored is not overwritten by the code's at the next start."""
    old = strategies.parse({**T._ON_CLOSE, "name": "Parabolic SAR (daily)", "description": "the rules of before",
                            "long_entry": C(T.I("psar", "direction"), "cross_above", 0), "long_exit": C(T.I("psar", "direction"), "lt", 0)})

    async def go():
        await store.ensure_builtins()
        async with db.sessions()() as s:
            row = await s.get(db.TradingStrategy, "web-parabolic-sar")
            row.definition, row.name, row.trading = old.model_dump(mode="json"), old.name, True
            await store.add_version(s, row, "the rules of before")
            await s.commit()
        await store.ensure_builtins()
        await store.ensure_builtins()  # a second start changes nothing
        row = (await store.load_strategies(["web-parabolic-sar"]))["web-parabolic-sar"]
        return row, await store.versions("web-parabolic-sar")

    row, vers = run(go())
    assert row.definition == strategies.builtin("web-parabolic-sar").model_dump(mode="json") and row.trading is False
    assert row.name == "Parabolic SAR (stop and reverse, long side)" and "switched off until you switch it on again" in row.status_note
    assert sum(v.why == store.TRIAL_UPGRADE_WHY for v in vers) == 1 and any(v.why == "the rules of before" for v in vers)
    before = next(v.version for v in vers if v.why == "the rules of before")
    r = client.post(f"/v1/trading/strategies/web-parabolic-sar/versions/{before}/restore", headers=KEY)  # the owner's rollback
    assert r.status_code == 200, r.text
    run(store.ensure_builtins())
    row = run(store.load_strategies(["web-parabolic-sar"]))["web-parabolic-sar"]
    assert row.definition["name"] == old.name and row.trading is False  # kept as restored, still off


def test_the_strategies_page_keeps_the_fourteen(retire, single, client, monkeypatch):
    lst = client.get("/v1/trading/strategies", headers=KEY).json()
    ids = [x["id"] for x in lst["strategies"]]
    assert set(ids) == set(strategies.KEPT_IDS) and len(ids) == 14
    by = {x["id"]: x for x in lst["strategies"]}
    assert by["web-bollinger"]["own_book"] and by["web-bollinger"]["governance"]["mode"] == "trial" and by["web-bollinger"]["switch_refusal"] is None
    assert by["web-low-volatility"]["trial"]["kind"] == "low_vol_30" and by["web-low-volatility"]["rotation"] is None
    assert by["web-below-sma20"]["rotation"]["rebalance"] == "weekly" and by["web-bollinger"]["timeframe"] == "5m"
    assert by["web-bollinger"]["trial"]["category"] == "intraday" and by["web-williams-r2"]["trial"]["verified"] == "verified"
    r = client.post("/v1/trading/strategies/ema-crossover/trading", json={"on": True, "confirm": True}, headers=KEY)
    assert r.status_code == 409 and "retired" in r.json()["detail"]
    assert client.post("/v1/trading/strategies/ema-crossover/activate", headers=KEY).status_code == 409
    r = client.post("/v1/trading/strategies/web-bollinger/trading", json={"on": True}, headers=KEY)  # no confirm needed: paper, its own book
    assert r.status_code == 200 and r.json()["trading"] is True and r.json()["governance"]["mode"] == "trial"
    assert "web-bollinger" in client.get("/v1/trading/strategies", headers=KEY).json()["trades_with"]
    r = client.post("/v1/trading/strategies/web-bollinger/backtest", json={}, headers=KEY)
    assert r.status_code == 409 and "strategy trial" in r.json()["detail"]


# --- the evening run ------------------------------------------------------------------------------------------------------------


def _at(d: date, hh: int, mm: int = 0) -> float:
    return datetime(d.year, d.month, d.day, hh, mm, tzinfo=IST).timestamp()


UNIVERSE = [f"S{k:02d}.NS" for k in range(12)]


async def _switch(*ids: str, on: bool = True) -> None:
    await store.ensure_builtins()
    async with db.sessions()() as s:
        for sid in ids:
            (await s.get(db.TradingStrategy, sid)).trading = on
        await s.commit()


def _trial(cache) -> T.Trial:
    tr = T.Trial(fakes.FakeMarket(n=600), cache, universe=UNIVERSE)
    tr.PACE_SECONDS = 0
    return tr


def test_the_evening_run_steps_each_switched_on_book_once_a_day():
    async def go():
        tr = _trial(store.Cache())
        none = await tr.run(_at(fakes.END, 16))
        await _switch("web-low-volatility", "web-ema-20-50", "web-dual-momentum")
        traders = await store.switched_on()
        early = await tr.run(_at(fakes.END, 12))
        first = await tr.run(_at(fakes.END, 16))
        again = await tr.run(_at(fakes.END, 17))
        friday = await tr.run(_at(fakes.END + timedelta(days=1), 16))  # the fake data ends on Thursday: no bar for Friday
        books = await store.Cache().get(T.BOOKS_KEY)
        over = await T.overview(store.Cache(), tr)
        return none, early, first, again, friday, books, over, traders

    none, early, first, again, friday, books, over, traders = run(go())
    assert traders == []  # switched on for the trial only: the auto traders never read them
    assert none["ran"] is False and "switched on" in none["why"]
    assert early["ran"] is False and "15:45" in early["why"]
    assert first["ran"] is True and first["books"] == 3 and first["stocks"] == len(UNIVERSE) and first["day"] == fakes.END.isoformat()
    assert first["week_end"] is False and first["month_end"] is False  # a Thursday in mid-month
    assert again["ran"] is False and "already run" in again["why"]
    assert friday["ran"] is False and "no Nifty 50 bar" in friday["why"]
    assert set(books) == {"web-low-volatility", "web-ema-20-50", "web-dual-momentum"}
    lv = books["web-low-volatility"]
    assert set(lv["positions"]) == set(L.LOW_VOL_30) and lv["review"] == "2026-09" and lv["version"] == T.VERSION  # the index's own 30
    assert abs(sum(lv["weights"].values()) - 1) < 1e-6 and lv["equity"][-1][0] == fakes.END.isoformat()
    assert "F&O rule could not be checked" in lv["actions"]["note"]
    assert lv["nifty_start"] == lv["nifty_last"] and lv["on"] is True
    gem = books["web-dual-momentum"]
    assert gem["pending"]["want"] in T.GEM.values() and not gem["positions"]  # bought at the next US close
    items = {x["id"]: x for x in over["strategies"]}
    assert len(items) == 11 and items["web-low-volatility"]["on"] and items["web-low-volatility"]["book"]["open"] == 30
    assert items["web-low-volatility"]["category"] == "allocation" and items["web-low-volatility"]["category_label"] == "Portfolio allocation"
    assert items["web-adx-di"]["pending"] and items["web-williams-r2"]["pending"] == [] and items["web-bollinger"]["kind"] == "bollinger_5m"
    assert items["web-bollinger"]["book"] is None and items["web-bollinger"]["reference"]["last_year"]
    assert over["since"] == fakes.END.isoformat() and [c["id"] for c in over["compare"]] == list(T.COMPARE)
    assert over["runs"][0]["ran"] is True and over["categories"]["intraday"] == "Intraday"


class DayMarket(fakes.FakeMarket):
    """The fake market as it was on `until` (its bars up to that day)."""

    until = fakes.END

    async def candles(self, symbol: str):
        return (await super().candles(symbol)).upto(self.until)


def test_a_switched_off_book_opens_nothing_and_its_positions_still_leave():
    days = fakes.weekdays_until(fakes.END, 8)  # Tue 1 Dec .. Thu 10 Dec: Fri 4 Dec ends a week

    async def go():
        cache = store.Cache()
        mk = DayMarket(n=600)
        tr = T.Trial(mk, cache, universe=UNIVERSE)
        tr.PACE_SECONDS = 0
        await _switch("web-below-sma20")
        out = {}
        for d in days[:4]:  # Tue 2 .. Fri 5 Dec
            mk.until = d
            out[d] = await tr.run(_at(d, 16))
            if d == days[2]:
                await _switch("web-below-sma20", on=False)
        mk.until = days[4]
        out[days[4]] = await tr.run(_at(days[4], 16))
        return out, (await cache.get(T.BOOKS_KEY))["web-below-sma20"]

    out, b = run(go())
    d0, d1, d2, d3, d4 = days[:5]
    assert out[d0]["bought"] == 0 and out[d1]["bought"] == 10  # decided on its first evening, bought at the next open
    assert d3.weekday() == 4 and out[d3]["week_end"] is True and out[d3]["sold"] == 0  # switched off: the sale ordered at the week's close
    assert out[d4]["sold"] == 10 and out[d4]["bought"] == 0  # filled at Monday's open
    assert b["positions"] == {} and b["stopped"] is True and all(c["why"].startswith("switched off: sold at the rebalance") for c in b["closed"])


def test_a_book_of_other_rules_is_archived_never_dropped():
    async def go():
        cache = store.Cache()
        await _switch("web-ema-20-50", "web-williams-r2")
        rows = await store.load_strategies(["web-ema-20-50", "web-williams-r2"])
        old = {**T.new_book("web-ema-20-50", "old", "2026-12-01"), "version": "before"}
        old["closed"] = [{"symbol": "S01.NS", "side": "long", "qty": 10, "entry_day": "2026-12-01", "entry": 100.0, "exit_day": "2026-12-02",
                          "exit": 101.0, "net": 8.0, "ret_pct": 0.8, "why": "exit rule"}]
        other = T.new_book("web-williams-r2", "W", "2026-12-01", rules_version=-1)  # of another version of its rules
        await cache.put(T.BOOKS_KEY, {"web-ema-20-50": old, "web-williams-r2": other})
        await _trial(cache).run(_at(fakes.END, 16))
        books = await cache.get(T.BOOKS_KEY)
        reset_key = await T.reset(cache, "web-ema-20-50")
        return books, await T.archived(cache, "web-ema-20-50"), await T.archived(cache, "web-williams-r2"), rows, reset_key

    books, arch, arch_w, rows, reset_key = run(go())
    b = books["web-ema-20-50"]
    assert b["version"] == T.VERSION and b["started_day"] == fakes.END.isoformat() and b["rules_version"] == rows["web-ema-20-50"].version
    assert b["fill"] == "next_open" and b["closed"] == [] and rows["web-ema-20-50"].version
    assert len(arch) == 2 and arch[0]["why"] == "reset by the owner" and arch[0]["key"] == reset_key  # the reset kept it too
    assert "engine changed" in arch[1]["why"] and arch[1]["closed"] == 1 and arch[1]["engine"] == "before"
    assert len(arch_w) == 1 and "rules changed" in arch_w[0]["why"] and books["web-williams-r2"]["rules_version"] == rows["web-williams-r2"].version


def test_a_book_waiting_for_its_archive_is_listed_with_the_archived_ones():
    from app.routes import trial as R

    async def go():
        cache = store.Cache()
        await _switch("web-ema-20-50")
        old = {**T.new_book("web-ema-20-50", "old", "2026-12-01"), "version": "before"}
        await cache.put(T.BOOKS_KEY, {"web-ema-20-50": old})
        return await R.trial_book("web-ema-20-50"), await T.overview(cache), await cache.get(T.BOOKS_KEY)

    detail, ov, books = run(go())
    assert detail["book"] is None and len(detail["archived"]) == 1  # not shown as the current book, never as gone
    a = detail["archived"][0]
    assert a["waiting"] is True and a["key"] is None and "engine changed" in a["why"] and a["engine"] == "before"
    item = next(s for s in ov["strategies"] if s["id"] == "web-ema-20-50")
    assert item["book"] is None and "engine changed" in item["archiving"]
    assert "web-ema-20-50" in books and books["web-ema-20-50"]["version"] == "before"  # reading archives nothing


# --- the routes -----------------------------------------------------------------------------------------------------------------


def test_the_trial_routes(client, monkeypatch):
    r = client.get("/v1/trading/trial", headers=KEY)
    assert r.status_code == 200 and len(r.json()["strategies"]) == 11 and r.json()["running"] is False
    assert r.json()["rules"]["capital"] == T.CAPITAL and "paper only" in r.json()["rules"]["orders"]
    r = client.get("/v1/trading/trial/web-bollinger", headers=KEY)
    assert r.status_code == 200 and r.json()["book"] is None and r.json()["reference"]["last_year"]
    assert client.get("/v1/trading/trial/ema-crossover", headers=KEY).status_code == 404
    monkeypatch.setattr(T, "due", lambda now: False)
    r = client.post("/v1/trading/trial/run", json={"confirm": True}, headers=KEY)
    assert r.status_code == 409 and "15:45" in r.json()["detail"]
    assert r.json() is not None
    assert client.get("/v1/trading/trial/web-bollinger", headers=KEY).json()["archived"] == []
    assert client.post("/v1/trading/trial/web-bollinger/reset", json={}, headers=KEY).status_code == 409
    assert client.post("/v1/trading/trial/web-bollinger/reset", json={"confirm": True}, headers=KEY).json() == {"reset": "web-bollinger", "archived": None}
    assert client.get("/v1/trading/trial").status_code == 401
