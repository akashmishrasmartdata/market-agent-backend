"""Where a strategy trades (the owner's choice on the Strategies page, app/trading/markets.py): the indices with options
and futures (one, several or all) and all the Nifty 500 stocks or only the ones picked; the futures of all seven indices
in Upstox's instrument files; and a live trader holding each strategy to its choice."""

from __future__ import annotations

import time

import pytest

from app import config as app_config
from app import db
from app.market.upstox import parse_book
from app.trading import markets, store
from app.trading.universe import SNAPSHOT

from .conftest import KEY, run
from .test_paper_fixes import _trader

FAR = int(time.time() * 1000) + 20 * 86400_000


def _fut(seg: str, key: str, sym: str, under_key: str, ts: str, lot: int = 25) -> dict:
    return {"segment": seg, "instrument_type": "FUT", "instrument_key": key, "underlying_symbol": sym, "underlying_key": under_key,
            "trading_symbol": ts, "lot_size": lot, "expiry": FAR}


def test_the_instrument_files_give_the_futures_of_all_seven_indices():
    nse = parse_book([
        _fut("NSE_FO", "NSE_FO|1", "NIFTY", "NSE_INDEX|Nifty 50", "NIFTY FUT", 75),
        _fut("NSE_FO", "NSE_FO|2", "FINNIFTY", "NSE_INDEX|Nifty Fin Service", "FINNIFTY FUT", 65),
        _fut("NSE_FO", "NSE_FO|3", "MIDCPNIFTY-X", "NSE_INDEX|NIFTY MID SELECT", "MIDCPNIFTY FUT", 120),  # named by its index key only
        _fut("NSE_FO", "NSE_FO|4", "NIFTYNXT50", "NSE_INDEX|Nifty Next 50", "NIFTYNXT50 FUT", 25),
        _fut("NSE_FO", "NSE_FO|5", "RELIANCE", "NSE_EQ|INE002A01018", "RELIANCE FUT", 250),  # a stock future: not an index
    ])
    bse = parse_book([
        _fut("BSE_FO", "BSE_FO|1", "SENSEX", "BSE_INDEX|SENSEX", "SENSEX FUT", 20),
        _fut("BSE_FO", "BSE_FO|2", "BANKEX", "BSE_INDEX|BANKEX", "BANKEX FUT", 30),
        _fut("BSE_FO", "BSE_FO|3", "NIFTY", "NSE_INDEX|Nifty 50", "NIFTY BSE FUT"),  # an NSE index's line in BSE's file: not used
    ])
    assert sorted(nse["idx_fut"]) == ["FINNIFTY", "MIDCPNIFTY", "NIFTY", "NIFTYNXT50"]
    assert nse["idx_fut"]["MIDCPNIFTY"][0][1:] == ("NSE_FO|3", "MIDCPNIFTY FUT", 120)
    assert sorted(bse["idx_fut"]) == ["BANKEX", "SENSEX"] and bse["idx_fut"]["SENSEX"][0][3] == 20


def test_sensex_and_bankex_futures_come_from_bses_file(monkeypatch):
    from app.market.upstox import UpstoxMarketData

    m = UpstoxMarketData("t")
    asked = []

    async def book(ex):
        asked.append(ex)
        return {"idx_fut": {"SENSEX": [(FAR, "BSE_FO|1", "SENSEX FUT", 20)], "NIFTY": [(FAR, "NSE_FO|1", "NIFTY FUT", 75)]}}

    monkeypatch.setattr(m, "_book", book)
    s, n = run(m.index_future("SENSEX")), run(m.index_future("NIFTY"))
    assert s["contract"] == "SENSEX FUT" and s["lot_size"] == 20 and n["contract"] == "NIFTY FUT" and asked == ["BSE", "NSE"]


# --- the choice --------------------------------------------------------------------------------------------------------------


def test_a_choice_is_checked_and_filled_in():
    row = lambda m: type("R", (), {"markets": m})()  # noqa: E731
    assert markets.of(row(None)) == {"index": ["NIFTY", "BANKNIFTY"], "stocks": "all"}  # as before the choice existed
    assert markets.of(row({"index": ["SENSEX", "NIFTY"], "stocks": ["reliance.ns", "TCS"]})) == {"index": ["NIFTY", "SENSEX"], "stocks": ["RELIANCE", "TCS"]}
    assert markets.indices(markets.of(row({"index": "all"}))) == markets.INDEX_IDS and len(markets.INDEX_IDS) == 7
    assert markets.check(["finnifty"], "all", None) == {"index": ["FINNIFTY"], "stocks": "all"}
    for bad, why in ((([], None), "at least one index"), ((["NIFTYIT"], None), "cannot be traded"), ((None, []), "at least one stock"),
                     ((None, [f"S{i}" for i in range(51)]), "at most 50"), ((None, ["NOTASTOCK"]), "not in the Nifty 500")):
        with pytest.raises(markets.MarketsError) as err:
            markets.check(*bad, {"RELIANCE", "TCS"})
        assert why in str(err.value)


def _nifty500():
    run(store.Cache().put("universe:nifty500", {"at": time.time(), "csv": SNAPSHOT.read_text(), "source": "test"}))


def test_the_page_lists_the_indices_and_the_nifty_500(client):
    _nifty500()
    r = client.get("/v1/trading/markets", headers=KEY)
    assert r.status_code == 200
    d = r.json()
    assert [x["id"] for x in d["indices"]] == markets.INDEX_IDS and {x["exchange"] for x in d["indices"]} == {"NSE", "BSE"}
    assert len(d["stocks"]) >= 400 and {"RELIANCE", "TCS"} <= {s["symbol"] for s in d["stocks"]} and d["max_stocks"] == 50
    assert "Nifty IT" in d["not_tradable"]


def test_where_a_strategy_trades_is_saved_and_audited(client):
    _nifty500()
    put = lambda sid, **b: client.put(f"/v1/trading/strategies/{sid}/markets", json=b, headers=KEY)  # noqa: E731
    r = put("atps-index", index=["NIFTY", "SENSEX"])
    assert r.status_code == 200 and r.json()["markets"] == {"index": ["NIFTY", "SENSEX"], "stocks": "all"}
    assert put("atps-index", index="all").json()["markets"]["index"] == "all"
    r = put("atps-stocks", stocks=["RELIANCE.NS", "tcs"])
    assert r.status_code == 200 and r.json()["markets"] == {"index": ["NIFTY", "BANKNIFTY"], "stocks": ["RELIANCE", "TCS"]}
    assert put("atps-stocks", stocks="all").json()["markets"]["stocks"] == "all"
    r = put("atps-index", index=["NIFTYIT"])
    assert r.status_code == 400 and "cannot be traded" in r.json()["detail"]
    r = put("atps-stocks", stocks=["NOTASTOCK"])
    assert r.status_code == 400 and "not in the Nifty 500" in r.json()["detail"]
    assert put("no-such", index="all").status_code == 404
    listed = {s["id"]: s for s in client.get("/v1/trading/strategies", headers=KEY).json()["strategies"]}
    assert listed["atps-index"]["markets"]["index"] == "all" and listed["ema-crossover"]["markets"] == {"index": ["NIFTY", "BANKNIFTY"], "stocks": "all"}

    async def audits():
        from sqlalchemy import select
        async with db.sessions()() as s:
            return [(a.action, a.target, a.detail) for a in (await s.execute(select(db.TradingAudit))).scalars().all()]
    rows = run(audits())
    assert ("strategy_markets", "atps-index", "AI Adaptive Trend Pullback Strategy (NIFTY / BANKNIFTY) trades NIFTY, SENSEX") in rows


# --- a live trader holds each strategy to its choice --------------------------------------------------------------------------


def _set(sid: str, **kw):
    async def go():
        await store.ensure_builtins()
        async with db.sessions()() as s:
            row = await s.get(db.TradingStrategy, sid)
            for k, v in kw.items():
                setattr(row, k, v)
            await s.commit()
    run(go())


def test_a_live_trader_trades_each_strategy_only_where_it_was_chosen(monkeypatch):
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)
    _set("atps-index", trading=True, markets={"index": ["FINNIFTY", "SENSEX"]})
    _set("atps-stocks", trading=True, markets={"stocks": ["RELIANCE", "TCS"]})

    async def go():
        tr = _trader()
        tr.replay = False
        await tr._load_strategies(force=True)
        idx = {"kind": "index", "underlying": "SENSEX"}
        may = (tr._may_trade("atps-index", idx), tr._may_trade("atps-index", {**idx, "underlying": "NIFTY"}),
               tr._may_trade("atps-stocks", {"kind": "stock", "symbol": "TCS"}), tr._may_trade("atps-stocks", {"kind": "stock", "symbol": "INFY"}))
        return list(tr.cfg.index.underlyings), tr.cfg.index.enabled, tr.cfg.trade_stocks, tr._stock_choice(), may

    underlyings, enabled, stocks, choice, may = run(go())
    assert underlyings == ["FINNIFTY", "SENSEX"] and enabled and stocks  # the trader reads what the switched-on strategies chose
    assert choice == (False, ["RELIANCE", "TCS"])  # only the picked stocks are read, not the shortlist
    assert may == (True, False, True, False)


def test_a_strategy_on_all_stocks_reads_the_shortlist_and_the_others_picks(monkeypatch):
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)
    _set("atps-stocks", trading=True, markets={"stocks": ["RELIANCE"]})
    _set("ema-crossover", trading=True)  # no choice yet: every Nifty 500 stock
    _set("index-scalp", trading=True)  # no choice yet: NIFTY and BANKNIFTY

    async def go():
        tr = _trader()
        tr.replay = False
        await tr._load_strategies(force=True)
        return tr._stock_choice(), list(tr.cfg.index.underlyings), tr._may_trade("ema-crossover", {"kind": "stock", "symbol": "INFY"})

    choice, underlyings, may = run(go())
    assert choice == (True, ["RELIANCE"]) and may
    assert underlyings == ["NIFTY", "BANKNIFTY"]  # index-scalp's default indices


def test_a_replay_keeps_its_own_instruments(monkeypatch):
    from .test_trading import _strategy

    async def go():
        sid = await _strategy()
        async with db.sessions()() as s:
            (await s.get(db.TradingStrategy, sid)).markets = {"stocks": ["RELIANCE"]}
            await s.commit()
        tr = _trader(sid=sid)  # a replay (a backtest, the shadow paper test): the choice is for the live traders
        await tr._load_strategies(force=True)
        return tr._mk, tr._may_trade("test-breakout", {"kind": "stock", "symbol": "INFY"}), tr._stock_choice()[0]

    mk, may, every = run(go())
    assert mk == {} and may and every


def test_the_trader_page_shows_what_the_switched_on_strategies_chose(client, monkeypatch):
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)
    _nifty500()
    a = client.post("/v1/trading/agents", json={"name": "Desk", "settings": {}}, headers=KEY).json()
    client.post("/v1/trading/strategies/atps-index/trading", json={"on": True, "confirm": True}, headers=KEY)
    client.put("/v1/trading/strategies/atps-index/markets", json={"index": ["NIFTY", "MIDCPNIFTY"]}, headers=KEY)
    st = client.get(f"/v1/trading/agents/{a['id']}", headers=KEY).json()["settings"]
    assert st["strategies"] == ["atps-index"] and st["index"]["underlyings"] == ["NIFTY", "MIDCPNIFTY"] and st["index"]["enabled"] is True
    assert st["trade_stocks"] is False  # no switched-on strategy trades stocks


def test_a_newly_chosen_index_is_looked_up_the_same_day():
    from .test_paper_fixes import DAY, FUT

    async def go():
        tr = _trader()
        asked = []

        async def index_future(u):
            asked.append(u)
            return {**FUT, "underlying": u, "key": f"K|{u}", "contract": f"{u} FUT"}

        tr.view.index_future = index_future
        tr.cfg.index.enabled, tr.cfg.index.underlyings = True, ["NIFTY"]
        await tr._futures(DAY)
        tr.cfg.index.underlyings = ["NIFTY", "SENSEX"]
        got = await tr._futures(DAY)
        await tr._futures(DAY)  # nothing new: not asked again
        return asked, sorted(got)

    asked, got = run(go())
    assert asked == ["NIFTY", "SENSEX"] and got == ["NIFTY", "SENSEX"]
