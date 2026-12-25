"""Earlier real trades analysed: matching fills into closed trades, and the figures the Trades & P&L page shows."""

from __future__ import annotations

from datetime import date

from app import trade_analysis as ta
from app.upstox_account import fy_chunks, parse_day

TODAY = date(2026, 12, 25)


def fill(day, side, qty, price, symbol="NIFTY", kind="CE", strike=24000.0, expiry="2026-08-14", tid="", segment="FO"):
    raw = {"day": day, "side": side, "qty": qty, "price": price, "symbol": symbol, "trade_id": tid, "asked_segment": segment, "segment": segment,
           "option_type": kind if kind in ("CE", "PE") else None, "strike": strike if kind in ("CE", "PE") else None,
           "expiry": expiry if kind != "EQ" else None}
    return ta.normalize(raw)


def test_ranges_are_cut_at_indian_financial_years():
    assert fy_chunks(date(2026, 1, 1), date(2026, 12, 25)) == [(date(2026, 1, 1), date(2026, 3, 31), "2526"), (date(2026, 4, 1), date(2026, 12, 25), "2627")]
    assert fy_chunks(date(2026, 4, 1), date(2026, 4, 1)) == [(date(2026, 4, 1), date(2026, 4, 1), "2627")]
    assert len(fy_chunks(date(2024, 4, 1), date(2027, 3, 31))) == 3


def test_days_are_read_in_every_way_upstox_writes_them():
    for s in ("2026-08-14", "14-08-2026", "14-AUG-2026", "14 Aug 2026", "2026-08-14T00:00:00", "14/08/2026"):
        assert parse_day(s) == date(2026, 8, 14), s
    assert parse_day("") is None and parse_day(None) is None and parse_day("soon") is None


def test_contracts_are_named_and_kept_apart():
    ce = fill("2026-08-14", "buy", 75, 10)
    pe = fill("2026-08-14", "buy", 75, 10, kind="PE")
    fut = fill("2026-08-14", "buy", 75, 10, kind="FUT", expiry="2026-08-28")
    eq = fill("2026-08-14", "buy", 5, 800, symbol="sbin", kind="EQ", segment="EQ")
    assert ce["contract"] == "NIFTY 24,000 CE 14 Aug 2026" and pe["kind"] == "PE" and ce["key"] != pe["key"]
    assert fut["contract"] == "NIFTY FUT 28 Aug 2026" and fut["kind"] == "FUT"
    assert eq["contract"] == "SBIN" and eq["kind"] == "EQ" and eq["value"] == 4000


def test_a_same_day_trade_uses_the_days_averages_whatever_the_order():
    fills = [fill("2026-08-14", "sell", 195, 53.05, tid="12"), fill("2026-08-14", "buy", 130, 51.5, tid="10"), fill("2026-08-14", "buy", 65, 51.5, tid="11")]
    trips, opens = ta.match(fills, TODAY)
    assert len(trips) == 1 and not opens
    t = trips[0]
    assert t["same_day"] and t["direction"] == "long" and t["qty"] == 195 and t["pnl"] == round(195 * 1.55, 2)
    assert t["entry_price"] == 51.5 and t["exit_price"] == 53.05 and t["days_held"] == 0 and t["dte"] == 0 and t["weekday"] == "Fri"


def test_carried_quantity_closes_first_in_first_out():
    fills = [fill("2026-08-03", "buy", 50, 100, expiry="2026-08-27"), fill("2026-08-04", "buy", 50, 110, expiry="2026-08-27"),
             fill("2026-08-06", "sell", 70, 120, expiry="2026-08-27")]
    trips, opens = ta.match(fills, date(2026, 8, 10))
    assert [(t["qty"], t["entry_day"], t["pnl"]) for t in trips] == [(50, "2026-08-03", 1000.0), (20, "2026-08-04", 200.0)]
    assert trips[0]["days_held"] == 3 and trips[0]["dte"] == 24
    assert len(opens) == 1 and opens[0]["qty"] == 30 and opens[0]["price"] == 110 and not opens[0]["ended"]
    assert "Still held" in opens[0]["note"]


def test_a_short_is_covered_and_a_flip_opens_the_other_way():
    trips, opens = ta.match([fill("2026-08-03", "sell", 10, 50), fill("2026-08-05", "buy", 10, 40)], TODAY)
    assert len(trips) == 1 and trips[0]["direction"] == "short" and trips[0]["pnl"] == 100 and trips[0]["entry_price"] == 50 and not opens
    trips, opens = ta.match([fill("2026-08-03", "buy", 10, 100), fill("2026-08-05", "sell", 15, 110)], date(2026, 8, 6))
    assert [(t["direction"], t["qty"], t["pnl"]) for t in trips] == [("long", 10, 100.0)]
    assert opens[0]["direction"] == "short" and opens[0]["qty"] == 5 and opens[0]["price"] == 110


def test_same_day_trades_match_before_carried_quantity():
    fills = [fill("2026-08-03", "buy", 100, 50, expiry="2026-08-27"), fill("2026-08-04", "buy", 100, 52, expiry="2026-08-27"),
             fill("2026-08-04", "sell", 100, 55, expiry="2026-08-27")]
    trips, opens = ta.match(fills, date(2026, 8, 5))
    assert len(trips) == 1 and trips[0]["same_day"] and trips[0]["pnl"] == 300
    assert opens[0]["qty"] == 100 and opens[0]["price"] == 50 and opens[0]["since"] == "2026-08-03"


def test_an_option_left_to_expiry_is_listed_not_valued():
    trips, opens = ta.match([fill("2026-07-28", "buy", 75, 10, strike=25000.0, expiry="2026-07-30")], TODAY)
    assert not trips and opens[0]["ended"] and opens[0]["value"] == 750 and "expiry" in opens[0]["note"]
    s = ta.summarize(trips, [], opens)
    assert s["kpis"]["ended_without_close"] == 1 and s["kpis"]["ended_without_close_value"] == 750 and s["kpis"]["realised_pnl"] == 0
    _, opens = ta.match([fill("2026-07-28", "sell", 5, 800, symbol="SBIN", kind="EQ", segment="EQ")], TODAY)
    assert not opens[0]["ended"] and "bought before the start date" in opens[0]["note"]


def test_shares_sold_before_any_buy_are_not_a_short_that_a_later_buy_covers():
    eq = dict(symbol="INFY", kind="EQ", segment="EQ")
    trips, opens = ta.match([fill("2026-02-09", "sell", 15, 1480, **eq), fill("2026-04-22", "buy", 5, 1618, **eq), fill("2026-11-17", "sell", 5, 1409, **eq)], TODAY)
    assert [(t["direction"], t["entry_day"], t["pnl"]) for t in trips] == [("long", "2026-04-22", -1045.0)]
    assert len(opens) == 1 and opens[0]["direction"] == "short" and opens[0]["qty"] == 15 and "bought before the start date" in opens[0]["note"]
    trips, _ = ta.match([fill("2026-02-09", "sell", 10, 100, **eq), fill("2026-02-09", "buy", 10, 98, **eq)], TODAY)
    assert trips[0]["same_day"] and trips[0]["pnl"] == 20  # an intraday short in shares is still matched


def test_the_figures_drawdown_and_streaks():
    fills = [  # three same-day trades on three days: +100, -300, +50
        fill("2026-08-03", "buy", 10, 100), fill("2026-08-03", "sell", 10, 110),
        fill("2026-08-04", "buy", 10, 100), fill("2026-08-04", "sell", 10, 70),
        fill("2026-08-05", "buy", 10, 100), fill("2026-08-05", "sell", 10, 105),
    ]
    trips, opens = ta.match(fills, TODAY)
    s = ta.summarize(trips, fills, opens)
    k = s["kpis"]
    assert k["realised_pnl"] == -150 and k["trades"] == 3 and k["wins"] == 2 and k["losses"] == 1 and k["win_rate"] == 66.7
    assert k["gross_profit"] == 150 and k["gross_loss"] == 300 and k["profit_factor"] == 0.5 and k["avg_win"] == 75 and k["avg_loss"] == -300
    assert k["payoff"] == 0.25 and k["expectancy"] == -50 and k["best_trade"]["pnl"] == 100 and k["worst_trade"]["pnl"] == -300
    assert k["max_drawdown"] == -300 and k["max_drawdown_day"] == "2026-08-04" and k["max_drawdown_from"] == "2026-08-03"
    assert k["win_streak"] == 1 and k["loss_streak"] == 1 and k["green_days"] == 2 and k["red_days"] == 1
    assert k["turnover"] == 3000 + 1100 + 700 + 1050 and k["days_traded"] == 3
    assert [d["cum"] for d in s["daily"]] == [100, -200, -150] and [d["drawdown"] for d in s["daily"]] == [0, -300, -250]
    assert s["monthly"] == [{"name": "2026-08", "pnl": -150.0, "trades": 3, "wins": 2, "losses": 1, "win_rate": 66.7, "gross_profit": 150.0,
                             "gross_loss": 300.0, "profit_factor": 0.5, "avg": -50.0, "turnover": 5850.0}]
    assert [w["name"] for w in s["by_weekday"]] == ["Mon", "Tue", "Wed"] and s["by_kind"][0]["name"] == "CE"
    assert s["by_holding"][0]["name"] == "Same day" and s["by_holding"][0]["trades"] == 3


def test_the_distribution_has_zero_as_an_edge():
    bins = ta.distribution([-300, 100, 50, -10, 0])
    assert sum(b["count"] for b in bins) == 5
    assert any(b["lo"] == 0 for b in bins)
    assert all(b["hi"] <= 0 or b["lo"] >= 0 for b in bins)  # no bin holds both wins and losses
    assert ta.distribution([]) == [] and ta.distribution([5, 5])[0]["count"] == 2


def test_filters_narrow_trades_but_not_the_charges():
    data = {"start": "2026-08-01", "end": "2026-08-31", "segment": "FO", "errors": {}, "truncated": [], "report": [],
            "charges": {"total": 40.0},
            "fills": [{"day": "2026-08-03", "side": "buy", "qty": 10, "price": 100, "symbol": "NIFTY", "option_type": "CE", "strike": 24000,
                       "expiry": "2026-08-27", "asked_segment": "FO"},
                      {"day": "2026-08-03", "side": "sell", "qty": 10, "price": 110, "symbol": "NIFTY", "option_type": "CE", "strike": 24000,
                       "expiry": "2026-08-27", "asked_segment": "FO"},
                      {"day": "2026-08-04", "side": "buy", "qty": 15, "price": 200, "symbol": "BANKNIFTY", "option_type": "PE", "strike": 52000,
                       "expiry": "2026-08-27", "asked_segment": "FO"},
                      {"day": "2026-08-04", "side": "sell", "qty": 15, "price": 180, "symbol": "BANKNIFTY", "option_type": "PE", "strike": 52000,
                       "expiry": "2026-08-27", "asked_segment": "FO"}]}
    whole = ta.build(data, ta.Filters(), TODAY)
    assert whole["kpis"]["realised_pnl"] == -200 and whole["net_pnl"] == -240 and not whole["filtered"]
    assert whole["options"]["underlyings"] == ["BANKNIFTY", "NIFTY"] and whole["options"]["kinds"] == ["CE", "PE"]
    ce = ta.build(data, ta.Filters.parse(kind="ce"), TODAY)
    assert ce["kpis"]["realised_pnl"] == 100 and ce["net_pnl"] is None and ce["filtered"] and ce["all_trades_pnl"] == -200
    assert len(ce["fills"]) == 2 and ce["kpis"]["turnover"] == 2100
    losers = ta.build(data, ta.Filters.parse(result="loss", underlying="banknifty"), TODAY)
    assert losers["kpis"]["trades"] == 1 and losers["trips"][0]["underlying"] == "BANKNIFTY"
    assert ta.Filters.parse(kind="XYZ", direction="sideways").as_dict()["kind"] == [] and not ta.Filters.parse(direction="sideways").any()
