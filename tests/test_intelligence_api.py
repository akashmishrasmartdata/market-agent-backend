"""The market intelligence routes: the catalog, the library (every strategy switched off, research only), a strategy's
modes (checked, a new version, audited, never on the frozen ATPS versions: a research copy instead), the studies'
guards, and the backtest and live trader honouring a mandatory engine."""

from __future__ import annotations

from app import config as app_config

from .conftest import KEY


def test_catalog_lists_engines_modes_and_limits(client):
    cat = client.get("/v1/intelligence/catalog", headers=KEY).json()
    ids = {m["id"] for m in cat["modules"]}
    assert {"market_structure", "smart_money_concepts", "fair_value_gap", "liquidity", "volume_profile", "price_action", "candlestick_patterns",
            "chart_patterns", "support_resistance", "supply_demand", "order_flow", "market_regime", "options_intelligence"} == ids
    flow = next(m for m in cat["modules"] if m["id"] == "order_flow")
    assert "mandatory" not in flow["modes"] and flow["quality"] == "APPROXIMATE"
    assert cat["default_mode"] == "research_only" and "mandatory" not in cat["research_preset"].values()
    assert cat["unavailable"]


def test_library_starts_switched_off_and_research_only(client):
    lib = client.get("/v1/intelligence/library", headers=KEY).json()
    items = [s for c in lib["concepts"] for s in c["strategies"]]
    assert lib["count"] == len(items) >= 24
    for s in items:
        assert s["modes"] == {}, s["code"]
        if s["template"]:
            assert s["trading"] is False, s["code"]
    assert {s["code"] for s in items if s["frozen"]} == {"ATPS-001", "ATPS-002"}
    one = client.get("/v1/trading/strategies/fvg-retest", headers=KEY).json()
    assert one["library"]["code"] == "FVG-001" and one["intelligence"] == {}


def test_modes_change_is_a_new_version_and_audited(client):
    before = client.get("/v1/trading/strategies/ema-crossover", headers=KEY).json()
    out = client.put("/v1/intelligence/strategies/ema-crossover/modes", headers=KEY,
                     json={"intelligence": {"market_structure": "mandatory", "liquidity": "confirmation", "fair_value_gap": "research_only"},
                           "why": "structure filter study"})
    assert out.status_code == 200, out.text
    body = out.json()
    assert body["version"] == before["version"] + 1
    assert body["intelligence"] == {"market_structure": "mandatory", "liquidity": "confirmation"}
    assert "Mandatory: Market structure" in body["rules"]["intelligence"].replace("mandatory", "Mandatory")
    assert body["rules"]["must_also"]
    v = client.get("/v1/trading/strategies/ema-crossover/versions", headers=KEY).json()["versions"]
    assert v[0]["why"].startswith("intelligence modes: structure filter study")
    audit = client.get("/v1/trading/audit", headers=KEY).json()
    rows = audit.get("audit") or audit.get("entries") or audit
    assert any(a.get("action") == "strategy_intelligence" and a.get("target") == "ema-crossover" for a in rows)
    # the same modes again: no new version
    again = client.put("/v1/intelligence/strategies/ema-crossover/modes", headers=KEY,
                       json={"intelligence": {"market_structure": "mandatory", "liquidity": "confirmation"}}).json()
    assert again["version"] == body["version"]


def test_modes_are_refused_when_invalid(client):
    for modes in ({"order_flow": "mandatory"}, {"options_intelligence": "mandatory"}, {"nope": "context"}, {"liquidity": "always"}):
        r = client.put("/v1/intelligence/strategies/ema-crossover/modes", headers=KEY, json={"intelligence": modes})
        assert r.status_code == 400, modes
    r = client.put("/v1/intelligence/strategies/ema-crossover/modes", headers=KEY,
                   json={"intelligence": {"market_structure": "mandatory"}, "intelligence_tf": "3m"})
    assert r.status_code == 400  # 3 minutes is shorter than the 5-minute strategy's own chart


def test_frozen_atps_keeps_its_versions_and_gets_a_research_copy(client, monkeypatch):
    monkeypatch.setattr(app_config, "SINGLE_STRATEGY", True)
    before = client.get("/v1/trading/strategies/atps-stocks", headers=KEY).json()
    r = client.put("/v1/intelligence/strategies/atps-stocks/modes", headers=KEY, json={"intelligence": {"market_structure": "mandatory"}})
    assert r.status_code == 409 and "frozen" in r.json()["detail"]
    after = client.get("/v1/trading/strategies/atps-stocks", headers=KEY).json()
    assert after["version"] == before["version"] and after["definition"] == before["definition"]
    copy = client.put("/v1/intelligence/strategies/atps-stocks/modes", headers=KEY,
                      json={"intelligence": {"market_structure": "mandatory"}, "research_copy": True}).json()
    assert copy["id"] != "atps-stocks" and copy["trading"] is False and copy["intelligence"] == {"market_structure": "mandatory"}
    assert "research" in copy["name"] and copy["validated"] is False and copy["error"] is None
    # many modes (a long text): the copy still reads back, its modes in its version note
    cat = client.get("/v1/intelligence/catalog", headers=KEY).json()
    big = client.put("/v1/intelligence/strategies/atps-stocks/modes", headers=KEY,
                     json={"intelligence": cat["research_preset"], "research_copy": True}).json()
    assert big["error"] is None and len(big["name"]) <= 120
    assert big["intelligence"] == {k: v for k, v in cat["research_preset"].items() if v != "research_only"}
    v = client.get(f"/v1/trading/strategies/{big['id']}/versions", headers=KEY).json()["versions"]
    assert "research copy of" in v[0]["why"] and "Liquidity" in v[0]["why"]
    still = client.get("/v1/trading/strategies/atps-stocks", headers=KEY).json()
    assert still["version"] == before["version"] and still["definition"] == before["definition"]


def test_studies_guarded_outside_quiet_hours_and_unknown_strategy(client):
    assert client.post("/v1/intelligence/studies/contribution/no-such", headers=KEY, json={}).status_code == 404
    v = client.get("/v1/intelligence/studies", headers=KEY).json()
    assert v["status"]["state"] == "idle"
    assert client.get("/v1/intelligence/studies/contribution/ema-crossover", headers=KEY).status_code == 404


def test_snapshot_needs_upstox(client):
    r = client.get("/v1/intelligence/snapshot", params={"symbol": "RELIANCE.NS"}, headers=KEY)
    assert r.status_code in (200, 400)
    if r.status_code == 400:
        assert "Upstox" in r.json()["detail"] or "bars" in r.json()["detail"]


# --- the live trader and the backtest honour a mandatory engine ----------------------------------------------------------


def _replay_with(monkeypatch, rule=None, warmup=None):
    from app.intelligence import registry
    from app.intelligence.base import C, I
    from app.trading import store
    from app.trading.engine import Trader
    from app.trading.meta import MetaModel

    from . import fakes
    from .conftest import run
    from .test_trading import BREAKOUT, _strategy, _trades, config, make_view, replay_day

    m = registry.MODULES["market_regime"]
    if rule == "never":
        monkeypatch.setattr(m, "rule", lambda side: C(I("regime_state", "bias"), "gt", 5))  # never holds
    if warmup is not None:
        monkeypatch.setattr(m, "warmup", warmup)

    async def go():
        sid = await _strategy({**BREAKOUT, "intelligence": {"market_regime": "mandatory", "market_structure": "context"}}, sid="t-intel")
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        await replay_day(tr, view)
        return tr, await _trades()

    return run(go())


def test_live_trader_rejects_when_a_mandatory_engine_does_not_hold(monkeypatch):
    tr, trades = _replay_with(monkeypatch, rule="never")
    assert not trades
    rej = [d for d in tr.decisions if d.get("stage") == "intelligence"]
    assert rej and "not met" in rej[0]["reason"] and "Market regime" in rej[0]["reason"]
    assert rej[0]["intelligence"]["modes"] == {"market_regime": "mandatory", "market_structure": "context"}
    assert rej[0]["intelligence"]["mandatory_failed"]


def test_live_trader_fails_closed_while_a_mandatory_engine_warms_up(monkeypatch):
    tr, trades = _replay_with(monkeypatch, warmup=10 ** 6)
    assert not trades
    rej = [d for d in tr.decisions if d.get("stage") == "intelligence"]
    assert rej and "unavailable" in rej[0]["reason"] and "warming up" in rej[0]["reason"]


def test_live_trader_trades_when_the_mandatory_engine_holds():
    """The same day with the engine's own condition: the trader decides as without it where the engine agrees, and every
    decision carries the engines' record (context lines in its notes)."""
    from app.trading import store
    from app.trading.engine import Trader
    from app.trading.meta import MetaModel

    from . import fakes
    from .conftest import run
    from .test_trading import BREAKOUT, _strategy, _trades, config, make_view, replay_day

    async def go():
        sid = await _strategy({**BREAKOUT, "intelligence": {"market_regime": "mandatory", "market_structure": "context"}}, sid="t-intel2")
        view = make_view()
        cache = store.Cache()
        tr = Trader("agent-1", "Test", config(sid), view, fakes.services(), cache, MetaModel(fakes.FakeML(), cache), state={})
        await tr.load()
        await replay_day(tr, view)
        return tr, await _trades()

    tr, trades = run(go())
    decided = [d for d in tr.decisions if d.get("intelligence")]
    assert decided, "every decision past the levels carries the engines' record"
    for d in decided:
        assert set(d["intelligence"]["status"]) >= {"market_regime", "market_structure"}
    for t in trades:
        assert not t.decision["intelligence"]["mandatory_failed"]
