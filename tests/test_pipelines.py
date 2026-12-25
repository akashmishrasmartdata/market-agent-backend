"""Phase 7 of the 16 Dec review: one retraining pipeline per model (app/trading/pipelines.py). Each run trains or refits
its model, checks it on data the fit never saw next to the champion, and only then lets the trader use it; the trader
uses a champion live (never in a replay) and falls back to what it did before when the ML server no longer has it; the
trader's model calls are scored at their own horizon for the live drift check; the trade-outcome model's challenger is
judged on the newest trades it did not learn from."""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from app import config
from app.ml_server import MlServerError
from app.trading import engine as engine_mod
from app.trading import pipelines as pl
from app.trading import store
from app.trading.meta import MetaModel
from app.trading.pipelines import (TRACK_PREFIX, PipelineError, Pipelines, _judge_direction, classification_report, future_times,
                                   quiet_hours, score_calls)
from app.trading.views import IST

from . import fakes
from .conftest import KEY, run
from .test_paper_fixes import _trader
from .test_trading import DAY, STOCK, _open

MODEL_ID = "pooled-0123456789abcdef"


def _at(d: date, h: int, m: int) -> float:
    return datetime(d.year, d.month, d.day, h, m, tzinfo=IST).timestamp()


def five_min_sessions(seed: int, start: float, days: int, end: date = DAY) -> list:
    """`days` NSE sessions of 5-minute bars (09:15 .. 15:25) ending on `end`."""
    rng = np.random.default_rng(seed)
    out, px = [], start
    d, sessions = end, []
    while len(sessions) < days:
        if d.weekday() < 5:
            sessions.append(d)
        d -= timedelta(days=1)
    for d in reversed(sessions):
        o = _open(d)
        for i in range(75):
            op = px
            px *= 1 + rng.normal(0, 0.001)
            out.append([o + i * 300, op, max(op, px) * 1.0005, min(op, px) * 0.9995, px, 1000.0 + i])
    return out


class PipeMarket:
    def __init__(self, days: int = 20) -> None:
        self.days = days
        self.asked: list = []

    async def intraday_bars(self, symbol: str, interval: str, days=None):
        self.asked.append((symbol, interval, days))
        return SimpleNamespace(exchange="NSE"), five_min_sessions(len(symbol), 1000.0, self.days)

    async def index_future(self, name: str) -> dict:
        return {"key": "NSE_FO|NIFTYFUT"}

    async def key_bars(self, key: str, interval: str, days=None, name: str = "") -> list:
        self.asked.append((key, interval, days))
        return five_min_sessions(7, 26000.0, self.days)


def _direction_result(log_loss: float, single: float = 0.70, champion=None, on_champion_rows=None, edge: float = 0.01) -> dict:
    def part(name: str) -> dict:
        m = {"model": name,
             "pooled": {"accuracy": 0.53, "baseline_accuracy": 0.52, "edge": edge, "log_loss": log_loss, "base_log_loss": 0.693,
                        "brier": 0.249, "base_brier": 0.25, "auc": 0.52, "rows": 1000},
             "pooled_on_shared_rows": {"accuracy": 0.53, "log_loss": log_loss, "rows": 900},
             "single": {"accuracy": 0.50, "baseline_accuracy": 0.51, "log_loss": single, "brier": 0.28, "rows": 900}}
        if champion is not None:
            m["champion"] = {"accuracy": 0.52, "log_loss": champion, "rows": 300}
            m["pooled_on_champion_rows"] = {"accuracy": 0.53, "log_loss": on_champion_rows, "rows": 300}
        return m

    return {"models": [part("lightgbm"), part("xgboost")], "model_id": MODEL_ID, "last_session": "2026-12-10", "sessions": 20,
            "test_sessions": 10, "tested_rows": 2000}


class PipeML:
    """The ML server's Phase 7 routes."""

    def __init__(self) -> None:
        self.calls: list = []
        self.pooled = _direction_result(0.690)
        self.holdouts: dict = {}
        self.missing: set = set()
        self.n = 0

    def _id(self, kind: str) -> str:
        self.n += 1
        return f"{kind}-{self.n:016x}"

    async def direction_pooled(self, series, ahead, test_days=10, max_days=120, keep=False, champion=None, compare=True) -> dict:
        self.calls.append(("direction_pooled", ahead, champion, len(series), len(series[0]["dates"])))
        return {**self.pooled, "model_id": self._id("pooled")}

    async def _fit(self, kind: str, body: dict, **refit) -> dict:
        if kind in self.missing:
            raise MlServerError("ML server 404: Not Found", 404)
        self.calls.append((kind, len(body["close"]), refit))
        return {"model_id": self._id(kind) if refit.get("keep") else None, "holdout": self.holdouts.get(kind, {}), "validation": {"status": "PASSED"},
                "states": [{"label": "calm"}, {"label": "turbulent"}], "params": {"alpha": 0.05}, "contamination": 0.02, "features": ["ret", "volume_z"]}

    async def regime(self, body, k=2, **refit):
        return await self._fit("hmm", body, **refit)

    async def volatility(self, body, ahead, bars_per_year, **refit):
        return await self._fit("garch", body, **refit)

    async def anomaly(self, body, window=20, **refit):
        return await self._fit("isolation_forest", body, **refit)

    async def sentiment(self, texts):
        return {"results": [{"label": "positive", "score": 0.7} for _ in texts]}


def _pipes(ml=None, market=None, on_change=None, meta=None):
    services = SimpleNamespace(ml=ml or PipeML(), market=market or PipeMarket(), sentiment=None)
    return Pipelines(services, store.Cache(), meta, on_change=on_change)


@pytest.fixture(autouse=True)
def _two_symbols(monkeypatch):
    monkeypatch.setattr(pl, "DATA_SYMBOLS", ["AAA.NS", "BBBB.NS"])


@pytest.fixture
def auto_promote(monkeypatch):
    """These tests are about a model taking over by itself: MODEL_AUTO_PROMOTE on. The default (off: a passing model
    waits for the owner's approval) is tested in test_p0_engine_safety.py."""
    monkeypatch.setattr(config, "MODEL_AUTO_PROMOTE", True)


# --- helpers ---------------------------------------------------------------------------------------------------------------


def test_future_bar_times_stay_inside_nse_hours_and_skip_the_weekend():
    assert DAY.weekday() == 4  # a Friday
    got = future_times(_at(DAY, 15, 20), 5, 3)
    monday = DAY + timedelta(days=3)
    assert got == [_at(DAY, 15, 25), _at(monday, 9, 15), _at(monday, 9, 20)]
    assert future_times(_at(DAY, 9, 0), 15, 1) == [_at(DAY, 9, 15)]  # before the open: the first bar of the session


def test_the_traders_calls_are_scored_at_their_own_horizon_within_the_session():
    o = _open(DAY)
    bars = np.array([[o + i * 60, 100 + i, 101 + i, 99 + i, 100.5 + i, 10] for i in range(375)], float)  # rising all day
    log = [{"key": "K", "minutes": 1, "tf": "1m", "bar": o + 10 * 60, "ahead": 12, "how": {"lightgbm": "pooled", "kronos-mini": "fine-tuned"},
            "calls": {"lightgbm": 0.8, "kronos-mini": 0.4, "xgboost": None}},
           {"key": "K", "minutes": 1, "tf": "1m", "bar": o + 370 * 60, "ahead": 12, "how": "own", "calls": {"lightgbm": 0.9}}]  # runs past the close
    rows = {(r["model"], r["how"]): r for r in score_calls(log, lambda key, minutes: bars)}
    assert set(rows) == {("lightgbm", "pooled"), ("kronos-mini", "fine-tuned")}
    assert rows[("lightgbm", "pooled")]["hits"] == 1 and abs(rows[("lightgbm", "pooled")]["brier"] - 0.04) < 1e-9
    assert rows[("kronos-mini", "fine-tuned")]["hits"] == 0 and abs(rows[("kronos-mini", "fine-tuned")]["brier"] - 0.36) < 1e-9


def test_classification_report_against_the_majority_label():
    pairs = [("positive", "positive")] * 40 + [("negative", "positive")] * 20
    rep = classification_report(pairs)
    assert rep["accuracy"] == pytest.approx(2 / 3, abs=1e-4) and rep["majority_baseline"] == pytest.approx(2 / 3, abs=1e-4)
    assert rep["beats_baseline"] is False and rep["classes"]["negative"]["recall"] == 0
    assert rep["confusion"]["negative"]["positive"] == 20 and classification_report([]) == {"n": 0}


def test_quiet_hours_are_the_weekday_session():
    assert quiet_hours(_at(DAY, 10, 0)) and not quiet_hours(_at(DAY, 16, 30)) and not quiet_hours(_at(DAY + timedelta(days=1), 10, 0))


# --- direction: the pooled intraday model --------------------------------------------------------------------------------


def test_the_pooled_model_is_promoted_only_when_it_beats_the_base_rate_the_per_instrument_models_and_the_champion():
    good = _judge_direction(_direction_result(0.690))
    assert good["promote"] and all(good["checks"].values())
    near_base = _judge_direction(_direction_result(0.6931))  # what 30 real sessions showed: about the base rate
    assert not near_base["promote"] and not near_base["checks"]["beats_base_rate"] and "beats base rate" in near_base["why"]
    worse_than_own = _judge_direction(_direction_result(0.690, single=0.689))
    assert not worse_than_own["promote"] and not worse_than_own["checks"]["beats_per_instrument"]
    worse_than_champ = _judge_direction(_direction_result(0.690, champion=0.685, on_champion_rows=0.688))
    assert not worse_than_champ["promote"] and not worse_than_champ["checks"]["beats_champion"] and not worse_than_champ["champion_fails"]
    champ_bad = _judge_direction(_direction_result(0.700, champion=0.70, on_champion_rows=0.70))
    assert not champ_bad["promote"] and champ_bad["champion_fails"]


def test_direction_pipeline_promotes_then_retires_its_champion(auto_promote):
    changed = []

    async def go():
        ml = PipeML()
        p = _pipes(ml, on_change=lambda: changed.append(1))
        first = await p.run("direction", "manual")
        rec1 = await p.record("direction")
        used = await p.in_use()
        ml.pooled = _direction_result(0.700, champion=0.70, on_champion_rows=0.70)
        second = await p.run("direction")
        return ml, first, rec1, used, second, await p.record("direction"), await p.in_use()

    ml, first, rec1, used, second, rec2, used2 = run(go())
    assert first["decision"] == "promoted" and set(rec1["champion"]) == {"5m", "15m"} and rec1["state"] == "ok"
    assert rec1["champion"]["5m"]["ahead"] == 6 and rec1["champion"]["15m"]["ahead"] == 2 and rec1["champion"]["5m"]["until"] == "2026-12-10"
    assert used["direction"] == rec1["champion"]
    assert [c[1] for c in ml.calls] == [6, 2, 6, 2]
    assert ml.calls[0][2] is None and ml.calls[2][2] == rec1["champion"]["5m"]["id"]  # the second run is judged against the champion
    assert ml.calls[0][3] == 2 and ml.calls[0][4] == 20 * 75 and ml.calls[1][4] == 20 * 25  # 5m bars, and 15m made from them
    assert second["decision"] == "retired" and rec2["champion"] == {} and rec2["state"] == "retired" and "direction" not in used2
    assert changed == [1, 1]  # the traders were told both times
    assert len(rec2["runs"]) == 2 and rec2["runs"][-1]["frames"]["5m"]["decision"] == "retired"


def test_a_pipeline_waits_for_the_ml_server_update_and_heavy_runs_stay_out_of_market_hours():
    async def go():
        ml = PipeML()
        ml.missing.add("hmm")
        p = _pipes(ml)
        run_ = await p.run("hmm")
        return p, run_, await p.record("hmm")

    p, run_, rec = run(go())
    assert run_["decision"] == "waiting" and rec["state"] == "waiting" and "deploying" in run_["why"]
    with pytest.raises(PipelineError) as e:
        p.start("direction", now=_at(DAY, 11, 0))
    assert e.value.status == 409 and "market hours" in str(e.value)
    with pytest.raises(PipelineError) as e:
        p.start("nope")
    assert e.value.status == 404


def test_only_the_traders_own_models_can_be_switched_off(auto_promote):
    async def go():
        p = _pipes()
        await p.run("direction")
        with pytest.raises(PipelineError):
            await p.set_use("finbert", False)
        before = await p.in_use()
        await p.set_use("direction", False)
        st = await p.status()
        return before, await p.in_use(), {r["key"]: r for r in st["pipelines"]}

    before, after, rows = run(go())
    assert "direction" in before and after == {}
    assert rows["direction"]["use"] is False and rows["direction"]["in_use"] is False and rows["finbert"]["in_use"] is None
    assert len(rows) == 8


def test_pipelines_are_due_after_the_close_at_their_own_interval():
    async def go():
        p = _pipes()
        never = await p.due(_at(DAY - timedelta(days=1), 11, 0))  # Thursday, in the session
        evening = await p.due(_at(DAY - timedelta(days=1), 16, 5))
        rec = await p.record("kronos")
        rec["last_run"] = _at(DAY - timedelta(days=1), 16, 5)
        await p._save(rec)
        next_evening = await p.due(_at(DAY, 16, 10))
        return never, evening, next_evening

    never, evening, next_evening = run(go())
    assert never == [] and set(evening) == set(pl.SPECS)
    assert "kronos" not in next_evening and "direction" in next_evening  # weekly vs daily


# --- market models: HMM, GARCH, Isolation Forest ---------------------------------------------------------------------------


def test_market_models_are_promoted_kept_or_retired_on_the_held_out_sessions(auto_promote):
    async def go():
        ml = PipeML()
        p = _pipes(ml)
        ml.holdouts = {"hmm": {"beats_gaussian": True, "better": True, "candidate": -1.1, "gaussian": -1.3},
                       "garch": {"beats_ewma": True, "better": True, "candidate": 1.1, "ewma": 1.2},
                       "isolation_forest": {"candidate": {"calibration": 0.2, "flag_rate": 0.024}, "better": True}}
        first = {k: await p.run(k) for k in ("hmm", "garch", "isolation_forest")}
        champs = {k: (await p.record(k))["champion"]["nifty"]["id"] for k in first}
        ml.holdouts = {"hmm": {"beats_gaussian": False, "champion_beats_gaussian": False, "better": False},
                       "garch": {"beats_ewma": True, "better": False, "candidate": 1.15, "champion": 1.1, "ewma": 1.2},
                       "isolation_forest": {"candidate": {"calibration": 2.0}, "champion": {"calibration": 1.5}, "better": False}}
        second = {k: await p.run(k) for k in first}
        return ml, first, champs, second, {k: (await p.record(k))["champion"] for k in first}

    ml, first, champs, second, after = run(go())
    assert {k: r["decision"] for k, r in first.items()} == {"hmm": "promoted", "garch": "promoted", "isolation_forest": "promoted"}
    fits = [c for c in ml.calls if c[0] in ("hmm", "garch", "isolation_forest")]
    assert all(c[2]["keep"] and c[2]["holdout"] == 5 * 75 for c in fits) and fits[0][1] == 20 * 75
    assert all("champion" not in c[2] for c in fits[:3]) and [c[2]["champion"] for c in fits[3:]] == [champs[k] for k in ("hmm", "garch", "isolation_forest")]
    assert second["hmm"]["decision"] == "retired" and after["hmm"] == {}
    assert second["garch"]["decision"] == "kept champion" and after["garch"]["nifty"]["id"] == champs["garch"]
    assert second["isolation_forest"]["decision"] == "retired" and after["isolation_forest"] == {}
    assert first["isolation_forest"]["data"]["instrument"] == "NIFTY futures"


# --- FinBERT, trade outcome, strategy selection --------------------------------------------------------------------------------


def test_finbert_is_evaluated_on_labelled_headlines_and_never_retrained():
    async def go():
        p = _pipes()
        with pytest.raises(PipelineError):
            await p.add_labels([{"text": "x", "label": "great"}])
        few = await p.run("finbert")
        await p.add_labels([{"text": f"good {i}", "label": "positive"} for i in range(40)] + [{"text": f"bad {i}", "label": "negative"} for i in range(20)])
        again = await p.add_labels([{"text": "good 0", "label": "neutral"}])  # relabelled, not added twice
        many = await p.run("finbert")
        return few, again, many, await p.record("finbert")

    few, again, many, rec = run(go())
    assert few["decision"] == "evaluated" and "no labelled" in few["why"]
    assert again == {"added": 1, "human_labels": 60}
    human = many["metrics"]["human"]
    assert human["n"] == 60 and human["accuracy"] == pytest.approx(39 / 60, abs=1e-4)  # the fake calls every headline positive
    assert many["metrics"]["trusted"] is False and rec["trusted"] is False and "labelled by people" in many["why"]


def test_strategy_selection_needs_live_or_replay_days_to_judge_the_bandit():
    async def go():
        return await _pipes().run("strategy_selection")

    out = run(go())
    assert out["decision"] == "evaluated" and out["metrics"]["walk_forward"]["verdict"] == "too few"


# --- live drift -----------------------------------------------------------------------------------------------------------------


def test_the_pooled_champion_drifting_live_is_retrained_at_the_next_tick(auto_promote):
    async def go():
        p = _pipes()
        await p.run("direction")
        rec = await p.record("direction")
        tested = rec["champion"]["5m"]["accuracy"]
        rows = [{"day": f"2026-12-{d:02d}", "model": m, "tf": "5m", "how": "pooled", "n": 100, "hits": 45, "brier": 25.5, "up": 50}
                for d in (7, 8, 9) for m in ("lightgbm", "xgboost")]
        await p.cache.put(TRACK_PREFIX + "agent-1", rows)
        drift = await p.check_drift(_at(DAY, 16, 1))
        due_in_session = await p.due(_at(DAY, 11, 0))
        due_after = await p.due(_at(DAY, 16, 1))
        return tested, drift, due_in_session, due_after, await p.track()

    tested, drift, due_in_session, due_after, track = run(go())
    assert drift["state"] == "drifting" and drift["frames"]["5m"]["live_hit_rate"] == 0.45 and drift["frames"]["5m"]["tested_accuracy"] == tested
    assert drift["frames"]["5m"]["calls"] == 600 and "direction" not in due_in_session and "direction" in due_after
    assert track[("lightgbm", "5m", "pooled")] == {"n": 300, "hit_rate": 0.45, "brier": 0.255, "days": 3}


# --- the trader uses the champions live and falls back -------------------------------------------------------------------------


class ChampML(fakes.FakeML):
    def __init__(self) -> None:
        super().__init__()
        self.pooled_ids = {MODEL_ID}
        self.pooled_calls: list = []
        self.kept_market: set = set()
        self.market_calls: list = []

    async def direction_pooled_score(self, model_id: str, series: dict) -> dict:
        self.pooled_calls.append((model_id, series["dates"][-1]))
        if model_id not in self.pooled_ids:
            raise MlServerError("ML server 404: that pooled model is not kept here", 404)
        return {"model_id": model_id, "models": [{"model": "lightgbm", "prob_up": 0.61}, {"model": "xgboost", "prob_up": 0.59}]}

    async def _market(self, kind: str, model_id=None) -> dict:
        self.market_calls.append((kind, model_id))
        if model_id is not None and model_id not in self.kept_market:
            raise MlServerError("ML server 404: not kept", 404)
        if kind == "regime":
            return {"states": [{"label": "calm", "volatility_pct": 0.1, "probability_now": 0.9}, {"label": "turbulent", "volatility_pct": 0.3,
                                                                                                    "probability_now": 0.1}],
                    "current": {"label": "calm"}, "validation": {"status": "PASSED"}, "loglik_per_bar": -1.2 if model_id else None}
        if kind == "anomaly":
            return {"latest_score": 0.1, "is_anomaly": False, "flag_rate": 0.02 if model_id else None}
        return {"total_pct": 0.5, "validation": {"status": "PASSED"}, "qlike": {"garch": 1.1, "ewma": 1.2, "bars": 20} if model_id else None}

    async def regime(self, body, k=2, **kw):
        return await self._market("regime")

    async def regime_score(self, model_id, body, recent=20):
        return await self._market("regime", model_id)

    async def anomaly(self, body, window=20, **kw):
        return await self._market("anomaly")

    async def anomaly_score(self, model_id, body, window=20):
        return await self._market("anomaly", model_id)

    async def volatility(self, body, ahead, bars_per_year, **kw):
        return await self._market("volatility")

    async def volatility_score(self, model_id, body, ahead, bars_per_year):
        return await self._market("volatility", model_id)


def _live_trader(ml: ChampML):
    tr = _trader(use_models=True)
    tr.services.ml = ml
    tr.replay = False  # as a live trader: champions are used (a replay never uses them)
    return tr


def test_the_live_trader_scores_with_the_pooled_champion_and_falls_back_when_it_is_gone():
    async def go():
        ml = ChampML()
        tr = _live_trader(ml)
        tr.champions = {"direction": {"1m": {"id": MODEL_ID, "ahead": tr.ahead_for(1), "edge": {"lightgbm": 0.02, "xgboost": 0.01}}}}
        now = _open(DAY) + 120 * 60
        out = []
        for step in range(3):
            if step == 1:
                ml.pooled_ids.clear()  # the ML server restarted without FINANCE_MODEL_DIR
            tr.view.advance(now + step * 60)
            tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
            await tr._run_models(STOCK.key, "AAA", 1, "1m", int(tr._bars[STOCK.key][-1][0]), False)
            out.append(dict(tr._models[(STOCK.key, 1)]))
        log = list(tr._calls_log.values())
        tr.view.advance(now + 60 * 60)  # an hour later: every call's horizon has passed
        tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
        n = await tr._track_models(DAY)
        return ml, out, log, n, dict(tr._champion_off), await tr.cache.get(TRACK_PREFIX + "agent-1")

    ml, out, log, n, off, track = run(go())
    assert [o["how"] for o in out] == ["pooled", "trained", "scored"]
    assert out[0]["calls"] == {"lightgbm": 0.61, "xgboost": 0.59} and out[0]["edge"] == {"lightgbm": 0.02, "xgboost": 0.01}
    assert len(ml.pooled_calls) == 2 and MODEL_ID in off  # after the 404 it is not asked again that day
    assert ml.pooled_calls[0][1].startswith("2026-12-11T11:1")  # clock times, not stand-in dates
    assert [c["how"] for c in log] == [{"lightgbm": "pooled", "xgboost": "pooled"}, {"lightgbm": "own", "xgboost": "own"},
                                       {"lightgbm": "own", "xgboost": "own"}]
    assert n == 4 and {(r["model"], r["how"]) for r in track} == {("lightgbm", "pooled"), ("xgboost", "pooled"), ("lightgbm", "own"), ("xgboost", "own")}
    assert all(r["day"] == DAY.isoformat() for r in track) and sum(r["n"] for r in track if r["how"] == "own") == 4


def test_a_replay_never_uses_the_champions():
    async def go():
        ml = ChampML()
        tr = _trader(use_models=True)
        tr.services.ml = ml
        tr.champions = {"direction": {"1m": {"id": MODEL_ID, "ahead": tr.ahead_for(1)}}, "kronos": {"1m": {"id": "kronos-0000000000000001"}}}
        tr.view.advance(_open(DAY) + 120 * 60)
        tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
        await tr._run_models(STOCK.key, "AAA", 1, "1m", int(tr._bars[STOCK.key][-1][0]), True)
        return ml, tr._models[(STOCK.key, 1)], tr._calls_log

    ml, out, log = run(go())
    assert out["how"] == "trained" and ml.pooled_calls == [] and ml.forecast_calls[-1]["variant"] is None and log == {}


def test_kronos_gets_clock_times_and_the_fine_tuned_variant_then_the_pretrained_weights():
    async def go():
        ml = ChampML()
        ml.variants = {"kronos-0000000000000001"}
        tr = _live_trader(ml)
        tr.champions = {"kronos": {"1m": {"id": "kronos-0000000000000001"}}}
        now = _open(DAY) + 120 * 60
        how = []
        for step in range(2):
            if step == 1:
                ml.variants.clear()
            tr.view.advance(now + step * 60)
            tr._bars[STOCK.key] = await tr.view.bars(STOCK.key)
            await tr._run_models(STOCK.key, "AAA", 1, "1m", int(tr._bars[STOCK.key][-1][0]), True)
            how.append(tr._models[(STOCK.key, 1)]["kronos"])
        return ml, how, list(tr._calls_log.values()), tr.ahead_for(1)

    ml, how, log, ahead = run(go())
    assert how == ["fine-tuned", "pretrained"]
    first, second = ml.forecast_calls  # the second bar's variant call was refused (404) before it was counted
    assert first["variant"] == "kronos-0000000000000001" and second["variant"] is None and second["times"]
    assert len(first["times"]) == first["n"] and len(first["future_times"]) == ahead
    last = datetime.fromisoformat(first["times"][-1])
    assert datetime.fromisoformat(first["future_times"][0]) - last == timedelta(minutes=1) and last.tzinfo is not None
    assert log[0]["how"]["kronos-mini"] == "fine-tuned" and log[1]["how"]["kronos-mini"] == "pretrained"


def test_the_market_check_scores_the_kept_models_and_fits_again_when_they_are_gone():
    async def go():
        ml = ChampML()
        tr = _live_trader(ml)
        ids = {"hmm": "hmm-0000000000000001", "isolation_forest": "isolation-0000000000000002", "garch": "garch-0000000000000003"}
        ml.kept_market = {ids["hmm"], ids["garch"]}  # the Isolation Forest is not kept there
        tr.champions = {k: {"nifty": {"id": v}} for k, v in ids.items()}
        tr.view.advance(_open(DAY) + 300 * 60)
        nkey = next(k for k in tr.view._bars if k != STOCK.key)
        tr._bars[nkey] = await tr.view.bars(nkey)
        await tr._run_market_ml(nkey)
        return ml, tr._market_ml, ids, dict(tr._champion_off)

    ml, out, ids, off = run(go())
    assert ml.market_calls == [("regime", ids["hmm"]), ("anomaly", ids["isolation_forest"]), ("anomaly", None), ("volatility", ids["garch"])]
    assert out["kept"] == {"hmm": ids["hmm"], "garch": ids["garch"]} and ids["isolation_forest"] in off and out["errors"] == {}
    assert out["regime_loglik_per_bar"] == -1.2 and out["garch_qlike"]["garch"] == 1.1 and out["turbulent"] is False


# --- the trade-outcome model: champion / challenger on the newest trades ---------------------------------------------------------


class OutcomeML:
    def __init__(self) -> None:
        self.fits: list = []
        self.champion_probs = None

    async def outcome(self, rows, won, weights, score, validate=True, keep=False) -> dict:
        self.fits.append((len(rows), len(score), validate))
        probs = [0.8 if r["s_rsi"] > 50 else 0.2 for r in score]
        return {"model_id": f"outcome-{len(self.fits)}", "probs": probs, "useful": True, "win_rate": 0.5,
                "models": [{"model": "lightgbm", "auc": 0.7, "brier": 0.2, "base_brier": 0.25, "useful": True}]}

    async def outcome_score(self, model_id, rows) -> dict:
        return {"probs": [1.0 if r["s_rsi"] > 50 else 0.0 for r in rows] if self.champion_probs == "perfect" else [0.5] * len(rows)}


def _samples(n: int, at: float) -> list:
    out = []
    for i in range(n):
        rsi = 30 + (i * 7) % 41
        out.append({"r": 1.0 if rsi > 50 else -1.0, "side": "long", "snapshot": {"rsi": rsi}, "source": "replay", "saved_at": at + i})
    return out


def test_the_trade_outcome_challenger_is_judged_on_the_newest_trades_it_did_not_learn_from(auto_promote):
    async def go():
        ml = OutcomeML()
        m = MetaModel(ml, store.Cache())
        first = await m.check(_samples(100, 1000.0))
        champ = dict(first["champion"])
        later = _samples(100, 1000.0) + _samples(30, champ["at"] + 10)
        ml.champion_probs = "perfect"
        kept = await m.check(later)
        ml.champion_probs = "coin"
        took = await m.check(later)
        return ml, first, champ, kept, took

    ml, first, champ, kept, took = run(go())
    assert ml.fits[:2] == [(80, 20, True), (100, 0, False)]  # validated without the newest 20, then the model in use learns from all
    assert first["useful"] and champ["model_id"] == "outcome-2" and first["holdout"]["challenger_beats_base"]
    assert first["holdout"]["challenger_brier"] == pytest.approx(0.04, abs=1e-4) and first["decision"].startswith("the new model took over")
    h = kept["holdout"]
    assert ml.fits[2] == (104, 26, True) and h["champion_rows"] == 26 and h["champion_brier"] == 0.0
    assert kept["decision"].startswith("kept the champion") and kept["model_id"] == "outcome-2"
    assert took["decision"].startswith("the new model took over") and took["holdout"]["champion_brier"] == 0.25
    assert math.isclose(took["holdout"]["challenger_brier_same_rows"], 0.04, abs_tol=1e-4) and took["model_id"] != "outcome-2"


def test_the_trade_outcome_holdout_never_exceeds_what_the_ml_server_scores_in_one_call(auto_promote):
    # 2,500+ trades on record made the newest 20% more than the 500 the ML server takes: every check failed (422).
    async def go():
        ml = OutcomeML()
        m = MetaModel(ml, store.Cache())
        return ml, await m.check(_samples(4000, 1000.0))

    ml, st = run(go())
    assert ml.fits[0] == (3500, 500, True) and st["useful"] and st["state"] == "useful"


# --- routes ----------------------------------------------------------------------------------------------------------------------


def test_pipeline_routes(client):
    r = client.get("/v1/trading/pipelines", headers=KEY)
    assert r.status_code == 200
    body = r.json()
    assert [p["key"] for p in body["pipelines"]] == list(pl.SPECS) and body["live_track"] == [] and body["running"] is None
    assert all(p["state"] == "never run" for p in body["pipelines"])
    assert client.put("/v1/trading/pipelines/finbert", json={"use": False}, headers=KEY).status_code == 400
    r = client.put("/v1/trading/pipelines/garch", json={"use": False}, headers=KEY)
    assert r.status_code == 200 and r.json()["use"]["garch"] is False
    assert client.post("/v1/trading/pipelines/nope/run", headers=KEY).status_code == 404
    r = client.post("/v1/trading/pipelines/finbert/labels", json={"labels": [{"text": "Profit jumps 40%", "label": "positive"}]}, headers=KEY)
    assert r.status_code == 200 and r.json() == {"added": 1, "human_labels": 1}
    assert client.post("/v1/trading/pipelines/finbert/labels", json={"labels": [{"text": "x", "label": "great"}]}, headers=KEY).status_code == 422
    r = client.get("/v1/trading/pipelines/finbert/labels", headers=KEY)
    assert r.json()["human"] == 1 and r.json()["latest_human"][0]["text"] == "Profit jumps 40%"
    assert client.get("/v1/trading/pipelines").status_code == 401


def test_engine_imports_the_pipeline_helpers():
    assert engine_mod.TRACK_PREFIX == TRACK_PREFIX and engine_mod.KRONOS_CLOCK in (True, False)
