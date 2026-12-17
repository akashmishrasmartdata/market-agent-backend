"""Stand-ins for Yahoo Finance, the RSS news, the ML server and the LLM: no network in the tests."""

from __future__ import annotations

import zlib
from datetime import date, timedelta
from typing import Any, Callable, List, Optional, Union

import numpy as np

from app.agent.runtime import Services
from app.llm.base import JsonResult, LlmError, LlmStep, ToolCall, ToolResult, Usage
from app.market.data import Candles, MarketDataError
from app.ml_server import MlServerError

END = date(2026, 12, 10)  # a Thursday: the last finished day in the fake data


def weekdays_until(end: date, n: int) -> List[date]:
    out, d = [], end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= timedelta(days=1)
    return list(reversed(out))


def make_candles(symbol: str, n: int = 600, drift: float = 0.0004, vol: float = 0.01, end: date = END) -> Candles:
    rng = np.random.default_rng(zlib.crc32(symbol.encode()))
    rets = rng.normal(drift, vol, n)
    close = 100 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = close * (1 - np.abs(rng.normal(0, vol / 2, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    volume = rng.integers(1_000_000, 2_000_000, n).astype(float)
    return Candles(symbol, weekdays_until(end, n), open_, high, low, close, volume, currency="INR", name=symbol)


class FakeMarket:
    def __init__(self, n: int = 600, overrides: Optional[dict] = None, live_quotes: Optional[dict] = None) -> None:
        self.n = n
        self.overrides = overrides or {}
        self.live_quotes = live_quotes or {}  # symbol -> LiveQuote; none by default (the last finished day answers)
        self.calls: List[str] = []

    async def live(self, wanted: List[str]) -> dict:
        return {s: q for s, q in self.live_quotes.items() if s in wanted}

    async def candles(self, symbol: str) -> Candles:
        self.calls.append(symbol)
        if symbol in self.overrides:
            return self.overrides[symbol]
        if symbol.startswith("BAD"):
            raise MarketDataError(f"no price history for {symbol} (unknown symbol? NSE shares end in .NS)")
        return make_candles(symbol, self.n)

    async def info(self, symbol: str) -> dict:
        return {"longName": "Reliance Industries Limited", "sector": "Energy", "trailingPE": 24.6, "marketCap": 1.9e13, "currency": "INR"}

    async def search(self, query: str) -> List[dict]:
        if "tata" in query.lower():
            return [{"symbol": "TATAMOTORS.NS", "name": "Tata Motors Limited", "exchange": "NSE", "kind": "stock"}]
        if "reliance" in query.lower():
            return [{"symbol": "RELIANCE.NS", "name": "Reliance Industries Limited", "exchange": "NSE", "kind": "stock"}]
        return []


class FakeNews:
    def __init__(self, items: Optional[List[dict]] = None) -> None:
        self.items = items if items is not None else [
            {"title": "Reliance shares rise after strong quarterly results", "source": "Mint", "published": "2026-12-10T05:00:00+00:00", "link": "https://example.com/1"},
            {"title": "Reliance Jio adds subscribers in November", "source": "Business Standard", "published": "2026-12-09T05:00:00+00:00", "link": "https://example.com/2"},
        ]

    async def headlines(self, query: str, days: int, limit: int, must_contain=None) -> List[dict]:
        return self.items[:limit]


class FakeML:
    """The ML server's /v1/finance answers, in its shapes."""

    def __init__(self, expected_return: float = 0.01, prob_up: float = 0.68, skill: float = 0.08, dir_prob: float = 0.64, dir_edge: float = 0.06, finbert: bool = True) -> None:
        self.expected_return, self.prob_up, self.skill = expected_return, prob_up, skill
        self.dir_prob, self.dir_edge, self.finbert = dir_prob, dir_edge, finbert
        self.forecast_calls: List[dict] = []
        self.evaluate_calls: List[dict] = []
        self.down = False
        self.direction_calls = 0  # trainings (direction)
        self.keeps = True  # False: an older ML server that ignores keep (no model_id)
        self.kept: dict = {}  # model_id -> ahead
        self.score_calls: List[tuple] = []  # (model_id, candles sent, newest stand-in date)
        self.scored_prob: Optional[float] = None
        self.variants: set = set()  # fine-tuned Kronos variants kept here

    async def health(self) -> dict:
        return {"reachable": True, "version": "0.4.0", "finance": {"kronos-mini": "ready", "chronos-2": "ready"}}

    async def models(self) -> dict:
        if self.down:
            raise MlServerError("the ML server could not be reached (ConnectError)")
        return {"models": [{"id": "kronos-mini", "status": "ready", "license": "MIT"}, {"id": "fingpt", "status": "not_hosted"}]}

    async def forecast(self, candles: dict, ahead: int, models: List[str], future_dates=None, windows: int = 2, times=None, future_times=None,
                       variant=None) -> dict:
        if self.down:
            raise MlServerError("the ML server could not be reached (ConnectError)")
        if variant and variant not in self.variants:
            raise MlServerError("ML server 404: that fine-tuned Kronos is not kept here", 404)
        self.forecast_calls.append({"ahead": ahead, "models": models, "n": len(candles["close"]), "future_dates": future_dates, "times": times,
                                    "future_times": future_times, "variant": variant})
        last = candles["close"][-1]
        dates = future_dates or [f"2026-12-{11 + i:02d}" for i in range(ahead)]
        likely = last * (1 + self.expected_return)
        final = {"low": likely * 0.98, "likely": likely, "high": likely * 1.02, "expected_return": self.expected_return, "prob_up": self.prob_up, "daily_volatility": 0.01}
        points = [{"date": d, "likely": last * (1 + self.expected_return * (i + 1) / ahead), "low": last * 0.97, "high": last * 1.03} for i, d in enumerate(dates)]
        per = [
            {"model": m, "status": "ok", "final": final, "backtest": {"skill": self.skill, "inside_band": 0.6, "mae": 1.0, "random_walk_mae": 1.1, "direction_hits": 3, "windows": 4}, "ms": 10}
            for m in models
        ]
        return {
            "last": last, "ahead": ahead, "dates": dates, "models": per,
            "ensemble": {
                "models": models, "weights": {m: round(1 / len(models), 4) for m in models}, "weight_basis": "1/MAE", "points": points, "final": final,
                "backtest": {"best_skill": self.skill, "average_skill": self.skill, "direction_hits": 3, "direction_total": 4},
            },
            "warnings": [], "ms": 20,
        }

    async def direction(self, candles: dict, ahead: int, detail: bool = False, keep: bool = False) -> dict:
        if self.down:
            raise MlServerError("the ML server could not be reached (ConnectError)")
        self.direction_calls += 1
        bt = {"tested_days": 200, "accuracy": 0.53 + self.dir_edge, "baseline_accuracy": 0.53, "edge": self.dir_edge, "brier": 0.24}
        models = [{"model": "lightgbm", "prob_up": self.dir_prob, "backtest": bt}, {"model": "xgboost", "prob_up": self.dir_prob, "backtest": bt}]
        if detail:
            # A perfect "oracle" for lightgbm and a coin for xgboost, on the last 40% of days.
            close, dates = candles["close"], candles["dates"]
            start = int(len(close) * 0.6)
            idx = range(start, len(close) - ahead)
            models[0]["days"] = [{"date": dates[i], "p": 0.8 if close[i + ahead] > close[i] else 0.2, "up": int(close[i + ahead] > close[i])} for i in idx]
            models[1]["days"] = [{"date": dates[i], "p": 0.5, "up": int(close[i + ahead] > close[i])} for i in idx]
        mid = None
        if keep and self.keeps:
            mid = f"kept{self.direction_calls:04d}"
            self.kept[mid] = ahead
        return {
            "ahead": ahead, "trained_days": 500, "base_rate_up": 0.53, "models": models, "model_id": mid,
            "ensemble": {"prob_up": self.dir_prob, "edge": self.dir_edge, "beats_baseline": self.dir_edge > 0.02},
        }

    async def direction_score(self, model_id: str, candles: dict) -> dict:
        if self.down:
            raise MlServerError("the ML server could not be reached (ConnectError)")
        self.score_calls.append((model_id, len(candles["close"]), candles["dates"][-1]))
        if model_id not in self.kept:
            raise MlServerError("ML server 404: that direction model is not kept here (the server restarted?): train it again", 404)
        p = self.dir_prob if self.scored_prob is None else self.scored_prob
        return {"model_id": model_id, "ahead": self.kept[model_id], "models": [{"model": "lightgbm", "prob_up": p}, {"model": "xgboost", "prob_up": p}],
                "ensemble": {"prob_up": p}}

    async def evaluate(self, candles: dict, ahead: int, models: List[str], cuts: List[int], samples: int = 8) -> dict:
        """Each fake model: "kronos-mini" knows the future exactly; "chronos-2" says no change; "bad" fails."""
        self.evaluate_calls.append({"ahead": ahead, "models": models, "cuts": cuts, "n": len(candles["close"])})
        close, dates = candles["close"], candles["dates"]
        out = []
        for m in models:
            if m == "bad":
                out.append({"model": m, "status": "failed", "error": "RuntimeError: out of memory"})
                continue
            preds = []
            for cut in cuts:
                last, actual = close[cut - 1], close[cut + ahead - 1]
                likely = actual if m == "kronos-mini" else last
                preds.append({"cut": cut, "date": dates[cut - 1], "last": last, "likely": likely, "low": likely * 0.99, "high": likely * 1.01,
                              "prob_up": 0.9 if likely > last else 0.1 if likely < last else 0.5, "actual": actual})
            out.append({"model": m, "status": "ok", "history_used": 256, "predictions": preds})
        return {"ahead": ahead, "cuts": len(cuts), "models": out, "ms": 1}

    async def sentiment(self, texts: List[str]) -> dict:
        if not self.finbert:
            raise MlServerError("ML server 503: FinBERT is switched off", 503)
        results = [{"label": "positive", "score": 0.7} for _ in texts]
        return {"model": "finbert", "results": results, "summary": {"label": "positive", "score": 0.7, "counts": {"positive": len(texts), "negative": 0, "neutral": 0}, "texts": len(texts)}}


Script = Union[str, dict, Exception, Callable[[list], Any]]


class ScriptLLM:
    """Answers with a script: a str is a final answer, {"calls": [(tool, args)], "text": ...} calls tools, an exception
    is raised, a callable gets the messages and returns one of those."""

    provider = "fake"

    def __init__(self, steps: Optional[List[Script]] = None, json_data: Optional[dict] = None, model: str = "fake-1") -> None:
        self.steps = list(steps or [])
        self.json_data = json_data or {}
        self.model = model
        self.seen: List[dict] = []
        self.json_prompts: List[str] = []

    def user_message(self, text: str) -> dict:
        return {"role": "user", "content": text}

    def tool_results_message(self, results: List[ToolResult], note: Optional[str] = None) -> dict:
        content: List[dict] = [{"type": "tool_result", "tool_use_id": r.call_id, "content": r.text, "is_error": r.is_error} for r in results]
        if note:
            content.append({"type": "text", "text": note})
        return {"role": "user", "content": content}

    async def step(self, system: str, messages: List[Any], tools) -> LlmStep:
        self.seen.append({"system": system, "messages": list(messages), "tools": [t.name for t in tools]})
        if not self.steps:
            raise AssertionError("the LLM script ran out of steps")
        item = self.steps.pop(0)
        if callable(item):
            item = item(messages)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, str):
            text, calls = item, []
        else:
            text = item.get("text", "")
            calls = [ToolCall(id=f"call{len(self.seen)}_{i}", name=n.replace(".", "__"), args=a) for i, (n, a) in enumerate(item.get("calls", []))]
        return LlmStep(
            text=text, calls=calls, usage=Usage(input_tokens=1000, output_tokens=200), model=self.model,
            stop_reason="tool_use" if calls else "end_turn", assistant_message={"role": "assistant", "content": text or "(tool calls)"},
        )

    async def complete_json(self, system: str, prompt: str, schema: dict, max_tokens: int = 16000) -> JsonResult:
        self.json_prompts.append(prompt)
        if isinstance(self.json_data, Exception):
            raise self.json_data
        return JsonResult(data=self.json_data, usage=Usage(input_tokens=2000, output_tokens=1000), model=self.model)


def services(llm: Optional[ScriptLLM] = None, ml: Optional[FakeML] = None, market: Optional[FakeMarket] = None, news: Optional[FakeNews] = None, llm_error: Optional[str] = None) -> Services:
    llm = llm or ScriptLLM()

    def factory():
        if llm_error:
            raise LlmError(llm_error)
        return llm

    return Services(market=market or FakeMarket(), news=news or FakeNews(), ml=ml or FakeML(), llm_factory=factory)
