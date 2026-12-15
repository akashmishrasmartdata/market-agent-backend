"""
The SmartAgentic ML Server's finance models (/v1/finance, token ML_FINANCE_TOKEN): Kronos and Chronos-2 price
forecasts with their backtest, LightGBM / XGBoost up-down probability, FinBERT sentiment. These models are shown and
used only here, never in the main orchestration.
"""

from __future__ import annotations

from typing import List, Optional, Protocol

import httpx

from . import config


class MlServerError(Exception):
    def __init__(self, message: str, status: Optional[int] = None) -> None:
        super().__init__(message)
        self.status = status


class FinanceModels(Protocol):
    async def models(self) -> dict: ...

    async def forecast(self, candles: dict, ahead: int, models: List[str], future_dates: Optional[List[str]] = None, windows: int = 2) -> dict: ...

    async def direction(self, candles: dict, ahead: int, detail: bool = False) -> dict: ...

    async def evaluate(self, candles: dict, ahead: int, models: List[str], cuts: List[int], samples: int = 8) -> dict: ...

    async def sentiment(self, texts: List[str]) -> dict: ...

    async def outcome(self, rows: List[dict], won: List[int], weights: List[float], score: List[dict], validate: bool = True, keep: bool = False) -> dict: ...

    async def outcome_score(self, model_id: str, score: List[dict]) -> dict: ...

    async def health(self) -> dict: ...


class MlServer:
    def __init__(self, base_url: str = config.ML_SERVER_URL, token: str = config.ML_FINANCE_TOKEN, transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self.base_url = base_url
        self.token = token
        self._transport = transport

    def _client(self, timeout: float) -> httpx.AsyncClient:
        # No token = an ML server whose finance routes are open (no ML_FINANCE_TOKEN there either).
        headers = {"X-Internal-Token": self.token} if self.token else {}
        return httpx.AsyncClient(base_url=self.base_url, timeout=timeout, transport=self._transport, headers=headers)

    async def _call(self, method: str, path: str, body: Optional[dict] = None, timeout: float = config.ML_TIMEOUT_SECONDS) -> dict:
        try:
            async with self._client(timeout) as client:
                r = await client.request(method, path, json=body)
        except httpx.TimeoutException as exc:
            raise MlServerError(f"the ML server did not answer within {int(timeout)} s") from exc
        except httpx.HTTPError as exc:
            raise MlServerError(f"the ML server could not be reached ({type(exc).__name__})") from exc
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = r.text[:300]
            raise MlServerError(f"ML server {r.status_code}: {detail}", r.status_code)
        return r.json()

    async def health(self) -> dict:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=5, transport=self._transport) as client:
                r = await client.get("/health")
            body = r.json()
            return {"reachable": r.status_code == 200, "version": body.get("version"), "finance": body.get("finance", {})}
        except (httpx.HTTPError, ValueError) as exc:
            return {"reachable": False, "error": type(exc).__name__, "finance": {}}

    async def models(self) -> dict:
        return await self._call("GET", "/v1/finance/models", timeout=15)

    async def forecast(self, candles: dict, ahead: int, models: List[str], future_dates: Optional[List[str]] = None, windows: int = 2) -> dict:
        body = {
            "candles": candles,
            "ahead": ahead,
            "models": models,
            "lookback": config.FORECAST_LOOKBACK,
            "samples": config.FORECAST_SAMPLES,
            "windows": windows,
            "backtest_samples": max(4, config.FORECAST_SAMPLES // 2),
        }
        if future_dates:
            body["future_dates"] = future_dates
        return await self._call("POST", "/v1/finance/forecast", body)

    async def direction(self, candles: dict, ahead: int, detail: bool = False) -> dict:
        body = {"candles": candles, "ahead": ahead}
        if detail:
            body["detail"] = True
        return await self._call("POST", "/v1/finance/direction", body)

    async def evaluate(self, candles: dict, ahead: int, models: List[str], cuts: List[int], samples: int = 8) -> dict:
        """Walk-forward check: each model's forecast at each cut-off (history = candles[:cut]) next to what happened."""
        body = {"candles": candles, "ahead": ahead, "models": models, "cuts": cuts, "lookback": config.FORECAST_LOOKBACK, "samples": samples}
        return await self._call("POST", "/v1/finance/evaluate", body, timeout=max(config.ML_TIMEOUT_SECONDS, 1800))

    async def sentiment(self, texts: List[str]) -> dict:
        return await self._call("POST", "/v1/finance/sentiment", {"texts": texts}, timeout=60)

    async def outcome(self, rows: List[dict], won: List[int], weights: List[float], score: List[dict], validate: bool = True, keep: bool = False) -> dict:
        """LightGBM / XGBoost on the paper trades' conditions -> chance a new trade wins (app/trading/meta.py). keep =
        the ML server keeps the trained models for fast scoring (outcome_score)."""
        body = {"rows": rows, "won": won, "weights": weights, "score": score, "validate": validate, "keep": keep}
        return await self._call("POST", "/v1/finance/outcome", body, timeout=max(60.0, config.ML_TIMEOUT_SECONDS))

    async def outcome_score(self, model_id: str, score: List[dict]) -> dict:
        """Scores candidate trades with a kept model: milliseconds (the trading engine's fast path waits at most 2 s)."""
        return await self._call("POST", "/v1/finance/outcome/score", {"model_id": model_id, "score": score}, timeout=2.0)

    # --- volatility, regime, unusual activity, the standard prediction (finance routes added 2026-12) --------------------

    async def volatility(self, candles: dict, ahead: int, bars_per_year: Optional[int] = None) -> dict:
        """GARCH(1,1) volatility forecast with its walk-forward check against EWMA."""
        body: dict = {"candles": candles, "ahead": ahead}
        if bars_per_year:
            body["bars_per_year"] = bars_per_year
        return await self._call("POST", "/v1/finance/volatility", body, timeout=30)

    async def regime(self, candles: dict, states: int = 2) -> dict:
        """Hidden Markov model: the market's state now (filtered probabilities, no later bar used)."""
        return await self._call("POST", "/v1/finance/regime", {"candles": candles, "states": states}, timeout=30)

    async def anomaly(self, candles: dict, recent: int = 20) -> dict:
        """Isolation Forest: how unusual the latest bars are."""
        return await self._call("POST", "/v1/finance/anomaly", {"candles": candles, "recent": recent}, timeout=30)

    async def predict(self, candles: dict, ahead: int, horizon_label: str, algorithms: Optional[List[str]] = None) -> dict:
        """One standard answer: direction, probability_up, expected_return_pct, expected_volatility, forecast_horizon,
        model_validation_status, calibration and each model's own answer."""
        body: dict = {"candles": candles, "ahead": ahead, "horizon_label": horizon_label}
        if algorithms:
            body["algorithms"] = algorithms
        return await self._call("POST", "/v1/finance/predict", body, timeout=max(60.0, config.ML_TIMEOUT_SECONDS))
