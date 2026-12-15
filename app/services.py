"""
What the agents talk to: market data (Yahoo Finance), news (RSS), the ML server's finance models and the LLM.
Built once at start; tests hand in fakes instead (app.main.create_app(services=...)).
"""

from __future__ import annotations

from typing import Optional

from . import config
from .agent.runtime import Runtime, Services
from .llm import LLM, LlmError, make_llm
from .market.data import YahooMarketData
from .market.feed import UpstoxFeed
from .market.upstox import UpstoxMarketData
from .market.news import RssNews
from .market.options import OptionChains
from .ml_server import MlServer
from .notify import Notifier


class LlmFactory:
    """One LLM client for the whole backend (its connection pool is shared), created on first use."""

    def __init__(self, provider: Optional[str] = None, model: Optional[str] = None) -> None:
        self.provider = provider or config.LLM_PROVIDER
        self.model = model if model is not None else config.LLM_MODEL
        self._llm: Optional[LLM] = None

    def __call__(self) -> LLM:
        if self._llm is None:
            try:
                self._llm = make_llm(self.provider, self.model)
            except LlmError:
                raise
            except Exception as exc:  # noqa: BLE001 - a missing SDK or bad setting, said plainly
                raise LlmError(f"the {self.provider} LLM could not be set up ({type(exc).__name__}); check LLM_PROVIDER and its key") from exc
        return self._llm

    def describe(self) -> dict:
        return {"provider": self.provider, "model": self.model or ("claude-opus-5-5" if self.provider == "anthropic" else "provider default")}


def default_services() -> Services:
    # Upstox (NSE, BSE, MCX) when its token is set, with Yahoo for the rest; Yahoo alone otherwise.
    # With Upstox, its WebSocket feed also pushes every trade to the dashboards (GET /v1/market/stream).
    if config.UPSTOX_ACCESS_TOKEN:
        market = UpstoxMarketData(config.UPSTOX_ACCESS_TOKEN, YahooMarketData())
        return Services(
            market=market, news=RssNews(), ml=MlServer(), llm_factory=LlmFactory(), feed=UpstoxFeed(market), notifier=Notifier(), options=OptionChains(market)
        )
    return Services(market=YahooMarketData(), news=RssNews(), ml=MlServer(), llm_factory=LlmFactory(), notifier=Notifier())


def with_engines(services: Services) -> Services:
    """The events calendar, fundamental health and news sentiment, built on the services' own clients (fakes in the
    tests) when not given. Returns the same object."""
    from .analysis.fundamentals import FundamentalHealth
    from .market.events import EventsCalendar
    from .market.sentiment import NewsSentiment

    if services.events is None:
        services.events = EventsCalendar(services.market, services.options)
    if services.fundamentals is None:
        services.fundamentals = FundamentalHealth(services.market)
    if services.sentiment is None:
        services.sentiment = NewsSentiment(services.market, services.news, services.ml)
    return services


def runtime_for(services: Services) -> Runtime:
    return Runtime(services)
