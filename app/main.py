"""
Agentic AI Stock Market Intelligence: the backend.

A Supervisor agent (Claude by default) with specialist agents as its skills: market data, technical, fundamental,
news & sentiment, economic, prediction (the ML server's Kronos, Chronos-2, LightGBM, XGBoost, FinBERT), risk,
backtesting and recommendation. Numbers come from code and models, never from the LLM; paper trading only.

  GET  /health                                 open: is it up, the database, the ML server's finance models, the LLM
  GET  /v1/models | /v1/skills                 the finance models (ML server) | the skills by specialist agent
  POST /v1/agents/design                       the builder: requirement -> R1..Rn, design, schedules, questions
  CRUD /v1/agents, /v1/agents/{id}/schedules   agents and their schedules (POST /v1/schedules/{id}/run runs one now)
  POST /v1/agents/{id}/chat                    one turn: answer, steps, report, spend
  POST /v1/tools/{skill_id}                    one skill directly, without the LLM
  GET  /v1/predictions[/track-record]          every prediction and how they turned out
  POST /v1/validation/runs                     walk-forward validation of every model (Nifty 50, 1-30 days)
  POST /v1/validation/intraday-runs            the same on 5m / 15m / 1h bars; GET /v1/intraday/forecast with its verdict
  CRUD /v1/alerts/rules, GET /v1/alerts/events  price alerts on live trades; sent to Telegram / email / WhatsApp too
  CRUD /v1/portfolios, POST .../orders         paper portfolios at live prices (one can follow the agents' signals)
  GET  /v1/options/chain                       option chains: OI, PCR, max pain, IV (Upstox)
  /v1/trading/...                              autonomous intraday paper-trading agents: Nifty 500 scan, strategies,
                                               risk engine, paper fills, reviews and learning, replays (app/trading)
  CRUD /v1/events, POST /v1/events/refresh     events calendar (results, expiries, RBI / CPI / GDP) and no-trade windows
  GET  /v1/fundamentals/{symbol}               fundamental health 0-100 in five parts
  GET  /v1/news/sentiment[?symbol=]            FinBERT news sentiment and the news-shock flag

Run: uvicorn app.main:app --port 9400   (settings: .env.example)
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func, select

from . import config, db, validation
from .alerts import AlertEngine
from .keep_awake import KeepAwake
from .agent.defaults import DEFAULT_AGENT, DEFAULT_SCHEDULES
from .agent.runtime import Runtime, Services
from .market.upstox import UpstoxError
from .notify import Notifier
from .paper import PaperWorker
from .routes import agents as agents_routes
from .routes import alerts as alerts_routes
from .routes import events as events_routes
from .routes import insights as insights_routes
from .routes import market as market_routes
from .routes import paper as paper_routes
from .routes import research as research_routes
from .routes import intelligence as intelligence_routes
from .routes import trading as trading_routes
from .routes import nifty_options as nifty_options_routes
from .routes import trial as trial_routes
from .routes import opt_trial as opt_trial_routes
from .routes import validation as validation_routes
from .routes.agents import new_schedule
from .scheduler import Scheduler
from .services import default_services, with_engines
from .trading import store as trading_store
from .trading.manager import TradingManager

logger = logging.getLogger("market_agent")


async def seed_default_agent() -> Optional[str]:
    """Creates the Stock Market Intelligence agent when the database has no agent yet."""
    async with db.sessions()() as s:
        if (await s.execute(select(func.count()).select_from(db.Agent))).scalar_one():
            return None
        a = db.Agent(name=DEFAULT_AGENT.name, definition=DEFAULT_AGENT.model_dump())
        s.add(a)
        await s.flush()
        for spec in DEFAULT_SCHEDULES:
            s.add(new_schedule(a.id, spec))
        await s.commit()
        logger.info("created the default agent %s", a.id)
        return a.id


def create_app(services: Optional[Services] = None, run_scheduler: Optional[bool] = None) -> FastAPI:
    services = with_engines(services or default_services())
    runtime = Runtime(services)
    run_scheduler = config.SCHEDULER_ENABLED if run_scheduler is None else run_scheduler

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await db.init_db()
        setup = db.database_setup()
        if setup and not setup["existed"]:
            logger.warning("MongoDB database '%s' did not exist: made it now, with %d collections",
                           setup["database"], len(setup["made_now"]))
        elif setup:
            logger.info("MongoDB database '%s' found (%d collections missing were made now)",
                        setup["database"], len(setup["made_now"]))
        await validation.mark_interrupted()
        if config.SEED_DEFAULT_AGENT:
            await seed_default_agent()
        scheduler = Scheduler(runtime, services.market, notifier=notifier) if run_scheduler else None
        if scheduler:
            scheduler.start()
        app.state.scheduler = scheduler
        # Alerts and the paper portfolios' worker run with the other background work (off in tests).
        engine = AlertEngine(services.market, services.feed, notifier) if run_scheduler and config.ALERTS_ENABLED else None
        worker = PaperWorker(services.market) if run_scheduler else None
        for w in (engine, worker):
            if w:
                w.start()
        app.state.alerts, app.state.paper = engine, worker
        recorder = None
        if run_scheduler and config.OPTIONS_RECORDER and getattr(services, "options", None) is not None:
            from .intelligence.options_recorder import Recorder

            recorder = Recorder(services.options, services.market, trading_store.Cache())
            recorder.start()
        app.state.options_recorder = recorder
        await trading_store.ensure_builtins()
        trial = None
        if run_scheduler and config.STRATEGY_TRIAL:
            from .trading.trial import Trial

            trial = Trial(services.market, trading_store.Cache())
            trial.start()  # the strategy trial's books, after each close (app/trading/trial.py)
        app.state.trial = trial
        opt_trial = None
        if run_scheduler and config.OPTIONS_TRIAL and getattr(services, "options", None) is not None and hasattr(services.market, "index_future"):
            from .trading.opt_trial import OptionsTrial, UpstoxFeed

            opt_trial = OptionsTrial(UpstoxFeed(services.market, services.options), trading_store.Cache(), events=services.events)
            opt_trial.start()  # the NIFTY options trial's paper books, in market hours (app/trading/opt_trial.py)
        app.state.opt_trial = opt_trial
        await services.events.seed_official()  # the verified RBI / CPI / GDP dates
        if run_scheduler:
            services.events.start()  # Yahoo, Upstox expiries and holidays: now and every morning
        if run_scheduler and config.TRADING_ENABLED:
            await trading.start_all()  # agents that were running before a restart, with their open positions
            trading.start_pipelines()  # each model's retraining pipeline, after the close (app/trading/pipelines.py)
            trading.start_watch()  # each session's health, alerts and the paper runs' replay checks (app/trading/paperrun.py)
        awake = KeepAwake(config.KEEP_AWAKE_URL, config.KEEP_AWAKE_MINUTES * 60) if run_scheduler and config.KEEP_AWAKE and config.KEEP_AWAKE_URL else None
        if awake:
            awake.start()  # a free Render service would otherwise sleep after 15 quiet minutes
        app.state.keep_awake = awake
        try:
            yield
        finally:
            if awake:
                await awake.stop()
            if recorder:
                await recorder.stop()
            if trial:
                await trial.stop()
            if opt_trial:
                await opt_trial.stop()
            await trading.shutdown()
            await services.events.stop()
            for w in (engine, worker):
                if w:
                    await w.stop()
            if scheduler:
                await scheduler.stop()
            if services.feed is not None:
                await services.feed.close()
            for task in list(app.state.background):
                task.cancel()
            await asyncio.gather(*app.state.background, return_exceptions=True)
            await db.dispose()

    app = FastAPI(title="Agentic AI Stock Market Intelligence", version=config.VERSION, lifespan=lifespan)
    app.state.runtime = runtime
    app.state.background = set()  # validation runs
    notifier = services.notifier or Notifier()
    app.state.notifier = notifier
    app.state.alerts = app.state.paper = app.state.keep_awake = app.state.trial = app.state.opt_trial = None
    trading = TradingManager(services)
    app.state.trading = trading
    if config.CORS_ORIGINS:
        app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(UpstoxError)
    async def upstox_down(request: Request, exc: UpstoxError) -> JSONResponse:
        # Upstox unreachable or refusing: say why (it is not a bug here), not "something went wrong".
        logger.warning("Upstox failed on %s %s: %s", request.method, request.url.path, exc)
        text = str(exc).rstrip(".")
        return JSONResponse(status_code=502, content={"detail": f"{text[:1].upper()}{text[1:]}. Try again in a minute."})

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unexpected error on %s %s", request.method, request.url.path)
        return JSONResponse(status_code=500, content={"detail": "Something went wrong on the server (the details are in its log). Try again; if it repeats, report it with the time."})

    @app.get("/ping")
    async def ping() -> dict:
        """Open and cheap: what the keep-awake call (and any uptime monitor) asks for."""
        return {"ok": True}

    @app.get("/health")
    async def health() -> dict:
        try:
            await db.ping()
            database = "ok"
        except Exception as exc:  # noqa: BLE001
            database = f"unreachable ({type(exc).__name__})"
        ml = await services.ml.health()
        llm = services.llm_factory.describe() if hasattr(services.llm_factory, "describe") else {}
        return {
            "ok": database == "ok",
            "version": config.VERSION,
            "database": database,
            "database_kind": "mongodb",
            "database_setup": db.database_setup(),  # name, existed at start, collections made at start
            "ml_server": ml,
            "llm": llm,
            "market_data": services.market.describe() if hasattr(services.market, "describe") else {"provider": "unknown"},
            "market_stream": services.feed.describe() if services.feed is not None else None,
            "scheduler": bool(app.state.scheduler) if hasattr(app.state, "scheduler") else False,
            "alerts": app.state.alerts.describe() if app.state.alerts else {"running": False},
            "channels": {k: v["ready"] for k, v in notifier.describe().items()},
            "trading_agents": {"running": len(app.state.trading.live), "live_problem": app.state.trading.live_problem()},
            "paper_trading_only": not app.state.trading.real_order_traders(),  # false once any running trader sends real orders
            "real_orders_enabled": config.LIVE_TRADING_ENABLED,  # false = a paper-only server: no trader can ever send a real order
            "keep_awake": app.state.keep_awake.describe() if app.state.keep_awake else {"on": False},
            "paper_run_watch": app.state.trading.runs.describe(),
        }

    app.include_router(agents_routes.router)
    app.include_router(market_routes.router)
    app.include_router(validation_routes.router)
    app.include_router(alerts_routes.router)
    app.include_router(paper_routes.router)
    app.include_router(research_routes.router)
    app.include_router(intelligence_routes.router)
    app.include_router(nifty_options_routes.router)  # before /v1/trading's own routes (its paths are longer)
    app.include_router(trial_routes.router)
    app.include_router(opt_trial_routes.router)
    app.include_router(trading_routes.router)
    app.include_router(events_routes.router)
    app.include_router(insights_routes.router)
    return app


def _app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()


app = _app()
