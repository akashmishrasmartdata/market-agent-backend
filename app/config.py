"""Settings, all from environment variables (see .env.example). Read once at import; tests set them before."""

from __future__ import annotations

import os


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _on(name: str, default: str = "on") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "off", "false", "no", "")


def _strict_on(name: str) -> bool:
    """For switches that must never turn on by accident: ON only for exactly 1 / on / true / yes. A typo, a stray
    value or an empty value keeps it OFF."""
    return os.getenv(name, "").strip().lower() in ("1", "on", "true", "yes")


def api_key() -> str:
    """Every /v1 call carries it in X-API-Key. Read on every call so tests can change it. Empty = /v1 is closed."""
    return os.getenv("BACKEND_API_KEY", "")


def admin_username() -> str:
    """The dashboard admin's FIRST username (app/sessions.py): the admin account is made with it the first time, then
    lives in the database and the admin may rename itself. It manages the other users."""
    return (os.getenv("ADMIN_USERNAME", "") or "admin").strip().lower()


def admin_password() -> str:
    """The admin's FIRST password: the admin account is made from it the first time someone signs in, and kept in the
    database (dashboard_users). After that the admin changes its password in the dashboard and this is not read
    again, except with ADMIN_PASSWORD_RESET. Empty while no admin exists = no admin sign-in yet (X-API-Key still works)."""
    return os.getenv("ADMIN_PASSWORD", "")


def admin_password_reset() -> bool:
    """ADMIN_PASSWORD_RESET=yes: a forgotten admin password. The admin's password is set back to ADMIN_PASSWORD on the
    next sign-in (and every session of the admin ends). Switch it off again once signed in."""
    return os.getenv("ADMIN_PASSWORD_RESET", "").strip().lower() in ("1", "true", "yes", "on")


def session_days() -> int:
    """How long a sign-in lasts without the password (the refresh token: SESSION_DAYS, 1-365, default 30)."""
    return max(1, min(365, _int("SESSION_DAYS", 30)))


def access_token_hours() -> int:
    """How long one access token lasts before the browser refreshes it (ACCESS_TOKEN_HOURS, 1-24, default 4)."""
    return max(1, min(24, _int("ACCESS_TOKEN_HOURS", 4)))


VERSION = "0.1.0"

# The database: MongoDB Atlas only (app/mongo.py keeps every table of app/db.py as a collection). The connection string
# comes from Atlas -> Connect -> Drivers, e.g. mongodb+srv://user:password@cluster0.abcde.mongodb.net/market_agent?...
# The database is the one named in the URL, else MONGODB_DB. MONGODB_URI / MONGODB_DB_NAME (the names many hosts and
# guides use) are read too when the usual ones are not set. Without a URL the backend does not start.
MONGODB_URL = (os.getenv("MONGODB_URL", "") or os.getenv("MONGODB_URI", "")).strip()
MONGODB_DB = (os.getenv("MONGODB_DB", "") or os.getenv("MONGODB_DB_NAME", "")).strip() or "market_agent"

# The SmartAgentic ML Server: its /v1/finance routes (Kronos, FinBERT, LightGBM / XGBoost direction, Chronos-2 on
# prices). No token while the ML server has no ML_FINANCE_TOKEN; if it sets one, ML_FINANCE_TOKEN here must match.
ML_SERVER_URL = os.getenv("ML_SERVER_URL", "http://127.0.0.1:9351").rstrip("/")
ML_FINANCE_TOKEN = os.getenv("ML_FINANCE_TOKEN", "")
ML_TIMEOUT_SECONDS = _float("ML_TIMEOUT_SECONDS", 180)

# The agent's LLM (the Supervisor): plans the steps, calls the specialists, explains. Numbers never come from it.
#   anthropic (default): ANTHROPIC_API_KEY, or a profile from `ant auth login`
#   openai: OPENAI_API_KEY        ollama: a local Ollama (OpenAI-compatible API) at OLLAMA_BASE_URL, $0 per request
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "")  # empty = the provider's default (anthropic: claude-opus-5-5)
LLM_EFFORT = os.getenv("LLM_EFFORT", "medium")  # anthropic: low | medium | high | xhigh | max
LLM_MAX_TOKENS = _int("LLM_MAX_TOKENS", 16000)
LLM_TIMEOUT_SECONDS = _float("LLM_TIMEOUT_SECONDS", 300)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")

# The agent loop.
MAX_ROUNDS = _int("AGENT_MAX_ROUNDS", 8)
MAX_PARALLEL_CALLS = _int("AGENT_MAX_PARALLEL_CALLS", 4)
SKILL_TIMEOUT_SECONDS = _float("SKILL_TIMEOUT_SECONDS", 240)
HISTORY_MESSAGES = _int("AGENT_HISTORY_MESSAGES", 20)
RESULT_CHARS = _int("AGENT_RESULT_CHARS", 8000)

# Schedules (e.g. a daily market analysis before the open) and the daily check of past predictions.
SCHEDULER_ENABLED = _on("SCHEDULER_ENABLED")
# A free Render service sleeps after 15 minutes without requests (app/keep_awake.py): the backend calls its own public
# address every KEEP_AWAKE_MINUTES (1-14). Render sets RENDER_EXTERNAL_URL; elsewhere KEEP_AWAKE_URL; neither = off.
KEEP_AWAKE = _on("KEEP_AWAKE")
KEEP_AWAKE_URL = (os.getenv("KEEP_AWAKE_URL", "").strip() or os.getenv("RENDER_EXTERNAL_URL", "").strip()).rstrip("/")
SCHEDULER_TICK_SECONDS = _int("SCHEDULER_TICK_SECONDS", 30)
KEEP_AWAKE_MINUTES = min(max(_int("KEEP_AWAKE_MINUTES", 10), 1), 14)

# Market data: Yahoo Finance (yfinance) daily candles, cached for a few minutes. NSE symbols end in .NS (BSE .BO).
MARKET_TIMEZONE = os.getenv("MARKET_TIMEZONE", "Asia/Kolkata")
MARKET_CACHE_SECONDS = _int("MARKET_CACHE_SECONDS", 600)
# Upstox (NSE, BSE and MCX straight from the exchanges, live): the owner's Analytics Token, read-only and valid a year,
# made at https://account.upstox.com/developer/apps#analytics. Empty = Yahoo Finance only (no MCX).
UPSTOX_ACCESS_TOKEN = os.getenv("UPSTOX_ACCESS_TOKEN", "").strip()
# Live prices (the latest trade, for the dashboard and quotes): kept this many seconds, so many viewers cost one request.
LIVE_CACHE_SECONDS = _int("LIVE_CACHE_SECONDS", 10)
HISTORY_YEARS = _int("HISTORY_YEARS", 5)

# News: Google News RSS search ({query} is filled in), plus any extra RSS feeds (comma-separated), filtered by name.
NEWS_RSS_SEARCH = os.getenv(
    "NEWS_RSS_SEARCH", "https://news.google.com/rss/search?q={query}+when:{days}d&hl=en-IN&gl=IN&ceid=IN:en"
)
NEWS_EXTRA_FEEDS = [u.strip() for u in os.getenv("NEWS_EXTRA_FEEDS", "").split(",") if u.strip()]
NEWS_CACHE_SECONDS = _int("NEWS_CACHE_SECONDS", 900)

# Price models the forecast uses by default (any of the ML server's finance price models). Kronos-mini is the
# fastest; add kronos-small / kronos-base / timesfm-2.5 per request or here.
FORECAST_MODELS = [m.strip() for m in os.getenv("FORECAST_MODELS", "kronos-mini,chronos-2").split(",") if m.strip()]
FORECAST_LOOKBACK = _int("FORECAST_LOOKBACK", 256)
FORECAST_SAMPLES = _int("FORECAST_SAMPLES", 16)
FORECAST_BACKTEST_WINDOWS = _int("FORECAST_BACKTEST_WINDOWS", 4)

# A schedule that was due while the backend was down runs only if it is at most this late; older ones are skipped
# (a pre-market report is no use at noon) and shown as "missed".
SCHEDULE_GRACE_MINUTES = _int("SCHEDULE_GRACE_MINUTES", 30)
# How long a claimed schedule run may take before another worker may claim it again.
SCHEDULE_CLAIM_MINUTES = _int("SCHEDULE_CLAIM_MINUTES", 30)
# Past predictions are checked against the real closes this often.
EVALUATE_EVERY_MINUTES = _int("EVALUATE_EVERY_MINUTES", 60)

# Alerts (app/alerts.py): checked on every live trade (Upstox feed) and, every ALERT_POLL_SECONDS, on the latest prices.
# Where they are sent besides the dashboard: app/notify.py (Telegram, email, WhatsApp; keys only in this .env).
ALERTS_ENABLED = _on("ALERTS_ENABLED")
ALERT_POLL_SECONDS = _int("ALERT_POLL_SECONDS", 20)
# The dashboard's address, for "open in the dashboard" links in messages (e.g. http://localhost:5400). Empty = none.
DASHBOARD_URL = os.getenv("DASHBOARD_URL", "").strip().rstrip("/")
# Where the paper-run watch's alerts go besides the dashboard (a data gap, a stuck trader, a refused Upstox token, a
# restart in the session): telegram, email, whatsapp, comma-separated. Empty = every channel set up above.
TRADING_ALERT_CHANNELS = os.getenv("TRADING_ALERT_CHANNELS", "").strip()

# Paper portfolios (app/paper.py): how often pending orders, signal exits and the signals portfolios are worked.
PAPER_TICK_SECONDS = _int("PAPER_TICK_SECONDS", 15)

# The autonomous intraday paper-trading agents (app/trading): agents that were running are started again after a
# restart, with their open positions. Off = they stay stopped until started from the dashboard.
TRADING_ENABLED = _on("TRADING_ENABLED")
# Real orders through a broker (app/trading/broker.py): OFF unless LIVE_TRADING_ENABLED is exactly 1 / on / true / yes
# (anything else, a typo included, keeps this a paper-trading-only server). While it is off: no trader can be set to the
# real broker, live permission cannot be granted, the broker refuses to start, and the order token below is not even
# read. Even when it is on, a trader sends real orders only after it is switched to the broker in its settings AND live
# trading is allowed for it on the Safety page (typed confirmation). Upstox's Analytics Token is read-only: orders need
# the daily OAuth access token.
LIVE_TRADING_ENABLED = _strict_on("LIVE_TRADING_ENABLED")
UPSTOX_TRADING_TOKEN = os.getenv("UPSTOX_TRADING_TOKEN", "").strip() if LIVE_TRADING_ENABLED else ""
PAPER_ONLY_TEXT = ("Real-money trading is switched off on this server: it trades on paper only. "
                   "To change that, set LIVE_TRADING_ENABLED=1 on the server and restart it, then connect Upstox on the Real account page.")

# The owner's real Upstox account (app/upstox_account.py): "Connect Upstox" signs in with Upstox's OAuth once a day
# (Upstox ends every access token at 3:30 IST). UPSTOX_API_KEY / UPSTOX_API_SECRET come from the owner's app in the
# Upstox developer console; its redirect URL must be UPSTOX_REDIRECT_URI exactly (default: this server's public
# address + /v1/account/upstox/callback). Seeing the account needs only the sign-in; an order also needs
# LIVE_TRADING_ENABLED=1 and the dashboard switched to the Real account. Read on every call so tests can change them.
def upstox_api_key() -> str:
    return os.getenv("UPSTOX_API_KEY", "").strip()


def upstox_api_secret() -> str:
    return os.getenv("UPSTOX_API_SECRET", "").strip()


def upstox_redirect_uri() -> str:
    own = os.getenv("UPSTOX_REDIRECT_URI", "").strip()
    if own:
        return own
    base = (os.getenv("PUBLIC_URL", "").strip() or os.getenv("RENDER_EXTERNAL_URL", "").strip()).rstrip("/")
    return f"{base}/v1/account/upstox/callback" if base else ""


def frontend_url() -> str:
    """Where the browser goes back to after the Upstox sign-in: FRONTEND_URL, else the first CORS origin (the static
    site), else this server itself (when it serves the dashboard)."""
    own = os.getenv("FRONTEND_URL", "").strip().rstrip("/")
    if own:
        return own
    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    return origins[0].rstrip("/") if origins else ""


# Upstox's addresses (the tests and a local fake Upstox point them elsewhere).
UPSTOX_API_BASE = os.getenv("UPSTOX_API_BASE", "https://api.upstox.com").rstrip("/")
UPSTOX_HFT_BASE = os.getenv("UPSTOX_HFT_BASE", "https://api-hft.upstox.com").rstrip("/")
UPSTOX_LOGIN_URL = os.getenv("UPSTOX_LOGIN_URL", "https://api.upstox.com/v2/login/authorization/dialog")

# The single strategy (app/trading/atps.py, the owner's decision of 17 Dec 2026): every trader trades the AI Adaptive Trend
# Pullback Strategy only, within its risk rules, on paper; the models only validate and the optimiser only proposes.
# On unless set to 0 / off / false / no.
SINGLE_STRATEGY = _on("SINGLE_STRATEGY")
# With the single strategy: a trader opens new trades (live, on paper) only with a version of it that passed the strategy
# research, the shadow paper test and the owner's approval (app/trading/discovery.py). ATPS v1.0 did not (17 Dec 2026),
# so autonomous trading stays off until a validated version is approved. Replays (and the shadow paper test) still
# trade. On unless set to 0 / off / false / no.
REQUIRE_VALIDATED_STRATEGY = _on("REQUIRE_VALIDATED_STRATEGY")
# The models' retraining pipelines (app/trading/pipelines.py) and the trade-outcome model (app/trading/meta.py): a new model
# that passes its held-out checks takes over by itself only when MODEL_AUTO_PROMOTE is exactly 1 / on / true / yes. Off
# (the default, a typo or an empty value included): it is kept as a pending candidate (its metrics, when and why) and the
# model in use stays until the owner approves it (POST /v1/trading/pipelines/{key}/candidates/{slot}/approve) or rejects
# it. A model in use that fails its own check is still retired automatically (a safety action). Read at every decision,
# so tests may change it.
MODEL_AUTO_PROMOTE = _strict_on("MODEL_AUTO_PROMOTE")
# The optimizer (app/trading/optimize.py): a strategy-parameter change that passes its backtest and the unseen sessions is
# applied as the strategy's next version by itself only when OPTIMIZER_AUTO_APPLY is exactly 1 / on / true / yes (and the
# optimizer's own auto-apply setting is on, the server is paper-only and no paper run uses the strategy). Off (the
# default, a typo or an empty value included): it is kept as a proposed change and the parameters in use stay until the
# owner applies it (POST /v1/trading/optimizer/{strategy}/apply). Rolling back an applied change that does worse live is
# not affected. Read at every run, so tests may change it.
OPTIMIZER_AUTO_APPLY = _strict_on("OPTIMIZER_AUTO_APPLY")

# The option chain recorder (app/intelligence/options_recorder.py): NIFTY and BANKNIFTY near-the-money chains, IV,
# futures OI and India VIX recorded every 5 minutes in market hours (with the scheduler). On unless set to 0 / off.
OPTIONS_RECORDER = _on("OPTIONS_RECORDER")

# The owner's decision of 23 Dec 2026: the Strategies page keeps ATPS (stocks, NIFTY / BANKNIFTY), NIFTY Options 5-Layer
# and the strategy trial's eleven; every other strategy is retired at start (off, out of the list, kept in the database
# and restorable: store.ensure_builtins). On unless set to 0 / off.
RETIRE_OLD_STRATEGIES = _on("RETIRE_OLD_STRATEGIES")
# The strategy trial (app/trading/trial.py): each switched-on trial strategy's paper book, run after each close (with the
# scheduler). On unless set to 0 / off.
STRATEGY_TRIAL = _on("STRATEGY_TRIAL")
# The NIFTY options trial (app/trading/opt_trial.py): sixteen NIFTY options configurations, each in its own paper book,
# traded live in market hours on Upstox's quotes (with the scheduler and Upstox). Every one starts switched off; the owner
# switches them on one by one. Paper only: it never places an order. On unless set to 0 / off.
OPTIONS_TRIAL = _on("OPTIONS_TRIAL")
# SHADOW mode (app/trading/opt_trial.py ShadowTrial): a strategy the owner puts in shadow mode is evaluated on the same
# quotes and rules in a book of its own whose outcomes are hypothetical (no paper trade; apart from every P&L). Every
# strategy starts off; with none in shadow mode it reads nothing. Runs with the options trial; on unless set to 0 / off.
OPTIONS_SHADOW = _on("OPTIONS_SHADOW")
# Trade intelligence (app/tradeintel): the market every minute of the session (NIFTY, its 50 members, sectors, the option
# chain, indicators, the 13 engines, news, global markets) and the options trial's signals, trades, legs and marks, kept
# on MongoDB for analysis and research datasets. It records only: it never trades or changes a strategy. On unless set
# to 0 / off (with the scheduler and Upstox). TI_QUOTA_MB (480) is the database's budget for its storage guard.
TRADE_INTEL = _on("TRADE_INTEL")

# On first start, with no agent in the database, create the Stock Market Intelligence agent (app/agent/defaults.py).
SEED_DEFAULT_AGENT = _on("SEED_DEFAULT_AGENT")

# Browsers allowed to call the API (comma-separated origins, e.g. http://localhost:5173, or the static-site frontend's
# https://...onrender.com). Empty = none.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
