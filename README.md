# Agentic AI Stock Market Intelligence: backend

A FastAPI backend that runs stock market AI agents for the Indian market: Nifty 50, Bank Nifty, Nifty 50 stocks, gold
and silver, over horizons of 1, 5 and 30 trading days. Each agent is a **Supervisor**, an LLM (Claude Opus 5.5 by
default), with specialist agents as its skills. Every number comes from code or from the finance models on the
SmartAgentic ML Server, never from the LLM. **Paper trading only:** there is no skill that places an order.

It is built like the SmartAgentic staff agents. The builder turns a requirement into numbered requirements, a design
and schedules. Each agent has a role (its skills), instructions, guardrails, a budget, written rules and a watchlist.
Every number in an answer is traced back to a tool result, the budget is checked before every LLM call, and steps
and spend are recorded.

**Indian markets only, in rupees.** With Upstox (below) the system shows NSE and BSE shares and ETFs, 24 Indian
indices, 14 MCX commodities and the NSE currency futures, nothing abroad: a US share, the S&P 500, COMEX or Brent is
refused with a plain message (`symbols.is_indian`, checked in `resolve` and in `UpstoxMarketData`), search keeps to
NSE/BSE listings, and `/v1/market/universe` lists no global markets. Indices are points, with no ₹. Without Upstox
(Yahoo only) gold, silver, crude and the dollar are prices abroad converted to rupees at each day's rate (gold per
10 g, silver per kg, crude per barrel), not MCX prices.

**Live prices.** Quotes carry the latest trade, with its time (`price_time`) and whether its market is open, kept
`LIVE_CACHE_SECONDS`. With Upstox, every trade is also pushed as it happens: `app/market/feed.py` keeps ONE WebSocket
to Upstox's market data feed (V3, "ltpc" mode, the Analytics Token is enough; protobuf read by a small decoder, no
generated code) for all the dashboards, and `GET /v1/market/stream` passes each trade on as Server-Sent Events. The
dashboard opens one stream per page with every symbol on it, flashes a price green or red as it trades, and falls back
to polling `/quotes` every 15 s whenever the stream is down. The feed reconnects by itself and closes 5 minutes after
the last dashboard leaves; `/health` shows it (`market_stream`). Charts, analysis, predictions and backtests use
finished trading days only, so a half-finished day never enters a model.

**Where prices come from.** With `UPSTOX_ACCESS_TOKEN` set (an Upstox Analytics Token: read-only, valid one year,
free; made at account.upstox.com/developer/apps#analytics), NSE, BSE and MCX come from Upstox
(`app/market/upstox.py`): daily candles (`/v3/historical-candle`), live prices (`/v2/market-quote/quotes`, 500 a
request) and the daily instrument files that map symbols (RELIANCE.NS -> NSE_EQ|ISIN, ^NSEI -> NSE_INDEX|Nifty 50).
Futures (`symbols.FUTURES`) are the nearest monthly contract, rolling after its last trading day, priced as the
exchange quotes it: MCX `GOLD`, `GOLDM`, `SILVER`, `SILVERM`, `CRUDEOIL`, `NATURALGAS`, `COPPER`, `ZINC`, `ALUMINIUM`,
`LEAD`, `NICKEL`, `MENTHAOIL`, `COTTON`, `CARDAMOM` (`.MCX`; gold per 10 g, silver per kg, crude per barrel) and NSE
currency futures `USDINR`, `EURINR`, `GBPINR`, `JPYINR` (`.CDS`; rupees per $1, €1, £1, ¥100; weekly contracts left
out). Their history is that contract's own from its first trade (the untraded placeholder days before it are
dropped), because Upstox gives expired contracts only to Upstox Plus, and not for MCX: a few months, too short for a
full prediction, so gold and silver forecasts use the NSE ETFs GOLDBEES/SILVERBEES. "gold", "silver", "crude",
"dollar", "euro"... mean these Indian prices. Company facts and the name search stay on Yahoo Finance, and NSE/BSE
fall back to Yahoo when Upstox fails (an expired token, the rate limit, an outage); futures have no other source.
`/health` says which is in use.
Without the token everything comes from Yahoo (spark endpoint, 20 symbols a request): NSE seconds old, BSE about 15
minutes late, COMEX about 10, no MCX.

## The agents

| Specialist agent (skill group) | Skills | What computes the numbers |
|---|---|---|
| Market Data Agent | `market.find_symbol`, `market.quote`, `market.history` | Upstox (NSE, BSE, MCX, NSE currency futures: live prices and candles); Yahoo Finance for company facts, and for everything without the token |
| Technical Analysis Agent | `technical.analyze` | RSI, MACD, moving averages, Bollinger, ATR, support / resistance (code) |
| Fundamental Analysis Agent | `fundamental.snapshot` | Yahoo Finance company figures |
| News & Sentiment Agent | `news.sentiment` | Google News RSS headlines scored by **FinBERT**; the LLM scores them when FinBERT is off |
| Economic Analysis Agent | `macro.snapshot` | Nifty 50, Sensex, India VIX, USD/INR, gold, silver, crude (MCX and NSE futures with Upstox) |
| Prediction Agent | `prediction.price_forecast`, `prediction.direction` | **Kronos** + **Chronos-2** (price), **LightGBM** + **XGBoost** (direction), each with its backtest |
| Risk Management Agent | `risk.assess` | Volatility, 95% VaR over the horizon, worst past loss, drawdown, beta vs the Nifty |
| Backtesting Agent | `backtest.strategy`, `backtest.track_record`, `backtest.model_validation` | Paper backtests with costs; how past predictions turned out; the latest model validation (below) |
| Recommendation Agent | `report.market_prediction`, `report.watchlist_scan` | All of the above, combined by fixed rules (`app/analysis/report.py`) |

**The prediction report** gives:
- the current price, the predicted close and two 10–90% ranges (the models' range, and one from the instrument's own
  volatility);
- the expected move and the direction, with its probability;
- news and technical sentiment, support, resistance and the risk level;
- how the price models did in their backtest, a confidence level and a paper signal;
- the reasons, and what would prove the forecast wrong.

**Confidence is earned.** It goes up one point for each of these:
- the price models beat "no change" (the random walk) in their backtest;
- the direction models beat their baseline;
- most of the proven signals agree.

It goes down for high risk and for rising volatility. Probabilities from models that did not beat their baseline are
pulled halfway to 50%. Below the agent's minimum confidence (default `medium`) there is **no signal**.

Every prediction is stored. Once its date has passed, it is checked against the real close (hourly, and on
`POST /v1/predictions/evaluate`). The track record shows the direction hit rate, error, range coverage and Brier score
by confidence level.

## The finance models

They run on the **SmartAgentic ML Server**, under `/v1/finance`. No token is needed while the ML server has no
`ML_FINANCE_TOKEN`; if it sets one, give the backend the same value.
They are never listed in the ML server's `/v1/models`, so the main orchestration does not show them; only this
backend uses them. `GET /v1/models` here lists them with their status and licence.

| Model | Used for | Licence |
|---|---|---|
| Kronos-mini / small / base | Price paths from open, high, low, close and volume | MIT |
| Chronos-2 | Price range from closes | Apache-2.0 |
| LightGBM, XGBoost | Chance of a higher close, trained per request on the instrument's own history | MIT / Apache-2.0 |
| FinBERT | Headline sentiment | **CC BY-NC-SA 4.0: non-commercial.** Switch it off on the ML server (`FINBERT_ENABLED=off`) for commercial use; the LLM then scores headlines. |
| FinGPT | — | Not hosted. It needs a GPU or a server with 16 GB+ of memory. |

**What the Nifty 50 validation showed** (run of 11 December 2026: 50 stocks, 12 cut-offs from October 2023 to
December 2026, horizons 1–30 days; Kronos-small and Kronos-base on 10 stocks at 1 and 5 days):
- **No model reliably beats "the price stays where it is"** at any horizon. Chronos-2 is level with it (MASE 0.996–1.03);
  the simple drift baseline is as good.
- Kronos-mini is 7–49% worse than the random walk, and Kronos-small and Kronos-base are 2–3× worse.
- The models' 10–90% ranges are too narrow: Kronos holds the real close 22–52% of the time (80% is right). Chronos-2
  (73–83%) and the volatility range (78–87%) are about right.
- LightGBM and XGBoost call up/down no better than a coin (balanced accuracy 0.49–0.50 over 38,000 days); trading their
  calls daily loses the costs.
- Kronos-mini's up/down call at 10 days (balanced accuracy 0.59) is the only result that clears its 95% interval, and
  only at that horizon: one of 26 checks, about what chance gives. Re-test it before trusting it.
- Per stock, the number of stocks where a model beats the random walk is about what chance gives at every horizon.

That is why the default is `FORECAST_MODELS=kronos-mini,chronos-2`, the volatility range is shown next to the models'
range, and most reports today end with "No signal". Treat every output as research, not advice.

**Timings** (CPU):
- A full report for one instrument: 5–25 s.
- A 10-instrument watchlist scan: about 50 s.
- Kronos-small adds about 20 s per forecast.

## Model validation

Before a model's output is trusted, it is tested on the past across the Nifty 50. A validation run:
- takes 10 years of daily candles for each instrument (the current Nifty 50 list by default);
- picks 12 cut-off dates spread over the last 3 years (walk-forward: each forecast sees only the candles before its
  cut-off);
- forecasts 1, 3, 5, 10, 15 and 30 trading days ahead with each price model, and runs the direction models;
- compares every model with three baselines: **no change** (the random walk), **drift** (the average past return
  continues) and **momentum** (the last 20 days' trend continues);
- labels each cut-off's market condition from the Nifty: **volatile** (20-day volatility above 1.4 × its 2-year
  median), else **bullish** or **bearish** (60-day return above +5% or below −5%), else **sideways**.

It scores, per model and horizon, overall and by market condition:
- price error: MAE, RMSE and **MASE** (error ÷ the random walk's error; below 1 beats "no change"), with a 95% interval
  from a bootstrap over dates;
- direction: balanced accuracy (with a 95% interval), precision and recall for "up", the Brier score and calibration;
- the 10–90% range: how often the real close fell inside it (80% is right);
- a paper trade (hold for the horizon when the chance of a rise is 55% or more and the expected move beats the
  round-trip cost of 2 × 10 bps, else stay out): average net return, win rate, Sharpe, maximum drawdown, compared with
  always holding.

The report names the best price model and the best direction model for each instrument and horizon, and says plainly
when nothing beats the random walk. The agent's `backtest.model_validation` skill answers questions such as "how
reliable is the 5-day forecast for HDFC Bank?" from the latest finished run.

Run it from the command line (it writes `<id>.json`, `<id>.md` and `<id>.csv` to `--out` and saves the run in the
database):

```bash
.venv/bin/python -m app.validate                       # Nifty 50, kronos-mini + chronos-2, all six horizons
.venv/bin/python -m app.validate --symbols ^NSEI,^NSEBANK,RELIANCE.NS --horizons 1,5 --origins 24
.venv/bin/python -m app.validate --heavy kronos-small,kronos-base --heavy-symbols 10 --heavy-horizons 1,5
```

or through the API (`POST /v1/validation/runs` with the same settings as JSON). One run at a time. On a 4-core CPU, a
full Nifty 50 run takes hours; it is meant to run overnight. Known limits:
- **Survivorship bias:** today's Nifty 50 list is used for the past, so companies that left the index are missing.
- Yahoo daily data only, with no corporate-action checks beyond Yahoo's adjustments.
- 12 cut-offs × 50 instruments is about 600 forecasts per model and horizon: enough to rule out a large edge, not to
  prove a small one. The intervals in the report show this.

## API

Every `/v1` call needs `X-API-Key: <BACKEND_API_KEY>`. Interactive docs are at `/docs`.

| Call | What it does |
|---|---|
| `GET /health` | No key needed. Shows the database, the ML server and its finance models, the LLM and the scheduler. |
| `GET /v1/models` | The finance models on the ML server. |
| `GET /v1/market/universe` | What the dashboard lists: overview tiles, indices, commodities, currencies (`global` is empty: Indian markets only), the Nifty 50, the default watchlist and display names. |
| `GET /v1/market/search?q=` | Up to 8 instruments for a name, alias or symbol. |
| `GET /v1/market/candles?symbol=&days=260` | Daily candles `[date, open, high, low, close, volume]` up to the last finished session (today's unfinished candle is left out). 404 for an unknown symbol. |
| `GET /v1/market/bars?symbol=X&interval=5m` | Bars for the trading chart, oldest first, `[time (epoch s; a daily bar's is midnight IST), open, high, low, close, volume]`. `1m 3m 5m 10m 15m 30m 1h` from Upstox (7 days of 1m up to a year of 1h, asked in pieces of a month or a quarter, plus today's bars so far from its intraday endpoint; cached 10 min / 15 s); `1d` = every finished day plus today's bar so far. `session_open` (IST) is where intraday bars start. The dashboard's chart (TradingView's open-source lightweight-charts, Apache-2.0) moves its newest bar with each trade from `/stream`. |
| `GET /v1/market/stream?symbols=a,b` | Server-Sent Events: each trade of these symbols as it happens (Upstox's WebSocket feed): `data: {"quotes": [{symbol, currency, price, previous_close, change, change_pct, price_time, market_open}]}`, several trades within 0.25 s in one message; event `status` `{live, error}` (poll `/quotes` while `live` is false); event `off` without Upstox. Up to 300 symbols. |
| `GET /v1/market/quotes?symbols=a,b&spark_days=30&live=true` | Up to 60 quotes: the latest price (live, with `price_time` and `market_open`; `live=false` gives the last finished close), the change from the previous close, 52-week high and low, and the last `spark_days` finished closes (`as_of` is the last of them). Prices are in rupees (`currency`, `unit`, `converted_from`). A symbol that fails comes back with `error`; the others still answer. |
| `GET /v1/skills` | The skills, grouped by specialist agent. |
| `POST /v1/agents/design` | The builder. Takes `{requirement, agent_id?, answers?}` and returns R1..Rn (each with what covers it, or `cannot`), a design, schedules, questions (each with options and a recommendation), the parts it left out and why, and `ready`. Nothing is saved. |
| `POST /v1/agents`, `GET/PUT/DELETE /v1/agents/{id}` | Agents. `PUT` takes `{definition}` and/or `{status: "active" \| "paused"}`. |
| `POST /v1/agents/{id}/chat` | One turn: `{message, conversation_id?}` in; the reply, the steps (which specialist, inputs, ok, time), the report, why it stopped and its cost out. |
| `GET /v1/agents/{id}/conversations`, `GET/DELETE /v1/conversations/{id}` | Saved conversations, with each step and report. |
| `GET /v1/agents/{id}/spend` | The budget: spent, left, and per use and model. |
| `GET/POST /v1/agents/{id}/schedules`, `PUT/DELETE /v1/schedules/{id}`, `POST /v1/schedules/{id}/run` | Schedules: 5-field cron in their own timezone. `run` runs one now. |
| `POST /v1/tools/{skill_id}` | One skill directly, without the LLM, e.g. `{"args": {"symbol": "^NSEI", "horizon_days": 5}}` for `report.market_prediction`. |
| `GET /v1/predictions`, `GET /v1/predictions/track-record`, `POST /v1/predictions/evaluate` | Stored predictions and how they turned out. |
| `POST /v1/validation/runs` | Starts a model validation run in the background (202). Takes the same settings as the command line, e.g. `{"symbols": ["^NSEI"], "horizons": [1, 5]}`; `{}` runs the defaults. 409 while another run is going. |
| `GET /v1/validation/runs`, `GET /v1/validation/runs/{id}` | Runs with their progress; one run's full report, or `?format=markdown` for the readable summary. |
| `POST /v1/validation/intraday-runs` | The same test on intraday bars (202), e.g. `{"interval": "15m"}`: 5m (60 days), 15m (120 days) or 1h (a year) of the Nifty 50, Bank Nifty and 8 large stocks, horizons in bars. 409 while another run is going. |
| `GET /v1/intraday/forecast?symbol=&interval=15m&ahead=8` | The next 1–24 bars (real bar times, 10–90% range, chance of a rise) with what the latest intraday validation found at that horizon, and a `signal` that says plainly when nothing is proven. |
| `GET /v1/intraday/verdict?interval=&ahead=&symbol=` | Only that verdict. |
| `GET /v1/options/underlyings`, `GET /v1/options/expiries?underlying=`, `GET /v1/options/chain?underlying=NIFTY&expiry=` | Upstox option chains of Nifty, Bank Nifty, Fin Nifty, Midcap Select, Next 50, Sensex, Bankex or an F&O stock: every strike with OI, change in OI, volume, IV, Greeks, LTP and bid/ask, plus PCR (OI and volume), max pain, support/resistance (most put/call OI), ATM IV, straddle and the move it prices in. Cached 5 s. |
| `GET/POST /v1/alerts/rules`, `PUT/DELETE /v1/alerts/rules/{id}` | Price alerts: a symbol, `price` or `change_pct`, `above` / `below` / `cross`, a level, channels, `once` or every crossing (with a cool-down). Checked on every pushed trade. |
| `GET /v1/alerts/events`, `POST /v1/alerts/events/read`, `DELETE /v1/alerts/events` | The notification list (alerts that went off, scheduled reports, tests) with how each channel went. |
| `GET /v1/alerts/channels`, `POST /v1/alerts/channels/{telegram\|email\|whatsapp}/test` | Which channels are set up (masked), and a test message. |
| `GET /v1/alerts/reports` | Agent schedules; `PUT /v1/schedules/{id}` with `{"notify": ["telegram"]}` sends each scheduled report there too. |
| `GET/POST /v1/portfolios`, `GET/PUT/DELETE /v1/portfolios/{id}` | Paper portfolios: `manual`, or `signals` (follows the agents' BULLISH/BEARISH predictions at or above a confidence, a set % of the portfolio each, sold on the prediction's target date). `GET` gives holdings at live prices, P&L, the Nifty 50 since the start, orders and the signal log. |
| `POST /v1/portfolios/{id}/orders/preview`, `POST /v1/portfolios/{id}/orders`, `DELETE /v1/portfolios/{id}/orders/{order_id}` | Paper orders at the live price with Indian delivery charges (STT, exchange, SEBI, stamp, GST, DP). When the exchange is closed the order waits and fills at the next open; pending orders can be cancelled. |
| `GET /v1/trading/engines` | The 17 engines with their state and facts. |
| `GET /v1/trading/portfolio` | All traders' positions together: shares, largest positions, correlation, risk budget. |
| `GET/PUT /v1/trading/governance`, `POST /v1/trading/governance/kill-all`, `POST /v1/trading/governance/release-all`, `DELETE /v1/trading/governance/breakers/{name}` | Limits, breakers, the global kill switch and releasing it. |
| `POST/DELETE /v1/trading/agents/{id}/live` | Give (`{phrase, max_order_value}`) or take back a trader's permission for real orders. |
| `GET /v1/trading/audit` | Every control action and change. |
| `GET /v1/trading/agents/{id}/orders`, `POST .../trades/{tid}/exit` (`{fraction}`), `POST .../trades/{tid}/modify` (`{stop, target}`), `POST .../orders/{oid}/cancel`, `POST .../orders/{oid}/modify` (`{limit}`), `DELETE .../swing/orders/{symbol}` | Orders and manual actions on positions. |
| `GET /v1/events`, `POST /v1/events`, `PUT/DELETE /v1/events/{id}`, `POST /v1/events/refresh`, `GET /v1/events/restriction` | The events calendar and what blocks new trades. |
| `GET /v1/fundamentals/{symbol}`, `GET /v1/news/sentiment?symbol=` | Fundamental health; news sentiment and shocks. |

On first start, the **Stock Market Intelligence Agent** is created (`app/agent/defaults.py`). It has every skill,
requirements R1–R17 with an honest status for each, a watchlist of 10 instruments and a daily pre-market schedule
(08:45 IST on weekdays). The schedule is **off** until you switch it on, because every run spends LLM budget.

## Alerts, paper portfolio, option chain and intraday research

- **Alerts** are checked on every trade the live feed pushes (and every `ALERT_POLL_SECONDS` without it). Each alert
  shows in the dashboard; it also goes to Telegram, email or WhatsApp (Twilio) once their keys are in `.env` (see
  `.env.example`; nothing is sent until they are). A claim in the database makes sure a crossing is sent once, even with
  two workers.
- **Paper portfolios** fill at the live price. Charges are those of a delivery trade: STT 0.1% both sides, exchange
  0.00297% (NSE) / 0.00375% (BSE), SEBI ₹10 per crore, stamp 0.015% on buys, 18% GST on exchange + SEBI, ₹15.93 DP per
  sell. A `signals` portfolio is the agents' real record in rupees: which signals it took, skipped and why are in its
  log. Indices and MCX can't be bought; the order form suggests the ETF (NIFTYBEES, BANKBEES, GOLDBEES, SILVERBEES).
- **Option chains** come from Upstox. PCR, max pain and OI walls describe positions, not the future; the page says so.
- **Intraday research** runs the same models on 5m/15m/1h bars (the ML server needs daily dates, so bars get stand-in
  weekday dates: the models see the order of the bars, not the time of day). Upstox's 15:30 closing-price bar is left
  out. The first 15m run (14 Dec 2026: 8 stocks, 120 days, 1–8 bars) found **no edge**: no model beat "no change" on
  price (best MASE 1.02–1.04, intervals over 1), no up/down call beat a coin toss reliably (best 0.52–0.53), and the
  ranges were too narrow (Kronos-mini held the close 44–56% of the time, 80% expected). Intraday forecasts are
  therefore labelled "for study, not for trading".

## The autonomous intraday paper trader

`app/trading/` trades paper money by rules, on Indian markets only (Upstox). Agents are created, started and stopped
from the dashboard's **Auto trader** page or `/v1/trading`. By default (`TRADING_ENABLED` not set, or `1`), agents
that were running start again (with their open positions) after a backend restart; with `TRADING_ENABLED=0` they wait
for Start. A position
from an earlier day still open after a restart (the backend was down at the square-off) is closed at the latest
price and marked "closed late".

- **What it trades.** A two-stage scan prices the whole Nifty 500 every minute (one batched Upstox quote call),
  filters out what cannot be traded well (price, turnover, spread, circuit limits), scores the rest and gives a
  shortlist to the strategies. Nifty and Bank Nifty are signalled on their front futures and traded as an ATM option
  buy (CE for long, PE for short), or as futures.
- **Strategies are data, not code.** Rules over 104 indicators (trend, EMA ribbon and slope, volume, anchored VWAP,
  volume profile, momentum, divergence, volatility incl. historical volatility, levels, Fibonacci, market structure
  with BOS/CHoCH, fair value gaps, order blocks, liquidity sweeps, double tops/bottoms, triangles, flags, head and shoulders, candlestick patterns), plus
  live-only facts (models, news, breadth, relative strength, order-book imbalance). A rule can read a longer chart
  than the strategy's own (`"tf": "15m"` / `"1d"`), always from its last finished bar. Users write strategies in the
  visual builder, as JSON, or in words (Claude drafts the rules; the code checks them). Every change is kept as a
  version (`trading_strategy_versions`) that can be compared and restored. CVD and order-flow footprints are not
  offered: Upstox does not give each trade's aggressor side (`/v1/trading/indicators` lists what is unavailable and why).
- **The fast path has no LLM in it.** A signal goes through direction, price freshness, stop/target, strategy status,
  regime, models, learning and risk checks, then a simulated fill with slippage and Indian intraday charges. Models
  (LightGBM/XGBoost on the ML server) are computed in the background; a decision reads the latest valid answer and,
  when there is none, a strategy that needs it rejects instead of waiting. Decisions take a few milliseconds
  (median 0.6–23 ms in replays) and each records its latency.
- **Risk rules** (all in the agent's settings): risk per trade, daily loss limit, drawdown, open positions, sector and
  position caps, least reward-to-risk, charges vs reward, spread, stale prices, no averaging, no revenge trade, losses
  in a row, trading hours (no new trade after 15:10, square-off by 15:20), holding limits (stocks 120 min, index
  30 min), and a kill switch. Nothing can make a trade bigger than these allow.
- **Claude only advises:** a morning outlook (a cautious one halves sizes), an evening review and, optionally, a note
  on each trade, under a daily call cap. It never places or blocks a trade.
- **Learning.** Every closed trade is reviewed (what was right, what went wrong, lessons) and its decision judged apart
  from its result. Signals that were not taken are followed to their outcome too ("shadow" trades), so the record is
  not only the trades it liked. Samples are weighted live 1, replay 0.7, shadow 0.5, backtest 0.3. A condition blocks
  trades only when it is reliably worse than the trades without it, over at least 3 trading days and in at most 60%
  of trades: a day where everything lost is the base rate, not a lesson. The trade-outcome model ("target before
  stop") is retrained in the background on the ML server (`/v1/finance/outcome`) and used only when it beats a plain
  guess on trades it has not seen; weights never change after one trade. Stop/target changes are proposed from
  hindsight and applied only when a backtest says they help.
- **Replays** trade a past day minute by minute with the agent's settings, seeing only what it would have seen then;
  their trades are kept apart (`mode = replay:<id>`).

First results (replays of 10 and 11 Dec 2026, 50 Nifty stocks + index futures, the built-in strategies): 6 and 9
trades, −₹2,627 and −₹2,864 after charges; both days stopped early on losses in a row. No built-in strategy has a
proven edge yet: backtest them before trusting any, and expect most to fail.

## The 17 engines

`GET /v1/trading/engines` reports each engine's state (ok / warn / off) with the facts behind it; the dashboard's
**Control room** page shows the same, with the portfolio, the safety controls and the audit log.

| # | Engine | Where it is | What it does |
|---|---|---|---|
| 1 | Market data | `app/market/`, `trading/scanner.py` | Upstox quotes, the WebSocket tick feed (SSE), bars 1m–1h, daily, weekly (`1w`, Monday) and monthly (`1mo`); option chains |
| 2 | Technical analysis | `trading/indicators.py` | 100+ indicators, incl. chart patterns: triangles (type 1 ascending, 2 descending, 3 symmetric), flags (1 bull, −1 bear), head and shoulders (1 top, −1 inverse), double tops/bottoms, candles |
| 3 | Fundamental analysis | `app/analysis/fundamentals.py`, `GET /v1/fundamentals/{symbol}` | 0–100 health score (profitability, growth, balance sheet, valuation, cash) from Yahoo's reported figures; readable by rules as `fundamental_score` |
| 4 | News, sentiment and events | `app/market/sentiment.py`, `app/market/events.py`, `/v1/news/sentiment`, `/v1/events` | FinBERT-scored headlines, news shocks; a calendar (results, ex-dates, expiries, RBI policy, CPI, GDP, Budget, your own) whose windows stop new trades |
| 5 | Market regime | `trading/regime.py`, ML `/v1/finance/regime` | Trend/volatility tags (strong, momentum, quiet, turbulent, anomaly, event) and a hidden Markov model; rules can require or avoid tags |
| 6 | AI prediction | ML server, skill `prediction.ai_signal` | Direction probability, expected return and volatility (GARCH), regime and anomaly in one call, with the validation status of each model |
| 7 | Strategy | `trading/strategy.py`, `trading/formula.py` | Strategies as data (visual builder, JSON or words), intraday or swing (`1d`), formula operands (`(close - ema(20)) / atr(14)`), limit entries, booking part early |
| 8 | Opportunity scanner | `trading/scanner.py` | The Nifty 500 priced every minute, filtered and ranked into a shortlist |
| 9 | AI decision | `trading/engine.py` | Each signal gets a scorecard (strategy, models, regime, learning, risk) and is taken, skipped or sent as a limit order; no LLM in this path |
| 10 | Risk | `trading/risk.py` | Per-trade risk, daily loss, drawdown, sector/position caps, total exposure, correlation (a new trade too correlated with open ones is refused), events |
| 11 | Trade execution | `trading/broker.py`, `trading/execution.py` | Paper broker (default; fills against the order book) or Upstox orders (see "Real orders" below) |
| 12 | Position monitoring | `trading/engine.py`, `trading/swing.py` | Stops, targets, trailing, time exits, square-off; manual exit (all or half), move stop/target, cancel or move a limit order |
| 13 | Self-learning | `trading/learning.py`, `trading/meta.py`, `trading/allocation.py` | Trade reviews, shadow trades, the outcome model (champion/challenger, rolled back if it does worse live) and a Thompson-sampling bandit that sizes strategies by regime |
| 14 | Backtesting | `trading/backtest.py`, `trading/lab.py` | Costs, slippage, Sharpe, Sortino, expectancy, walk-forward folds, stress tests (costs doubled, more slippage, best trades removed, Monte Carlo drawdown) and a look-ahead check |
| 15 | Paper trading | `trading/engine.py`, `trading/swing.py`, replays | Intraday trader plus a swing desk (holds days, delivery charges, enters at the next open) |
| 16 | Portfolio management | `trading/portfolio.py`, `GET /v1/trading/portfolio` | All traders together: shares by sector, instrument, direction and holding; largest positions; a 60-day correlation matrix; risk budget used |
| 17 | Safety and governance | `trading/governance.py`, `/v1/trading/governance` | Global kill switch, limits across all traders, circuit breakers (fast Nifty move, stale data, failing orders, runaway entries, caution sizing), live permission, audit trail |

**Swing trading** (`app/trading/swing.py`, paper only). A swing strategy has timeframe `1d`, holding `swing` and
`max_hold_days`. Ten minutes after the close it checks the top stocks by turnover on finished daily bars, manages open
swing positions (trailing stop, exit rule, time) and queues orders for the next open; they fill two minutes after the
open, unless the price gapped past the stop or the target. Stops and targets are watched every minute during the
session. Charges are those of a delivery trade. Its budget is a share of the trader's capital (`swing.capital_pct`).

**Backtests are stricter.** "Validated" now needs, besides enough trades and a positive average after charges, a
positive average with charges doubled. Walk-forward splits the trades into 4 folds by date and says whether most were
positive; the look-ahead check recomputes signals on cut-off data and reports any that change.

**Real orders.** Off by default. All five must hold: `LIVE_TRADING_ENABLED=1` in `.env`, `UPSTOX_TRADING_TOKEN` (the
OAuth access token; the Analytics token cannot place orders), the trader's broker set to Upstox, a permission given
on the Control room's Safety tab with the typed phrase `I ACCEPT REAL MONEY RISK`, and no kill switch or breaker on.
Upstox also needs orders to come from the account's registered static IP. The Upstox broker was written from Upstox's
documentation and has **not** been run against a real account; start with the smallest quantity.

## Run it

**Docker** (with its own MongoDB):

```bash
cp .env.example .env    # BACKEND_API_KEY, MONGO_PASSWORD, POSTGRES_PASSWORD, ML_SERVER_URL, ANTHROPIC_API_KEY
docker compose up -d --build
curl http://127.0.0.1:9400/health
```

`docker compose logs -f market-agent` follows the log; `docker compose down` stops it and keeps the databases (their
volumes); `docker compose down -v` deletes the databases too. The API listens on `127.0.0.1:9400` only. An ML server on
the same machine is `ML_SERVER_URL=http://host.docker.internal:<port>`, and it must listen on Docker's bridge address
(`--host 172.17.0.1`), not on `127.0.0.1`. In Docker, Claude needs `ANTHROPIC_API_KEY`: `ant auth login` signs in
this machine only and is not copied into containers.

**On a server** (HTTPS in front, e.g. Oracle Cloud's free tier in Mumbai): `docker-compose.server.yml` adds Caddy
for a free, self-renewing certificate; `deploy/ORACLE.md` walks through it step by step, moving the data included.

**On Render's free plan** a service sleeps after 15 minutes without requests, and the traders, schedules and alerts
stop with it. The backend therefore calls its own public `/ping` every 10 minutes (`KEEP_AWAKE_MINUTES`), through the
address Render gives it (`RENDER_EXTERNAL_URL`), so the call counts as a visit; `/health` shows it under `keep_awake`.
It cannot wake a service that is already asleep (after a Render restart the first request does). Render's 750 free
hours a month cover one service running all month (744 hours), not two.

**The database.** With `MONGODB_URL` set, every table is a MongoDB collection (`app/mongo.py` runs the same queries
there) and `DATABASE_URL` is not used; `/health` shows `"database_kind": "mongodb"`. In Docker that is the compose's
own MongoDB container (volume `market-agent-mongo`, password `MONGO_PASSWORD`, on `127.0.0.1:27019` of the machine
only), unless `.env` sets another `MONGODB_URL`. Without Docker and without `MONGODB_URL`: SQLite in `./data`.

**From PostgreSQL to MongoDB, once.** The data from before MongoDB stays in the PostgreSQL container. Copy it before
the backend first starts on the empty MongoDB (a backend that finds no agent creates the default one). The copy reads
PostgreSQL, never changes it, and stops if MongoDB already holds data (`--merge` adds to it, same id = replaced;
`--check` only counts):

```bash
docker compose build market-agent
docker compose stop market-agent
docker compose up -d --wait market-agent-mongo
docker compose run --rm --no-deps market-agent python -m app.copy_to_mongo
docker compose up -d market-agent
```

Without Docker: `COPY_FROM=<the SQL database URL> MONGODB_URL=<...> .venv/bin/python -m app.copy_to_mongo`.

**MongoDB Atlas** (or any MongoDB on the internet) is the way for a host that runs no containers of yours, such as
Render: the compose's MongoDB lives on its own machine only. In Atlas: a cluster (the free M0 holds 512 MB; this
backend's data is a few MB), a database user, and under Network Access the addresses that connect (Render has no
fixed address: `0.0.0.0/0`, the password then protects it). Put the string from Connect -> Drivers in `MONGODB_URL`,
copy the data in as above, then give Render the same `MONGODB_URL`.

Only one backend per database may run the background work (schedules, alerts, paper orders, the traders): any
other backend on the same database gets `SCHEDULER_ENABLED=off`. Schedules are claimed safely by several backends,
but the traders and the paper portfolios' locks are per process. Times are kept to the millisecond (MongoDB's
precision).

**Without Docker** (SQLite in `./data`):

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cp .env.example .env    # fill it in
.venv/bin/uvicorn app.main:app --port 9400 --env-file .env
```

**The ML server side.** Give it 8 GB of memory
(`ML_MEMORY=8g`). Rebuild it: the image then downloads Kronos and FinBERT. The ML server's README covers the details.

**The LLM.** The default is Claude Opus 5.5 with an `ANTHROPIC_API_KEY` from the Claude Console; on your own machine,
`ant auth login` works instead of a key. Alternatives: `LLM_PROVIDER=openai` with `OPENAI_API_KEY`, or
`LLM_PROVIDER=ollama` for a local model at $0. Without credentials, everything except chat and the builder still
works, and those two say what is missing.

**The dashboard.** `../Frontend` is the web UI for all of this (markets, instrument pages with predictions, the
watchlist scan, the assistant, the track record, model validation, agents). Its README says how to run it.

## Tests

```bash
.venv/bin/python -m pytest -q
```

The tests use fakes for Yahoo, the news, the ML server and the LLM, so they make no network calls. They run on
SQLite; to run them on PostgreSQL, point `TEST_DATABASE_URL` at an empty test database (its tables are dropped):

```bash
TEST_DATABASE_URL=postgresql+asyncpg://user:password@127.0.0.1:5432/market_agent_test .venv/bin/python -m pytest -q
```

On MongoDB, `TEST_MONGODB_URL` points at a server (each run uses, then drops, a database of its own; the raw-SQL test
is skipped, and the copy from SQL runs only here):

```bash
docker run -d --name market-agent-mongo-test -p 127.0.0.1:27018:27017 mongo:8
TEST_MONGODB_URL=mongodb://127.0.0.1:27018 .venv/bin/python -m pytest -q
```

They cover:
- the analysis and the report rules;
- the number tracer;
- the agent loop: budget, step limit, unknown skills, failures and the disclaimer;
- the builder's checks;
- the API, schedules (including missed runs) and the track record;
- model validation: no look-ahead, the baselines, the scores and the run API;
- the paper trader on synthetic sessions: scan, signal, risk, fill, exit, review and learning; one trade per signal,
  stale prices, the kill switch, restart recovery, the LLM unavailable, models in the background, multi-timeframe
  rules without look-ahead, strategy versions, and learning that avoids only what is reliably worse;
- the engines: formulas, correlation and exposure limits, the paper and Upstox brokers (with a fake Upstox), governance,
  allocation, delivery charges, swing backtests and the swing desk, limit entries and booking part early, the look-ahead
  check, walk-forward, weekly and monthly bars, chart patterns, events, fundamentals and sentiment.

## Not built yet

These are marked `cannot` or `partial` in the default agent's requirements:
- An intraday edge: intraday forecasts and their validation exist, but no model has passed it yet.
- Continuous futures history across contracts (Upstox gives only the current contract's history), so no full
  prediction for MCX or currency futures.
- Exchange data shown to clients or the public needs an exchange licence (an authorised vendor such as TrueData):
  a broker's API data is for the account holder's own use.
- Portfolio analysis of a real (broker) portfolio; the paper portfolios are virtual.
- FinGPT.
- Cumulative volume delta and order-flow footprints (need tick data with the aggressor side).
- Fine-tuning Kronos or Chronos on trades (needs a GPU); the trader tracks how often each model was right instead.
- Real orders tested on a real account (the Upstox broker exists but has not placed one); swing trading is paper only.
- Inflation and RBI figures themselves: the calendar has their dates (to stop trades around them), not the numbers.
  The Budget 2027 date is not in it yet (add it on the Events page once announced).
- Reading financial reports: fundamentals come from Yahoo's reported figures, not the filings.
- Global markets (left out by choice: Indian markets only).

Yahoo Finance and Google News suit a proof of concept, but their terms limit commercial use. A licensed provider plugs
in by implementing the four methods of `MarketData` in `app/market/data.py`.
