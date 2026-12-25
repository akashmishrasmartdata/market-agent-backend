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

**The live trader on the feed.** The live traders use the same connection. Each trader tells the feed its own
instruments after every step (`Trader.sync_feed`): its open positions and resting limit orders ("hot"), and in the
session also the last scan's shortlist and the index futures. These are subscribed in "full" mode (the last trade, the
5-level order book, the day's open/high/low, volume, average price, open interest; up to 1500 instruments), and
switched back to "ltpc" or unsubscribed when no trader wants them. The trader reads their quotes from the feed
(`LiveView.quotes`; over REST when a quote is older than 10 s, for everything else, and whenever the feed is down). A
trade on a hot instrument wakes the trader at once (at most twice a second, `MIN_STEP_SECONDS`) instead of every
`monitor_seconds`, and the highest and lowest trade since its last look reach the stop, target, scale-out and resting
limit checks: a stop or target touched between two looks fills at its level when the price is back on the entry's side,
as a resting order would. The scan still asks REST for all ~500 members once a minute. The trader's screen shows "Live
prices" or "Prices every N s"; `GET /v1/trading/agents/{id}` gives `live.price_feed`.

**Fast scans and bars (16 Dec).** A full-mode message also carries the last finished minute ("I1"), about a second
after the minute ends; Upstox's intraday candles have it only 20-25 s later (measured: 19.6 s on RELIANCE, 25.1 s on
the NIFTY future). The feed keeps each trader instrument's minutes from its first message on (`UpstoxFeed.trade_minutes`;
cleared on a reconnect), and `LiveView.bars` puts them after REST's bars. REST is asked again only when the feed does
not cover the gap after REST's newest minute, or every 10 minutes, and each time the feed's minutes are checked against
it (`minutes_checked`, `minutes_differed`, `feed_missed`). A bar counts as finished once its last minute is in the
data, or at the latest 45 s after its end (`LIVE_LAG`; before, a fixed 20 s could take a bar without its last minute).
A live scan starts right after a minute ends: with the feed once every instrument it reads has sent that minute (0.5 s
at the earliest, 5 s at the latest), without it 30 s after (`scan_seconds` rounds up to whole minutes live), and the
trader's loop wakes for it (`Trader.next_wake`). The direction models train once a day per instrument and bar size and
are kept on the ML server (`keep: true`); every later bar is scored with them (`POST /v1/finance/direction/score`,
milliseconds instead of about 2 s), and a signal whose strategy reads the models waits up to 3 s for its own bar's
answer (`MODEL_WAIT`). An ML server without the score route keeps nothing, and every bar trains as before. Time-of-day
volume and the previous day's levels are computed with numpy, and each instrument's bars become one array per fetch:
the rules of a scan on a new bar take about 0.7 s instead of 1.6 s. Past the `shortlist` (15), members scoring 70 or
more join up to `shortlist_max` (25). `live.speed` gives each scan's parts, bar end to decision (median and p95),
the models scored or trained and where the bars came from; the Auto trader's Scan tab shows them.

**Replays and backtests read the past as live read it (16 Dec, Phase 4).** A backtest takes the market from the
Nifty 50's 5-minute bars whatever the strategy's own bar size, at each moment from the last bar finished by then
(`backtest.Tape`; before, the strategy's own bars matched by exact timestamp), India VIX up 8% or more on its previous
close makes it volatile, and day changes start from the official previous close (daily candles): the 15:29 one-minute
close is off it by 17.5 bps at the median, up to 42.6 bps (measured on 32 stocks). Sharpe and Sortino count every
session of the test, a day without a trade as 0; every exit order pays its own brokerage (backtest and live paper); a
bar that moves the target on is checked against the new stop and target; a look-ahead found means not validated, and
the check covers index futures too. Only a backtest at least as big as the standard one (the default days and ten
stocks) replaces a strategy's saved verdict; a smaller one is shown with `saved: false` and why. Backtests of 1m, 3m,
10m and 30m strategies no longer fail (`intraday.bar_minutes`). A replay takes that morning's daily candles (volume,
turnover, ATR, the official previous close) and India VIX, as live does; each replayed minute lets the live traders go
first (at most 3 s), and a day replayed again replaces that agent's earlier replay samples of the day (trades and
shadows) so it teaches the learner once. `GET /v1/trading/live-vs-backtest` compares each strategy's paper and replayed
trades of its current rules with its backtest (worse / in line / better, 10 trades needed), and
`GET /v1/trading/agents/{id}/replays/{run}/vs-live` matches a replayed day with the live trades of that day, trade by
trade. Still not known for the past: market breadth, expired futures and options (Upstox Plus), and the index members
of that time (today's Nifty 500 list is used).

**Indicators checked against reference calculations (16 Dec, Phase 5).** Each of the 104 indicators is compared with
TA-Lib where it has the indicator, TradingView's formulas (Supertrend, Ichimoku, DMI, VWAP and its bands, Squeeze, MFI,
...) and, for the rest, its own description written again bar by bar (`tests/indicator_refs.py`, sharing no code with
`app/trading/indicators.py`). Where TradingView and TA-Lib differ, TradingView's convention is kept (CMO from Chande's
sums, ATR's and DMI's first bars, MACD's fast average); after their warm-up the two agree to 1e-13. Fixed on the way:
EMA and Wilder averages start from the simple average of their first N values (RSI's first values were up to 38
points off TA-Lib's); the parabolic SAR turns from beyond the turning bar's extreme; Supertrend's bands and first
direction, Ichimoku's 25-bar shift, the squeeze's momentum (a regression line) and the DMI's true range as
TradingView's; UO, CMO, MFI and KAMA start on TA-Lib's bar; MFI and CMO no longer read float rounding as a move;
standard deviation and historical volatility are the population's; VWAP bands keep their digits at high prices; RVOL,
time-of-day RVOL and the volume z-score are unknown, not infinite, when the past traded nothing; three white soldiers
and three black crows check every bar's wick. Each indicator says how many bars it needs to settle (`warmup`, 3x its
length for averages, 10x for Wilder's smoothing; RSI 14 read after 42 bars was up to 6.6 points off, ADX 32), a
strategy fetches that many (`bars_needed`), and a backtest fetches `warm_up_days` more before its own days and trades
only from its first day. The research analysis (`app/analysis/indicators.py`, the chat and the Technical tab) gives
the trading engine's RSI, MACD, ATR and Bollinger values; MACD is left out under 34 days of history. Run on 13 real
NSE instruments (3 months of 5-minute and a week of 1-minute Upstox bars): no difference left, and the longer charts
built from 1-minute bars equal Upstox's own 5-, 15-, 30- and 60-minute candles (9,594 candles). Found and left for the
strategies' validation: the candlestick patterns follow their descriptions but are much looser than TA-Lib's (of
hammers, shooting stars, piercing lines, stars, soldiers and crows, TA-Lib also sees 3-20%); and Upstox's past
1-minute bars from about August to 4 December 2026 hold no trading from 15:15 to 15:29 but one print at the close.

**The built-in strategies checked (16 Dec, Phase 6).** Every built-in's rules are its description: each condition,
computed again from the reference calculations (`tests/indicator_refs.py`), equals the strategy's own bar by bar, the
signal is those conditions inside its session window, a both-ways strategy sells short on the mirror of what it buys
on, and each backtests without look-ahead with its stop and target on the right sides (73 tests in
`tests/test_builtin_strategies.py`; on real Upstox bars as well: 996 checks, no difference). Five descriptions left out
conditions their rules have (ADX over 18 on the breakouts, the tweezer candles, the pullback's RSI band, the squeeze's
EMA side); they are complete now, and at start-up a stored built-in whose rules are still the code's takes the new
description. Run through the app's own backtest on real bars (50 Nifty 50 stocks, a year of 5-minute bars; Nifty and
Bank Nifty futures, 100 days of 1-minute bars; six years of daily bars), with as many random entries alongside: none
is validated (20 losing, 2 unproven, 1 with too few trades). Before charges and slippage every one makes about 0R a
trade (-0.08R to +0.10R), most within 0.06R of random entries; the charges (about 0.25R a trade on 5-minute bars, 0.14R
on 15-minute, 0.5R on index futures) and 3 bps of slippage a side make them lose.
Fixed on the way: the swing backtest warms up too (its EMA 200 started on the test's first day; live reads five years
of daily bars); F&O STT is the rate since 1 April 2026 (futures 0.05%, options 0.15% of the premium; a Nifty futures
round trip was charged ₹442, not ₹893); the backtest refuses a trade whose charges take over `max_cost_share` of the
reward, as the live risk check does (an index scalp's 1-minute stop of 6 points had 1R of charges a trade); "validated"
also needs three of the four walk-forward periods and the average without the best 5% of trades to make money; and
lengths counted in sessions (RVOL at this time of day over 10 days, the previous day's pivots) are part of the warm-up
and of the bars a live frame keeps (a 5-minute frame held 8 of the 10 sessions).

**A retraining pipeline for each model (16 Dec, Phase 7).** The learner only decides how much each model's call counts
(model selection); the models themselves are now retrained and checked by their own pipelines
(`app/trading/pipelines.py`). Each runs after the close (from 16:00 IST, never in the session) at its own interval,
trains or refits its model on fresh data, scores the new fit on data it never saw next to the model in use (the
champion) and a plain baseline, and only then lets the trader use it; a champion that stops passing is retired and the
trader goes back to what it did before. Every run is kept with its data, scores and decision (Learning page, "Model
pipelines"; `GET /v1/trading/pipelines`).
- Direction (LightGBM + XGBoost, daily): one pooled model per bar size (5m, 15m) from the default instruments' last
  ~120 sessions, with the minute of the session and the weekday as features and labels inside the session; tested
  session by session on the latest 10 against the base rate, the per-instrument models the trader trains each morning
  and the champion. On 50 Nifty 50 stocks over 30 sessions (100,450 calls) the per-instrument models were right 50.3%
  of the time (always calling the commoner way: 50.6%) with a Brier score of 0.28 against the base rate's 0.25
  (overconfident), the pooled one 52.2% (base 51.5%) but with probabilities no better than the base rate (Brier 0.2499
  vs 0.2498), so it is not promoted.
- Kronos-mini (weekly): fine-tuned on 5-minute bars with their clock times (the predictor only), judged on held-out
  windows by the cross-entropy of the bars' tokens and by sampled forecasts, next to the pre-trained weights. The trader
  now sends Kronos each bar's clock time; before, intraday bars went under stand-in daily dates (minute and hour 0, the
  next bars days ahead). On 20 Nifty 50 stocks (1,200 windows, 6 bars ahead) the clock times made no difference
  (direction right 50.6% vs 50.4%, both a coin); fine-tuned on 60 sessions it lowered the held-out cross-entropy by
  1.1% and called 58.1% of 160 held-out forecasts' direction right against the pre-trained weights' 50.6% (about 1.9
  standard errors: a hint, not proof), so it would be promoted.
- HMM, GARCH, Isolation Forest (daily): refitted on the Nifty futures' last ~62 sessions of 5-minute bars with the
  latest 5 held out (HMM must beat one Gaussian there, GARCH must beat EWMA, the forest must flag within 3x of its set
  share), and better than the champion on the same bars; the trader's market check then scores the kept model every 5
  minutes instead of fitting one on each call. Over 12 evenings of real bars the HMM always passed, the forest always
  passed, and GARCH beat EWMA until 10 December and was then retired.
- FinBERT (weekly): never retrained (non-commercial licence); evaluated on headlines labelled by people (Learning page,
  `POST /v1/trading/pipelines/finbert/labels`) and by the market (the stock's move over the next session net of the
  Nifty's, beyond ±1%).
- Trade-outcome model: the challenger learns from all but the newest 20% of trades and must beat the base rate on them;
  the champion is scored on the trades saved after it was trained.
- Strategy allocation (bandit): checked walk-forward, day by day, against flat sizes.

The trader uses champions in live trading only (never in replays), each can be switched off, and when the ML server no
longer has one (a restart without `FINANCE_MODEL_DIR`, or before its update is deployed) it falls back for the day.
The trader's model calls are scored at their own horizon after each close (live drift): a pooled champion whose live
hit rate falls two standard errors below its tested accuracy is retrained the next evening and retired if nothing
passes.

**Extended live paper trading (16 Dec, Phase 8).** The first live paper run (15 and 16 Dec, on the laptop) showed what
tests cannot: on 15 Dec Upstox could not be reached from 09:32 to 15:29 with four positions open, nothing said so
outside the activity log, and at 15:20 they were squared off at the last prices seen (09:31's). The day's report said
-₹102 for them; walked through Upstox's 1-minute bars like a backtest, all four hit their stops between 09:33 and 10:07,
-₹1,985, and the learning learnt from the made-up results. Now:
- No price nobody saw is booked (`app/trading/gaps.py`). When a position's price comes back after 90 s or more, the
  1-minute bars of the gap are walked as the backtest walks them (the stop first when one minute reaches both, a minute
  that opens past a level fills at its open, the planned holding time, the square-off), and an exit found there is
  booked at that level and minute. An exit with no price (the square-off, the kill switch, a restart's position from an
  earlier day) is read from the bars too; when they cannot be read either, the trade is "price pending": booked at the
  last price seen for now, kept out of the learning, and priced again from the bars (the day's report with it) when
  Upstox answers.
- A paper run per trader with its length and pass marks set before the results (`app/trading/paperrun.py`;
  `POST /v1/trading/agents/{id}/run`: sessions, minimum trades, minimum share of minutes with prices). Its settings,
  strategy versions and models are noted at the start and any later change is listed with its day.
- The health of every session, minute by minute (watched with prices, no quotes, the trader stuck, not watched), and
  alerts for a data gap, a stuck trader, a refused token and a backend restart in the session, and their end: to the
  dashboard's alerts and the channels in `TRADING_ALERT_CHANNELS` (empty: every channel set up). `/health` ->
  `paper_run_watch`; `GET /v1/trading/agents/{id}/health`.
- Each session replayed outside the busy hours of a later day and matched trade by trade with live, so it shows how far
  replays (and backtests) can be trusted for this trader.
- The scorecard (`GET /v1/trading/agents/{id}/run`; AutoTrader -> "Paper run"): each session, the results after
  charges in R with their 90% range, the clean trades apart from those held through a data gap or still waiting for a
  price, drawdown, per strategy and market regime, how many trades it takes to show a 0.1R edge (about 270 when a
  trade's spread is 1R), and the verdict against the run's own pass marks.
The data is in MongoDB Atlas, so a long run keeps it across restarts and deploys.

**AI-enhanced against traditional (16 Dec, Phase 9).** `app/trading/versus.py` (`POST /v1/trading/versus`, outside the
busy hours; Learning -> "AI-enhanced against traditional") backtests every intraday strategy on the same bars as plain
rules (their own stop, target and time) and with the trade plan, then walks the learner and bandit, and the trade-outcome
model (re-trained every 10 sessions), over the plan's trades day by day, each using only the days before. The direction
models' arm takes a function with their answer per signal bar (an experiment: the live models are trained every
morning). Each layer is judged against the arm before it by the change in a day's result after charges (90% range,
days resampled); one that only skips or shrinks trades also against random skips of as many trades each day, and one
that changes the trades (the plan, the models) by whether its trades average better: a gain from trading less is
"fewer_trades", not "helps". The live record (`GET /v1/trading/versus` -> `live`) follows every signal each check
refused to its outcome against the trades taken. On a year of Upstox bars (20 strategies, 50 Nifty stocks, 234
sessions, after charges): every arm loses. Traditional -0.42R a trade (-₹1.13 crore on ₹10 lakh a strategy), the plan
-0.45R (fewer trades, not better ones), the learner and bandit -0.28R (it helps: the trades it skipped averaged -0.57R,
those it kept -0.29R, better than every random skip of as many), the trade-outcome model useful in 4 of 23 trainings
and no better than random skips; the direction models (30 sessions) -0.48R against the plan's -0.46R. The comparison
also found the trade-outcome check failing on every record over 2,500 trades (its holdout went over the 500 trades the
ML server scores at once): fixed.

**Main AutoTrader safety (24–25 Dec 2026, review Phase 3 / 3.1; no strategy rule, stop, target, sizing or limit
changed).** Times of day are strict HH:MM (a bad value is refused, never read as midnight). Each open position is
monitored on its own (one slow or failing position never holds the others' exits). A close writes the closed trade
first, with one conditional update (`status = 'open'`, a close id on the record), and books it once: of two processes
closing the same position exactly one counts it (realized, losses in a row, learning, the exit order and event); the
other only takes it off its book. A crash after the write is counted once by the next process (realized is rebuilt from
the closed records). New entries fail closed when the portfolio check, the spread or a fresh quote is not known.
`MODEL_AUTO_PROMOTE` (off by default) keeps a new model waiting for the owner's approval. Remaining: a real (Upstox)
exit is sent before the record is claimed, so two processes exiting the same real position at the same moment could
both send one (real trading is disabled).

**Continuous optimisation from measured performance (16 Dec, Phase 10).** `app/trading/optimize.py` (Learning ->
"Optimizer"; `GET /v1/trading/optimizer`, `PUT /v1/trading/optimizer/settings`, `POST /v1/trading/optimizer/{sid}/run`,
`.../apply`, `.../undo`) works through the strategies the running traders use, one each evening after 16:00 IST (or at
the weekend) when no model pipeline or comparison is running, each at most every 7 days. It backtests the rules in use
and a small fixed menu of changes the strategy language carries (no new entries after 14:00 or 13:00, none before 09:30,
only on VWAP's, the 50 EMA's or Supertrend's side, the stop 0.75x or 1.5x, the target at 1.5R or 3R, half the holding
time) on the same bars (120 days by default). The older two thirds of the sessions choose the change with the best
day-by-day gain after charges whose trades also average better (both 90% ranges clear of zero, at least 20 trades); the
newest third, which chose nothing, checks that one change by the same test. A change that passes becomes the strategy's
next version (its standard backtest saved) only when the server allows it (`OPTIMIZER_AUTO_APPLY=1`; off by default since
25 Dec 2026, also with SINGLE_STRATEGY off), auto-apply is on in the optimizer's settings, the server is paper-only and no
paper run of a trader using the strategy is going on; otherwise it is proposed and applied by hand (Optimizer page, or
`POST /v1/trading/optimizer/{sid}/apply`). A server-side off never overwrites the owner's saved setting. One change a run, so
changes add up one tested step at a time. Each applied change is followed on its live and replayed trades and the rules
before come back as the next version when, after 30 trades, it does reliably worse than they did. On a year of Upstox bars (20 intraday strategies, 50 Nifty stocks, 248 sessions; chosen on the older 165, checked on the newest 83): 10 changes passed, 4 had better days but not clearly better trades on the newest sessions, and 6 strategies had nothing better. "No new entries after 13:00" was chosen 9 times (Phase 9's learner skipped those hours most). With the passed changes the 20 strategies lost ₹28.7 lakh instead of ₹37.6 lakh on the checking sessions, but none of them makes money: the optimizer makes the losses smaller, it does not create an edge.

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

Upstox's rate limit (`app/market/upstox.py`). The server stays under Upstox's limits with:
- a budget of 450 requests a minute and 1,800 per 30 minutes, the last part kept for price quotes;
- at most 20 requests in any one second (a burst waits its turn);
- a priority reserve: the last 200 (30 min) and 15 (minute) of what the quotes leave are kept for index bars
  (NSE_INDEX / BSE_INDEX) and for requests inside `upstox.priority()`. Those are the NIFTY options trial's futures bars,
  its legs' bars, its calendar and its option chains (`app/trading/opt_trial.py` `UpstoxFeed`). A reload of every
  stock's bars can never starve them.

A refusal (429) holds back only the kind Upstox refused: bars, option chains or other requests. The prices keep flowing
while the bars wait. A refused quote holds back every kind. While a kind waits, one request of it goes out as a probe
(quotes every 5 s, other kinds every 10 s), and only its own answer ends its wait. The wait is 60 s, or Upstox's
Retry-After when longer (at most 15 minutes).

A restart does not start the budget from zero. Each process saves its last 30 minutes of requests (by kind and second)
and any wait Upstox imposed to the store, every 20 s and at shutdown, under `upstox:requests:<process>`. The next
process counts them at start (`app/main.py` `UpstoxLog`). Its reload of every bar therefore stays inside the limits,
instead of running over Upstox's 30-minute limit, which locked the bars out for about 20 minutes after the restarts of
23 and 24 Dec.

`/health` `market_data.requests` shows:
- the counts by kind;
- `refused_by_kind` and `waiting_by_kind`;
- `last_refusal`: when, which kind and path, Upstox's own message, Retry-After, and the requests in the last second
  and minute at that moment.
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
| LightGBM, XGBoost | Chance of a higher close, trained per request on the instrument's own history; intraday also one pooled model from many instruments (Phase 7 pipeline) | MIT / Apache-2.0 |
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
| `GET /v1/trading/research`, `GET /v1/trading/research/runs/{id}`, `POST /v1/trading/research/run` (`{kind, trials, days}`, 202) | Strategy research: each ATPS version validated or not, the candidates' stages, the runs, the audit; one run's report; start a run (after the close). |
| `POST /v1/trading/research/{strategy}/approve`, `.../reject`, `.../rollback` (`{by, note}`) | Your decision on a candidate that passed the research and the shadow paper test, or rolling an approved version back. |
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

**The single strategy (ATPS, since 17 Dec).** With `SINGLE_STRATEGY` on (the default) every agent trades one
strategy only, the AI Adaptive Trend Pullback Strategy (`app/trading/atps.py`, rules in `strategy.py` as the built-ins
`atps-stocks` and `atps-index`): the strategy finds the setup, the AI validates it, a quality score ranks it, the risk
engine approves it and the paper broker enters it.
- **Charts.** Stocks (Nifty 500): trend on 1h, confirmation on 15m, entry on 5m, out the same day. NIFTY / BANKNIFTY
  (on their futures, for volume and VWAP): 15m / 5m / 1m, held 30 minutes at most.
- **A buy, on completed candles.** The trend chart's 21 EMA over its 50 and its price over its 200 EMA; EMA 9 > 21 > 50,
  ADX over 25 and higher highs and lows on the confirmation chart; price above VWAP; a pullback to the 21 EMA (held
  above the 50) on falling volume; a bullish confirmation candle on 1.5x the usual volume with RSI 50–70, not more than
  1.5 ATR from the 21 EMA. A sale is the mirror. Entry is a stop entry: in at the market once the price crosses the
  candle's high (breaks its low), within 2 bars (index: 3); nothing waits at the broker. Stop beyond the pullback's swing
  (0.15 ATR buffer), target 2R from the real fill, a 1 ATR trailing stop after 1.5R.
- **The AI validates, the score ranks.** The direction models' chance (over 50%), the price forecast not contradicting
  them and the stock's news (FinBERT) not against it are mandatory. The quality score (trend 20, EMA alignment 15,
  volume 20, VWAP 10, structure 10, AI 15, reward to risk 10): 90+ goes first, 80+ is traded, 70–79 is watchlist only,
  under 70 is rejected, and any failed mandatory condition (no pullback, no candle, RSI, stretched, stale or incomplete
  data, R:R under 2) rejects whatever the score. Zero trades on a day is a valid outcome.
- **Held to it.** Whatever a trader's settings say: only these two rows, at most 0.5% risk a trade, a 1.5% daily loss,
  5 trades a day, 3 open, 3 losses in a row, at least 1:2, paper broker only, no swing, no adaptive plan, the stop
  never moved further away by hand, no LLM note on every trade, and no new trade at all until a version has passed
  the strategy research, a shadow paper test and your approval (`REQUIRE_VALIDATED_STRATEGY`, below). A stricter
  value you set stays. Learning only proposes: a losing streak no longer pauses it by itself and the optimizer never
  applies a change (paper-test a proposal, then apply it by hand). `GET /v1/trading/atps` returns the configuration,
  the score's parts and the locks.
- With `SINGLE_STRATEGY=0` the agents trade the strategies chosen in their settings, as before. The paper-only lock is
  `LIVE_TRADING_ENABLED`, not this switch: with it off (the default) no trader can send a real order either way.
- **On real bars it loses (17 Dec).** Backtested on the Upstox bars of 50 Nifty 50 stocks (5-minute, 231 sessions to
  15 Dec 2026) and the NIFTY / BANKNIFTY futures (1-minute, Oct to Dec), as the app runs it (no model answers for the
  past, charges, 3 bps slippage a side): stocks 341 trades, 36% won, -0.37R a trade after charges (-0.16R before),
  profit factor 0.50, all four walk-forward periods losing, a drawdown of 130R; the index 11 trades at -0.32R.
  Random entries with the same plan and charges lose -0.40R to -0.42R, so the rules add almost nothing; a higher
  quality score (85, 90, 95) is no better than 80, and the models' walk-forward answers (the last 30 sessions) halved
  the trades without improving them. The stop is 0.40% of the price on the median stock trade, so charges alone take
  0.22R. Kept on paper and frozen (no rule changed) until the owner decides.
- **The backtest and the trader agree.** Replayed minute by minute on the same real NIFTY / BANKNIFTY futures bars (42
  sessions, 15 Oct to 15 Dec, paper, no model answers on either side), the trader took the same 11 trades as the
  backtest: the same signal minute, the same stop, the same exit reason, none more. Two differences found on the way
  were fixed: the backtest checked a stop entry's charges on its fill with slippage instead of on its trigger as the
  trader does, and a replay never looked at an entry order's last minute. Two smaller differences were fixed with
  the research (P2): a replay now prices every fill with the backtest's 3 bps (the trader's 2 bps plus
  `REPLAY_HALF_SPREAD_BPS` 1 bp of half spread; live keeps its order book), and a stop entry reached within a minute
  is timed from that minute's start, so its time exit comes when the backtest's does. Stocks were not compared (the
  cached stock bars are 5-minute; a replay needs 1-minute, which needs the Upstox token).

**Strategy research: ATPS v1.1 (17 Dec, P2).** `app/trading/discovery.py` looks for a better version of ATPS in the
data and proves it before it may trade. Many versions can be researched; one trades, and nothing switches by itself.
- **v1.0 stays the baseline.** Its rules are kept unchanged (`tests/data/atps_v1_0.json` holds them; a test fails if
  the built-ins drift), and every report shows v1.0 beside the candidate.
- **Time-ordered sessions.** Training is the first 50% of the sessions, validation the next 20%, and the last 30% are
  out of sample. The search only ever holds bars that end where validation starts (`Data.upto`). The out-of-sample
  sessions are read once, for the one chosen candidate, and never to choose it. v1.0's own baseline reads them too,
  since nothing is chosen there.
- **Every trade goes through the trader's portfolio.** Risk 0.5% a trade, a 1.5% daily loss, 5 trades a day, 3 open,
  3 losses in a row, 10% of the capital in a position and 25% in a sector, 30 minutes of cooling off after a loss,
  cash without leverage; the day a 5% drawdown would have suspended trading is reported. Signals in the same minute
  go best quality first. All charges by segment and 3 bps slippage
  a side apply. The numbers are in % of a ₹10 lakh capital, with the Sharpe over every session (days without trades
  count).
- **The steps.**
  1. v1.0's baseline, with random entries for comparison.
  2. Indicator contribution: tests 1–8, from EMA only to the full rules. Each filter is also taken out of the full
     rules with the quality score off, because a score of 80 re-checks the same conditions.
  3. Each AI model on its own, plus their consensus. This step needs past answers made offline; the server keeps none.
  4. A seeded Optuna TPE search of the owner's parameter list on the training sessions. The objective is the training
     Sharpe, with at least 40 trades. Without Optuna a seeded random search runs. The same seed and the same number of
     workers give the same trials.
  5. The best five are tried on the validation sessions.
  6. Three walk-forward folds, each with a search of its own.
  7. If a candidate held up on validation, it gets one out-of-sample run, then random entries, stress tests (2x and
     3x slippage, 1.5x charges), parameter stability (one step each way), the deflated Sharpe for the trials tried
     and a look-ahead check.
- **The gates, all of them.**
  - Out of sample: at least 30 trades, a positive expectancy after costs whose 90% range is above zero, a profit
    factor over 1.5, a Sharpe over 1, and above the random entries' 95th percentile.
  - A drawdown under 10%, and 2 of 3 walk-forward folds positive.
  - At least 70% of the neighbouring parameter sets hold up.
  - Still positive at double slippage.
  - A deflated Sharpe of at least 0.95.
  - No look-ahead, and no risk-limit breach.

  The report says which gates failed and by how much. A target under 1:2 is only reported, never a candidate. A part
  measured on fewer than 20 trades a side is "too few to tell", neither kept nor offered for removal.
- **From candidate to trading.** A candidate that passes every gate enters shadow paper: after each session, that
  day is replayed with the active rules and with the candidate's, on paper, learning off, and the rows are deleted.
  After at least 15 sessions and 30 trades it is judged. If it is positive, it waits for your approval on the Strategy
  research page. Approving it adds a strategy version (ATPS v1.1, then 1.2 and so on), audited, with rollback to the
  version before. `REQUIRE_VALIDATED_STRATEGY` (on unless 0) makes the trader refuse new ATPS trades at a "validation"
  stage until such a version is approved. Replays and the shadow test still trade. Editing the ATPS rules by hand
  (`PUT /v1/trading/strategies/{id}`) or through the optimizer's apply is refused (409) on a single-strategy server;
  rules change only through this pipeline.
- **Running it.** On the server, from the Strategy research page or `POST /v1/trading/research/run` (after 15:45 or
  before 08:45 IST, or at the weekend). It uses the Nifty 50 stocks or the NIFTY / BANKNIFTY futures, bars from
  Upstox. From a shell:
  `python -m app.trading.discovery run stocks [--universe nifty50|nifty500|A,B] [--trials 120] [--workers 4]
  [--ai tables.json] [--save]`, and `python -m app.trading.discovery import report.json` puts an offline run on the
  page. `optuna` is in `requirements.txt`.
- **Result (17 Dec, cached real Upstox bars): NO VALID STRATEGY, for stocks and for the index.** Autonomous trading
  stays off.
  - Stocks: the Nifty 50, 5-minute bars, 165 sessions from 20 Apr to 15 Dec 2026, split 82 / 33 / 50.
  - v1.0 through the portfolio: 204 trades before out of sample, -0.40R after costs (-0.17R before), profit factor
    0.45, Sharpe -6.8, a drawdown of 3.3% of capital. Out of sample: 93 trades, -0.35R, profit factor 0.64,
    Sharpe -3.8, a drawdown of 1.2%. The earlier 130R drawdown was in R; with 0.5% risk and the 10% position cap it
    is about 3% of capital. Random entries over the same out-of-sample sessions: median -0.35R, 95th percentile
    -0.24R, so v1.0 is no better than random.
  - Indicator contribution: no filter has a measurable effect. EMA only gives 550 trades at -0.42R; taking out
    relative volume gives 521 trades at -0.50R. Every regime, side, hour, month and weekday loses.
  - Search: 120 trials, of which 5 (4%) were positive on training. The best was +0.004R on 45 trades (10-minute
    chart, 09:30–11:30, 2.5 ATR stop, 1:3). The best five all lost on validation (-0.31R to -0.43R), so no candidate
    was chosen and the out-of-sample sessions were never used for one. Walk-forward: 0 of 3 folds positive.
  - AI models, on v1.0's 227 trades before out of sample. The past answers were made offline with the ML server's
    code: LightGBM / XGBoost trained on each stock's bars before each day, plus pre-trained Kronos-mini and
    Chronos-2. Direction right 49–52% of the time. Trades a model would keep lose less than the ones it would drop
    (for example XGBoost -0.31R against -0.51R), but no difference is measurable and the kept trades still lose. No
    model was right more than half the time on the training sessions, so the weighted consensus has no weights. With
    equal weights it keeps 38 of 83 validation trades, at -0.30R. FinBERT cannot be measured on the past: there is no
    dated news archive.
  - Index: the NIFTY / BANKNIFTY futures, 1-minute bars, only 41 sessions (16 Oct to 15 Dec; Upstox gives the current
    contract only). v1.0 made 9 trades before out of sample and 2 in it, too few to say anything. The best training
    trial lost on validation; walk-forward was 0 of 3.
  - Limits:
    - The stock list is today's (survivorship).
    - A refused signal would free its stock sooner in live trading.
    - The daily loss counts closed trades only.
    - The index assumes leverage.
    - Only the Nifty 50, not ATPS's Nifty 500 watchlist: 500 stocks' 1-minute history is for a bigger machine
      (`--universe nifty500`).

**P3: data-driven trading edge discovery (17 Dec).** `app/research/` asks whether any intraday edge in Indian stocks
or index futures survives costs, multiple testing and an untouched test. It is a research package only. It never
trades, never places an order and never touches the agent's strategy or settings; a test checks this. Its outputs
are reports and, only if a candidate passes every gate, one frozen candidate for the forward test. Otherwise the
verdict is NO VALID STRATEGY and `REQUIRE_VALIDATED_STRATEGY` keeps autonomous trading off.
- **Periods (owner's decision, 17 Dec).**
  - Training: 1 Jan 2024 – 30 Jun 2025.
  - Chronological validation: 1 Jul – 31 Dec 2025.
  - 2026 (already reviewed in P2): research-and-development validation only.
  - Forward test: every bar from 18 Dec 2026 on. `Store.bars()` never returns forward bars. Only
    `Store.forward_bars()` does, and only for a candidate frozen by `forward.freeze()` whose files, rules and
    hypothesis library still match their sha256. No function takes forward results back into a selection.
- **Data (`store.py`).**
  - Source: the outside kit's 1-minute and daily Upstox bars (`p3_download.zip`). Coverage: 496 Nifty 500 stocks,
    Nifty 50, Bank Nifty and India VIX from Jan 2024; the live NIFTY / BANKNIFTY futures from Sep 2026.
  - Import safety: the files are untrusted. Archive members are checked one by one (no absolute paths, `..` or links;
    size and unpack limits; only the expected names). Nothing in them is run.
  - Cleaning: time order, duplicates, session minutes, impossible prices.
  - Corporate actions: Upstox's daily bars come split-adjusted. Each session's 1-minute bars are scaled to them when
    they differ by a split ratio. Splits found in the daily bars by price and volume, or listed in
    `corporate_actions.csv`, are adjusted. A split-like gap that is not confirmed is only marked; no event is taken
    across it.
  - A quality report is produced per symbol.
  - Universe: point in time by liquidity (`pit_universe`).
  - Futures: `continuous()` joins contracts with back-adjusted rolls.
- **Features (`features.py`).** 70 causal features over the 14 research areas.
  - Covered: EMA, relative volume by time of day, VWAP, momentum, volatility and compression, structure, opening
    range, gaps, relative strength against Nifty 50, sector strength without the stock itself, liquidity, timing
    (with the monthly F&O expiry), regime (Nifty trend, volatility rank, India VIX, breadth), failed breakouts and
    price action.
  - A test cuts the bars short and checks that no value changes (no look-ahead).
- **Labels (`labels.py`).** Triple barrier.
  - Entry: at the next bar's open plus slippage. Slippage is 3–15 bps a side by the stock's traded value.
  - Barriers: three pre-registered stop / target / time sets, all at least 1:2.
  - Path: walked on 1-minute bars. A bar reaching both barriers counts as the stop. A gap through the stop fills at
    the open.
  - Size and costs: the trader's sizing (0.5% risk, at most 10% of capital in a position). Every charge comes from
    `app/trading/costs.py`. Results are in net R, with MFE, MAE and bars held.
- **Hypotheses (`hypotheses.py`).** 58 pre-registered rules over the 14 areas, long and short, × 3 barriers = 174
  tests. The library's sha256 is in every report. Requirement 17's EMA / EMA + volume 1.5× / 2× rules are among them.
- **Discovery and significance (`edge.py`, `stats.py`).**
  - Pass 1: features and the cross-section.
  - Pass 2: every test on every stock, each with matched random entries (same stock, session, side and barrier).
  - Training: day-clustered t, Benjamini-Hochberg at q 0.05 over all 174 tests, and an edge over the random entries
    (also corrected). White's Reality Check, Hansen's SPA and PBO (CSCV) cover everything tried.
  - Validation: opened only for training survivors. If there are none, it opens for the 10 best by training t, to
    show decay; nothing is chosen from them.
  - 2026: checked last.
  - Each opening is logged in the audit. The gates are fixed in `edge.GATES`.
- **Models (`models.py`).**
  - Prediction targets: the chance of the target before the stop, expected net R, downside and duration.
  - Models: logistic regression (the baseline), XGBoost, LightGBM, CatBoost, their mean and a stacking. GARCH(1,1)
    per stock and a 3-state HMM on Nifty serve as features; both are fitted on training only and the HMM is filtered,
    not smoothed. IsolationForest tests skipping the most unusual 10% of trades.
  - Validation scheme: purged walk-forward inside training (2 sessions of embargo), isotonic calibration, and a
    threshold rule fixed in advance.
  - Contribution: each model's filter against taking every trade, with a 90% range.
  - Not run:
    - Kronos and Chronos-2: no forecasting server, and a look-ahead risk from their pre-training data.
    - FinBERT: no dated news.
    - LLM supervisor: it knows what happened after these dates, so it may only explain trades in the forward test.
- **Candidates and portfolio (`candidates.py`).**
  - Candidates: the tests that pass training, validation and 2026, plus an AI-filtered version when the filter
    helped on training's out-of-fold trades.
  - Portfolio: each candidate goes through `discovery.portfolio` (the trader's risk limits) and is stress-tested with
    charges ×1.5 and ×2 and 5 extra bps of slippage.
  - Comparison: ATPS v1.0 with its rules unchanged (AI off: no AI answers exist for 2024–2025), matched random
    entries, Nifty 50 held, and not trading.
  - Selection: a candidate must pass every gate. If several pass, the best validation Sharpe wins (fixed in
    advance). The winner is frozen and still cannot trade until the forward test, shadow paper and your approval.
- **Running it** (a shell; nothing on the server changes):
  - `python -m app.research import p3_data.zip <dest> todo.json [--actions corporate_actions.csv]`
  - `python -m app.research run <dest> <out> [--kind stocks|index] [--workers 4]` writes `report.md`,
    `report.json` and `scan.npz`.
  - `python -m app.research forward <dest> <out>/frozen/<name>` scores the frozen candidate on forward bars.
  - The models need `requirements-research.txt` (not used by the server).
  - `--legacy --engineering` runs everything on the 2026 5-minute cache with the periods moved onto 2026. This only
    checks that the engines run; it is not a result.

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
  30 min), and a kill switch. Nothing can make a trade bigger than these allow. Resume clears a suspension for good:
  a limit still past its line counts again from that moment. A new capital on a running trader moves the day's start
  and the peak with it, so it is not counted as a loss.
- **The trade plan** (`app/trading/plan.py`, settings `plan.*`). Each trade picks its own target, from 1:1 up to
  1:4 (`plan.max_target_r`), and its own holding time. Both come from a setup grade, which adds up trend strength
  (ADX), whether the trade runs with the market, volume, relative strength against the Nifty, the models and the
  strategy's own record. The target is then capped at what the stock can travel in the time left, and the holding
  time is about three times the time a typical move needs to reach the target.
  - A target nearer than `risk.min_rr` is allowed only when a win chance supports it: the record or the models (the
    two are averaged when both are known). The expected gain after charges must also be at least `risk.min_edge_r`,
    and the target is never nearer than `risk.rr_floor`. With no win chance, the target stays at the fixed least
    reward to risk.
  - The record is a maximum-likelihood fit over closed trades with different targets. Trades count with weights:
    live 1, replays 0.7, signals not taken but followed to their outcome 0.5, backtests 0.3. A win chance starts at 6
    weighted trades. While a strategy's own record is short, its fit is pulled toward all trades in the same
    direction (the pull weighs as much as 10 of its own trades), so a new strategy gets a win chance early.
  - Open trades are checked every minute against their plan, and the trade is closed before its stop when:
    - the strategy signals the other way;
    - the price loses the VWAP and the EMAs;
    - a large candle on heavy volume goes against the trade;
    - the market turns against the trade;
    - the trade has not moved by half its planned time;
    - the trade gives back most of a gain.
  - The stop moves to break-even at +1R, and it locks profit as the trade gains. A trade losing steam gets less
    time.
  - At its target, a trade still in a strong trend has its target moved one R further. This happens at most twice,
    and each time the stop locks profit. At the end of its time, a working trade gets more time.
  - A stock in its own clear trend that has moved at least 0.75% more than the Nifty can be traded against the
    market's direction (for example, shorting a weak stock in a rising market), at 0.6× size.
  - Every change to a trade is logged as a `manage` event, and the trade report shows it under "The plan".
  - Intraday strategy backtests follow the same plan: each trade's own target and time, the bar-by-bar checks, early
    exits, target extensions and counter-market trades. The past has no model answers, so a backtest target never goes
    under the least reward to risk. Backtests use the running agent's plan settings (the defaults when none runs).
    Each backtest trade keeps its first target and whether it reached that target before its stop, so saved
    backtests feed the record at weight 0.3. Swing backtests keep their fixed levels.
- **The best signals get the free slots** (settings `plan.select_best`, `plan.patience`, `plan.wait_minutes`). Each
  scan first runs every check on every signal, with the position and trade-count limits left out. Then it ranks the
  signals that passed by expected gain in R after charges: the win chance at the planned target (or a setup-quality
  estimate without one), less charges. The free slots go to the best, not to whichever came first. The real risk
  check runs again on each chosen trade against the current book.
  - A signal without a slot waits in line (`waiting` in the live snapshot, "Next in line" on the screen) for up to
    `plan.wait_minutes` and never longer than two of its bars. It takes the next free slot if it is still the best.
    It is dropped when the price runs more than 0.4R past its entry or 0.6R toward its stop; otherwise its entry,
    stop and target follow the price.
  - With only one or two slots left, an ordinary signal (expected under 0.3R and not grade A) waits one scan for
    something better.
  - Signals ruled out here show under the `selection` stage in Decisions, with their rank.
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

### The strategy trial (23 Dec 2026)

The owner's decision: the Strategies page keeps three of the earlier strategies, ATPS (stocks), ATPS (NIFTY /
BANKNIFTY) and NIFTY Options 5-Layer, and adds eleven published strategies to compare side by side for a week or more.
Every other strategy is retired at start (`RETIRE_OLD_STRATEGIES`, on unless 0). A retired strategy is switched off,
left out of the list and refused by the switch, but it stays in the database with its rules, versions and trades. The
owner's own strategies were retired once; `TradingCache` key `strategies:retired:2026-12-23` lists them and how they
were, so they can be set back.

- **The eleven** (`app/trading/trial.py`, built-ins `web-*`). They are the ten with the best last year of 53 tested on
  the Nifty 50 (15 Dec 2025 – 22 Dec 2026), plus the Bollinger lower band. Each trades its published rules, checked
  against its source. `trial.kind` names the code that trades it, and `trial.category` groups them on the page (swing,
  positional, portfolio allocation, intraday, experimental).
  - **Parabolic SAR** (`sar`): Wilder's stop and reverse as stop orders, the long side only (a deviation: Wilder reverses
    to a short). It buys when the high touches the falling SAR and sells when the low touches the rising SAR, at the
    SAR or at the open past it.
  - **ADX + DI** (`adx_di`, StockCharts): +DI crosses above −DI with ADX(14) over 25. The stop is the signal day's
    low, trailed by the SAR, and +DI crossing back does not sell. Wilder's extreme-point rule is not used.
  - **Ichimoku** (`ichimoku`, StockCharts' "Ichimoku Cloud Trading Strategies", 18 Mar 2024): the bias is a close above
    the cloud's lower line. The pullback is a close under the base line; the signal is the next close above the
    conversion line. The stop is the pullback's low, trailed by the SAR.
  - **Supertrend 10, 3** (`supertrend_weekly`): on weekly bars, long or flat.
  - **EMA 20/50** and **Williams %R(2)** (`close_rules`): their own entry and exit rules. Williams %R(2) is verified
    from Quantified Strategies' Substack copy (21 Aug 2024).
  - **Below the 20-day average** (`rotation`, Experimental: no published rules): the 10 furthest below it, each week.
  - **Bollinger mean reversion** (`bollinger_5m`, CrossTrade and its Pine Script). It runs on 5-minute bars of the
    Nifty 50, long and short, and is skipped when ADX(14) is over 25 or the last 20 bars trend.
    - A rejection bar at the band enters at the next bar's open.
    - The stop is 1 ATR beyond the bar and the target is the middle band; when one bar touches both, the stop counts.
    - A trade lasts at most 15 bars and is flat by 15:25. Each evening the day's bars are replayed, with intraday
      charges.
  - **GEM** (`gem`, Antonacci). On the month's last US close: if IVV beat BIL (T-bills) over 12 months, it holds the
    stronger of IVV and VEU; otherwise it holds BND. It is filled at the next US close, in rupees (Yahoo).
  - **Nifty100 Low Volatility 30** and **Nifty200 Momentum 30** (`low_vol_30`, `momentum_30`): NSE's methodology
    (November 2026, sections 17 and 18).
    - Selection: Low Volatility 30 takes the 30 lowest-volatility stocks and keeps a held one while it ranks in the top
      60. Momentum 30 takes the top 30 by normalised score: the top 15 always come in, and a held stock goes when it
      ranks past 45.
    - Weights: Low Volatility 30 weights by 1 / volatility, capping at 3% the stocks that trade less than the Nifty
      50's least traded. Momentum 30 weights by its score, capped at 5%.
    - Reviews: quarterly for Low Volatility 30 and half-yearly for Momentum 30, rebalanced at the close of the
      effective day.
    - A new book starts from the index's own members (`app/trading/trial_lists.py`). The live F&O rule comes from
      Upstox's instrument file (`fo_stocks`).
  - `trial.verified` is `verified` only when every material rule was read in its source. Otherwise it is `partly`
    (SAR, ADX, GEM, Supertrend, Momentum 30, Bollinger) or `pending` (Below SMA20), and `trial.pending` lists each
    unconfirmed rule as SOURCE VERIFICATION PENDING or DATA PENDING. Nothing was made up. The source check of 23 Dec
    2026: the books by Wilder and Antonacci, optimalmomentum.com and quantifiedstrategies.com could not be read, so
    those rules come from secondary sources, which are named.
- **Fills** (`trial.FILL`, per book `book["fill"]`).
  - **Realistic (`next_open`, the default):** a signal at a day's close becomes an order filled at the next session's
    open, plus 3 bp slippage and full charges.
  - Sells fill first, then buys, best first. A buy is not made when its stock opens at or under its stop, or has no
    bar that day.
  - Stops (ADX, Ichimoku) are checked during the day, the entry day included: the fill is at the stop, or at the open
    past it on a gap. The SAR rests as a stop order from the evening before.
  - A rotation decides at its period's last close and fills at the next open.
  - The index portfolios rebalance at their effective day's close, as the index does. GEM fills at the next US close;
    Bollinger at the next 5-minute bar's open.
  - **Published (`close`):** the same rules filled at the signal's own close. It is kept for the backtests, beside the
    realistic fill.
- **Each one's own paper book** (`own_book`). A book has ₹10 lakh with delivery charges (intraday ones for Bollinger)
  and 3 bp slippage a side. The rule strategies hold at most 10 positions of ₹1 lakh; the portfolios hold their
  weights.
  - It steps once a day after 15:45 IST on the day's finished bars (`STRATEGY_TRIAL`, with the scheduler; or
    `POST /v1/trading/trial/run`).
  - A book starts on the first evening after its switch goes on. Switched off, it opens nothing new and its buy orders
    are cancelled. What it holds still leaves on its rules, or at the next rebalance or review.
  - **History is never lost.** A book carries the engine version (`trial.VERSION`) and the strategy's rules version
    (`rules_version`, and on each closed trade). When either changes, the book is archived under
    `trial:archive:<id>:<ms>` with its trades, positions, cash and daily values, and the new rules get a book of their
    own. Reset archives too, and `GET /v1/trading/trial/{id}` lists the archived books.
  - **No automatic activation.** At start, `store.ensure_builtins` records changed code rules as the strategy's next
    version and switches it OFF, with a note, so a new version never trades on an old switch. Earlier versions stay
    restorable (`POST /v1/trading/strategies/{id}/versions/{v}/restore`), and a restored version is not overwritten at
    the next start.
  - Win rate and profit factor count a position, from its first buy to its full exit, as one trade
    (`trial.round_trips`). A portfolio's trims back to weight are parts of a trade.
  - The auto trader and the swing desk never trade these, and no order is ever sent.
- **Pages and routes.** The Strategy trial page shows a leaderboard with categories, verification, data quality, last
  year and 10 years against the benchmark. For each strategy it shows its rules, pending items, backtests by period
  (realistic and published fill, gross and net, the benchmark), years, the earlier figures, positions, orders, closed
  trades and archived books.
  - Routes: `GET /v1/trading/trial`, `GET /v1/trading/trial/{id}`, `POST /v1/trading/trial/run` and
    `POST /v1/trading/trial/{id}/reset` (confirm; archives the book).
- **Reference figures** (`app/trading/trial_reference.json`, corrected 23 Dec 2026).
  - **Data:** Yahoo daily bars, adjusted for splits and dividends. TMPV's history before the Tata Motors demerger is
    scaled by 400 / 660.75.
  - **Stock strategies** use the Nifty 50's members of each day since Dec 2016, built from Wikipedia's list of changes
    plus three from news reports. 98.5% of member-days are priced; HDFC and Tata Motors DVR are missing. A stock whose
    prices end is sold at its last close.
  - **Data gaps and assumptions** (each affected backtest is labelled, never shown as validated):
    - *Members with no prices* (HDFC Ltd until its merger into HDFC Bank on 13 Jul 2023, Tata Motors DVR in 2016–17,
      Cairn India until 2017) cannot be bought on their member days: the books choose among the other members. The
      effect on the results is unknown, in either direction.
    - *Prices that end* (delisted, merged or renamed): a held stock is sold at its last close with the usual charges. In a
      real merger the holder gets the acquirer's shares, so the exit can differ from what a holder would have received.
    - *Renames* are mapped to the symbols the prices are kept under (Bharti Infratel → Indus Towers, Indiabulls Housing
      → Sammaan Capital, LTIMindtree → LTM, Tata Motors → TMPV).
    - *Corporate actions:* splits, bonuses and dividends are in Yahoo's adjusted prices. Of the demergers, only Tata
      Motors' is adjusted here; the others are as Yahoo adjusts them, not checked one by one.
    - *A missing bar:* a stock without a bar on a session is not traded that session (the run lists it as a problem).
    - *Nifty 100 / 200:* no past member lists, so the two NSE index strategies are survivorship-biased (below).
  - **Benchmarks** are total-return indices from NSE Indices: Nifty 50 TRI; Nifty 100 TRI and the Low Volatility 30
    TRI; Nifty 200 TRI and the Momentum 30 TRI. GEM is compared with MSCI ACWI (ACWI, total return) in rupees.
  - **Periods:** 10 years, 2017–20, 2021–25, before the selection year (Dec 2016 – Dec 2025) and the last year. Ichimoku
    and Williams %R also have the period after their source's date.
  - **Figures:** realistic and published fills, gross and net of costs, by calendar year, rolling 1- and 3-year
    returns, and the worst drawdown with its recovery.
  - **Accounting:** each book is checked a second way, against cash, positions, realised and open P&L, round trips,
    slots and the recomputed CAGR, drawdown and Sharpe.
  - **Earlier figures:** the morning's figures (close fills, today's lists, trims as trades) are kept for comparison.
  - **The two NSE index strategies:** past Nifty 100 / 200 lists are not available here, so their replication is
    survivorship-biased (Momentum 30: 28% a year against the index's 17%). Their result is the index's own TRI.
  - **No independent validation yet:** every period has been examined before, so none is an independent final
    validation. The trial's paper books from now on are the out-of-sample test. The figures say what the rules did,
    not what they will do.

### The NIFTY options trial (24 Dec 2026)

Fifteen NIFTY options strategies in sixteen configurations (the 9:20 straddle twice, with a 25% and a 40% stop), each
in its own paper book (₹5 lakh), traded live in market hours (`app/trading/opt_trial.py`, rules in `opt_strats.py`).
None of them is validated.

- **Classification** (`verified`; each strategy's `pending` lists what is not confirmed):
  - **Partially verified**, from published sources. Quantsapp's pages, read: PDH/PDL breakout, swing structure
    breakout, 30-minute ORB, the VWAP + EMA 9/21 crossover scalp, the expiry-day morning-range iron condor and the
    straddle-width iron fly. Candleback (the 9:20 and 12 PM straddles) refuses connections from here, so those rules
    are the owner's summary of its page. Each strategy has a rule its source does not show, marked SOURCE
    VERIFICATION PENDING. None is fully verified.
  - **Experimental**, with no published rules found: Supertrend + EMA, liquidity sweep + CHoCH, SMC + FVG, volume
    profile breakout, VWAP rejection, bull call spread and bear put spread. These are the trial's own rules, version 1.
  - No AI filter is added to any strategy.
  - **The 30-minute ORB is blocked** (`WAITING_FOR_IV_HISTORY`). Its IV-rank filter needs 252 days of at-the-money IV,
    and the server has recorded it only since 22 Dec 2026, so it makes no trades until about a year of samples exists.
    Its rules are unchanged, and its picker refuses an entry it cannot rank.
- **Signals and contracts.** Signals come from NIFTY's front-month futures: finished 1-minute bars grouped into 5 and
  15 minutes from 09:15, daily bars and the last trade. The contract comes from the live chain: strike by the rule
  (ATM, delta, distance or put-call parity), expiry by the rule, and the lot size from the contract list.
- **Simulation.**
  - **Fills:** one lot a leg (NSE F&O quantities are lot multiples, so an order fills whole or not at all). A buy
    walks the 5-level offers and a sell walks the bids. An entry the book cannot fill is not made.
  - **Multi-leg entries:** every leg is first checked on one snapshot, then sent one by one, hedges first, each on a
    fresh read of its own book. If a later leg cannot fill, the filled legs are closed at once at their next
    executable price. That round trip is booked as a trade marked `incomplete`, with its charges and the refusal.
  - **Exits:** always at the order book's next executable price, never at the stop's own price. A leg with no bid or
    offer keeps `closing` and is tried again at every look. No price is ever made up, at 15:15 or otherwise.
  - **Missed stops:** a futures stop or target touched between looks is caught on the finished 1-minute bars since
    the entry. A sold leg not priced for over 20 s (a failed read, no quote, a restart) has its own 1-minute bars
    read, at most once a minute. On a hit, it is closed at the next executable price.
  - **Expired legs:** a leg still open after its expiry settles at intrinsic value on NIFTY's close of the expiry
    day (STT on an exercised bought leg).
  - **Charges:** brokerage and every statutory charge (`costs.py`).
  - **Margin: Upstox's own margin calculator** for every structure with a sold leg (`UpstoxMarketData.margin`,
    `POST /v2/charges/margin`, the one request the market data client sends that is not a read: it computes and
    places nothing; any other write is refused in the client before it is sent). All the legs are asked together at
    their planned prices, intraday product (`I`), so the hedge is counted. Upstox's `final_margin` is what the trade
    blocks and what the capital check uses (`margin_basis: "upstox"`). Each leg's SPAN, exposure, premium and total, and
    Upstox's `required_margin`, are kept on the trade (`upstox_margin`). The request and answer fields come from Upstox's
    published Python SDK (2.33.0, `ChargeApi.post_margin`, models `Instrument`, `MarginData`, `Margin`), because Upstox's
    documentation could not be read from here.
    - A bought option alone blocks its premium (`margin_basis: "premium"`); Upstox is not asked.
    - When the calculator cannot be read (no answer in 6 s, an error, an answer without a positive `final_margin`), the
      trial's own estimate is used and the trade says why (`margin_basis: "estimated"`): the largest loss for defined
      risk, or about NSE's margin for a naked sale (9% of the lot's futures value). A token the calculator refuses
      (401 / 403) is not asked again for 6 hours, and it does not mark the market data's token as expired.
    - An entry the book's capital (5,00,000 plus what it booked) cannot carry is refused.
    - `status.margin` in the overview says whether the last ask was answered by Upstox, or why not.
- **Guards.**
  - **Stale data:** no entry on a contract whose last trade is over 30 s old, or while the futures' quote or bars are
    stale. A refused entry is tried again within its own rule's window. Open positions are still checked on their
    own quotes when the futures' quote is missing.
  - **No duplicates:** one position a book, and at most the rule's number of trades a day, which survives a restart.
  - **One instance:** only one server instance runs the books. The lease `optrial:lease` is taken atomically on
    MongoDB (`store.Cache.take_lease`), so a deploy overlap cannot trade twice. A stopping instance saves its books
    and lets the lease go.
  - **Exchange calendar:** the session comes from Upstox's market calendar, read each day. No entry is made until the
    calendar is confirmed.
- **Switches.** Every configuration starts off; the owner switches each one on (`optrial:switch`). Books are under
  `optrial:book:<id>`. A reset, or a change of engine or rules, archives the book under `optrial:archive:<id>:<ms>`.
- **Modes: off, shadow, paper** (24 Dec 2026). Each configuration is in one mode at a time, and every one starts off.
  - Off: nothing is evaluated or traded.
  - Paper: the trial above (its switch).
  - Shadow (`ShadowTrial`): the same strategy, rules, one-lot sizing and simulated fills and charges, in a book of its
    own (`optshadow:*` keys, its own lease). Its outcomes are HYPOTHETICAL: no paper trade is made, and they are never
    in a paper book's, the trial's or any portfolio's P&L. Its records go to `shadow_signals` and `shadow_trades`
    (marked `hypothetical`), never to the paper trades' analytics or dataset.
  - With no strategy in shadow mode, the shadow trial reads nothing. A test checks that a paper book's trades are the
    same with a strategy in shadow mode beside it.
  - Putting a strategy in a mode switches the other mode off first; an open position there still leaves on its own
    rules. The paper switch on takes a strategy out of shadow mode.
- **Separation.** Paper only: nothing imports the broker. The auto trader, ATPS, the 5-Layer trader, the stock trial
  and the validated-strategy gate never read these books.
- **Trade intelligence.** Every signal, trade, leg and mark is also kept by the trade intelligence recorder, with
  the market around it (see "Trade intelligence" below). The trial only hands it notes; it never waits for them.
- **Routes** (all need X-API-Key):
  - `GET /v1/trading/options-trial`: every configuration, its status, open position, book and the comparison table.
  - `GET /v1/trading/options-trial/daily?day=YYYY-MM-DD`: the day's summary of every book. It gives each trade's
    entry, exit, stop loss, target, gross P&L, charges, net P&L and holding time. It also gives the day's win rate
    and drawdown, the book's drawdown, and why entries were refused, skipped or blocked.
  - `GET /v1/trading/options-trial/{id}`: trades, days, events and archived books.
  - `GET /v1/trading/options-trial/margin-check`: asks Upstox's margin calculator once for a sample (an at-the-money
    iron fly, wings 5 strikes out, one lot, the nearest expiry). It returns whether this server's token reads it,
    Upstox's answer and the trial's estimate. Nothing is placed or saved; only the instance running the trial asks (409
    otherwise).
  - `POST /v1/trading/options-trial/{id}/switch`.
  - `GET /v1/trading/options-trial/modes`, `POST /v1/trading/options-trial/{id}/mode` (`{"mode": "off" | "shadow" |
    "paper"}`), `GET /v1/trading/options-trial/shadow` (the shadow books, hypothetical).
  - `POST /v1/trading/options-trial/switch-all` (confirm).
  - `POST /v1/trading/options-trial/{id}/reset` (confirm).
  - `POST /v1/trading/options-trial/{id}/exit` (confirm): the owner's manual exit (paper; no order is sent). Every open
    leg closes at the next look (about 5 s, in market hours) at its book's bid / offer, through the same exits as the
    rules; a leg with no bid / offer waits. The trade is marked `manual` and its exit reason is "manual exit (the
    owner)", so it is never read as the strategy's own exit. The strategy stays on. Only the instance running the trial
    takes it (409 otherwise); the overview's `can_exit` says so.
- **Settings.** `OPTIONS_TRIAL` (on by default) runs it with the scheduler and Upstox. `OPTIONS_SHADOW` (on by
  default, with the trial) runs the shadow trial.
- **Rollback.** The trial writes only its own `optrial:*` and `optshadow:*` keys in `trading_cache`, with no
  migration. Deploying the previous commit stops it, and nothing else reads those keys.

### Trade intelligence (24 Dec 2026)

`app/tradeintel/` records the market and the options trial's decisions so that they can be studied later: which
strategy did well in which market, why a trade won or lost, and research datasets for models. It only records. It
never trades, never changes a strategy or its rules, and nothing it computes is used by the trial, ATPS, the 5-Layer
trader or the autonomous engine.

- **Recorder** (`recorder.py`). It runs in market hours, whether or not a strategy is on, on one server instance at a
  time (the lease `tradeintel:lease`).
  - Every minute: one Upstox quotes read covers NIFTY futures, spot, India VIX, the sector indices and the NIFTY 50.
    It also reads the nearest expiry's chain, shared with the trial's reads. The result is one `market_snapshots`
    document (the core) with its parts in their own collections:
    - every minute: `market_regime_history`, and `option_chain_history` near the money (ATM ±5 strikes);
    - every 5 minutes: the full chain, `constituent_snapshots`, `market_breadth_snapshots` and `sector_snapshots`;
    - every 5 minutes: `indicator_snapshots` (1m–1h from the futures' finished bars, 1d from NIFTY's daily bars
      before today) and `intelligence_snapshots` (the 13 engines);
    - every 15 minutes: the next expiry's chain and `global_market_history` (Yahoo);
    - every 5 minutes: `news_sentiment_history` (the aggregate, and each headline once).
  - A snapshot is also taken before the open (from 09:05) and after the close.
  - Right after a signal, an entry or an exit, an event snapshot is taken (quotes only; the slower parts are
    referenced as last read).
- **The trial's records.** `strategy_versions` (immutable, by rules hash), `strategy_signals`, `rejected_signals`,
  `strategy_trade_history`, `trade_legs`, `trade_events` and `option_quote_history`. The last holds each open leg's
  premium, bid / ask and book every look (5 s), one document a minute, with its depth every minute.
- **A trade's market.** A trade refers to its market by id:
  - `decision_snapshot_id`: the last minute's snapshot at or before the entry, so only what was known then;
  - `entry_snapshot_id`: the one taken right after the entry;
  - `exit_decision_snapshot_id` and `exit_snapshot_id`: the same at the exit;
  - `signal_snapshot_id`: the one at the signal.
  MFE / MAE come from the marks.
- **After a trade and after the close.**
  - `trade_learning_records`: the alignment of trend, breadth and sentiment with the trade, IV and theta estimates
    (from Upstox's Greeks), costs and the profit kept. These are observations, not proven causes. Entry and exit
    quality are not computed, because there is no validated definition yet.
  - `daily_strategy_metrics`: every strategy switched on, including days with no trade.
  - Each signal's NIFTY movement afterwards (+5 / 15 / 30 / 60 minutes and to the close).
  - The day's `data_quality_events`, with its `day_summary` row (`dq:day_summary:<day>`).
  - The close runs once a day: a restart after the close finds the day_summary and writes nothing again.
  - If the server was down at a day's close, the next session's first look closes the last 7 days that have
    snapshots but no day_summary. A day closed this way has no close snapshot and no subsequent moves, because that
    market can no longer be read. Its day_summary says so.
- **Point in time.** Bars count once finished. Daily values use the days before today. An opening range is given
  once it has ended. A global quote timed after the moment is refused. The dataset leaves out (and counts) a trade
  whose snapshot is later than its entry.
- **Nothing is made up.** A part that cannot be read is None and named in the snapshot's `missing`.
  - GIFT NIFTY, the India 10-year yield and FII / DII have no source this server can reach. They are listed as
    unavailable.
  - The NIFTY 50 weights are the factsheet's 10 largest (`data/nifty50_weights.json`, as of 30 Nov 2026).
  - Upstox gives no rho.
  - Order flow and the volume profile are approximations from candles, and are labelled so.
  - The two sector keys not verified yet (NIFTY Healthcare and Consumer Durables) are asked apart. If Upstox refuses
    them, they are said missing for the day.
- **Never in the trading's way.** The trial's notes go into a queue in memory and are written by the recorder's own
  loop. A failing database is counted in `/status`; the trading goes on unchanged (tested). Every document has a
  stable `_id`, so a retry, a restart or a second instance writes the same document again.
  - Records are written in the order they were made. A failed write stays at the head of the queue, so an older
    version of a record never lands over a newer one.
  - If the database cannot be reached (or Atlas is over its quota), the queue waits, with back-off up to 60 s. The
    critical records (trades, legs, events, signals, rejected signals, learning records, days, versions, data quality,
    shadow records; `durable.CRITICAL`) are never dropped for room. Only the raw series give way when the queue is
    full (20,000), and each such loss is a `queue_full` gap row.
  - A record the database refuses is tried 3 times. It is then kept whole, as JSON, in a `write_failed` row (a dead
    letter), never silently lost.
  - **Write-ahead log** (`durable.WAL`, Phase 3). Every critical record goes first into this run's local log
    (`TI_SPOOL_DIR/<run>/seg-NNNNNN.log`, JSON lines written by the log's own thread: the trial never waits for the
    disk; to the OS at once, fsync at most every second) and leaves it only when the database has acknowledged it
    (an ack line). A record leaves the memory queue only after its write succeeded, so a flush cancelled half-way
    (a stop, a deploy) loses nothing. Past the memory's room (60,000 critical records) records stay in the log only
    and are read back in order. A log that cannot be written (disk full, read-only) is a `wal_unavailable` row and a
    failed health check; the records stay in memory meanwhile.
  - A stop writes the queue for up to 10 s; what is left stays in the log, marked `closed`. The next start claims a
    dead run's log (closed, or its `alive` heartbeat older than 120 s) by an atomic rename that holds the claim's
    time, copies its records into its own log (fsynced) and only then removes the claimed one. A claim is stale
    after 120 s without its heartbeat; a release refuses a claim another run took over (fencing). Lines cut by a
    crash are skipped and counted; version-1 spool files are read too.
  - **Revisions.** Each record has `_rev` (its creation time in µs, strictly increasing in a run). A write never
    replaces a newer revision (MongoDB filter on `_rev`), and the read-merge-writes (signals, trades, shadow trades)
    are compare-and-swaps on it: two writers of one record keep both parts, a replayed log never undoes a later
    write (`stale_skipped`).
  - Render gives each deploy a new disk, so without a persistent disk the log does not survive a redeploy (a
    Render persistent disk mounted at `TI_SPOOL_DIR` keeps it; set `TI_SPOOL_PERSISTENT=on` so the health check
    says so). For that case every run writes a run row each minute. A run that ended uncleanly is found at the next
    start and counted in a `records_lost` row.
    Every 5 minutes the trades are rebuilt from the trial's books (`rebuilt: true`) when their records are missing.
    A closed trade is never overwritten by an open one.
  - A trade whose market record has gaps says so: `market_complete: false` and `data_gaps`. A minute with no
    snapshot for over 150 s is a gap row. Each `day_summary` has the day's coverage and gaps.
  - `/v1/tradeintel/status` has a health list: the loop, the snapshots, today's gaps, the database, the storage, the
    local log (WAL) and the records kept.
  - A signal retried at every look is written again at its 1st, 2nd, 4th, 8th … and every 60th try, and at the close.
  - **One opportunity, one id** (Phase 3). A setup is its strategy version, book, day, trades before, direction,
    legs, expiry rule, reason with its levels and plan (`records.opportunity_base`). Sightings within 120 s of each
    other, before a decision, are retries of one opportunity; the same setup after a gap or after it was traded or
    finally refused is a new one (`previous_id`, `after_gap_s`), and one never seen again is `ended: lapsed`. The id
    has its first sighting's time. After a restart an opportunity written open within 120 s goes on under its id.
  - **Every look** (`strategy_evaluations`, Phase 3). Each look of each strategy has a status (NO_SIGNAL,
    OUTSIDE_ENTRY_WINDOW, POSITION_ALREADY_OPEN, STALE_DATA, MISSING_DATA, SIGNAL_GENERATED, TRADE_EXECUTED,
    INSUFFICIENT_MARGIN, LOW_LIQUIDITY, CONTRACT_UNAVAILABLE, RULE_NOT_MET, ENTRY_REFUSED, MAX_TRADES_REACHED,
    DONE_FOR_DAY, SYSTEM_ERROR …), counted per book and day with its reasons and each change of status (with the
    decision snapshot and the regime); the minutes each strategy was switched on are sampled once a minute. A
    strategy reports its state, not each condition's result: no condition is made up. Each close reconciles the
    trial's book with the records (`reconcile_mismatch` row) and splits the day by book and rules version.
  - A trade's marks count, MFE / MAE and their times carry across a restart.
  - **Phase 3.1 corrections** (the review of TradeIntel-Review-3; no strategy rule, stop, target, sizing or risk
    limit changed):
    - The WAL's `sync()` / `close()` answer True only when every record is on the disk (written and fsynced). A line
      the disk refuses is held in order and written again (a torn piece never joins the next line); a failed fsync
      holds every line since the last good one. A claimed dead log is released only once its records are fsynced in
      this run's log; claims are heartbeated, and dead runs' logs are claimed every 60 s while running. Remaining
      risk: records only in memory when the process dies with the disk full and the database down are lost (said in
      `wal_close_failed` / `records_lost`).
    - Revisions everywhere: a signal's state only moves forward (pending → retrying → rejected / lapsed / day
      closed / traded; two final states never flip), merges carry a revision per field, MFE / MAE extremes and
      merges are compare-and-swaps (a trade's write never wipes them), and the close's settlement of signals goes
      through the same path.
    - Observed times apart from the look's (logical) time: `decision_at` (the clock when the strategy decided),
      `fill_at`, `quote_at`, `exit_decision_at`, `exit_fill_at`, `exit_quote_at` on trades and legs, with
      `*_source` "observed" or "look"; `persisted_at`, `first_persisted_at` and `outcome_available_at` (when its
      result was first in the database) are set when the record is written.
    - A strategy's history features use only earlier outcomes of the same version and book that were available
      before the decision (`outcome_available_at`), never manual, rebuilt, unresolved or incomplete ones; an unknown
      availability leaves them empty when strict. Fill-time features (`f_*`, group `contract_fill`) are only in a
      `feature_time=fill` dataset.
    - A frozen dataset's id is its content (`fz:<sha256>`): its description is BUILDING, every chunk is written once
      and read back, then it is VERIFIED (compare-and-swap); `POST dataset/freeze` answers 409 when it does not verify
      and nothing is served from a BUILDING or changed one.
    - The archive: one run at a time (lease `lease:archiver`, renewed before each pointer move and deletion chunk),
      every pointer write a compare-and-swap, a record deleted only while stored exactly as archived
      (`store.delete_exact`), S3 objects created only if absent (`If-None-Match: *`; a store that cannot is refused),
      `archive_files` chunks insert-only. The retention stays off unless `TI_RETENTION_DAYS` is set.
    - Every look: looks, signals and executions are counted apart (a signal's outcome is no second look), written
      every 60 s (was 300) with `counted_until`; availability is sampled once a minute on its own timer (not with the
      snapshots, which slow down with storage) per strategy version and book, and the minutes nobody watched are
      `minutes_unobserved`. An opportunity's identity leaves out the numbers in its reason and plan (the look's price).
    - Research: `recent_period` (was `out_of_sample`: the latest trades of the same record, not untouched data; the
      old weight name is still read), win-rate intervals by session bootstrap, completeness counts (complete /
      incomplete / unknown), the mark-to-market drawdown per book, a version's risk-adjusted return over its own
      sessions, and the report's switched-on sessions without a trade split into no-trade, downtime and missing data.
  - **Phase 3.2 corrections** (the review of TradeIntel-Review-4; no strategy rule, stop, target, sizing or risk
    limit changed; tests in `tests/test_tradeintel_p32.py`, `tests/test_opt_trial_p32.py`, `tests/test_p0_engine_safety.py`):
    - The WAL never says "durable" while a record it had no room for (past `WAL_HELD_MAX`) is not in the database:
      `sync()`, `close()` and `ok` stay False and the status shows `missing` until the database acks it, so a claimed
      dead log is kept. Spilled records are read back from the disk or from the lines held in memory (`read_back`);
      one in neither is waited for, never counted lost. A line only on its way to the writer thread is no WAL failure
      (it made a false `wal_unavailable` row, and so a downtime day, under load).
    - A newer write of the same value moves the field's revision; a whole trade (or hypothetical trade) record keeps
      every field merged after it at a newer revision (signal and snapshot references), and sets its own at its
      revision (`records.revision_kept`).
    - Outcome versions: each distinct outcome of a closed trade (net, gross, charges, exit, result and the manual /
      rebuilt / unresolved / incomplete marks) is `outcome_versions["n"]`, with `written_at` and `available_at`
      stamped only after its write is committed (a lost confirmation is redone at the day's close, later, never
      earlier). A strategy's history at a decision uses the version known then (`analytics.outcome_known`): a later
      correction never enters an earlier decision. Strict datasets (`pit_strict`, the default) leave out a row whose
      label availability is not confirmed (`left_out.label_availability_unknown`, records from before versions
      included) and purge by the label's own version (`label_available_at`, no exit-time fallback); contracts whose
      chain time is unknown are left empty; unresolved exits are their own `kind=unresolved`, never normal.
      `DATASET_VERSION` 6.
    - Reconciliation compares each closed trade's net, gross, charges and each leg's entry and exit with its book;
      a record that differs is written again from the book, marked `corrected`, its earlier figures kept as the
      earlier outcome version.
    - Research: a switched-on session with no look or no availability recorded is `unknown` (never no-trade); every
      period of the report is classified, those without trades too; the ranking's and matrix's drawdown is per book
      (the worst book; `max_drawdown_basis`); the risk-adjusted return counts only trade days and watched no-trade
      sessions (downtime, missing-data and unknown sessions are not zero-return days).
    - The NIFTY options trial: a fill is checked just before each leg against the lease, the trial's window, the
      strategy's own last entry minute (read from its own rules: `opt_trial.last_entry_min`), the futures' age and the
      leg's quote age; a passed window refuses the entry (final, OUTSIDE_ENTRY_WINDOW), and a failure after a leg was
      filled closes the filled legs through the existing incomplete-entry procedure. Books changed by the exits are
      written (fenced) before any entry waits, and a trade's execution records reach the recorder only after its book's
      write succeeded (dropped and counted in `executions_not_committed` when the lease was lost).
    - The autonomous trader: an open position's save is one conditional update (only while its record is open), later
      writes to a closed record are compare-and-swaps, and after a restart the day's losses in a row, each stock's last
      loss and the day's entries are rebuilt from the records (never looser than the state saved).
- **Storage.** Measured on a test session (indicators every 15 minutes), as uncompressed JSON:
  - about 6.2 MB a session of market data, the features and regimes (0.46 MB) included;
  - plus about 1.9 KB a minute for each open 2-leg trade's premium marks (looks every 5 s), which is about 0.65 MB for
    a trade held all day;
  - with the 16 configurations on, about 8–12 MB a session, or about 40–60 sessions in 480 MB.
  `GET /v1/tradeintel/storage` gives the real figures after each close.
  - The storage guard reads the database's size every hour (every 15 minutes from 90%) against `TI_QUOTA_MB`
    (480). It counts the larger of data + indexes and storage + indexes.
  - Alerts at 70, 80, 90 and 95% (`TI_ALERT_PCTS`): each once a day, as a `storage_alert` row and an alert.
  - From 80% the raw series are written three times less often. From 95% they stop and the snapshots' cores are
    taken every 5 minutes. From 98% (`TI_CRITICAL_PCT`) only the trial's records are written.
  - Each close keeps the day's size (`storage_day`). `GET storage` projects the growth: the sessions left before each
    level and the budget, with an approximate date.
  - **Archive** (`archive.py`, off by default). With `TI_ARCHIVE` set (`dir:/path`, `s3://bucket/prefix` or `atlas`),
    each day older than `TI_ARCHIVE_AFTER_DAYS` (2) of the raw series and `market_snapshots` becomes one
    zstd-compressed Parquet file with its row count, the SHA-256 of its records and (version 2) each record's own
    SHA-256. The file is read back and checked, then listed in `archive_manifests`. A file is never overwritten: its
    name has its records' SHA-256 (`<coll>/<day>/<sha16>.parquet`), each written file is a version manifest of its
    own (`arc:<coll>:<day>:<sha16>`), and the day's pointer (`arc:<coll>:<day>`, a compare-and-swap) moves to a
    version only once it is verified. `POST archive/restore` puts a day's archived records back (only the missing
    ones, never over one there) and checks the day. S3 needs boto3, which is not in requirements.txt. Render's own
    disk is replaced at each deploy, so `dir:` needs a mounted persistent disk.
  - **Retention** (off by default: nothing is ever deleted). Only with `TI_RETENTION_DAYS` set, and only the
    collections in `TI_RETENTION_COLLECTIONS` (by default the raw series except `option_quote_history`; never a
    critical collection or `market_snapshots`). A day is deleted only when its file was verified, is read back and
    checked again, and still matches the database's records. A file that fails is an `archive_check_failed` row; a
    database with more records than the file is archived again (`archive_stale`). Each deletion is an
    `archive_deleted` row. A deletion keeps a checkpoint (`deleting`: started, how many done); an interrupted one is
    carried on by record id, deleting only the records still exactly as archived.
- **Analysis** (`analytics.py`).
  - Results by market condition at the decision: strategy, regime, trend, VIX, gap, move, breadth, sentiment, news,
    PCR, IV rank, days to expiry, weekday, entry time, direction, sector and exit. Each group has its count, win rate
    with its 95% interval, net, profit factor and drawdown.
  - A group under 20 trades draws no conclusion.
  - The research dataset: one row a closed trade, features from its decision snapshot only, split by day oldest
    first (train / validation / test) with an embargo between the parts. Its description can be kept in
    `ml_dataset_versions`.
  - It says INSUFFICIENT DATA under 60 sessions and 100 trades. No model is trained; `strategy_predictions` and
    `ml_model_versions` stay empty until one is validated.
  - The suitability shows how each strategy's past paper trades did in conditions like now's. It says INSUFFICIENT
    DATA under 100 trades. It is descriptive, never a prediction.
- **Features and regimes** (`features.py`, dataset version 2).
  - Each minute's snapshot has its features (`x_*`): returns over 1 / 5 / 15 / 30 minutes; distances to VWAP, the
    5-minute EMAs, PDH / PDL and the day's high / low; ATR and VIX percentiles (from earlier sessions only, 20 at
    least); breadth, PCR, OI, IV, straddle and spread changes over 5 / 15 minutes; heavyweight and sector alignment;
    minutes since the open and to expiry.
  - 14 regime dimensions (`REGIME_RULES`), each a number and a class: trend direction and strength, volatility,
    market structure, opening, breadth, concentration, IV level and change, liquidity, sentiment, session, expiry,
    event.
  - Each entry keeps its contracts' own premium and spread changes, from the chains recorded before it.
  - The strategy's recent results (`s_*`) count only its trades closed before the entry.
  - The retrospective day (`retro_day`: how the day turned out) is kept in the learning records only, never as a
    feature.
  - The dataset purges a row whose exit reaches into the next part, can leave out trades with gaps
    (`complete_only`), and can be filtered by regime and feature group. Its `independence` says how many trades
    overlap in time (16 strategies trade the same market).
- **Research** (`research.py`, research only).
  - The preliminary ranking, by rules version (default), version and book, or strategy (`by=`). Gates, not scores:
    20 closed trades on 10 sessions, 80% of ALL its closed trades with a complete market record (an unknown one
    counts as not complete) and 80% with the market verified before the decision. Then per metric a percentile
    among those past the gates, weighted: net expectancy 25, profit factor 15, max drawdown 15, out of sample (the
    average net of its latest 30% of trades by entry) 15, regime consistency 10, risk-adjusted 10, execution 5, win
    rate 5 (`weights=`; initial research weights, not validated). It shows each strategy's expectancy interval
    (day-block bootstrap) and the overlap between strategies. It is PRELIMINARY, it never selects a strategy, and
    one day's result is never a choice.
  - Strategy × market condition (`matrix?dim=`): each strategy's (or version's, or book's) trades in each class of
    one regime dimension at entry, with trades, sessions, win rate and its interval, net after charges, profit
    factor, drawdown, expectancy interval and record completeness; "not known" is its own column. Reports by day,
    week, month or the dates given (`report`, with each strategy's sessions on without a trade and the downtime
    rows) and rolling expectancy, profit factor and drawdown (`rolling`). Paper and shadow trades are never pooled
    (`source=`). Everything NOT VALIDATED.
  - The dataset's defaults are for training: `pit_strict` (only rows whose market is verified before the decision)
    and `normal_only` (no manual exits or rebuilt trades; `kind=manual|rebuilt|all` apart). Each feature group is
    checked on its own (market, contracts, the strategy's history) and left empty when read after the decision;
    the fill-time features are out unless `feature_time=fill`; the strategy history is per rules version.
    `POST dataset/freeze` (confirm) keeps the exact rows in chunks with their own SHA-256, once (VERIFIED, or 409); a trade recorded
    later for a kept day is "late" and never enters a kept part; `dataset/frozen?id=&format=` serves them checked.
    `folds=` gives walk-forward folds with the embargo.
  - The strategy suitability model is an interface only (`model/suitability`): every prediction null,
    `model_status` INSUFFICIENT_DATA, `execution_allowed` false. Nothing is trained, promoted or applied.
  - The model families (logistic regression, random forest, XGBoost, LightGBM, CatBoost). The dataset is prepared as
    each takes it, every parameter fitted on the train part only.
  - Readiness. The stage the data allows (5 / 20 / 60 / 120 / 250 / 500 sessions) and the validation plan:
    chronological parts, purging, embargo, a forward test, calibration, Brier, log loss, expected net and drift
    (PSI). Prediction stays DISABLED; the 60-session and 100-trade threshold only opens exploratory research.
- **Routes** (`/v1/tradeintel/...`, all need X-API-Key, all read only except `POST dataset/version`):
  - `status`, `storage`;
  - `trades?from=&to=&sid=&result=` (flat rows with the market at the decision, m_*);
  - `trade?id=` (record, legs, events, marks, market at signal / decision / entry / exit with breadth, sectors and
    the near chain, analysis);
  - `snapshots?day=`, `snapshot?id=|at=&parts=`;
  - `signals`, `rejected`, `days`, `learning`, `data-quality`;
  - `analytics?by=`, `dataset?regime=&feature_groups=&complete_only=`, `dataset/matrix?family=`,
    `POST dataset/version`, `datasets`, `suitability`, `predictions`, `features`, `ml/readiness`,
    `ranking?period=day|week|month|all&weights=`, `shadow`;
  - `export?dataset=trades|legs|events|signals|rejected|days|learning|snapshots|data_quality|ml&format=csv|json|parquet`
    with `regime`, `feature_groups`, `complete_only` and (ml) `family`. A Parquet file (pyarrow, in
    requirements.txt) carries its metadata: schema version, feature definitions, regime rules, strategy versions,
    source times and data quality. A JSON file carries it with `meta=true`.
  - `archive`, `POST archive/run` (confirm), `archive/read?collection=&day=`, `POST archive/restore` (apply +
    confirm);
  - Phase 3: `evaluations?mode=paper|shadow`, `matrix?dim=&by=&source=`, `report?period=`, `rolling?window=`,
    `ranking?by=version|book|strategy`, `POST dataset/freeze` (confirm), `dataset/frozen?id=&format=`,
    `dataset/pit?trade_id=`, `model/suitability`; `export` takes `source=shadow` for trades / ml.
- **Settings.** `TRADE_INTEL` (on by default, with the scheduler and Upstox). The cadences are `TI_SNAP_S`,
  `TI_CONSTITUENTS_S`, `TI_DETAIL_S`, `TI_NEAR_CHAIN_S`, `TI_FULL_CHAIN_S`, `TI_NEXT_CHAIN_S`, `TI_INDICATORS_S`,
  `TI_GLOBAL_S`, `TI_NEWS_S`, `TI_MARK_S` and `TI_DEPTH_S`. The storage guard uses `TI_QUOTA_MB`, `TI_GUARD_PCT`,
  `TI_STOP_PCT`, `TI_CRITICAL_PCT` and `TI_ALERT_PCTS`. The write-ahead log is `TI_SPOOL_DIR` (`off` for none;
  `TI_SPOOL_PERSISTENT=on` when it is a persistent disk). The archive
  uses `TI_ARCHIVE`, `TI_ARCHIVE_AFTER_DAYS` and `TI_ARCHIVE_S3_ENDPOINT`; the retention uses `TI_RETENTION_DAYS`
  and `TI_RETENTION_COLLECTIONS`.
- **Rollback.** Its own 29 collections only (Phase 3 adds `strategy_evaluations` and `dataset_rows`), and the lease key. Deploying the previous commit stops it; nothing else
  reads them.

## The 17 engines

`GET /v1/trading/engines` reports each engine's state (ok / warn / off) with the facts behind it; the dashboard's
**Control room** page shows the same, with the portfolio, the safety controls and the audit log.

| # | Engine | Where it is | What it does |
|---|---|---|---|
| 1 | Market data | `app/market/`, `trading/scanner.py` | Upstox quotes, the WebSocket tick feed (SSE for dashboards, full mode with the order book for the live traders), bars 1m–1h, daily, weekly (`1w`, Monday) and monthly (`1mo`); option chains |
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
| 12 | Position monitoring | `trading/engine.py`, `trading/swing.py`, `trading/manager.py` | Stops, targets, trailing, time exits, square-off, checked on every trade the live feed pushes; manual exit (all or half), move stop/target, cancel or move a limit order |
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
The kill switch and Stop sell swing holdings too; a paused or suspended trader makes no new swing buy; swing holdings
count toward the trader's exposure, sector and correlation limits (not toward its open-positions limit).

**Backtests are stricter.** "Validated" now needs, besides enough trades and a positive average after charges, a
positive average with charges doubled. Walk-forward splits the trades into 4 folds by date and says whether most were
positive; the look-ahead check recomputes signals on cut-off data and reports any that change.

**Real orders.** Off by default: with `LIVE_TRADING_ENABLED` unset the server trades on paper only. Then no trader can
be saved with the Upstox broker, live permission cannot be given, the Upstox broker refuses to start, the order token
is not even read, and `/health` says `"real_orders_enabled": false`. Only exactly `1`, `on`, `true` or `yes` turns the
switch on (a typo keeps it off). All five must hold: `LIVE_TRADING_ENABLED=1` in `.env`, `UPSTOX_TRADING_TOKEN` (the
OAuth access token; the Analytics token cannot place orders), the trader's broker set to Upstox, a permission given
on the Control room's Safety tab with the typed phrase `I ACCEPT REAL MONEY RISK`, and no kill switch or breaker on.
Upstox also needs orders to come from the account's registered static IP. The Upstox broker was written from Upstox's
documentation and has **not** been run against a real account; start with the smallest quantity.

Those gates decide where a **new** entry goes. Since 17 Dec a position (and a resting order) remembers the broker it was
sent to, and its exit, part exits, stop and cancel go there whatever the gates say later: the global kill switch, a
revoked permission or a paper setting close a real position at Upstox, never on paper. For that the engine needs only
`LIVE_TRADING_ENABLED` and the token. With real orders switched off, a position held at Upstox is not booked as closed:
it stays open with the reason shown. "Closed in Upstox" (`closed_in_upstox_at` on the exit route) marks it closed at
the price you give once you have closed it there.

A real exit that Upstox did not fill is reported as still open (502), with what filled booked as a part exit. It is
tried again after 15 s, with its stop placed again. A protective stop that already filled at Upstox is the exit, and no
second order is sent. A market order left working after 5 s is cancelled for the rest. Part fills of resting limits
become the position, or are sold again at once when trading stopped. `modify_order` changes Upstox first.

A restart leaves today's protective stops resting and sells again a limit that filled while the backend was down.
Kill and Stop answer with what is still open at Upstox; Stop keeps the trader on, with its kill switch, until it is
closed.

An exit (or part exit) first reads Upstox's positions and never sends more than the account still holds of it, so a
position closed outside the engine (Upstox's own square-off, or by hand) is not turned into the opposite one. The
missing part is booked at Upstox's price when today's trades there show it (trades of that instrument the engine did
not send, adding up to exactly the missing quantity); otherwise nothing is sent for it and the position waits for
"Closed in Upstox". When the positions cannot be read the exit goes as before. The account is shared, so the reconcile
compares its intraday quantity with every live trader's real positions together, and a difference counts only when it
is still there at the next reconcile (60 s later). An earlier day's real position (the backend was down at 15:20) is
booked at Upstox's own square-off price from its trade history when those trades match (equity only; F&O stays the
1-minute-bar estimate). Keep your own intraday trades in the same shares out of the engine's account: it cannot tell
them apart. All of this is tested only against a made-up Upstox.

## Run it

**Docker** (the data in MongoDB Atlas):

```bash
cp .env.example .env    # BACKEND_API_KEY, MONGODB_URL (Atlas), ML_SERVER_URL, ANTHROPIC_API_KEY
docker compose up -d --build
curl http://127.0.0.1:9400/health
```

`docker compose logs -f market-agent` follows the log; `docker compose down` stops it (the data stays in Atlas). The
API listens on `127.0.0.1:9400` only. An ML server on
the same machine is `ML_SERVER_URL=http://host.docker.internal:<port>`, and it must listen on Docker's bridge address
(`--host 172.17.0.1`), not on `127.0.0.1`. In Docker, Claude needs `ANTHROPIC_API_KEY`: `ant auth login` signs in
this machine only and is not copied into containers.

**On a server** (HTTPS in front, e.g. Oracle Cloud's free tier in Mumbai): `docker-compose.server.yml` adds Caddy
for a free, self-renewing certificate; `deploy/ORACLE.md` walks through it step by step.

**On Render's free plan** a service sleeps after 15 minutes without requests, and the traders, schedules and alerts
stop with it. The backend therefore calls its own public `/ping` every 10 minutes (`KEEP_AWAKE_MINUTES`), through the
address Render gives it (`RENDER_EXTERNAL_URL`), so the call counts as a visit; `/health` shows it under `keep_awake`.
It cannot wake a service that is already asleep (after a Render restart the first request does). Render's 750 free
hours a month cover one service running all month (744 hours), not two.

**The database: MongoDB Atlas only.** Every model in `app/db.py` is a collection (`app/mongo.py` runs the backend's
SQLAlchemy statements on MongoDB; there is no SQL database). The connection string from Atlas -> Connect -> Drivers
goes in `MONGODB_URL` (or `MONGODB_URI`), in `.env` or the host's environment (Render -> Environment); the database is
the one named in it, else `MONGODB_DB` (or `MONGODB_DB_NAME`, default `market_agent`). Without it the backend does not
start. Atlas -> Network Access must let the backend in (Render has no fixed address: `0.0.0.0/0`, the password then
protects it). Nothing has to be made in Atlas by hand: at every start the backend checks the database and makes it
when it is missing, with every collection and index. The log says which ("did not exist: made it now" or "found"),
and `/health` shows `"database_kind": "mongodb"` and the check under `database_setup`.

Only one backend per database may run the background work (schedules, alerts, paper orders, the traders): any
other backend on the same database gets `SCHEDULER_ENABLED=off`. Schedules are claimed safely by several backends,
but the traders and the paper portfolios' locks are per process. Times are kept to the millisecond (MongoDB's
precision).

**Without Docker** (`MONGODB_URL` in `.env` as above):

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
TEST_MONGODB_URL=mongodb://127.0.0.1:27018 .venv/bin/python -m pytest -q
```

The tests use fakes for Yahoo, the news, the ML server and the LLM, so they make no network calls. They need a MongoDB
server in `TEST_MONGODB_URL` (each run uses, then drops, a database of its own; never point it at Atlas):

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
  check, walk-forward, weekly and monthly bars, chart patterns, events, fundamentals and sentiment;
- the paper-trading fixes of 16 Dec (`tests/test_paper_fixes.py`): swing rows and the reconcile, Resume and capital
  changes, model answers per bar size, futures looked up again, the portfolio's daily loss ending at midnight, removed
  strategies after a restart, live facts in exit rules, the first bar after an entry, auto-pause by version, the move
  after a target, the bootstrap chance of ending down, and the replay's market, contracts and limit fills;
- the fixes after the outside review of 16 Dec (`tests/test_review_fixes.py`): a paper-only server (the strict
  real-money switch, no real broker, no live permission), the portfolio limits checked again right before every entry
  order (resting, in-flight and swing entries counted), the bar caches pruned, and earlier bars fetched when a
  strategy's indicators or the models need more history than 21 days of 1-minute bars give;
- the live feed in the trader (`tests/test_live_feed.py`): full-mode messages decoded, the traders' instruments
  subscribed, switched and dropped on the dashboards' connection, quotes from the feed with REST for the rest, a wake on
  each trade of a position (at most twice a second), and stops and resting limits touched between two looks filled at
  their level;
- fast scans (`tests/test_speed.py`): a bar finished once its last minute is in, the feed's finished minutes kept,
  merged after REST's and checked against them, the scan right after a minute ends and the loop waking for it, kept
  direction models scored (and trained again after a restart, a new day, or on an older ML server), the wait for this
  bar's model answer, the faster indicators giving the same values, the dynamic shortlist and the speed figures.
- replay and backtest accuracy (`tests/test_replay_accuracy.py`): the market tape as of each moment, India VIX, official
  closes, every session in Sharpe and Sortino, a leak blocking "validated", each exit order's brokerage, the new stop in
  the bar that moves the target, the standard-size rule for saved verdicts, replays taking daily candles and VIX, live
  first, a day teaching once, and the live-vs-backtest and replay-vs-live comparisons.
- indicators against reference calculations (`tests/test_indicator_reference.py`): 43 TA-Lib series recorded at
  1,810 checkpoints (`tests/data/talib_reference.json`; TA-Lib itself is not needed), TradingView's formulas and the
  indicators' definitions on 5- and 1-minute bars, every one of the 104 indicators checked against something, every
  output free of look-ahead and infinities and within its range, the 21 candlestick patterns on textbook bars and near
  misses, the longer charts against a plain regrouping, the warm-up rules, and the research analysis = the engine.
- the built-in strategies (`tests/test_builtin_strategies.py`): each rule against its description, the short side as the
  long side's mirror, no look-ahead and sound levels in a backtest, the verdict's thresholds (walk-forward and the best
  5% included) and the description refresh; with the swing warm-up, the session lengths, the F&O STT and the backtest's
  charges check in the indicator, engine and replay-accuracy tests.
- the retraining pipelines (`tests/test_pipelines.py`): promote, keep and retire on held-out data for the pooled
  direction model and the Nifty models, waiting for the ML server's update, heavy runs kept out of market hours, the
  schedule, switching a model off, FinBERT on labelled headlines, the bandit's walk-forward check, live calls scored at
  their own horizon and drift, the live trader using each champion and falling back (never in a replay), Kronos' clock
  times and fine-tuned weights, the trade-outcome challenger judged on the newest trades (at most the 500 the ML server
  scores at once), and the routes.
- extended live paper trading (`tests/test_paper_run.py`): the walk through a gap's 1-minute bars, a stop hit while
  blind, the square-off with no price, a pending price put right later (the day's report and a restart with it), a
  position left open by a restart, the watch's minutes and its alerts (a data gap, a refused token, a stuck loop, a
  restart), the session summary, the verdict, the scorecard keeping gap and pending trades apart, the replay checks
  and the routes.
- AI-enhanced against traditional (`tests/test_versus.py`): the arms' settings, the learner and the trade-outcome
  model deciding each day from earlier days only, scores weighted by size, a selective filter beating its placebo and
  a blind one not, a layer that changes the trades helping only when they are better, the verdict saying when the AI
  arm still loses, the models' hook in the backtest, the arms end to end, the live record and the routes.
- continuous optimisation (`tests/test_optimize.py`): a change chosen on the older sessions and checked on the newest,
  fewer trades not counted as better trades (random drops of a losing strategy's trades improve its days, not its
  trades), too few sessions or trades deciding nothing, the menu only offering changes the strategy language carries,
  a run backtesting every change on the same bars, a passed change becoming the next version and rolled back when its
  live trades do worse, a change only proposed during a paper run or on a real-orders server and then applied or undone
  by hand, the evening schedule, and the routes.
- real orders (`tests/test_real_orders.py`, a made-up Upstox in memory): the global kill switch and a revoked
  permission closing a real position at Upstox, a paper position never sent there, a paper-only server never booking a
  real position on paper, "closed in Upstox", a restart keeping today's stop (or taking its fill as the exit) and
  selling a limit that filled meanwhile, part fills of limit and market orders, a limit filled past its stop closed
  again, `modify_order` and a failed stop move, manual exits that did not (all) go through, a stop that filled before
  the exit, `settle`, the reconcile of real positions only, earlier-day orders and the wait after a failed scale-out;
  exits never larger than what Upstox holds (an outside close booked at its trade price, or nothing sent), a part exit
  refused, another trader's shares in the same account, the account-wide reconcile that counts a difference seen twice,
  an earlier day's price from Upstox's trade history (or the estimate when it does not match, and for F&O), and reading
  Upstox's trade answers.
- the single strategy (`tests/test_atps.py`, and its two rows in `tests/test_builtin_strategies.py`): every rule
  against reference calculations bar by bar and the sale as the buy's mirror; the settings held to it (a stricter one
  kept, nothing changed with the switch off); the quality score with the AI behind it, against it, silent or not asked,
  a reward under 2:1, stale and missing candles; the backtest's stop entry and fixed plan; stop entries in a replay
  and on live paper (crossed, crossed between two looks, run out, cancelled, never moved); another strategy's signal
  refused, a stop never moved further away, a losing streak only proposed, the optimizer never applying; the route;
  a replayed day end to end; the 3rd loss in a row cancelling a waiting stop entry at once (not at the next scan) and
  the next day trading again; entries waiting to fill counted toward the day's trades; real orders shut with
  `SINGLE_STRATEGY` on and off; the backtest deciding a stop entry at its trigger as the trader does; and a replayed
  stop entry watched through its last minute (as the backtest checks all its bars).
- the strategy research (`tests/test_discovery.py`): v1.0's rules unchanged; candidates' parameters made consistent
  (charts that divide evenly, no target under 1:2); the portfolio's risk limits (best quality first, open positions,
  losses in a row, trades a day, cooling off, cash, sector) and breaches; numbers in % of the capital over every
  session; a seeded search and its random fallback; the Nifty 50 by default; no candidate when validation fails, with
  the out-of-sample sessions touched only by v1.0's baseline; a candidate only when every gate passes (random entries
  doing better fail it, and the report says which gate); too few sessions; the deflated Sharpe; random entries; each
  AI model judged before the out-of-sample sessions, the consensus weighted on training only, and too few trades not
  judged; leave-one-out with the quality score off; shadow paper, approval, rollback and the next version's label;
  a failed shadow test; the rules locked against edits; a trader trading only a validated version, and the gate's
  switches; a replay priced as the backtest.
- the P3 research (`tests/test_p3_research.py`, on synthetic markets; the model tests skip without
  `requirements-research.txt`):
  - the import refusing unsafe archives (paths, links, oversized files) and checking every file;
  - cleaning counted;
  - splits found by price and volume but not crashes, and 1-minute bars scaled to the adjusted daily ones;
  - the forward bars locked, and a changed frozen file refused;
  - 5-minute bars aligned to 09:15;
  - a back-adjusted futures roll and a point-in-time universe;
  - every feature unchanged when later bars are cut off;
  - sector strength without the stock itself;
  - the barriers: target first, both on one bar = stop, a gap fills at the open, time exits, slippage, charges, one
    trade at a time;
  - Benjamini-Hochberg as in the textbook;
  - clustered t from sums;
  - SPA / PBO on noise and on an edge;
  - the library's 58 rules and 174 tests;
  - discovery finding a planted edge and finding nothing in noise;
  - purged folds, and the HMM filter never reading later days;
  - the models learning nothing from noise;
  - nothing in `app/research` able to trade.

## Not built yet

These are marked `cannot` or `partial` in the default agent's requirements:
- An intraday edge: intraday forecasts and their validation exist, but no model has passed it yet; nor has any of the
  built-in strategies on a year of real bars (Phase 6: before charges and slippage they make about what random entries
  make, so the charges decide), nor the pooled intraday direction model (Phase 7: right slightly more often than the
  base rate, but its probabilities are no better than it). With the AI layers (Phase 9), or after the optimizer's changes (Phase 10), they lose less, not nothing.
- Continuous futures history across contracts (Upstox gives only the current contract's history), so no full
  prediction for MCX or currency futures.
- Exchange data shown to clients or the public needs an exchange licence (an authorised vendor such as TrueData):
  a broker's API data is for the account holder's own use.
- Portfolio analysis of a real (broker) portfolio; the paper portfolios are virtual.
- FinGPT.
- Cumulative volume delta and order-flow footprints (need tick data with the aggressor side).
- Fine-tuning Kronos or Chronos on trades (needs a GPU); the trader tracks how often each model was right instead.
- Real orders tested on a real account (the Upstox broker exists but has not placed one); swing trading is paper only.
- A single strategy that makes money: ATPS loses on real bars, and the research (above) found no version that
  passes its gates, so no agent trades it by itself (`REQUIRE_VALIDATED_STRATEGY`). Its trend chart's 200 EMA starts on the 4,000 bars a chart keeps (about 330 hourly bars for stocks, 265
  15-minute bars for the index), not on years of history. A replay with the models off rejects every ATPS signal (the
  AI validation is mandatory); the backtest leaves the AI part out instead.
- Inflation and RBI figures themselves: the calendar has their dates (to stop trades around them), not the numbers.
  The Budget 2027 date is not in it yet (add it on the Events page once announced).
- Reading financial reports: fundamentals come from Yahoo's reported figures, not the filings.
- Global markets (left out by choice: Indian markets only).

Yahoo Finance and Google News suit a proof of concept, but their terms limit commercial use. A licensed provider plugs
in by implementing the four methods of `MarketData` in `app/market/data.py`.
