"""
Trade intelligence: the NIFTY options trial's permanent record and what is learnt from it (the owner's spec of
24 Dec 2026, "Trade Intelligence, Historical Analytics & Strategy Learning Engine").

- store.py: the MongoDB collections (one a kind of record), their indexes, idempotent writes; a memory store for tests.
- snapshot.py: the market at a moment, point in time (only what was known then): NIFTY futures / spot / VIX and their
  levels, the NIFTY 50's members and breadth, sector indices, the futures' indicators on every timeframe, the 13
  intelligence engines, the option chain, news sentiment, global markets and the economic calendar.
- recorder.py: the recording loop (market hours, whether or not a strategy is on) and the trial's records (signals,
  rejected signals, trades, legs, events, premium marks), written in the background: a failure never blocks trading.
- records.py: how a trade, a leg, a signal and a day are kept; the post-trade analysis (observations, never causes).
- analytics.py, dataset.py: performance with sample sizes and uncertainty; versioned, leakage-checked ML datasets.

Research only: nothing here trades, changes a strategy's rules or reads into the trading decisions.
"""
