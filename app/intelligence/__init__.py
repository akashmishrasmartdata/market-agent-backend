"""
Universal Trading Intelligence Engine: the permanent market-analysis layer under every strategy.

    market data (1-minute bars, live feed) -> every timeframe built from them (finished bars only) ->
    the engines (market structure, smart money, fair value gaps, liquidity, volume profile, price action, candle and
    chart patterns, support / resistance, supply / demand, order flow, regime, options) -> one snapshot ->
    the strategy (its own rules and indicators, and how it uses each engine) -> the outcome model -> risk -> paper trade

Market intelligence says what the market is doing; a strategy decides when a trade is valid. A new strategy names its
rules and indicators and chooses, per engine, context / confirmation / mandatory / research only; it never has to
re-implement the analysis. Importing this package registers the engines' detectors in the indicator registry.
"""

from . import (candlestick, chart_patterns, fair_value_gap, liquidity, market_regime, market_structure, options_intelligence,  # noqa: F401
               order_flow, price_action, smart_money, supply_demand, support_resistance, volume_profile)
