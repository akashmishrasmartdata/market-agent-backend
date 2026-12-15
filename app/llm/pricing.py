"""
Price per million tokens, for the agent's budget (Anthropic first-party rates, Nov 2026; OpenAI list prices; local
Ollama models cost nothing). An unknown model is priced like the most expensive known one, so a budget never
under-counts. Cache writes cost 1.25 x input (5-minute cache).
"""

from __future__ import annotations

from .base import Usage

# model -> (input, output, cache read) in USD per million tokens
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "gpt-4o": (2.50, 10.00, 1.25),
    "gpt-4o-mini": (0.15, 0.60, 0.075),
    "gpt-4.1": (2.00, 8.00, 0.50),
}
FALLBACK = (10.00, 50.00, 1.00)


def cost_usd(provider: str, model: str, usage: Usage) -> float:
    if provider == "ollama":
        return 0.0
    price_in, price_out, price_cache = PRICES.get(model, FALLBACK)
    return (
        usage.input_tokens * price_in
        + usage.output_tokens * price_out
        + usage.cache_read_tokens * price_cache
        + usage.cache_write_tokens * price_in * 1.25
    ) / 1_000_000
