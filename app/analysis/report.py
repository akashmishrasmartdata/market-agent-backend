"""
The final market prediction: the specialists' results combined by rules in code (never by the LLM), the way the
Recommendation and Risk agents of the design decide.

- Up-probability: the price models' (Kronos, Chronos-2 ensemble) and the direction models' (LightGBM, XGBoost)
  probabilities, each pulled halfway to 50% when its backtest did not beat its baseline.
- Direction: bullish / bearish only when that probability and the expected move agree; else sideways.
- Confidence: one point each for price models beating the random walk, direction models beating their baseline, and
  most signals (technical, news, price models, direction models) pointing the same way; minus one for high risk and
  for rising volatility. 3+ = high, 2 = medium, else low.
- Signal: only when the confidence reaches the agent's minimum (guardrails); paper only, never an order.
"""

from __future__ import annotations

import math
from typing import List, Optional

CONFIDENCE_RANK = {"low": 0, "medium": 1, "high": 2}
Z90 = 1.2816


def _r(x: Optional[float], d: int = 2) -> Optional[float]:
    return None if x is None else float(round(float(x), d))


def price_text(x: Optional[float], currency: str = "INR") -> str:
    """A price as people in India write it: 125430.5 -> "₹1,25,430.50" (points, currency "", have no ₹)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    whole, frac = f"{abs(float(x)):.2f}".split(".")
    head, groups = whole[:-3], [whole[-3:]]
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    sign = "₹" if currency == "INR" else (f"{currency} " if currency else "")
    return ("−" if x < 0 else "") + sign + ",".join(groups) + "." + frac


def _sign(x: Optional[float], dead: float = 0.0) -> int:
    if x is None or abs(x) <= dead:
        return 0
    return 1 if x > 0 else -1


def combine(
    *,
    symbol: str,
    name: str,
    currency: str,
    as_of: str,
    unit: str = "",
    last_close: float,
    horizon_days: int,
    target_date: str,
    forecast: dict,
    direction: Optional[dict],
    technical: dict,
    sentiment: Optional[dict],
    risk: dict,
    min_confidence: str = "medium",
) -> dict:
    ens = forecast.get("ensemble") or {}
    final = ens.get("final") or {}
    if not final:
        raise ValueError("no price model answered, so there is no forecast to report")
    best_skill = (ens.get("backtest") or {}).get("best_skill")
    price_beats = best_skill is not None and best_skill > 0.02
    p_price = float(final["prob_up"])
    parts = [0.5 + (p_price - 0.5) * (1.0 if price_beats else 0.5)]
    dir_edge = None
    p_dir = None
    if direction and direction.get("ensemble"):
        p_dir = float(direction["ensemble"]["prob_up"])
        dir_edge = direction["ensemble"].get("edge")
        parts.append(0.5 + (p_dir - 0.5) * (1.0 if (dir_edge or 0) > 0.02 else 0.5))
    p_up = sum(parts) / len(parts)
    exp_ret = float(final["expected_return"])
    if p_up >= 0.55 and exp_ret > 0.002:
        label, sign = "bullish", 1
    elif p_up <= 0.45 and exp_ret < -0.002:
        label, sign = "bearish", -1
    else:
        label, sign = "sideways", 0

    dir_beats = dir_edge is not None and dir_edge > 0.02
    signals = {
        "technical": _sign(technical.get("score"), 0.1),
        # The same dead zone as the news label (positive above +0.15, negative below -0.15).
        "news": _sign((sentiment or {}).get("score"), 0.15) if sentiment else None,
        "price_models": _sign(p_price - 0.5, 0.03),
        "direction_models": _sign(p_dir - 0.5, 0.03) if p_dir is not None else None,
    }
    # Models that did not beat their baseline in the backtest are shown but do not count as agreeing evidence.
    unproven = {k for k, beats in (("price_models", price_beats), ("direction_models", dir_beats)) if not beats}
    available = {k: v for k, v in signals.items() if v is not None and k not in unproven}
    agreeing = [k for k, v in available.items() if sign != 0 and v == sign]

    points, why = 0, []
    if price_beats:
        points += 1
        why.append(f"price models beat the random walk in the backtest (best skill {best_skill:+.2f})")
    else:
        why.append("price models did not beat the random walk in the backtest" + (f" (best skill {best_skill:+.2f})" if best_skill is not None else ""))
    if dir_beats:
        points += 1
        why.append(f"direction models beat their baseline by {100 * dir_edge:.1f} points")
    elif dir_edge is not None:
        why.append(f"direction models were not better than their baseline (edge {100 * dir_edge:+.1f} points)")
    left_out = sorted(k for k in unproven if signals[k] is not None)
    counted = f" (not counted: {', '.join(left_out)})" if left_out else ""
    if sign != 0 and len(agreeing) >= max(2, math.ceil(0.75 * len(available))):
        points += 1
        why.append(f"{len(agreeing)} of {len(available)} signals point {label}: {', '.join(agreeing)}{counted}")
    elif sign != 0:
        why.append(f"signals disagree: only {len(agreeing)} of {len(available)} point {label}{counted}")
    if risk.get("risk_level") == "high":
        points -= 1
        why.append("risk level is high")
    if risk.get("volatility_regime") == "rising":
        points -= 1
        why.append("volatility is rising")
    confidence = "high" if points >= 3 else "medium" if points == 2 else "low"
    if label == "sideways" and confidence == "high":
        confidence = "medium"

    if CONFIDENCE_RANK[confidence] < CONFIDENCE_RANK.get(min_confidence, 1):
        signal = f"No signal: confidence {confidence} is below the minimum ({min_confidence})"
    elif label == "sideways":
        signal = "No clear edge: wait / hold (paper)"
    else:
        signal = f"{label.upper()} bias (paper trading only)"

    support, resistance = technical.get("support"), technical.get("resistance")
    if label == "bullish":
        invalidation = f"a close below support {price_text(support, currency)}"
    elif label == "bearish":
        invalidation = f"a close above resistance {price_text(resistance, currency)}"
    else:
        invalidation = f"a close outside {price_text(support, currency)} to {price_text(resistance, currency)}"

    # Range from the instrument's own volatility (10th-90th percentile over the horizon), next to the models' range:
    # in backtests the models' ranges are often too narrow (see inside_band).
    vol = risk.get("volatility_60d_annual") or risk.get("volatility_20d_annual") or 0.0
    spread = Z90 * vol * math.sqrt(horizon_days / 252)
    hist_low, hist_high = last_close * math.exp(-spread), last_close * math.exp(spread)
    coverage = [m["backtest"]["inside_band"] for m in forecast.get("models", []) if m.get("status") == "ok" and m.get("backtest")]
    avg_coverage = sum(coverage) / len(coverage) if coverage else None

    period = f"next trading day ({target_date})" if horizon_days == 1 else f"next {horizon_days} trading days (to {target_date})"
    table = [
        ["Instrument", f"{name} ({symbol})"],
        ["Current price", f"{last_close:,.2f} {currency} {unit}".strip() + f" (close of {as_of})"],
        ["Predicted close", f"{final['likely']:,.2f}"],
        [
            "Price models in the backtest",
            "not tested" if best_skill is None
            else f"beat 'no change' (best skill {best_skill:+.2f})" if price_beats
            else f"did not beat 'no change' (best skill {best_skill:+.2f}): treat the predicted close as a rough guide",
        ],
        ["Expected range (models, 10-90%)", f"{final['low']:,.2f} - {final['high']:,.2f}"],
        ["Expected range (own volatility, 10-90%)", f"{hist_low:,.2f} - {hist_high:,.2f}"],
        ["Expected movement", f"{100 * exp_ret:+.2f}%"],
        ["Market direction", label],
        ["Probability of upward movement", f"{100 * p_up:.0f}%"],
        ["News sentiment", (sentiment or {}).get("label", "not available")],
        ["Technical sentiment", technical.get("sentiment", "not available")],
        ["Support level", f"{support:,.2f}" if support is not None else "-"],
        ["Resistance level", f"{resistance:,.2f}" if resistance is not None else "-"],
        ["Risk level", risk.get("risk_level", "-")],
        ["Model confidence", confidence],
        ["Signal", signal],
        ["Prediction period", period],
    ]
    return {
        "symbol": symbol,
        "name": name,
        "currency": currency,
        "unit": unit,
        "as_of": as_of,
        "horizon_days": horizon_days,
        "target_date": target_date,
        "last_close": _r(last_close, 4),
        "predicted_close": _r(final["likely"], 4),
        "range_models": [_r(final["low"], 4), _r(final["high"], 4)],
        "range_volatility": [_r(hist_low, 4), _r(hist_high, 4)],
        "expected_return": _r(exp_ret, 6),
        "prob_up": _r(p_up, 4),
        "direction": label,
        "confidence": confidence,
        "signal": signal,
        "invalidation": invalidation,
        "support": support,
        "resistance": resistance,
        "signals": signals,
        "why": why,
        "models": {
            "price": {
                "weights": ens.get("weights"),
                "weight_basis": ens.get("weight_basis"),
                "best_skill_vs_random_walk": best_skill,
                "band_coverage_in_backtest": _r(avg_coverage, 3),
                "prob_up": _r(p_price, 4),
                "per_model": [
                    {"model": m["model"], "status": m["status"], "likely": (m.get("final") or {}).get("likely"), "skill": (m.get("backtest") or {}).get("skill")}
                    for m in forecast.get("models", [])
                ],
            },
            "direction": None
            if not direction
            else {"prob_up": _r(p_dir, 4), "edge": dir_edge, "per_model": [{"model": m["model"], "prob_up": m["prob_up"], **m["backtest"]} for m in direction.get("models", [])]},
        },
        "table": table,
        "disclaimer": "Model output for research and paper trading only, not investment advice. Markets can move outside every range shown.",
    }


def summary_lines(report: dict) -> List[str]:
    return [f"{k}: {v}" for k, v in report["table"]]
