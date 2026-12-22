"""
Supply and demand engine: zones where the price based (a few small bars) and then left fast (a departure bar of at
least `departure` ATR): demand under the price (a base before a rise), supply over it (a base before a fall). The
detector is the registry's "supply_demand" (nearest zones, distance in ATR, inside or not, fresh = not visited yet);
this engine reads it into the snapshot and adds a zone strength.
"""

from __future__ import annotations

from typing import Dict, Optional

from ..trading.indicators import Frame
from .base import EXACT, ALL, C, I, Module, val

PARAMS = {"departure": 1.5, "base_bars": 3}


def _zone(f: Frame, i: int, side: str) -> Optional[dict]:
    lo, hi = val(f, "supply_demand", PARAMS, f"{side}_low", i, 2), val(f, "supply_demand", PARAMS, f"{side}_high", i, 2)
    if lo is None or hi is None:
        return None
    fresh = bool(val(f, "supply_demand", PARAMS, f"{side}_fresh", i))
    dist = val(f, "supply_demand", PARAMS, f"{side}_dist", i, 2)
    inside = bool(val(f, "supply_demand", PARAMS, f"in_{side}", i))
    # Strength 0-3: fresh (never revisited), close (within 1 ATR), the price reacting there now.
    strength = int(fresh) + int(dist is not None and dist <= 1) + int(inside)
    return {"low": lo, "high": hi, "fresh": fresh, "distance_atr": dist, "inside": inside, "strength": strength}


def read(f: Frame, i: int) -> dict:
    return {"demand": _zone(f, i, "demand"), "supply": _zone(f, i, "supply"),
            "definition": "v1.0: a base of up to 3 bars before a departure bar of 1.5 ATR or more"}


def features(f: Frame, i: int) -> Dict[str, Optional[float]]:
    g = lambda out: val(f, "supply_demand", PARAMS, out, i)  # noqa: E731
    return {"sd_demand_dist": g("demand_dist"), "sd_supply_dist": g("supply_dist"), "sd_in_demand": g("in_demand"), "sd_in_supply": g("in_supply"),
            "sd_demand_fresh": g("demand_fresh"), "sd_supply_fresh": g("supply_fresh")}


def rule(side: str) -> dict:
    if side == "long":  # at (or just over) demand, not inside supply
        return ALL(C(I("supply_demand", "demand_dist", **PARAMS), "lte", 0.5), C(I("supply_demand", "in_supply", **PARAMS), "is_not"))
    return ALL(C(I("supply_demand", "supply_dist", **PARAMS), "lte", 0.5), C(I("supply_demand", "in_demand", **PARAMS), "is_not"))


MODULE = Module(
    id="supply_demand", label="Supply and demand", version="1.0", quality=EXACT,
    description="Demand zones (a base before a rise) and supply zones (a base before a fall): nearest of each, distance, fresh or "
                "visited, the price inside or not, and a 0-3 strength.",
    read=read, features=features, rule=rule,
    rule_text={"long": "within 0.5 ATR of a demand zone and not inside a supply zone", "short": "within 0.5 ATR of a supply zone and not inside a demand zone"},
    indicators=("supply_demand",), warmup=140,
)
