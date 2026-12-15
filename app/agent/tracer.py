"""
Every number in the agent's answer must be traceable to the question or to a tool result of the turn (the same rule as
the SmartAgentic staff agents' tracer). Rounding, thousands separators and fraction <-> percent forms count as the same
number. Small whole numbers (up to 31: days, counts, list positions) and years are always allowed.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Set

NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?")


def _numbers(text: str) -> List[str]:
    return [m.group(0) for m in NUMBER.finditer(text or "")]


def _value(token: str) -> float:
    return float(token.replace(",", "").lstrip("+"))


def _decimals(token: str) -> int:
    t = token.replace(",", "")
    return len(t.split(".", 1)[1]) if "." in t else 0


def source_values(texts: Iterable[str]) -> Set[float]:
    vals: Set[float] = set()
    for t in texts:
        for tok in _numbers(t):
            try:
                v = _value(tok)
            except ValueError:
                continue
            vals.update({v, abs(v), v * 100, abs(v) * 100, v / 100})
    return vals


def untraced(reply: str, sources: Iterable[str]) -> List[str]:
    vals = source_values(sources)
    out: List[str] = []
    for tok in _numbers(reply):
        try:
            v = _value(tok)
        except ValueError:
            continue
        a = abs(v)
        if (a <= 31 and float(a).is_integer()) or (1900 <= a <= 2100 and float(a).is_integer()):
            continue
        tol_round = 0.5 * 10 ** (-_decimals(tok)) + 1e-9
        if any(abs(a - abs(s)) <= max(tol_round, 0.001 * abs(s)) for s in vals):
            continue
        out.append(tok)
    return list(dict.fromkeys(out))


def drop_sentences(reply: str, bad: List[str]) -> str:
    """Last resort: remove the sentences / table rows that hold an untraceable number."""
    if not bad:
        return reply
    pieces = re.split(r"(?<=[.!?])\s+|\n", reply)
    kept = [p for p in pieces if not any(re.search(rf"(?<![\d.]){re.escape(b)}(?![\d])", p) for b in bad)]
    return "\n".join(p for p in kept if p.strip())
