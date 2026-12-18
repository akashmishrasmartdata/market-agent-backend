"""
Triple-barrier labelling (P3.3): what a trade taken on a signal would have done, net of every charge.

* The signal is read at the close of bar i of the entry chart; the trade enters at the open of the next bar, plus
  slippage (worse for the trader), between 09:30 and 14:45 IST.
* Barriers, all pre-registered (BARRIERS): a stop and a target at multiples of the entry chart's ATR at the signal,
  and a time limit (a number of bars, or the session's exit at 15:20).
* The path is walked on the finest bars there are (1-minute when the store has them): the first bar to reach the
  stop or the target decides; a bar that reaches both counts as the stop (the worse case); a bar that opens beyond the
  stop fills at its open (worse than the stop); the target fills at the target; the time limit exits at the close of
  the last bar, with slippage.
* Size: the trader's rules (0.5% of ₹10 lakh at risk, at most 10% of the capital in one position) or one lot (index
  futures research); charges from app.trading.costs for the segment (brokerage, STT, exchange, SEBI, stamp duty, GST).
* Label: +1 target first, -1 stop first, 0 time limit; net and gross result in R (the money risked at the stop),
  MFE / MAE in R, bars held, charges in R.
* sequential=True: one trade at a time per instrument and rule (a signal while a trade is open is skipped), as the
  trader would.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from app.trading import costs

from .features import Features
from .store import IST_OFFSET, Bars

CAPITAL = 1_000_000.0
RISK_PCT = 0.5
POSITION_PCT = 10.0
ENTRY_FROM = 9 * 60 + 30
ENTRY_UNTIL = 14 * 60 + 45
EXIT_AT = 15 * 60 + 20
BASE_SLIPPAGE_BPS = 3.0  # a side, as the backtest
REASONS = {1: "target", -1: "stop", 0: "time"}


@dataclass(frozen=True)
class Barrier:
    name: str
    stop_atr: float
    target_atr: float
    hold_bars: Optional[int]  # entry-chart bars; None = until 15:20

    def text(self) -> str:
        hold = f"{self.hold_bars} bars" if self.hold_bars else "the session's end (15:20)"
        return f"stop {self.stop_atr:g} ATR, target {self.target_atr:g} ATR (1:{self.target_atr / self.stop_atr:g}), held at most until {hold}"


# Pre-registered: the least reward to risk is 1:2 (the spec's), so none of these weakens a risk rule.
BARRIERS: Dict[str, Barrier] = {
    "A": Barrier("A", 1.5, 3.0, 12),
    "B": Barrier("B", 2.0, 4.0, 36),
    "C": Barrier("C", 3.0, 6.0, None),
}


def slippage_bps(value_cr: float) -> float:
    """A side, by liquidity (median daily traded value, crore): the less traded, the wider the spread paid."""
    if not np.isfinite(value_cr):
        return 8.0
    if value_cr >= 100:
        return BASE_SLIPPAGE_BPS
    if value_cr >= 25:
        return 5.0
    if value_cr >= 5:
        return 8.0
    return 15.0


COLS = ("i", "t_signal", "t_entry", "t_exit", "side", "entry", "stop", "target", "exit", "label", "bars", "qty", "gross", "charges", "net",
        "risk_rupees", "r", "gross_r", "mfe_r", "mae_r", "cost_r", "slip_bps", "tag")


def empty() -> Dict[str, np.ndarray]:
    return {k: np.zeros(0) for k in COLS}


def label(f: Features, path: Bars, idx: np.ndarray, side: int, spec: Barrier, segment: str = "equity_intraday", lot: int = 1,
          sizing: str = "risk", sequential: bool = True, slip_bps: Optional[np.ndarray] = None, capital: float = CAPITAL,
          tags: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """The trades of signals at entry-chart bars `idx` (ascending), each a dict column of COLS. tags: a number per
    signal carried to its trade (default: the entry's IST day)."""
    b = f.bars
    mins = b.minutes
    out = {k: [] for k in COLS}
    if not len(idx) or not path.n:
        return empty()
    pday = path.day
    pmin = path.minute
    psid = np.cumsum(np.r_[0, (np.diff(pday) != 0).astype(int)])
    last_ok = np.full(int(psid[-1]) + 1, -1)
    okb = np.flatnonzero(pmin < EXIT_AT)
    last_ok[psid[okb]] = okb  # the last bar of each session that starts before 15:20 (indices ascend)
    last_ok = last_ok[psid]
    last_exit = -1
    for pos, i in enumerate(np.asarray(idx, dtype=np.int64)):
        a = f.atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        te = int(b.t[i]) + mins * 60
        if te < last_exit:
            continue
        emin = ((te + IST_OFFSET) % 86400) // 60
        if emin < ENTRY_FROM or emin > ENTRY_UNTIL:
            continue
        p0 = int(np.searchsorted(path.t, te))
        if p0 >= path.n or pday[p0] != b.day[i] or path.t[p0] - te >= mins * 60:
            continue
        end_t = te + spec.hold_bars * mins * 60 if spec.hold_bars else None
        # the path bars of the trade: same session, starting before 15:20 and before the time limit
        pe = int(last_ok[p0])
        if end_t is not None:
            pe = min(pe, int(np.searchsorted(path.t, end_t)) - 1)
        if pe < p0:
            continue
        sb = (slip_bps[i] if slip_bps is not None else BASE_SLIPPAGE_BPS) / 1e4
        entry = path.o[p0] * (1 + side * sb)
        stop = entry - side * spec.stop_atr * a
        target = entry + side * spec.target_atr * a
        if stop <= 0:
            continue
        H, L, O = path.h[p0:pe + 1], path.l[p0:pe + 1], path.o[p0:pe + 1]
        if side > 0:
            hit_s = L <= stop
            hit_t = H >= target
        else:
            hit_s = H >= stop
            hit_t = L <= target
        ks = int(np.argmax(hit_s)) if hit_s.any() else 10**9
        kt = int(np.argmax(hit_t)) if hit_t.any() else 10**9
        if ks <= kt and ks < 10**9:
            k, lab = ks, -1
            fill = min(stop, O[k]) if side > 0 else max(stop, O[k])
            exit_ = fill * (1 - side * sb)
        elif kt < 10**9:
            k, lab = kt, 1
            exit_ = target
        else:
            k, lab = len(H) - 1, 0
            exit_ = path.c[p0 + k] * (1 - side * sb)
        rpu = abs(entry - stop)
        if sizing == "risk":
            q = min(capital * RISK_PCT / 100 / rpu, capital * POSITION_PCT / 100 / entry)
            qty = int(q // lot * lot)
        else:
            qty = int(lot)
        if qty <= 0:
            continue
        gross = side * (exit_ - entry) * qty
        first, second = ("buy", "sell") if side > 0 else ("sell", "buy")
        ch = costs.charges(segment, first, entry * qty)["total"] + costs.charges(segment, second, exit_ * qty)["total"]
        risk = rpu * qty
        net = gross - ch
        hh, ll = H[:k + 1].max(), L[:k + 1].min()
        mfe = (hh - entry) if side > 0 else (entry - ll)
        mae = (entry - ll) if side > 0 else (hh - entry)
        t_exit = int(path.t[p0 + k]) + path.minutes * 60
        for key, val in (("i", i), ("t_signal", b.t[i]), ("t_entry", te), ("t_exit", t_exit), ("side", side), ("entry", entry), ("stop", stop),
                         ("target", target), ("exit", exit_), ("label", lab), ("bars", k + 1), ("qty", qty), ("gross", gross), ("charges", ch),
                         ("net", net), ("risk_rupees", risk), ("r", net / risk), ("gross_r", gross / risk), ("mfe_r", mfe / rpu), ("mae_r", mae / rpu),
                         ("cost_r", ch / risk), ("slip_bps", sb * 1e4),
                         ("tag", tags[pos] if tags is not None else (te + IST_OFFSET) // 86400)):
            out[key].append(val)
        if sequential:
            last_exit = t_exit
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def matched_random(f: Features, idx: np.ndarray, rng: np.random.Generator, k: int = 1, window: int = 60) -> Tuple[np.ndarray, np.ndarray]:
    """For each signal, k random entries of the same stock at the same time of day on another session within `window`
    sessions either side: the baseline a rule has to beat. Another session, because the session a rule fires in is
    chosen by how that session moves (a random entry earlier on the same day would know it). Returns the entry-chart
    bars (ascending) and, for each, the signal's IST day (the random result is counted on the signal's day)."""
    b = f.bars
    sid, slot = f.sid, f.slot
    ns = int(sid[-1]) + 1 if b.n else 0
    width = int(slot.max()) + 1 if b.n else 0
    table = np.full((ns, max(width, 1)), -1, dtype=np.int64)
    good = slot >= 0
    table[sid[good], slot[good]] = np.flatnonzero(good)
    out, tags = [], []
    for i in np.asarray(idx, dtype=np.int64):
        s, sl = int(sid[i]), int(slot[i])
        lo, hi = max(0, s - window), min(ns - 1, s + window)
        if hi <= lo:
            continue
        for _ in range(k):
            for _try in range(4):
                s2 = int(rng.integers(lo, hi))
                s2 = s2 + 1 if s2 >= s else s2
                j = table[s2, sl] if s2 <= hi else -1
                if j >= 0:
                    out.append(int(j))
                    tags.append(int(b.day[i]))
                    break
    if not out:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    o = np.asarray(out, dtype=np.int64)
    t = np.asarray(tags, dtype=np.int64)
    order = np.argsort(o, kind="stable")
    return o[order], t[order]
