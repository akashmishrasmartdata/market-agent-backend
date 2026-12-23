"""The built-in strategies checked (27 original; the 19 library templates of 22 Dec where noted) (the outside review's phase 6; the two of the single strategy, ATPS, since 17 Dec).

- Each one's rules are its description: every condition of every rule, computed again with the reference calculations
  of tests/indicator_refs.py (no code shared with the trading engine), equals the strategy's own, bar by bar; and the
  entry signals are those conditions together, inside the strategy's session window.
- A strategy that trades both ways sells short on the mirror image of what it buys on (and exits the same way).
- Every built-in that can be backtested runs on bars of its size: no look-ahead, and a stop and target on the right
  sides of every entry.
- The backtest's verdict (validated, unproven, losing, too few) follows its stated thresholds.
- A stored built-in gets the code's fuller description when its rules are still the code's.
The description checks were run as well on real Upstox bars (16 Dec: the last 60 sessions of five Nifty 50 stocks at
each strategy's size, 12 sessions of Nifty futures, 900 daily bars): 996 conditions and signals, no difference.
"""

from __future__ import annotations

import math
import random
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from app.trading import backtest as bt
from app.trading import formula
from app.trading import strategy as strategies
from app.trading.indicators import DAY_MINUTES, Frame
from app.trading.views import IST

from . import indicator_refs as R

NAN = math.nan


def A(x) -> np.ndarray:
    return np.asarray(x, float)


def _pair(a, b):
    a, b = A(a), A(b)
    return a, b, np.isfinite(a) & np.isfinite(b)


def gt(a, b):
    a, b, ok = _pair(a, b)
    with np.errstate(invalid="ignore"):
        return ok & (a > b)


def lt(a, b):
    a, b, ok = _pair(a, b)
    with np.errstate(invalid="ignore"):
        return ok & (a < b)


def gte(a, b):
    a, b, ok = _pair(a, b)
    with np.errstate(invalid="ignore"):
        return ok & (a >= b)


def lte(a, b):
    a, b, ok = _pair(a, b)
    with np.errstate(invalid="ignore"):
        return ok & (a <= b)


def _prev(x):
    return np.r_[NAN, A(x)[:-1]]


def xa(a, b):
    """a crosses above b at this bar: at or below it on the bar before, above it now."""
    a, b = A(a) * np.ones(1), A(b) * np.ones(1)
    return lte(_prev(a), _prev(b)) & gt(a, b)


def xb(a, b):
    a, b = A(a) * np.ones(1), A(b) * np.ones(1)
    return gte(_prev(a), _prev(b)) & lt(a, b)


def btw(a, lo, hi):
    return gte(a, lo) & lte(a, hi)


def yes(a):
    return gt(a, 0.5)


def no(a):
    a = A(a)
    with np.errstate(invalid="ignore"):
        return np.isfinite(a) & (a <= 0.5)


def roc(c, n):
    return [(c[i] / c[i - n] - 1) * 100 if i >= n else NAN for i in range(len(c))]


def higher(t, o, h, l, c, minutes):
    """The bars grouped from 09:15 in steps of `minutes`, and for each bar the index of the last longer bar finished by
    its close (-1: none yet)."""
    groups: dict = {}
    for i in range(len(t)):
        k = (R.ist_day(t[i]), (R.ist_minute(t[i]) - R.OPEN) // minutes)
        groups.setdefault(k, []).append(i)
    keys = sorted(groups)
    hc = [[c[groups[k][-1]] for k in keys], [max(h[i] for i in groups[k]) for k in keys], [min(l[i] for i in groups[k]) for k in keys]]
    step = (t[1] - t[0]) // 60
    idx = []
    for i in range(len(t)):
        day, m = R.ist_day(t[i]), R.ist_minute(t[i])
        done = [j for j, (d, k) in enumerate(keys) if d < day or (d == day and min(R.OPEN + (k + 1) * minutes, R.CLOSE) <= m + step)]
        idx.append(done[-1] if done else -1)
    return hc, idx


def on_bars(x, idx):
    x = A(x)
    return A([x[j] if j >= 0 else NAN for j in idx])


def rolling(x, n, fn):
    """fn of the last n values, this bar's included (NaN until there are n)."""
    x = A(x).tolist()
    return A([fn(x[i - n + 1 : i + 1]) if i >= n - 1 and all(math.isfinite(v) for v in x[i - n + 1 : i + 1]) else NAN for i in range(len(x))])


def ratio(a, b):
    """a / b, nothing where b is 0 (a candle with no range has no shape)."""
    a, b = A(a), A(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
    r[~np.isfinite(r)] = NAN
    return r


def mean(w):
    return sum(w) / len(w)


class Refs:
    """The reference values on one frame's bars, each computed once."""

    def __init__(self, f: Frame):
        self.f = f
        self.t, self.o, self.h, self.l, self.c, self.v = (getattr(f, k).tolist() for k in ("t", "open", "high", "low", "close", "volume"))
        self._cache: dict = {}

    def get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def ema(self, n):
        return self.get(("ema", n), lambda: R.ema(self.c, n))

    @property
    def a14(self):
        return self.get("a14", lambda: R.atr14(self.h, self.l, self.c))

    @property
    def vwap(self):
        return self.get("vwap", lambda: R.vwap_bands(self.t, self.h, self.l, self.c, self.v, 1.0)[0])

    def rvol(self, n=20):
        return self.get(("rvol", n), lambda: R.rvol(self.v, n))

    @property
    def rvol_tod(self):
        return self.get("rvol_tod", lambda: R.rvol_tod(self.t, self.v, 10))

    def dmi(self, n=14):
        return self.get(("dmi", n), lambda: R.dmi(self.h, self.l, self.c, n))

    def donchian(self, n=20):
        return self.get(("don", n), lambda: R.donchian(self.h, self.l, n))

    @property
    def st_dir(self):
        return self.get("st", lambda: R.supertrend(self.h, self.l, self.c, 10, 3.0))[1]

    @property
    def rsi(self):
        return self.get("rsi", lambda: R.rsi(self.c, 14))

    @property
    def bb(self):
        return self.get("bb", lambda: R.bbands(self.c, 20, 2.0))

    @property
    def obv(self):
        return self.get("obv", lambda: (R.obv(self.c, self.v), R.ema(R.obv(self.c, self.v), 20)))

    @property
    def structure(self):
        return self.get("structure", lambda: R.structure(self.h, self.l, self.c, 3))

    @property
    def squeeze(self):
        def calc():
            bu, _, bl = R.bbands(self.c, 20, 2.0)
            ku, km = R.keltner(self.h, self.l, self.c, 20, 1.5, 20)
            kl = [2 * m - u if R.ok(m, u) else NAN for m, u in zip(km, ku)]
            on = [NAN if not R.ok(a, b) else float(a < b and c > d) for a, b, c, d in zip(bu, ku, bl, kl)]
            fired = [NAN if not i or not R.ok(on[i], on[i - 1]) else float(on[i - 1] == 1 and on[i] == 0) for i in range(len(on))]
            return fired, R.squeeze_momentum(self.h, self.l, self.c, 20)
        return self.get("squeeze", calc)

    def ours(self, ind, out=None, **params):
        """Of the engine's own, for the shapes the reference file does not redo (candlesticks, flags, head and
        shoulders: checked on drawn bars in test_indicator_reference.py and test_patterns.py)."""
        return self.f.get(ind, params, out)


# Each built-in's conditions as its description gives them, in the order its rules list them.
def SPEC(sid: str, r: Refs) -> dict:
    c, o, h, l = r.c, r.o, r.h, r.l
    e9, e20, e21, e50 = r.ema(9), r.ema(20), r.ema(21), r.ema(50)
    if sid in ("atps-stocks", "atps-index"):
        # The single strategy: the trend chart (1h / 15m) and the confirmation chart (15m / 5m) read on their finished bars.
        q = strategies.builtin(sid).quality
        (tc, th, tl), ti = higher(r.t, o, h, l, c, TF_MINUTES[q.trend_tf])
        (cc, ch, cl), ci = higher(r.t, o, h, l, c, TF_MINUTES[q.confirm_tf])
        t21, t50, t200 = (on_bars(R.ema(tc, n), ti) for n in (21, 50, 200))
        c9, c21, c50 = (on_bars(R.ema(cc, n), ci) for n in (9, 21, 50))
        cadx, ctrend, tclose = on_bars(R.dmi(ch, cl, cc, 14)[2], ci), on_bars(R.structure(ch, cl, cc, 3)["trend"], ci), on_bars(tc, ti)
        a, C_, E21, E50 = r.a14, A(c), A(e21), A(e50)
        lo6, hi6, clo6, chi6 = rolling(l, 6, min), rolling(h, 6, max), rolling(c, 6, min), rolling(c, 6, max)
        pull = ratio(rolling(_prev(r.v), 5, mean), rolling(np.r_[[NAN] * 6, A(r.v)[:-6]], 20, mean))  # the pullback's volume, falling
        rng = A(h) - A(l)
        return {"long": [gt(t21, t50), gt(tclose, t200), gt(c9, c21), gt(c21, c50), gt(cadx, 25), gt(ctrend, 0), gt(c, r.vwap),
                         lte(ratio(lo6 - E21, a), 0.25), gt(clo6 - E50, 0), lt(pull, 1), gt(c, o), gte(ratio(C_ - A(l), rng), 0.5),
                         gte(r.rvol(), 1.5), btw(r.rsi, 50, 70), lte(ratio(C_ - E21, a), 1.5)],
                "short": [lt(t21, t50), lt(tclose, t200), lt(c9, c21), lt(c21, c50), gt(cadx, 25), lt(ctrend, 0), lt(c, r.vwap),
                          lte(ratio(E21 - hi6, a), 0.25), gt(E50 - chi6, 0), lt(pull, 1), lt(c, o), gte(ratio(A(h) - C_, rng), 0.5),
                          gte(r.rvol(), 1.5), btw(r.rsi, 30, 50), lte(ratio(E21 - C_, a), 1.5)]}
    if sid == "ema-crossover":
        return {"long": [xa(e9, e21), gt(c, r.vwap), gt(r.rvol(), 1.2)], "short": [xb(e9, e21), lt(c, r.vwap), gt(r.rvol(), 1.2)],
                "long_exit": xb(e9, e21), "short_exit": xa(e9, e21)}
    if sid == "momentum":
        p, m, adx = r.dmi()
        return {"long": [gt(roc(c, 10), 0.6), gt(adx, 25), gt(p, m), gt(r.rvol(), 1.5), gt(c, e20)],
                "short": [lt(roc(c, 10), -0.6), gt(adx, 25), gt(m, p), gt(r.rvol(), 1.5), lt(c, e20)]}
    if sid == "breakout":
        return {"long": [xa(c, r.donchian()[0]), gt(r.rvol(), 1.8), gt(r.dmi()[2], 18)]}
    if sid == "breakdown":
        return {"short": [xb(c, r.donchian()[1]), gt(r.rvol(), 1.8), gt(r.dmi()[2], 18)]}
    if sid == "trend-pullback":
        return {"long": [gt(e20, e50), yes(r.st_dir), lte(l, e20), gt(c, e20), btw(r.rsi, 40, 65)],
                "short": [lt(e20, e50), lt(r.st_dir, 0), gte(h, e20), lt(c, e20), btw(r.rsi, 35, 60)]}
    if sid == "mean-reversion":
        up, _, lo = r.bb
        return {"long": [lt(c, lo), lt(r.rsi, 30), lt(r.dmi()[2], 20)], "short": [gt(c, up), gt(r.rsi, 70), lt(r.dmi()[2], 20)]}
    if sid == "vwap-reclaim":
        return {"long": [xa(c, r.vwap), gt(r.rvol(), 1.5), gt(e9, e21)], "short": [xb(c, r.vwap), gt(r.rvol(), 1.5), lt(e9, e21)],
                "long_exit": xb(c, r.vwap), "short_exit": xa(c, r.vwap)}
    if sid == "opening-range-breakout":
        hi, lo = R.orb(r.t, h, l, r.f.interval, 15)
        return {"long": [xa(c, hi), gt(r.rvol_tod, 1.3)], "short": [xb(c, lo), gt(r.rvol_tod, 1.3)]}
    if sid == "volume-spike":
        z, body = R.volume_z(r.v, 20), R.price(o, h, l, c)["body_pct"]
        return {"long": [gt(z, 3), gt(c, o), gt(body, 60), gt(c, r.vwap)], "short": [gt(z, 3), lt(c, o), gt(body, 60), lt(c, r.vwap)]}
    if sid == "support-resistance":
        piv = [R.pivots(p, "classic") for p in R.prev_day(r.t, o, h, l, c)]
        s1, r1 = [x["s1"] if x else NAN for x in piv], [x["r1"] if x else NAN for x in piv]
        return {"long": [lte(l, s1), gt(c, s1), yes(r.ours("hammer")) | yes(r.ours("bullish_engulfing")) | yes(r.ours("tweezer_bottom"))],
                "short": [gte(h, r1), lt(c, r1), yes(r.ours("shooting_star")) | yes(r.ours("bearish_engulfing")) | yes(r.ours("tweezer_top"))]}
    if sid == "macd-supertrend":
        m, s = R.macd(c, 12, 26, 9)
        return {"long": [xa(m, s), yes(r.st_dir), gt(c, e50)], "short": [xb(m, s), lt(r.st_dir, 0), lt(c, e50)]}
    if sid == "squeeze-breakout":
        fired, mom = r.squeeze
        return {"long": [yes(fired), gt(mom, 0), gt(c, e20)], "short": [yes(fired), lt(mom, 0), lt(c, e20)]}
    if sid == "index-scalp":
        adx = r.dmi()[2]
        return {"long": [xa(e9, e21), gt(c, r.vwap), gt(adx, 20)], "short": [xb(e9, e21), lt(c, r.vwap), gt(adx, 20)]}
    if sid == "index-momentum":
        up, lo = r.donchian()
        return {"long": [xa(c, up), gt(roc(c, 5), 0.1), yes(r.st_dir)], "short": [xb(c, lo), lt(roc(c, 5), -0.1), lt(r.st_dir, 0)]}
    if sid == "ema-volume":
        slope = R.ema_slope(c, r.a14, 21, 5)[1]
        dist = [(x - e) / a if R.ok(e, a) else NAN for x, e, a in zip(c, e21, r.a14)]
        ov, os_ = r.obv
        return {"long": [gt(e9, e21), gt(e21, e50), gt(slope, 0.3), btw(dist, 0, 0.6), gt(c, o), gt(r.rvol(), 1.3), gt(ov, os_), gt(c, r.vwap)],
                "short": [lt(e9, e21), lt(e21, e50), lt(slope, -0.3), btw(dist, -0.6, 0), lt(c, o), gt(r.rvol(), 1.3), lt(ov, os_), lt(c, r.vwap)],
                "long_exit": lt(c, e50), "short_exit": gt(c, e50)}
    if sid == "price-action":
        s = r.structure
        return {"long": [gt(s["trend"], 0), yes(s["bos_up"]), gt(c, r.vwap), gt(r.rvol(), 1.2)],
                "short": [lt(s["trend"], 0), yes(s["bos_down"]), lt(c, r.vwap), gt(r.rvol(), 1.2)],
                "long_exit": yes(s["choch_down"]), "short_exit": yes(s["choch_up"])}
    if sid == "volume-breakout":
        up, lo = r.donchian()
        ov, os_ = r.obv
        bear, bull = R.divergence(h, l, R.obv_from_second(c, r.v), 20)
        return {"long": [xa(c, up), gt(r.rvol_tod, 2), gt(ov, os_), no(bear)], "short": [xb(c, lo), gt(r.rvol_tod, 2), lt(ov, os_), no(bull)]}
    if sid == "mtf-trend":
        (hc, hh, hl), idx = higher(r.t, o, h, l, c, 60)
        e20h, e50h = R.ema(hc, 20), R.ema(hc, 50)
        slope = R.ema_slope(hc, R.atr14(hh, hl, hc), 20, 3)[0]
        up, upslope = on_bars(e20h, idx), on_bars(slope, idx)
        dn = on_bars(e50h, idx)
        return {"long": [gt(up, dn), gt(upslope, 0), xa(e9, e21), gt(r.rvol(), 1.2)], "short": [lt(up, dn), lt(upslope, 0), xb(e9, e21), gt(r.rvol(), 1.2)]}
    if sid == "flag-breakout":
        return {"long": [yes(r.ours("flag", "breakout_up")), gt(r.rvol(), 1.2)], "short": [yes(r.ours("flag", "breakout_down")), gt(r.rvol(), 1.2)]}
    if sid == "head-shoulders":
        return {"long": [yes(r.ours("head_shoulders", "break_up"))], "short": [yes(r.ours("head_shoulders", "break_down"))]}
    if sid == "swing-ema-pullback":
        return {"long": [gt(e20, e50), gt(e50, r.ema(200)), lte(l, e20), gt(c, e20), btw(r.rsi, 40, 60), gt(r.rvol(), 0.9)], "long_exit": lt(c, e50)}
    if sid == "swing-breakout":
        return {"long": [xa(c, r.donchian(55)[0]), gt(r.rvol(), 1.5), gt(r.dmi()[2], 20)]}
    if sid == "positional-trend":
        return {"long": [xa(r.ema(50), r.ema(200)), gt(r.dmi()[2], 20)], "long_exit": lt(c, r.ema(100))}
    if sid == "ai-prediction":  # live facts: known at the last bar only
        last = lambda x: A([NAN] * (len(c) - 1) + [x])  # noqa: E731
        return {"long": [gte(last(0.7), 0.6), gte(last(0.5), 0.3), gt(c, r.vwap)], "short": [lte(last(0.7), 0.4), lte(last(0.5), -0.3), lt(c, r.vwap)]}
    if sid == "news-momentum":
        last = lambda x: A([NAN] * (len(c) - 1) + [x])  # noqa: E731
        ch = R.day_so_far(r.t, o, h, l, c, R.prev_day(r.t, o, h, l, c))["change_pct"]
        return {"long": [gt(last(0.5), 0.3), gt(r.rvol(), 2), gt(c, r.vwap), gt(ch, 1)], "short": [lt(last(0.5), -0.3), gt(r.rvol(), 2), lt(c, r.vwap), lt(ch, -1)]}
    # The strategy trial's two with rules at the close (app/trading/trial.py; the others are written out in trial.py and
    # checked in tests/test_trial.py).
    if sid == "web-ema-20-50":
        return {"long": [xa(e20, e50)], "long_exit": lt(e20, e50)}
    if sid == "web-williams-r2":
        hh, ll = R.highest(h, 2), R.lowest(l, 2)
        wr = [-100 * (a - x) / (a - b) if R.ok(a, b) and a > b else NAN for a, b, x in zip(hh, ll, c)]
        return {"long": [lt(wr, -90)], "long_exit": gt(c, _prev(h)) | gt(wr, -30)}
    raise KeyError(sid)


CTX = {"model_prob_up": 0.7, "model_expected_return_pct": 0.5, "news_sentiment": 0.5}
SIZES = {"1m": 1, "3m": 3, "5m": 5, "15m": 15}
TF_MINUTES = {**SIZES, "30m": 30, "1h": 60}


def daily_bars(seed: int = 3, n: int = 900, price: float = 900.0) -> list:
    """Weekday daily bars [midnight IST, o, h, l, c, v] with trending and ranging stretches."""
    rnd = random.Random(seed)
    out, d, drift = [], date(2023, 1, 2), 0.0
    while len(out) < n:
        if d.weekday() < 5:
            if rnd.random() < 0.04:
                drift = rnd.choice((-1, 0, 1, 1)) * 0.004
            o = R.tick(price * (1 + rnd.gauss(0, 0.004)))
            c = R.tick(o * (1 + drift + rnd.gauss(0, 0.014)))
            hi = R.tick(max(o, c) * (1 + abs(rnd.gauss(0, 0.006))))
            lo = R.tick(min(o, c) * (1 - abs(rnd.gauss(0, 0.006))))
            out.append([float(datetime(d.year, d.month, d.day, tzinfo=IST).timestamp()), o, hi, lo, c, float(int(1e6 * rnd.lognormvariate(0, 0.45)))])
            price = c
        d += timedelta(days=1)
    return out


def frame_for(sd: strategies.StrategyDef, seed: int = 5) -> Frame:
    if sd.swing:
        return Frame(daily_bars(seed), DAY_MINUTES, "SWING")
    m = SIZES[sd.timeframe]
    sessions = {1: 4, 3: 10, 5: 30, 15: 60}[m]
    if sd.quality is not None:  # the single strategy: its trend chart's 200 EMA needs 200 of that chart's bars first
        sessions = {1: 14, 5: 45}[m]
    return Frame(R.nse_bars(seed=seed, sessions=sessions, minutes=m), m, "REF")


# The hours each one trades in, as described: from 09:20 to 15:00 unless its description says otherwise.
WINDOWS = {"opening-range-breakout": ("09:30", "11:00"), "index-scalp": ("09:25", "15:05"), "index-momentum": ("09:30", "15:00"),
           "atps-stocks": ("09:30", "14:45"), "atps-index": ("09:30", "15:00")}


def window(f: Frame, sid: str) -> np.ndarray:
    if strategies.builtin(sid).swing:
        return np.ones(f.n, bool)
    a, b = (int(x[:2]) * 60 + int(x[3:]) for x in WINDOWS.get(sid, ("09:20", "15:00")))
    close = A([R.ist_minute(t) for t in f.t.tolist()]) + f.interval  # a bar's signal comes at its close
    return (close >= a) & (close <= b)


def _clauses(rule: dict) -> list:
    return rule["all"] if "all" in rule else [rule]


# The predefined library's templates (app/intelligence/library.py) read the intelligence engines' own detectors, which
# tests/indicator_refs.py does not compute again: their rules are checked in tests/test_intelligence.py (conditions
# exercised, causal, the engines' own unit tests); the mirror and the backtest checks below cover them too.
from app.intelligence.library import TEMPLATES as _LIBRARY  # noqa: E402

# NIFTY Options 5-Layer also reads the detectors: its own tests are in tests/test_nifty_options.py.
ORIGINAL = [k for k in strategies.BUILTINS if k not in _LIBRARY and k not in strategies.OPTIONS_IDS and not strategies.builtin(k).rotation
            and not strategies.builtin(k).coded]  # the trial's coded ones (trial.py): tests/test_trial.py


@pytest.mark.parametrize("sid", ORIGINAL)
def test_each_rule_is_its_description(sid):
    sd = strategies.builtin(sid)
    f = frame_for(sd)
    spec = SPEC(sid, Refs(f))
    ctx = CTX if sd.live_only else None
    sides = {"long": sd.long_entry, "short": sd.short_entry, "long_exit": sd.long_exit, "short_exit": sd.short_exit}
    assert {k for k, v in sides.items() if v} == set(spec), "the description's sides and the rules' differ"
    for side, want in spec.items():
        clauses = _clauses(sides[side]) if side in ("long", "short") else [sides[side]]
        want = want if isinstance(want, list) else [want]
        assert len(clauses) == len(want), (side, "a condition more or less than the description")
        for k, (cl, w) in enumerate(zip(clauses, want)):
            got = strategies.evaluate(cl, f, ctx)
            bad = np.flatnonzero(got != w)
            assert not len(bad), f"{sid} {side} condition {k + 1} ({strategies.cond_text(cl)}): differs at bar {bad[0]} (rules {got[bad[0]]}, description {w[bad[0]]})"
        if side in ("long", "short"):
            sig = sd.signals(f, ctx)[side]
            together = np.logical_and.reduce(want) & window(f, sid)
            assert (sig == together).all(), f"{sid} {side}: the signal is not its conditions together in its window"


def test_the_conditions_are_exercised():
    """The comparison above is only worth something where the conditions take both values: each holds somewhere and
    fails somewhere on the test bars (the live facts excepted: known on the last bar only)."""
    never = []
    for sid in ORIGINAL:
        sd = strategies.builtin(sid)
        if sd.live_only:
            continue
        for side, want in SPEC(sid, Refs(frame_for(sd))).items():
            for k, w in enumerate(want if isinstance(want, list) else [want]):
                if not w.any() or w.all():
                    never.append((sid, side, k + 1))
    assert len(never) <= 6, never  # the rare shapes (a flag, a head and shoulders, a 50/200 cross) may not appear


# --- the mirror ---------------------------------------------------------------------------------------------------------------

FLIP = {"gt": "lt", "lt": "gt", "gte": "lte", "lte": "gte", "cross_above": "cross_below", "cross_below": "cross_above", "eq": "eq"}
_PAIRS = [(("bbands", "lower"), ("bbands", "upper")), (("donchian", "upper"), ("donchian", "lower")), (("orb", "high"), ("orb", "low")),
          (("pivots", "s1"), ("pivots", "r1")), (("pivots", "s2"), ("pivots", "r2")), (("pivots", "s3"), ("pivots", "r3")),
          (("price", "high"), ("price", "low")), (("adx", "plus_di"), ("adx", "minus_di")), (("hammer", "signal"), ("shooting_star", "signal")),
          (("bullish_engulfing", "signal"), ("bearish_engulfing", "signal")), (("tweezer_bottom", "signal"), ("tweezer_top", "signal")),
          (("structure", "bos_up"), ("structure", "bos_down")), (("structure", "choch_up"), ("structure", "choch_down")),
          (("flag", "breakout_up"), ("flag", "breakout_down")), (("flag", "flag_low"), ("flag", "flag_high")),
          (("head_shoulders", "break_up"), ("head_shoulders", "break_down")), (("divergence", "bearish"), ("divergence", "bullish")),
          # the intelligence engines' detectors (the library's templates)
          (("smc", "mss_up"), ("smc", "mss_down")), (("smc_blocks", "bull_retest"), ("smc_blocks", "bear_retest")),
          (("smc_blocks", "bull_bottom"), ("smc_blocks", "bear_top")), (("fvg_zones", "bull_retest"), ("fvg_zones", "bear_retest")),
          (("fvg_zones", "ifvg_bull_retest"), ("fvg_zones", "ifvg_bear_retest")), (("fvg_zones", "near_bull_bottom"), ("fvg_zones", "near_bear_top")),
          (("fvg_zones", "ifvg_bull_bottom"), ("fvg_zones", "ifvg_bear_top")), (("liquidity", "ssl_swept"), ("liquidity", "bsl_swept")),
          (("liquidity", "eql_swept"), ("liquidity", "eqh_swept")), (("vp", "val"), ("vp", "vah")),
          (("price_action", "retest_up"), ("price_action", "retest_down")), (("price_action", "false_down"), ("price_action", "false_up")),
          (("price_action", "breakout_level"), ("price_action", "breakdown_level")), (("double_top_bottom", "double_bottom"), ("double_top_bottom", "double_top")),
          (("pin_bar_bull", "signal"), ("pin_bar_bear", "signal")), (("sr_zones", "room_down_atr"), ("sr_zones", "room_up_atr")),
          (("day", "high"), ("day", "low")), (("supply_demand", "in_demand"), ("supply_demand", "in_supply")),
          (("supply_demand", "demand_fresh"), ("supply_demand", "supply_fresh")), (("supply_demand", "demand_low"), ("supply_demand", "supply_high"))]
PAIR = {**dict(_PAIRS), **{b: a for a, b in _PAIRS}}
SIGNED = {("roc", "value"), ("ema_slope", "pct"), ("ema_slope", "atr"), ("ma_dist", "atr"), ("ma_dist", "pct"), ("squeeze", "momentum"),
          ("structure", "trend"), ("supertrend", "direction"), ("day", "change_pct"), ("macd", "macd"), ("macd", "signal"), ("macd", "hist"),
          ("obv", "value"), ("obv", "signal"), ("ctx", "model_expected_return_pct"), ("ctx", "news_sentiment"), ("regime_state", "bias")}
CENTRED = {("rsi", "value"): 100.0, ("ctx", "model_prob_up"): 1.0}  # mirrored: centre - x
SWAPPED = {("adx", "plus_di"), ("adx", "minus_di")}  # mirrored: the other one, not negated
SAME = {("adx", "adx"), ("rvol", "value"), ("rvol_tod", "value"), ("volume_z", "value"), ("price", "body_pct"), ("squeeze", "fired"), ("chop", "value")}
DISCRETE = {("supertrend", "direction"), ("structure", "trend")}  # +1 / -1: "is" means above 0
# Distances that are both positive, one each way: the mirror reads the other one against the same number.
PAIRED_VALUE = {("sr_zones", "room_down_atr"), ("sr_zones", "room_up_atr")}
# A formula's mirror, written out (checked on a market turned upside down: test_the_formula_mirrors_hold): the value is
# the same on the mirror image, so the comparison stays.
FORMULA_MIRROR = {"(lowest(low, 6) - ema(21)) / atr(14)": "(ema(21) - highest(high, 6)) / atr(14)",
                  "lowest(close, 6) - ema(50)": "ema(50) - highest(close, 6)",
                  "avg(prev(volume, 1), 5) / avg(prev(volume, 6), 20)": "avg(prev(volume, 1), 5) / avg(prev(volume, 6), 20)",
                  "(close - low) / (high - low)": "(high - close) / (high - low)",
                  "(close - ema(21)) / atr(14)": "(ema(21) - close) / atr(14)",
                  # NIFTY Options 5-Layer (app/trading/nifty_options.py): its detectors' long and short outputs
                  'min(abs(regime_state(out="regime") - 4), 1)': 'min(abs(regime_state(out="regime") - 4), 1)',
                  'min(abs(regime_state(out="regime") - 3), 1)': 'min(abs(regime_state(out="regime") - 3), 1)',
                  'highest(smc(strength=3, displacement=1.5, out="mss_down"), 4)': 'highest(smc(strength=3, displacement=1.5, out="mss_up"), 4)',
                  'highest(price_action(lookback=20, retest_bars=10, tolerance=0.25, out="retest_up"), 3)':
                      'highest(price_action(lookback=20, retest_bars=10, tolerance=0.25, out="retest_down"), 3)',
                  "highest(rvol(20), 12)": "highest(rvol(20), 12)",
                  'highest(liquidity(strength=3, tolerance=0.15, out="bsl_swept"), 3)': 'highest(liquidity(strength=3, tolerance=0.15, out="ssl_swept"), 3)',
                  'highest(liquidity(strength=3, tolerance=0.15, out="ssl_swept"), 6)': 'highest(liquidity(strength=3, tolerance=0.15, out="bsl_swept"), 6)',
                  'highest(structure(strength=3, out="choch_up"), 6)': 'highest(structure(strength=3, out="choch_down"), 6)',
                  'highest(structure(strength=3, out="bos_up"), 3)': 'highest(structure(strength=3, out="bos_down"), 3)',
                  "close - highest(prev(high, 1), 3)": "lowest(prev(low, 1), 3) - close",
                  "(min(open, close) - low) / atr(14)": "(high - max(open, close)) / atr(14)",
                  "(close - lowest(low, 5)) / atr(14)": "(highest(high, 5) - close) / atr(14)"}
# A level's mirror: the level on the mirror image is the mirror of the other side's level.
LEVEL_MIRROR = {"lowest(low, 6) - 0.15 * atr(14)": "highest(high, 6) + 0.15 * atr(14)", "lowest(low, 5) - 0.1 * atr(14)": "highest(high, 5) + 0.1 * atr(14)"}


def _key(o: dict):
    return ("ctx", o["ctx"]) if "ctx" in o else (o.get("ind"), o.get("out"))


def _other(o: dict) -> dict:
    k = _key(o)
    if o.get("add_atr"):  # a price level offset by some ATR: offset the other way on the mirror image
        o = {**o, "add_atr": -o["add_atr"]}
    if k in PAIR:
        return {**o, "ind": PAIR[k][0], "out": PAIR[k][1]}
    return o


def _canon(c: dict) -> dict:
    """An "is" on a +1/-1 output read as "above 0" (what it means)."""
    if "all" in c or "any" in c:
        k = "all" if "all" in c else "any"
        return {k: [_canon(x) for x in c[k]]}
    if c["op"] == "is" and _key(c["left"]) in DISCRETE:
        return {"left": c["left"], "op": "gt", "right": {"value": 0.0}}
    return c


def mirror(c: dict) -> dict:
    """The rule that holds on a market exactly when `c` holds on its mirror image (prices upside down)."""
    c = _canon(c)
    if "all" in c or "any" in c:
        k = "all" if "all" in c else "any"
        return {k: [mirror(x) for x in c[k]]}
    left, op = c["left"], c["op"]
    if "formula" in left:
        assert "value" in c.get("right", {}), "a formula against a number only"
        return {**c, "left": {**left, "formula": FORMULA_MIRROR[left["formula"]]}}
    k = _key(left)
    if op in ("is", "is_not"):
        return {"left": _other(left), "op": op}
    if op == "between":
        lo, hi = c["low"]["value"], c["high"]["value"]
        if k in SIGNED:
            return {"left": left, "op": "between", "low": {"value": -hi}, "high": {"value": -lo}}
        if k in CENTRED:
            m = CENTRED[k]
            return {"left": left, "op": "between", "low": {"value": m - hi}, "high": {"value": m - lo}}
        return c
    right = c["right"]
    if "value" in right:
        x = right["value"]
        if k in SAME:
            return c
        if k in PAIRED_VALUE:
            return {"left": _other(left), "op": op, "right": right}
        if k in SIGNED:
            return {"left": left, "op": FLIP[op], "right": {"value": -x}}
        if k in CENTRED:
            return {"left": left, "op": FLIP[op], "right": {"value": CENTRED[k] - x}}
        raise AssertionError(f"no mirror for {k} against a number")
    if k in SWAPPED:
        return {"left": _other(left), "op": op, "right": _other(right)}
    return {"left": _other(left), "op": FLIP[op], "right": _other(right)}


def _same(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, abs_tol=1e-12)
    return a == b


# The strategy trial's coded ones (web-bollinger) have their short side in code: tests/test_trial.py checks it.
BOTH = [k for k, v in strategies.BUILTINS.items() if v.get("direction") == "both" and not strategies.builtin(k).coded]


@pytest.mark.parametrize("sid", BOTH)
def test_selling_short_is_the_mirror_of_buying(sid):
    sd = strategies.builtin(sid)
    assert _same(mirror(sd.long_entry), _canon(sd.short_entry)), strategies.cond_text(sd.short_entry)
    if sd.long_exit or sd.short_exit:
        assert _same(mirror(sd.long_exit), _canon(sd.short_exit))
    for lev in (sd.stop, sd.target, sd.trailing):
        if getattr(lev, "operand", None):
            short = lev.short_operand or lev.operand
            if "formula" in lev.operand:
                assert short["formula"] == LEVEL_MIRROR[lev.operand["formula"]], (sid, "a level the short side should mirror")
                continue
            assert _same(_other(lev.operand), short) or _key(lev.operand) not in PAIR, (sid, "a level the short side should mirror")


def _upside_down(f: Frame) -> Frame:
    """The same market turned upside down around a price above all of it: highs become lows."""
    k = float(f.high.max()) * 2
    bars = [[t, k - o, k - lo, k - hi, k - c, v] for t, o, hi, lo, c, v in zip(*(getattr(f, x).tolist() for x in ("t", "open", "high", "low", "close", "volume")))]
    return Frame(bars, f.interval, f.symbol + "-MIRROR")


def test_the_formula_mirrors_hold():
    f = frame_for(strategies.builtin("atps-index"))
    g = _upside_down(f)
    for long_text, short_text in FORMULA_MIRROR.items():
        x, y = (np.asarray(formula.evaluate(formula.compile_formula(t), fr), float) for t, fr in ((long_text, g), (short_text, f)))
        both = np.isfinite(x) & np.isfinite(y)
        assert both.sum() > 100 and np.allclose(x[both], y[both], rtol=1e-6, atol=1e-6) and (np.isfinite(x) == np.isfinite(y)).all(), long_text
    k = float(f.high.max()) * 2
    for long_text, short_text in LEVEL_MIRROR.items():
        x = k - np.asarray(formula.evaluate(formula.compile_formula(long_text), g), float)
        y = np.asarray(formula.evaluate(formula.compile_formula(short_text), f), float)
        both = np.isfinite(x) & np.isfinite(y)
        assert both.sum() > 100 and np.allclose(x[both], y[both], rtol=1e-6, atol=1e-6), long_text


def test_the_mirror_finds_a_lopsided_rule():
    d = dict(strategies.BUILTINS["momentum"])
    d["short_entry"] = strategies.ALL(strategies.C(strategies.I("roc", period=10), "lt", -0.4), *d["short_entry"]["all"][1:])
    sd = strategies.parse(d)
    assert not _same(mirror(sd.long_entry), _canon(sd.short_entry))


# --- every built-in runs ---------------------------------------------------------------------------------------------------------

# The strategy trial's own_book ones trade in their own books: trial.backtest, tests/test_trial.py.
BACKTESTED = [k for k in strategies.BUILTINS if not strategies.builtin(k).live_only and not strategies.builtin(k).own_book]


@pytest.mark.parametrize("sid", BACKTESTED)
def test_each_builtin_runs_without_look_ahead_and_with_sound_levels(sid):
    sd = strategies.builtin(sid)
    frames = {f"S{k}": frame_for(sd, seed) for k, seed in enumerate((5, 11, 17))}
    lk = bt.leakage_check(sd, frames, samples=40)
    assert lk["ok"] is not False, lk
    seen = 0
    for f in frames.values():
        for side, sig in sd.signals(f).items():
            sgn = 1 if side == "long" else -1
            for i in np.flatnonzero(sig)[:60]:
                entry = float(f.close[i])
                stop, target, why = sd.levels(f, int(i), side, entry)
                if stop is None:
                    assert why, (sid, i)
                    continue
                seen += 1
                assert sgn * (entry - stop) > 0 and sgn * (target - entry) > 0, (sid, side, i, entry, stop, target)
    assert seen or sid in ("flag-breakout", "head-shoulders", "positional-trend"), f"{sid} gave no signal with levels on the test bars"


def test_every_builtin_is_counted():
    assert len(strategies.BUILTINS) == 27 + len(_LIBRARY) + len(strategies.OPTIONS_IDS) + len(strategies.TRIAL_IDS) == 58
    assert list(strategies.BUILTINS)[:2] == list(strategies.ATPS_IDS) and set(strategies.ATPS_IDS) <= set(strategies.INTRADAY_BUILTINS)
    assert set(strategies.INTRADAY_BUILTINS) | set(strategies.SWING_BUILTINS) | set(strategies.TRIAL_IDS) == set(strategies.BUILTINS)
    assert {k for k in strategies.BUILTINS if strategies.builtin(k).live_only} == {"ai-prediction", "news-momentum"}


# --- the verdict ----------------------------------------------------------------------------------------------------------------


def _trades(rs, cost_r=0.05, start=1_790_000_000):
    out = []
    for k, r in enumerate(rs):
        t = start + k * 86400
        out.append({"entry_time": t, "exit_time": t + 3600, "r": float(r), "net": float(r) * 1000, "charges": 40.0, "minutes": 60,
                    "side": "long", "regime": "bullish", "entry_minute": 600, "reason": "target" if r > 0 else "stop", "symbol": "AAA",
                    "cost_r": cost_r, "entry": 1000.0, "risk_rupees": 1000.0, "qty": 100})
    return out


def test_the_verdict_follows_its_thresholds():
    rng = np.random.default_rng(1)
    assert bt.score([])["verdict"] == "too_few"
    assert bt.score(_trades([1.0] * 19))["verdict"] == "too_few"  # under 20 trades, however good
    assert bt.score(_trades(rng.normal(-0.5, 0.3, 40)))["verdict"] == "losing"
    good = rng.normal(0.4, 0.5, 60)
    assert bt.score(_trades(good))["verdict"] == "validated"
    assert bt.score(_trades(good, cost_r=0.5))["verdict"] == "unproven"  # gone with charges doubled
    late_bad = np.r_[good[:36], -np.abs(good[36:])]  # the later 40% lost
    assert bt.score(_trades(late_bad))["verdict"] != "validated"
    assert bt.score(_trades(rng.normal(0.02, 1.0, 60)))["verdict"] == "unproven"  # not reliably above zero
    # Phase 6: made money overall, but in two of the four periods only, or only thanks to its best 5% of trades.
    steady = np.abs(rng.normal(0.3, 0.1, 80))
    lumpy = np.r_[steady[:20] + 0.9, -steady[20:40] * 0.1, steady[40:60] + 0.9, -steady[60:] * 0.1]
    res = bt.score(_trades(lumpy))
    assert res["avg_r_ci90"][0] > 0 and res["out_of_sample"]["avg_r"] > 0 and res["walk_forward"]["positive"] == 2
    assert res["verdict"] == "unproven" and "2 of 4 periods" in res["why"]
    lucky = np.full(100, -0.05)
    lucky[[5, 20, 35, 60, 85]] = 4.0  # five big wins, one or two in each period; the other 95 trades lose
    res = bt.score(_trades(lucky, cost_r=0.01))
    assert res["avg_r_ci90"][0] > 0 and res["walk_forward"]["consistent"] and res["stress"]["costs_doubled"]["avg_r"] > 0
    assert res["verdict"] == "unproven" and "best 5%" in res["why"]
    assert bt.score(_trades(steady))["verdict"] == "validated" and "periods made money" in bt.score(_trades(steady))["why"]


def test_a_stored_builtin_gets_the_fuller_description_unless_its_rules_changed():
    """Five built-ins' descriptions left out conditions their rules have (ADX over 18 on the breakouts, the tweezer
    candles, the pullback's RSI band, the squeeze's EMA side). A database keeps the definition it was given, so at
    start-up a built-in whose rules are still the code's gets the code's description; one someone edited keeps its own."""
    from sqlalchemy import select

    from app import db
    from app.trading import store

    from .conftest import run

    old = "The close breaks above the highest high of the last 20 bars on heavy volume."
    assert "ADX over 18" in strategies.builtin("breakout").description

    async def go():
        await store.ensure_builtins()
        async with db.sessions()() as s:
            rows = {r.id: r for r in (await s.execute(select(db.TradingStrategy))).scalars().all()}
            rows["breakout"].definition = {**rows["breakout"].definition, "description": old}
            edited = {**rows["breakdown"].definition, "description": "mine", "max_hold_minutes": 60}
            rows["breakdown"].definition = edited
            await s.commit()
        await store.ensure_builtins()
        async with db.sessions()() as s:
            rows = {r.id: r for r in (await s.execute(select(db.TradingStrategy))).scalars().all()}
            return rows["breakout"].definition, rows["breakdown"].definition, rows["squeeze-breakout"].definition

    up, kept, fresh = run(go())
    assert up["description"] == strategies.builtin("breakout").description
    assert strategies.parse(up).model_dump(mode="json") == strategies.builtin("breakout").model_dump(mode="json")
    assert kept["description"] == "mine" and kept["max_hold_minutes"] == 60
    assert fresh["description"] == strategies.builtin("squeeze-breakout").description
    assert store.stale_description("breakout", {"nonsense": 1}) is None
