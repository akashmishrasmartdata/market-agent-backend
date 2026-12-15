"""Chart patterns and supply / demand zones (app/trading/indicators.py): each one drawn on made-up bars is found on the bar
its last swing is confirmed and not before; a random walk rarely shows one; a value never changes when later bars arrive;
each is fast enough for the trading loop; and the rule language can use them as they are."""

from __future__ import annotations

import time

import numpy as np
import pytest

from app.trading import strategy as strategies
from app.trading.indicators import REGISTRY, Frame, catalog

T0 = 1765770300  # 09:15 IST
NEW = ("head_shoulders", "triangle", "wedge", "rectangle", "flag", "supply_demand")
SIGNALS = {"head_shoulders": ("break_down", "break_up"), "triangle": ("breakout_up", "breakout_down"), "wedge": ("breakout_up", "breakout_down"),
           "rectangle": ("breakout_up", "breakout_down"), "flag": ("breakout_up", "breakout_down")}


def path(points, wick: float = 0.2, gap: float = 0.1) -> list:
    """1-minute bars whose closes run straight between (bar, price) waypoints. Each bar opens a tenth of the way from the
    previous close to its own (so no two bars share a high or a low) and has `wick` above and below its body."""
    xs, ys = zip(*points)
    closes = np.interp(np.arange(xs[-1] + 1), xs, ys)
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        o = prev + gap * (c - prev)
        out.append([T0 + 60 * i, o, max(o, c) + wick, min(o, c) - wick, c, 1000.0])
        prev = c
    return out


def mirror(points, axis: float = 200.0) -> list:
    return [(x, axis - y) for x, y in points]


def walk(n: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    out, px = [], 1000.0
    for i in range(n):
        op = px
        px *= 1 + rng.normal(0, 0.001)
        hi, lo = max(op, px) * (1 + abs(rng.normal(0, 0.0004))), min(op, px) * (1 - abs(rng.normal(0, 0.0004)))
        out.append([T0 + 60 * i, op, hi, lo, px, 1000.0 + rng.integers(0, 500)])
    return out


def outs(bars: list, ind: str, params: dict | None = None) -> dict:
    f = Frame(bars, 1)
    return {o: f.get(ind, params, o) for o, _ in REGISTRY[ind].outputs}


def first_active(x: np.ndarray) -> int:
    on = np.flatnonzero(np.nan_to_num(x) != 0)
    return int(on[0]) if len(on) else -1


# The shapes: a swing high or low at each waypoint that turns.
HS = [(0, 100), (30, 110), (40, 104), (52, 114), (64, 104), (74, 110), (100, 96), (130, 88)]  # shoulders 30/74, head 52
ASC = [(0, 100), (25, 110), (35, 102), (45, 110), (53, 104), (61, 110), (67, 106), (80, 116)]  # flat top, rising lows
SYM = [(0, 100), (25, 114), (35, 102), (45, 112), (53, 104), (61, 110), (67, 106), (80, 116)]  # falling highs, rising lows
RISING_WEDGE = [(0, 100), (25, 110), (35, 102), (45, 113), (53, 107), (61, 115), (67, 111), (80, 100)]
RANGE = [(0, 100), (25, 110), (35, 102), (45, 110), (53, 102), (61, 110), (67, 104), (80, 98)]
FLAG = [(0, 100), (5, 101), (10, 100), (15, 101), (20, 100), (25, 101), (30, 100), (35, 101), (40, 100), (46, 108), (54, 106), (56, 109.5), (60, 111)]
ZONE = [(0, 100), (5, 101), (10, 100), (15, 101), (20, 100), (25, 101), (31, 100), (32, 102.5), (40, 104), (50, 100.3), (55, 102), (65, 99), (70, 101)]


def test_registered_for_the_dashboard_and_the_rule_language():
    cat = catalog()
    assert "structure" in {c["id"] for c in cat["categories"]}
    listed = {i["id"]: i for i in cat["indicators"]}
    f = Frame(walk(300, 1), 1)
    for ind in NEW:
        spec = REGISTRY[ind]
        assert spec.category == "structure" and listed[ind]["description"] and listed[ind]["outputs"]
        res = spec.fn(f, **spec.resolve({}))
        assert set(res) == {o for o, _ in spec.outputs}, ind  # every output named in the catalog is computed
        for o, _ in spec.outputs:
            assert len(f.get(ind, None, o)) == f.n
            cond = strategies.norm_cond({"left": {"ind": ind, "out": o}, "op": "gte", "right": 0})
            assert strategies.evaluate(cond, f).shape == (f.n,) and strategies.cond_text(cond)


@pytest.mark.parametrize("points,sign", [(HS, 1), (mirror(HS), -1)], ids=["top", "inverse"])
def test_head_and_shoulders(points, sign):
    bars = path(points)
    b = np.asarray(bars)
    hi, lo, cl = b[:, 2], b[:, 3], b[:, 4]
    r = outs(bars, "head_shoulders")
    confirmed = 74 + 5  # the right shoulder (bar 74) is a swing once 5 lower bars follow it
    assert first_active(r["pattern"]) == confirmed and r["pattern"][confirmed] == sign
    troughs = lo if sign == 1 else hi
    neck = troughs[40]
    assert np.isclose(troughs[64], neck) and np.isclose(r["neckline"][confirmed], neck)  # level troughs: a flat neckline
    head = (hi if sign == 1 else lo)[52]
    target = neck - (head - neck)
    assert np.isclose(r["target"][confirmed], target)
    assert np.isclose(r["right_shoulder"][confirmed], (hi if sign == 1 else lo)[74])
    # the break: the first close through the neckline after the pattern is known, flagged once, on the right side
    brk, other = (r["break_down"], r["break_up"]) if sign == 1 else (r["break_up"], r["break_down"])
    beyond = np.flatnonzero(sign * cl[confirmed:] < sign * neck) + confirmed
    assert list(np.flatnonzero(brk > 0)) == [beyond[0]] and np.nansum(other) == 0
    # it ends on the bar the target is reached
    hit = int(np.flatnonzero((lo <= target) if sign == 1 else (hi >= target))[0])
    assert r["pattern"][hit] == sign and not np.nan_to_num(r["pattern"][hit + 1:]).any()
    # not before its confirmation: on the bars up to the one before, there is no pattern
    assert not np.nan_to_num(outs(bars[:confirmed], "head_shoulders")["pattern"]).any()
    assert outs(bars[: confirmed + 1], "head_shoulders")["pattern"][-1] == sign


def test_shoulders_too_far_apart_are_not_a_pattern():
    lopsided = [(0, 100), (30, 110), (40, 104), (52, 114), (64, 104), (74, 107), (100, 96), (130, 88)]  # 3 apart: ~3 ATR
    r = outs(path(lopsided), "head_shoulders")
    assert not np.nan_to_num(r["pattern"]).any()
    assert np.nan_to_num(outs(path(lopsided), "head_shoulders", {"tolerance": 4})["pattern"]).any()


@pytest.mark.parametrize("ind,points,code,side", [
    ("triangle", ASC, 1, "breakout_up"), ("triangle", mirror(ASC), 2, "breakout_down"), ("triangle", SYM, 3, "breakout_up"),
    ("wedge", RISING_WEDGE, 1, "breakout_down"), ("wedge", mirror(RISING_WEDGE), -1, "breakout_up"),
    ("rectangle", RANGE, 1, "breakout_down"),
], ids=["ascending", "descending", "symmetric", "rising-wedge", "falling-wedge", "rectangle"])
def test_line_patterns(ind, points, code, side):
    bars = path(points)
    cl = np.asarray(bars)[:, 4]
    r = outs(bars, ind)
    kind = r["active" if ind == "rectangle" else "type"]
    confirmed = 61 + 3  # the fifth swing point (bar 61) is confirmed 3 bars later
    assert first_active(kind) == confirmed and kind[confirmed] == code
    up, down = r["breakout_up"], r["breakout_down"]
    hits = np.flatnonzero(np.nan_to_num(up + down) > 0)
    assert len(hits) == 1 and r[side][hits[0]] == 1
    t = int(hits[0])
    # inside the lines from confirmation until the breakout bar, which closes outside; gone after it
    assert (kind[confirmed: t + 1] == code).all() and not np.nan_to_num(kind[t + 1:]).any()
    assert ((cl[confirmed:t] <= r["upper"][confirmed:t]) & (cl[confirmed:t] >= r["lower"][confirmed:t])).all()
    assert cl[t] > r["upper"][t] if side == "breakout_up" else cl[t] < r["lower"][t]
    assert np.isnan(r["upper"][t + 1:]).all()
    if ind == "rectangle" or code in (1, 2) and ind == "triangle":  # the flat side sits on the touches (high + wick or low - wick)
        flat = r["upper"] if code == 1 else r["lower"]
        level = 110.2 if code == 1 else 89.8
        assert np.allclose(flat[confirmed: t + 1], level)
    assert not np.nan_to_num(outs(bars[:confirmed], ind)[next(iter(r))]).any()
    assert outs(bars[: confirmed + 1], ind)[next(iter(r))][-1] == code


@pytest.mark.parametrize("points,sign", [(FLAG, 1), (mirror(FLAG), -1)], ids=["bull", "bear"])
def test_flag(points, sign):
    bars = path(points)
    b = np.asarray(bars)
    r = outs(bars, "flag")
    assert first_active(r["pattern"]) == 46 + 3 and r["pattern"][49] == sign  # the pole tops out at 46; a flag needs 3 bars
    assert r["pole_atr"][49] >= 5
    brk, other = (r["breakout_up"], r["breakout_down"]) if sign == 1 else (r["breakout_down"], r["breakout_up"])
    assert list(np.flatnonzero(brk > 0)) == [56] and np.nansum(other) == 0
    assert (r["pattern"][49:57] == sign).all() and not np.nan_to_num(r["pattern"][57:]).any()
    flag_hi, flag_lo = b[47:56, 2].max(), b[47:56, 3].min()
    assert np.isclose(r["flag_high"][55], flag_hi) and np.isclose(r["flag_low"][55], flag_lo)
    pole_end = b[46, 2] if sign == 1 else b[46, 3]
    pole_start = b[38:47, 3].min() if sign == 1 else b[38:47, 2].max()
    want = flag_hi + (pole_end - pole_start) if sign == 1 else flag_lo - (pole_start - pole_end)
    assert np.isclose(r["target"][56], want)
    assert sign * b[56, 4] > sign * (flag_hi if sign == 1 else flag_lo)
    assert not np.nan_to_num(outs(bars[:49], "flag")["pattern"]).any()


def test_a_deep_pullback_is_not_a_flag():
    deep = FLAG[:10] + [(54, 103), (56, 109.5), (60, 111)]  # gives back 5 of the pole's 8
    b = np.asarray(path(deep))
    r = outs(path(deep), "flag")
    top, start = b[46, 2], b[38:47, 3].min()
    past_half = int(np.flatnonzero(b[47:, 3] < top - 0.5 * (top - start))[0]) + 47
    assert (r["pattern"][49:past_half] == 1).all()  # a flag while it holds half the pole
    assert not np.nan_to_num(r["pattern"][past_half:]).any() and not np.nan_to_num(r["breakout_up"]).any()


@pytest.mark.parametrize("points,side", [(ZONE, "demand"), (mirror(ZONE), "supply")])
def test_supply_and_demand_zone(points, side):
    bars = path(points)
    b = np.asarray(bars)
    o, hi, lo, cl = b[:, 1], b[:, 2], b[:, 3], b[:, 4]
    f = Frame(bars, 1)
    a = f.get("atr", {"period": 14})
    r = outs(bars, "supply_demand")
    other = "supply" if side == "demand" else "demand"
    born = 32  # the strong bar leaving the base (bars 29-31, small bodies)
    assert abs(cl[born] - o[born]) >= 1.5 * a[born]
    base = slice(born - 3, born)
    if side == "demand":
        z_lo, z_hi = lo[base].min(), np.maximum(o[base], cl[base]).max()
    else:
        z_lo, z_hi = np.minimum(o[base], cl[base]).min(), hi[base].max()
    zl, zh = r[f"{side}_low"], r[f"{side}_high"]
    assert np.isnan(zl[:born]).all() and np.isclose(zl[born], z_lo) and np.isclose(zh[born], z_hi)
    assert np.isnan(r[f"{other}_low"]).all() and not np.nan_to_num(r[f"in_{other}"]).any()
    # first test: price back in the zone, fresh; later tests are not fresh
    touched = (lo <= z_hi) if side == "demand" else (hi >= z_lo)
    visits = np.flatnonzero(touched[born + 1:]) + born + 1
    gone = int((np.flatnonzero(cl[born + 1:] < z_lo) if side == "demand" else np.flatnonzero(cl[born + 1:] > z_hi))[0]) + born + 1
    first = int(visits[0])
    assert first < gone
    inside = r[f"in_{side}"]
    assert not inside[born:first].any() and inside[first] == 1 and r[f"{side}_fresh"][first] == 1
    assert (r[f"{side}_fresh"][born:first + 1] == 1).all() and not r[f"{side}_fresh"][first + 1:gone].any()
    later = [v for v in visits if first < v < gone]
    assert later and (inside[later] == 1).all()
    # the distance: 0 inside, else from the near edge, in ATR
    t = first - 3
    want = (cl[t] - z_hi) / a[t] if side == "demand" else (z_lo - cl[t]) / a[t]
    assert want > 0 and np.isclose(r[f"{side}_dist"][t], want) and r[f"{side}_dist"][first] >= 0
    # a close through the zone ends it
    assert np.isfinite(zl[gone - 1]) and np.isnan(zl[gone:]).all() and not inside[gone:].any()


def test_a_random_walk_rarely_shows_a_pattern():
    bars = walk(10000, 11)
    f = Frame(bars, 1)
    for ind, flags in SIGNALS.items():
        first = REGISTRY[ind].outputs[0][0]
        x = np.nan_to_num(f.get(ind, None, first)) != 0
        starts = int((x & ~np.r_[False, x[:-1]]).sum())
        signals = sum(int(np.nansum(f.get(ind, None, o))) for o in flags)
        assert starts / f.n < 0.025, (ind, starts)
        assert signals / f.n < 0.02, (ind, signals)
    for side in ("demand", "supply"):
        assert np.nanmean(f.get("supply_demand", None, f"in_{side}")) < 0.1


CUTS_PARAMS = [("head_shoulders", {}), ("head_shoulders", {"strength": 3, "tolerance": 2}), ("triangle", {}), ("triangle", {"touches": 4}),
               ("wedge", {}), ("wedge", {"touches": 6, "tolerance": 1.5}), ("rectangle", {}), ("rectangle", {"strength": 2}),
               ("flag", {}), ("flag", {"pole": 3.0}), ("supply_demand", {}), ("supply_demand", {"base_bars": 1, "departure": 1.0})]


@pytest.mark.parametrize("ind,params", CUTS_PARAMS, ids=[f"{i}-{k}" for k, (i, _) in enumerate(CUTS_PARAMS)])
def test_no_lookahead(ind, params):
    """Computed on the bars up to t and on 50 more: every value up to t is the same (a later bar never changes it)."""
    series = [walk(1500, 5)] + [path(p) for p in (HS, mirror(HS), ASC, SYM, RISING_WEDGE, RANGE, FLAG, mirror(FLAG), ZONE, mirror(ZONE))]
    seen = 0
    for bars in series:
        full = Frame(bars, 1)
        cuts = range(120, len(bars), 37) if len(bars) > 200 else range(20, len(bars) - 1)  # the shapes: every bar
        for t in cuts:
            part, more = Frame(bars[:t], 1), (Frame(bars[: t + 50], 1) if t + 50 < len(bars) else full)
            for o, _ in REGISTRY[ind].outputs:
                x, y = part.get(ind, params, o), more.get(ind, params, o)[:t]
                assert np.allclose(x, y, equal_nan=True), (ind, params, o, t, np.flatnonzero(~np.isclose(x, y, equal_nan=True))[:5])
        seen += int(np.nan_to_num(full.get(ind, params, REGISTRY[ind].outputs[0][0])).any())
    assert seen  # it did find something to check


def test_fast_enough_for_the_trading_loop():
    bars = walk(2500, 3)
    for ind in NEW:
        best = 1e9
        for _ in range(5):
            f = Frame(bars, 1)
            f.get("atr", {"period": 14})
            t = time.perf_counter()
            f.get(ind)
            best = min(best, time.perf_counter() - t)
        assert best < 0.05, (ind, best)  # about 1-4 ms on a laptop; the bound only catches something gone quadratic


def test_a_strategy_trades_a_head_and_shoulders_break():
    """The rule language uses the pattern as it is: sell short on the neckline break, the stop beyond the right shoulder,
    the target the measured move."""
    sd = strategies.parse({
        "name": "H&S break", "timeframe": "1m", "direction": "short", "session_start": "09:20", "session_end": "15:00",
        "short_entry": {"left": {"ind": "head_shoulders", "out": "break_down"}, "op": "is"},
        "stop": {"type": "indicator", "operand": {"ind": "head_shoulders", "out": "right_shoulder"}},
        "target": {"type": "indicator", "operand": {"ind": "head_shoulders", "out": "target"}},
    })
    bars = path(HS)
    f = Frame(bars, 1)
    sig = sd.signals(f)["short"]
    assert list(np.flatnonzero(sig)) == list(np.flatnonzero(f.get("head_shoulders", None, "break_down") > 0))
    i = int(np.flatnonzero(sig)[0])
    stop, target, why = sd.levels(f, i, "short", float(f.close[i]))
    assert not why and stop > f.close[i] > target
    assert np.isclose(target, f.get("head_shoulders", None, "target")[i])
