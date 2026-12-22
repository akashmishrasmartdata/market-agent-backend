"""Reference calculations for tests/test_detector_reference.py: the market intelligence detectors (app/intelligence,
registered in the indicator registry) written again from their specification only: the registered description,
output labels and parameter meanings, and the engine modules' docstrings. One bar at a time, in plain Python lists.

Nothing here imports app/trading/indicators.py or app/intelligence: a value both agree on was reached twice,
independently. The building blocks (ATR, EMA, ADX, choppiness, the EMA slope, volume z-score, the swing points and the
swing structure) are the already-independent ones of tests/indicator_refs.py.

Where the specification leaves a choice open (mostly: from which bar an output is known rather than NaN, and ties),
the app's convention is adopted, marked "convention:" with the app function it comes from (line numbers as of
22 Dec 2026). Where the app does something its specification says otherwise, the specification is kept here and the
test of that output is an expected failure (test_detector_reference.py, SUSPECTED); a switch reproduces the app's
behaviour only so that the other outputs can still be checked apart from that one disagreement.
"""

from __future__ import annotations

import math

from . import indicator_refs as R

NAN = float("nan")
ok = R.ok


def masked(out, known):
    return {k: [x if known[i] else NAN for i, x in enumerate(v)] for k, v in out.items()}


def median(w):
    s = sorted(w)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def week_key(t):
    """The IST week (starting Monday) of an epoch time: its Monday."""
    d = R.ist_day(t)
    return d.toordinal() - d.weekday()


# --- swing_state ----------------------------------------------------------------------------------------------------------


def swing_state(h, l, k):
    """The last two confirmed swing highs and lows compared: HH and HL = +1, LH and LL = -1, else 0."""
    pts = R.swing_points(h, l, k)
    n = len(h)
    keys = ("state", "hh", "hl", "lh", "ll", "last_high", "last_low", "prev_high", "prev_low", "bars_since_swing")
    out = {x: [NAN] * n for x in keys}
    hs, ls = [], []
    last_conf = None
    j = 0
    for t in range(n):
        while j < len(pts) and pts[j][0] <= t:
            (hs if pts[j][3] == 1 else ls).append(pts[j][2])
            last_conf = pts[j][0]
            j += 1
        if hs:
            out["last_high"][t] = hs[-1]
        if ls:
            out["last_low"][t] = ls[-1]
        # convention (market_structure.py:38, 54-71, _swing_walk): hh / lh unknown until two swing highs, hl / ll until two
        # swing lows, the state until two of each.
        if len(hs) >= 2:
            out["prev_high"][t] = hs[-2]
            out["hh"][t], out["lh"][t] = float(hs[-1] > hs[-2]), float(hs[-1] < hs[-2])
        if len(ls) >= 2:
            out["prev_low"][t] = ls[-2]
            out["hl"][t], out["ll"][t] = float(ls[-1] > ls[-2]), float(ls[-1] < ls[-2])
        if len(hs) >= 2 and len(ls) >= 2:
            up = hs[-1] > hs[-2] and ls[-1] > ls[-2]
            down = hs[-1] < hs[-2] and ls[-1] < ls[-2]
            out["state"][t] = 1.0 if up else -1.0 if down else 0.0
        if last_conf is not None:
            out["bars_since_swing"][t] = float(t - last_conf)
    return out


# --- flow_approx ----------------------------------------------------------------------------------------------------------


def flow_approx(t, h, l, c, v, n):
    a = R.atr14(h, l, c)
    z = R.volume_z(v, 20)
    m = len(c)
    delta, cvd = [], []
    acc = 0.0
    for i in range(m):
        r = h[i] - l[i]
        clv = ((c[i] - l[i]) - (h[i] - c[i])) / r if r > 0 else 0.0  # close location value, -1 at the low to +1 at the high
        d = v[i] * clv
        if i and R.ist_day(t[i]) != R.ist_day(t[i - 1]):
            acc = 0.0
        acc += d
        delta.append(d)
        cvd.append(acc)
    slope, absorb, div = [NAN] * m, [NAN] * m, [NAN] * m
    for i in range(m):
        # convention (order_flow.py:51-55, _flow): the average bar volume is the mean of the last 20 bars (this one
        # included, 5 at least); the change over N bars only within one session (the CVD restarts each session).
        w = v[max(0, i - 19) : i + 1]
        avg = sum(w) / len(w) if len(w) >= 5 else NAN
        if i >= n and R.ist_day(t[i]) == R.ist_day(t[i - n]) and ok(avg) and avg > 0:
            slope[i] = (cvd[i] - cvd[i - n]) / avg
            dp = c[i] - c[i - n]
            # the price fell while the delta added up to buying: bullish; the mirror: bearish
            div[i] = 1.0 if dp < 0 and slope[i] > 0 else -1.0 if dp > 0 and slope[i] < 0 else 0.0
        if ok(z[i], a[i]):
            absorb[i] = float(z[i] >= 2 and h[i] - l[i] < 0.6 * a[i])  # volume z-score 2+, range under 0.6 ATR
    return {"delta": delta, "cvd": cvd, "cvd_slope": slope, "absorption": absorb, "divergence": div}


# --- smc ------------------------------------------------------------------------------------------------------------------


def displacement(o, h, l, c, a, disp):
    """+1 / -1: a body of at least `disp` ATR closing in the outer 30% of the bar's range (0 none, NaN without ATR)."""
    out = []
    for i in range(len(c)):
        if not ok(a[i]):
            out.append(NAN)
            continue
        r = h[i] - l[i]
        loc = (c[i] - l[i]) / r if r > 0 else 0.5
        if c[i] - o[i] >= disp * a[i] and loc >= 0.7:
            out.append(1.0)
        elif o[i] - c[i] >= disp * a[i] and loc <= 0.3:
            out.append(-1.0)
        else:
            out.append(0.0)
    return out


def smc(o, h, l, c, k, disp):
    a = R.atr14(h, l, c)
    d = displacement(o, h, l, c, a, disp)
    hi, lo = R.swing(h, l, k)
    st = R.structure(h, l, c, k)
    n = len(c)
    out = {x: [NAN] * n for x in ("range_high", "range_low", "equilibrium", "range_position", "zone", "mss_up", "mss_down")}
    out["displacement"] = d
    for i in range(n):
        if ok(a[i]):  # convention (smart_money.py:65-66, _smc): the MSS flags are unknown while the ATR is
            recent = d[max(0, i - 2) : i + 1]  # a change of character made by a displacement: this bar or the two before
            out["mss_up"][i] = float(bool(st["choch_up"][i]) and 1.0 in recent)
            out["mss_down"][i] = float(bool(st["choch_down"][i]) and -1.0 in recent)
        # convention (smart_money.py:62-67, _smc): no dealing range while the last swing high is not above the last low.
        if ok(hi[i], lo[i]) and hi[i] > lo[i]:
            out["range_high"][i], out["range_low"][i] = hi[i], lo[i]
            out["equilibrium"][i] = (hi[i] + lo[i]) / 2
            pos = (c[i] - lo[i]) / (hi[i] - lo[i])
            out["range_position"][i] = pos
            # convention (smart_money.py:63, _smc): "at equilibrium" is the middle 10% of the range (45-55%).
            out["zone"][i] = 1.0 if pos > 0.55 else -1.0 if pos < 0.45 else 0.0
    return out


# --- smc_blocks ------------------------------------------------------------------------------------------------------------


def smc_blocks(o, h, l, c, disp, max_age, body_only=False):
    """The latest bullish (bearish) order block: the opposite-coloured bar before a displacement bar (the module
    docstring's displacement: a body of `disp` ATR closing in the outer 30% of its range; body_only: the app's rule, the
    body alone). Untested until a later bar trades into it, tested after; a close through its far side breaks it into a
    breaker of the other side, whose retest is a bar into it closing back out on the new side."""
    a = R.atr14(h, l, c)
    d = displacement(o, h, l, c, a, disp)
    n = len(c)
    keys = ("bull_top", "bull_bottom", "bull_status", "bull_age", "bear_top", "bear_bottom", "bear_status", "bear_age",
            "bull_breaker_top", "bull_breaker_bottom", "bear_breaker_top", "bear_breaker_bottom")
    out = {x: [NAN] * n for x in keys}
    sig = {x: [0.0] * n for x in ("bull_retest", "bear_retest", "bull_breaker_retest", "bear_breaker_retest")}
    bull = bear = None  # {"top", "bottom", "born", "tested"}
    bull_brk = bear_brk = None  # {"top", "bottom", "born"}
    for t in range(1, n):
        if bull:
            if c[t] < bull["bottom"]:  # a close through it: gone, and resistance from now on
                bear_brk, bull = {"top": bull["top"], "bottom": bull["bottom"], "born": t}, None
            elif l[t] <= bull["top"]:  # back in it
                bull["tested"] = True
                # convention (smart_money.py:112, _blocks_walk; as the "order_block" indicator's in_bull): holding = a bar that
                # opened above the block, traded into it and did not close under its bottom.
                if c[t] >= bull["bottom"] and o[t] > bull["top"]:
                    sig["bull_retest"][t] = 1.0
        if bear:
            if c[t] > bear["top"]:
                bull_brk, bear = {"top": bear["top"], "bottom": bear["bottom"], "born": t}, None
            elif h[t] >= bear["bottom"]:
                bear["tested"] = True
                if c[t] <= bear["top"] and o[t] < bear["bottom"]:
                    sig["bear_retest"][t] = 1.0
        if bull_brk and bull_brk["born"] < t:  # a broken bearish block, now support
            if c[t] < bull_brk["bottom"]:
                bull_brk = None
            elif l[t] <= bull_brk["top"] and c[t] > bull_brk["top"]:
                sig["bull_breaker_retest"][t] = 1.0
        if bear_brk and bear_brk["born"] < t:
            if c[t] > bear_brk["top"]:
                bear_brk = None
            elif h[t] >= bear_brk["bottom"] and c[t] < bear_brk["bottom"]:
                sig["bear_breaker_retest"][t] = 1.0
        if ok(a[t]):
            body = c[t] - o[t]
            strong_up = body >= disp * a[t] if body_only else d[t] == 1.0
            strong_dn = -body >= disp * a[t] if body_only else d[t] == -1.0
            # convention (smart_money.py:135-138, _blocks_walk; as the "order_block" indicator): "the last opposite bar before" the
            # strong bar is the bar just before it, and only if it is of the other colour; a new block replaces the old.
            if strong_up and c[t - 1] < o[t - 1]:
                bull = {"top": h[t - 1], "bottom": l[t - 1], "born": t, "tested": False}
            elif strong_dn and c[t - 1] > o[t - 1]:
                bear = {"top": h[t - 1], "bottom": l[t - 1], "born": t, "tested": False}
        # convention: the age counts from the strong bar (from the breaking bar for a breaker); over max_age: forgotten.
        bull = bull if bull and t - bull["born"] <= max_age else None
        bear = bear if bear and t - bear["born"] <= max_age else None
        bull_brk = bull_brk if bull_brk and t - bull_brk["born"] <= max_age else None
        bear_brk = bear_brk if bear_brk and t - bear_brk["born"] <= max_age else None
        for side, z in (("bull", bull), ("bear", bear)):
            if z:
                out[f"{side}_top"][t], out[f"{side}_bottom"][t] = z["top"], z["bottom"]
                out[f"{side}_status"][t] = 2.0 if z["tested"] else 1.0
                out[f"{side}_age"][t] = float(t - z["born"])
        for side, z in (("bull", bull_brk), ("bear", bear_brk)):
            if z:
                out[f"{side}_breaker_top"][t], out[f"{side}_breaker_bottom"][t] = z["top"], z["bottom"]
    # convention (smart_money.py:94, _smc_blocks): the retest flags are unknown while the ATR is.
    return {**out, **masked(sig, [ok(x) for x in a])}


# --- fvg_zones -------------------------------------------------------------------------------------------------------------


def fvg_zones(h, l, c, min_atr, max_age, keep=None):
    """Every three-bar gap with its life: ACTIVE -> PARTIAL (entered) -> FILLED (traded to its far edge) /
    INVALIDATED (a close beyond the far edge: an inverse gap of the other side from then) / EXPIRED (over max_age).
    keep: the app's cap (the newest `keep` open gaps of each side, the newest `keep` inverse gaps); the docstring keeps
    every gap."""
    a = R.atr14(h, l, c)
    n = len(c)
    counts = ("bull", "bear", "active_bull", "active_bear", "bull_retest", "bear_retest", "ifvg_bull_retest", "ifvg_bear_retest")
    out = {x: [0.0] * n for x in counts}
    for x in ("near_bull_top", "near_bull_bottom", "near_bull_fill", "near_bull_retests", "near_bull_age", "near_bull_size_atr",
              "near_bear_top", "near_bear_bottom", "near_bear_fill", "near_bear_retests", "near_bear_age", "near_bear_size_atr",
              "dist_bull_atr", "dist_bear_atr", "ifvg_bull_top", "ifvg_bull_bottom", "ifvg_bear_top", "ifvg_bear_bottom"):
        out[x] = [NAN] * n
    gaps = []  # open gaps, oldest first: {"up", "top", "bottom", "born", "fill", "retests", "inside", "size_atr"}
    inverse = []  # inverse gaps, oldest first: {"up", "top", "bottom", "born"}
    for t in range(n):
        kept = []
        for g in gaps:
            up = g["up"]
            into = l[t] <= g["top"] if up else h[t] >= g["bottom"]  # the bar traded into it
            if into:
                depth = g["top"] - max(l[t], g["bottom"]) if up else min(h[t], g["top"]) - g["bottom"]
                g["fill"] = max(g["fill"], min(1.0, depth / (g["top"] - g["bottom"])))
                # convention (fair_value_gap.py:54-55, _walk): "times the price came back into it" counts the visits (a
                # run of bars inside is one return), as its label says.
                if not g["inside"]:
                    g["retests"] += 1
                if (up and c[t] > g["top"]) or (not up and c[t] < g["bottom"]):  # a wick into it, closed back out
                    out["bull_retest" if up else "bear_retest"][t] = 1.0
            g["inside"] = into
            if (up and c[t] < g["bottom"]) or (not up and c[t] > g["top"]):
                inverse.append({"up": not up, "top": g["top"], "bottom": g["bottom"], "born": t})
            elif (up and l[t] <= g["bottom"]) or (not up and h[t] >= g["top"]):
                pass  # filled
            elif t - g["born"] > max_age:
                pass  # expired. convention (fair_value_gap.py:59-64, _walk): the bar's own events count before the age.
            else:
                kept.append(g)
        gaps = kept
        kept = []
        for z in inverse:
            if z["born"] < t:
                # convention (fair_value_gap.py:77, _walk): an inverse gap ends at a close back through it or after
                # max_age bars, as a gap does.
                if (z["up"] and c[t] < z["bottom"]) or (not z["up"] and c[t] > z["top"]) or t - z["born"] > max_age:
                    continue
                if z["up"] and l[t] <= z["top"] and c[t] > z["top"]:
                    out["ifvg_bull_retest"][t] = 1.0
                if not z["up"] and h[t] >= z["bottom"] and c[t] < z["bottom"]:
                    out["ifvg_bear_retest"][t] = 1.0
            kept.append(z)
        inverse = kept[-keep:] if keep else kept
        # convention (fair_value_gap.py:92-96, _walk): a gap must beat min_atr ATR (strictly), the ATR being known and > 0.
        if t >= 2 and ok(a[t]) and a[t] > 0:
            if l[t] - h[t - 2] > min_atr * a[t]:
                gaps.append({"up": True, "top": l[t], "bottom": h[t - 2], "born": t, "fill": 0.0, "retests": 0, "inside": False,
                             "size_atr": (l[t] - h[t - 2]) / a[t]})
                out["bull"][t] = 1.0
            if l[t - 2] - h[t] > min_atr * a[t]:
                gaps.append({"up": False, "top": l[t - 2], "bottom": h[t], "born": t, "fill": 0.0, "retests": 0, "inside": False,
                             "size_atr": (l[t - 2] - h[t]) / a[t]})
                out["bear"][t] = 1.0
            if keep:
                bulls, bears = [g for g in gaps if g["up"]][-keep:], [g for g in gaps if not g["up"]][-keep:]
                gaps = sorted(bulls + bears, key=lambda g: g["born"])
        out["active_bull"][t] = float(sum(1 for g in gaps if g["up"]))
        out["active_bear"][t] = float(sum(1 for g in gaps if not g["up"]))
        # the nearest bullish gap at or below the price (its bottom under the close), the highest top; ties: the oldest
        # (convention, fair_value_gap.py:109, 115, _walk)
        below = [g for g in gaps if g["up"] and g["bottom"] <= c[t]]
        if below:
            g = max(below, key=lambda g: g["top"])
            _near(out, "bull", g, t)
            if ok(a[t]) and a[t] > 0:
                out["dist_bull_atr"][t] = (c[t] - g["top"]) / a[t]
        above = [g for g in gaps if not g["up"] and g["top"] >= c[t]]
        if above:
            g = min(above, key=lambda g: g["bottom"])
            _near(out, "bear", g, t)
            if ok(a[t]) and a[t] > 0:
                out["dist_bear_atr"][t] = (g["bottom"] - c[t]) / a[t]
        ib, sb = [z for z in inverse if z["up"]], [z for z in inverse if not z["up"]]
        if ib:  # the newest still standing
            out["ifvg_bull_top"][t], out["ifvg_bull_bottom"][t] = ib[-1]["top"], ib[-1]["bottom"]
        if sb:
            out["ifvg_bear_top"][t], out["ifvg_bear_bottom"][t] = sb[-1]["top"], sb[-1]["bottom"]
    # convention (fair_value_gap.py:126-128, _walk): the counts and flags are unknown while the ATR is.
    known = [ok(x) for x in a]
    return {**out, **masked({k: out[k] for k in counts}, known)}


def _near(out, side, g, t):
    out[f"near_{side}_top"][t], out[f"near_{side}_bottom"][t] = g["top"], g["bottom"]
    out[f"near_{side}_fill"][t] = 100 * g["fill"]
    out[f"near_{side}_retests"][t] = float(g["retests"])
    out[f"near_{side}_age"][t] = float(t - g["born"])
    out[f"near_{side}_size_atr"][t] = g["size_atr"]  # its size in the ATR of the bar that made it


# --- liquidity -------------------------------------------------------------------------------------------------------------


def liquidity(t, h, l, c, k, tol, keep=None):
    """Untaken swing highs (BSL) and lows (SSL), equal highs / lows, sweeps, the previous week's high and low.
    keep: the app's cap (only the newest `keep` untaken highs and lows are remembered); the docstring keeps every
    untaken swing."""
    a = R.atr14(h, l, c)
    pts = R.swing_points(h, l, k)
    n = len(c)
    keys = ("bsl", "ssl", "bsl_dist_atr", "ssl_dist_atr", "eqh_level", "eql_level", "since_ssl_sweep", "since_bsl_sweep", "pwh", "pwl")
    out = {x: [NAN] * n for x in keys}
    flags = ("eqh", "eql", "ssl_swept", "bsl_swept", "eql_swept", "eqh_swept", "ambiguous")
    for x in flags:
        out[x] = [0.0] * n
    highs, lows = [], []  # untaken levels in the order confirmed: (price, +1 / -1)
    last_ssl = last_bsl = None
    j = 0
    for i in range(n):
        # convention (liquidity.py:89, _walk): equal within tolerance x ATR, exactly equal while the ATR is unknown
        tl = tol * a[i] if ok(a[i]) else 0.0
        eqh0, eql0 = _equal(highs, tl, 1), _equal(lows, tl, -1)
        # A sweep: beyond an untaken level, closed back inside. Either way, beyond is taken.
        swept_l = any(l[i] < x[0] < c[i] for x in lows)
        swept_h = any(c[i] < x[0] < h[i] for x in highs)
        if swept_l and swept_h:
            out["ambiguous"][i] = 1.0  # both sides on one bar: counted as neither
        else:
            if swept_l:
                out["ssl_swept"][i], last_ssl = 1.0, i
                # convention (liquidity.py:100, _walk): equal lows are swept when their outer (lower) level is
                if eql0 is not None and l[i] < eql0 < c[i]:
                    out["eql_swept"][i] = 1.0
            if swept_h:
                out["bsl_swept"][i], last_bsl = 1.0, i
                if eqh0 is not None and h[i] > eqh0 > c[i]:
                    out["eqh_swept"][i] = 1.0
        lows = [x for x in lows if not l[i] < x[0]]
        highs = [x for x in highs if not h[i] > x[0]]
        # convention (liquidity.py:105-114, _walk): the swings confirmed at this bar join after the bar has been judged
        while j < len(pts) and pts[j][0] <= i:
            (highs if pts[j][3] == 1 else lows).append((pts[j][2], pts[j][3]))
            j += 1
        if keep:
            highs, lows = highs[-keep:], lows[-keep:]
        up = [x[0] for x in highs if x[0] > c[i]]
        dn = [x[0] for x in lows if x[0] < c[i]]
        if up:
            out["bsl"][i] = min(up)
            if ok(a[i]) and a[i] > 0:
                out["bsl_dist_atr"][i] = (min(up) - c[i]) / a[i]
        if dn:
            out["ssl"][i] = max(dn)
            if ok(a[i]) and a[i] > 0:
                out["ssl_dist_atr"][i] = (c[i] - max(dn)) / a[i]
        eqh, eql = _equal(highs, tl, 1), _equal(lows, tl, -1)
        if eqh is not None:
            out["eqh"][i], out["eqh_level"][i] = 1.0, eqh
        if eql is not None:
            out["eql"][i], out["eql_level"][i] = 1.0, eql
        if last_ssl is not None:
            out["since_ssl_sweep"][i] = float(i - last_ssl)
        if last_bsl is not None:
            out["since_bsl_sweep"][i] = float(i - last_bsl)
    # The previous week's high and low. convention (liquidity.py:30-39, _weeks): the week (from Monday, IST) before this one
    # among the bars' weeks.
    weeks = []
    for i in range(n):
        wk = week_key(t[i])
        if not weeks or weeks[-1][0] != wk:
            weeks.append([wk, h[i], l[i]])
        weeks[-1][1], weeks[-1][2] = max(weeks[-1][1], h[i]), min(weeks[-1][2], l[i])
    w = -1
    for i in range(n):
        if not i or week_key(t[i]) != week_key(t[i - 1]):
            w += 1
        if w:
            out["pwh"][i], out["pwl"][i] = weeks[w - 1][1], weeks[w - 1][2]
    # convention (liquidity.py:69-70, _liquidity): the flags are unknown while the ATR is.
    return {**out, **masked({x: out[x] for x in flags}, [ok(x) for x in a])}


def _equal(levels, tl, side):
    """Equal highs (lows): the most recent pair of untaken levels within tl (the newest level and the nearest before it
    that is within tl): its outer price. convention (liquidity.py:42-48, _equal): the outer price is the level."""
    for x in range(len(levels) - 1, 0, -1):
        for y in range(x - 1, -1, -1):
            if abs(levels[x][0] - levels[y][0]) <= tl:
                return max(levels[x][0], levels[y][0]) if side > 0 else min(levels[x][0], levels[y][0])
    return None


# --- vp ---------------------------------------------------------------------------------------------------------------------


def _hist(idx, h, l, v, base, width):
    """Each bar's volume spread evenly over the price bins its range touches (bin b = [base + b w, base + (b+1) w))."""
    hist = {}
    for k in idx:
        lo_b, hi_b = math.floor((l[k] - base) / width), math.floor((h[k] - base) / width)
        for b in range(lo_b, hi_b + 1):
            hist[b] = hist.get(b, 0.0) + (v[k] / (hi_b - lo_b + 1) if v[k] > 0 else 0.0)
    return hist


def _levels(hist, base, width, value_area, lo_end, hi_end):
    """POC (the busiest bin, the lowest on a tie) and the value area grown one bin at a time toward the busier
    neighbour (ties up) until it holds value_area% of the volume, within the bins lo_end..hi_end."""
    total = sum(hist.values())
    if total <= 0:
        return None
    top = min(b for b in hist if hist[b] == max(hist.values()))
    lo_k = hi_k = top
    acc = hist[top]
    while acc < total * value_area / 100 and (lo_k > lo_end or hi_k < hi_end):
        up = hist.get(hi_k + 1, 0.0) if hi_k < hi_end else -1.0
        dn = hist.get(lo_k - 1, 0.0) if lo_k > lo_end else -1.0
        if up >= dn:
            hi_k, acc = hi_k + 1, acc + max(up, 0.0)
        else:
            lo_k, acc = lo_k - 1, acc + max(dn, 0.0)
    return base + (top + 0.5) * width, base + (hi_k + 1) * width, base + lo_k * width


def vp(t, o, h, l, c, v, mode, value_area):
    """The volume profile of the session so far, of the previous session, or of the previous week. The bins are 0.1% of
    the price (0.05 at least). convention: the session's bins start from 0.97 x its first open, 0.1% of that open wide
    (volume_profile.py:136-137, _session_walk), and span the bins with volume (the slice in its line 149); the
    previous session's and week's start from their lowest low, 0.1% of it wide, and span its whole range (profile(),
    volume_profile.py:35-50); the POC is the lowest of equally busy bins (np.argmax, line 76)."""
    a = R.atr14(h, l, c)
    n = len(c)
    out = {x: [NAN] * n for x in ("poc", "vah", "val", "position", "poc_dist_atr")}
    width_at = [NAN] * n
    keys = [week_key(x) if mode == "week" else R.ist_day(x) for x in t]  # convention: the period before among the bars'
    start = 0
    prev = None
    for i in range(n):
        if i and keys[i] != keys[i - 1]:
            if mode != "session":  # the period before is finished
                idx = list(range(start, i))
                base = min(l[k] for k in idx)
                width = max(base * 0.001, 0.05)
                hist = _hist(idx, h, l, v, base, width)
                top_b = math.floor((max(h[k] for k in idx) - base) / width)
                lv = _levels(hist, base, width, value_area, 0, top_b)
                prev = (lv, width) if lv else None
            start = i
        if mode == "session":
            base, width = o[start] * 0.97, max(o[start] * 0.001, 0.05)
            hist = _hist(range(start, i + 1), h, l, v, base, width)
            filled = [b for b in hist if hist[b] > 0]
            lv = _levels(hist, base, width, value_area, min(filled), max(filled)) if filled else None
            cur = (lv, width) if lv else None
        else:
            cur = prev
        if not cur:
            continue
        (poc, vah, val), width_at[i] = cur
        out["poc"][i], out["vah"][i], out["val"][i] = poc, vah, val
        # a close on the VAH (VAL) itself is inside; equal to 1e-9 (the levels are sums of bin widths, rounded in floats)
        eps = 1e-9 * abs(c[i])
        out["position"][i] = 1.0 if c[i] - vah > eps else -1.0 if val - c[i] > eps else 0.0
        if ok(a[i]) and a[i] > 0:
            out["poc_dist_atr"][i] = (c[i] - poc) / a[i]
    return out, width_at


# --- price_action ----------------------------------------------------------------------------------------------------------


def price_action(o, h, l, c, lookback, retest_bars, tol, pullback_near_ema=False):
    """pullback_near_ema: also the app's extra pullback condition (a close within 0.25 ATR of the 20 EMA), which the
    docstring does not state: only so that the bias, built on every event, can be checked apart from that disagreement."""
    a = R.atr14(h, l, c)
    e20, e50 = R.ema(c, 20), R.ema(c, 50)
    n = len(c)
    rng = [h[i] - l[i] for i in range(n)]
    keys = ("breakout", "breakdown", "retest_up", "retest_down", "false_up", "false_down", "consolidation", "expansion",
            "compression", "rejection_up", "rejection_down", "pullback_up", "pullback_down", "bias")
    out = {x: [0.0] * n for x in keys}
    for x in ("level_up", "level_down", "breakout_level", "breakdown_level"):
        out[x] = [NAN] * n
    bo = bd = None  # the open breakout (breakdown): (level, bar)
    side, side_bar = 0, None
    for i in range(n):
        if i >= lookback:
            out["level_up"][i] = max(h[i - lookback : i])  # the highest high of the `lookback` bars before
            out["level_down"][i] = min(l[i - lookback : i])
        tl = tol * a[i] if ok(a[i]) else 0.0
        # retests and failures of the breakout before this bar, within retest_bars of it
        if bo and i - bo[1] > retest_bars:
            bo = None
        if bo:
            if c[i] < bo[0]:
                out["false_up"][i], bo = 1.0, None
            elif l[i] <= bo[0] + tl:  # back to the level; holding = not closed under it (convention: price_action.py:107)
                out["retest_up"][i] = 1.0
        if bd and i - bd[1] > retest_bars:
            bd = None
        if bd:
            if c[i] > bd[0]:
                out["false_down"][i], bd = 1.0, None
            elif h[i] >= bd[0] - tl:
                out["retest_down"][i] = 1.0
        if i >= lookback:
            above, below = c[i] > out["level_up"][i], c[i] < out["level_down"][i]
            was_above = i > lookback and c[i - 1] > out["level_up"][i - 1]
            was_below = i > lookback and c[i - 1] < out["level_down"][i - 1]
            if above and not was_above:  # the first close above the range high
                out["breakout"][i], bo = 1.0, (out["level_up"][i], i)
            if below and not was_below:
                out["breakdown"][i], bd = 1.0, (out["level_down"][i], i)
        if bo:
            out["breakout_level"][i] = bo[0]
        if bd:
            out["breakdown_level"][i] = bd[0]
        r = rng[i]
        if ok(a[i]):
            out["consolidation"][i] = float(i >= 9 and max(h[i - 9 : i + 1]) - min(l[i - 9 : i + 1]) <= 1.5 * a[i])
            if r >= 0.5 * a[i] and r > 0:  # a bar of half an ATR or more, a wick of 60% of it, closing in the other third
                lw, uw = min(o[i], c[i]) - l[i], h[i] - max(o[i], c[i])
                loc = (c[i] - l[i]) / r
                out["rejection_up"][i] = float(lw >= 0.6 * r and loc >= 2 / 3)
                out["rejection_down"][i] = float(uw >= 0.6 * r and loc <= 1 / 3)
        if i >= 10:
            out["expansion"][i] = float(r >= 2 * sum(rng[i - 10 : i]) / 10)
        if i >= 19:
            out["compression"][i] = float(sum(rng[i - 4 : i + 1]) / 5 < 0.6 * sum(rng[i - 19 : i + 1]) / 20)
        if i >= 3 and ok(e20[i], e50[i]):
            up = e20[i] > e50[i] and c[i] > e50[i] and c[i] < c[i - 3]
            dn = e20[i] < e50[i] and c[i] < e50[i] and c[i] > c[i - 3]
            if pullback_near_ema:
                up = up and c[i] < e20[i] + 0.25 * a[i]
                dn = dn and c[i] > e20[i] - 0.25 * a[i]
            out["pullback_up"][i], out["pullback_down"][i] = float(up), float(dn)
        bull = any(out[x][i] for x in ("breakout", "retest_up", "false_down", "rejection_up", "pullback_up"))
        bear = any(out[x][i] for x in ("breakdown", "retest_down", "false_up", "rejection_down", "pullback_down"))
        if bull or bear:
            # convention (price_action.py:130): bullish and bearish events on one bar = no side from there
            side, side_bar = (1 if bull else -1) if bull != bear else 0, i
        out["bias"][i] = float(side) if side_bar is not None and i - side_bar <= retest_bars else 0.0
    # convention (price_action.py:87): the events are unknown (NaN) until the range, the ATR, the 50 EMA and
    # the 10 ranges before exist, and from bar 20 on.
    known = [i >= lookback and ok(a[i], e50[i]) and i >= 20 for i in range(n)]
    levels = ("level_up", "level_down", "breakout_level", "breakdown_level")
    return {**masked({k: v for k, v in out.items() if k not in levels}, known), **{k: out[k] for k in levels}}


# --- candle_bias ------------------------------------------------------------------------------------------------------------

# The registry's candle patterns by side, from their descriptions; doji, spinning top, inside and outside bars are no side.
BULLISH = ("hammer", "inverted_hammer", "bullish_engulfing", "bullish_harami", "piercing", "morning_star",
           "three_white_soldiers", "marubozu_bull", "tweezer_bottom", "pin_bar_bull", "dragonfly_doji")
BEARISH = ("shooting_star", "hanging_man", "bearish_engulfing", "bearish_harami", "dark_cloud", "evening_star",
           "three_black_crows", "marubozu_bear", "tweezer_top", "pin_bar_bear", "gravestone_doji")


def candle_bias(bull_bar, bear_bar, known_bar, n):
    """bull_bar[i] / bear_bar[i]: bar i fits at least one bullish / bearish pattern; known_bar[i]: every pattern is known
    there. A bar counts once however many patterns it fits; a bar with both counts on both sides, so it is no side."""
    m = len(bull_bar)
    out = {x: [NAN] * m for x in ("bias", "bull", "bear")}
    for i in range(m):
        lo = i - n + 1
        # convention (candlestick.py:79, _candle_bias): unknown until every pattern is known on each of the N bars
        if lo < 0 or not all(known_bar[lo : i + 1]):
            continue
        bu = sum(1 for k in range(lo, i + 1) if bull_bar[k])
        be = sum(1 for k in range(lo, i + 1) if bear_bar[k])
        out["bull"][i], out["bear"][i] = float(bu), float(be)
        out["bias"][i] = 1.0 if bu and not be else -1.0 if be and not bu else 0.0
    return out


# --- sr_zones -----------------------------------------------------------------------------------------------------------------


def _clusters(points, tl):
    zones = []
    for p in sorted(points):
        if zones and p - zones[-1][1] <= tl:  # within the tolerance of the zone's nearest swing: the same zone
            zones[-1][1] = p
            zones[-1][2] += 1
        else:
            zones.append([p, p, 1])
    return zones


def sr_zones(h, l, c, k, tol, last=20, atr_refresh=None):
    """The last `last` confirmed swings (highs and lows together) merged into zones (sorted by price, a swing within
    tol ATR of the zone's top joins it). Support: the nearest zone at or under the close; resistance: at or over it.
    atr_refresh: the app's convention, zones re-clustered only when a swing is added or the ATR has moved by more than
    this share since the last clustering (support_resistance.py:77, _walk); None: with this bar's ATR."""
    a = R.atr14(h, l, c)
    pts = R.swing_points(h, l, k)
    n = len(c)
    keys = ("support", "support_low", "support_touches", "resistance", "resistance_high", "resistance_touches",
            "room_up_atr", "room_down_atr", "in_zone")
    out = {x: [NAN] * n for x in keys}
    known = []
    zones, used, dirty = [], None, False
    j = 0
    for i in range(n):
        while j < len(pts) and pts[j][0] <= i:
            known.append(pts[j][2])
            j += 1
            dirty = True
        known = known[-last:]
        # convention (support_resistance.py:72, _walk): unknown with fewer than 4 swings (or no ATR)
        if not ok(a[i]) or a[i] <= 0 or len(known) < 4:
            continue
        tl = tol * a[i]
        if atr_refresh is None or dirty or used is None or abs(tl - used) > atr_refresh * used:
            zones, used, dirty = _clusters(known, tl), tl, False
        out["room_up_atr"][i] = out["room_down_atr"][i] = 99.0
        sup = [z for z in zones if z[0] <= c[i]]
        res = [z for z in zones if z[1] >= c[i]]
        if sup:
            z = max(sup, key=lambda z: z[1])
            # convention (support_resistance.py:84-88): a zone around the close supports from the close down: its top is the close
            out["support"][i], out["support_low"][i], out["support_touches"][i] = min(z[1], c[i]), z[0], float(z[2])
            out["room_down_atr"][i] = max(0.0, c[i] - z[1]) / a[i]
        if res:
            z = min(res, key=lambda z: z[0])
            out["resistance"][i], out["resistance_high"][i], out["resistance_touches"][i] = max(z[0], c[i]), z[1], float(z[2])
            out["room_up_atr"][i] = max(0.0, z[0] - c[i]) / a[i]
        # convention (support_resistance.py:90): a zone reaches half the tolerance (this bar's) beyond its outer swings (a one-swing zone
        # is one price)
        out["in_zone"][i] = float(any(z[0] - 0.5 * tl <= c[i] <= z[1] + 0.5 * tl for z in zones))
    return out


# --- regime_state -------------------------------------------------------------------------------------------------------------

BULL_TREND, BEAR_TREND, SIDEWAYS, CHOPPY, BREAKOUT, REVERSAL, UNCERTAIN = 1, 2, 3, 4, 5, 6, 0


def regime_state(t, o, h, l, c, minutes, both_ways_at_choppy=True):
    """The docstring's rules in its precedence. both_ways_at_choppy: a reversal (breakout) both ways counts at the
    CHOPPY rule's place in the order (the app's reading, market_regime.py:66-68, _regime_state); False: at its own."""
    n = len(c)
    st = R.structure(h, l, c, 3)
    sm = smc(o, h, l, c, 3, 1.5)
    pa = price_action(o, h, l, c, 20, 10, 0.25)
    ss = swing_state(h, l, 3)["state"]
    ch = R.chop(h, l, c, 14)
    _, _, adx = R.dmi(h, l, c, 14)
    a = R.atr14(h, l, c)
    # convention (market_regime.py:48): "the 20 EMA sloping" = its change over the last 5 bars (the ema_slope indicator)
    _, slope = R.ema_slope(c, a, 20, 5)
    natr = [100 * x / y if ok(x) else NAN for x, y in zip(a, c)]
    per_day = max(1, 375 // max(1, minutes))
    out = {x: [NAN] * n for x in ("regime", "bias", "volatility")}
    for i in range(n):
        lo5, lo3 = max(0, i - 4), max(0, i - 2)
        rev_up = any(st["choch_up"][k] or sm["mss_up"][k] == 1 for k in range(lo5, i + 1))
        rev_dn = any(st["choch_down"][k] or sm["mss_down"][k] == 1 for k in range(lo5, i + 1))
        bo_up = any(pa["breakout"][k] == 1 and pa["expansion"][k] == 1 for k in range(lo3, i + 1))
        bo_dn = any(pa["breakdown"][k] == 1 and pa["expansion"][k] == 1 for k in range(lo3, i + 1))
        flips = sum(1 for k in range(max(1, i - 29), i + 1) if st["trend"][k] != st["trend"][k - 1])
        # volatility: the NATR against its median over the last five sessions. convention: the
        # last 5 sessions' worth of bars (one session's at least), market_regime.py:58-59.
        w = [x for x in natr[max(0, i - 5 * per_day + 1) : i + 1] if ok(x)]
        if len(w) >= per_day and ok(natr[i]):
            med = median(w)
            out["volatility"][i] = 1.0 if natr[i] > 1.5 * med else -1.0 if natr[i] < 0.7 * med else 0.0
        if not ok(ch[i], adx[i], slope[i], ss[i]):  # unknown inputs (warming up): no regime at all
            continue
        rules = [
            (REVERSAL, rev_up != rev_dn, 1 if rev_up else -1),
            (BREAKOUT, bo_up != bo_dn, 1 if bo_up else -1),
            (CHOPPY, ch[i] > 61.8 or flips >= 3 or (rev_up and rev_dn) or (bo_up and bo_dn), 0),
            (BULL_TREND, ss[i] == 1 and slope[i] > 0 and adx[i] >= 20, 1),
            (BEAR_TREND, ss[i] == -1 and slope[i] < 0 and adx[i] >= 20, -1),
            (SIDEWAYS, adx[i] < 20, 0),
        ]
        if not both_ways_at_choppy:
            rules = [(CHOPPY, rev_up and rev_dn, 0), rules[0], (CHOPPY, bo_up and bo_dn, 0), *rules[1:]]
        reg, side = next(((r, s) for r, hold, s in rules if hold), (UNCERTAIN, 0))
        out["regime"][i], out["bias"][i] = float(reg), float(side)
    return out


# --- chart_bias: the confirmations its life starts from ------------------------------------------------------------------------

# The registry's swing-based chart patterns (chart_patterns.py docstring) and the output that is each one's confirmation
# (a close through its line), by side, from the patterns' own output labels.
CONFIRMS_BULL = (("head_shoulders", "break_up"), ("double_top_bottom", "double_bottom"), ("flag", "breakout_up"),
                 ("triangle", "breakout_up"), ("wedge", "breakout_up"), ("rectangle", "breakout_up"))
CONFIRMS_BEAR = (("head_shoulders", "break_down"), ("double_top_bottom", "double_top"), ("flag", "breakout_down"),
                 ("triangle", "breakout_down"), ("wedge", "breakout_down"), ("rectangle", "breakout_down"))
