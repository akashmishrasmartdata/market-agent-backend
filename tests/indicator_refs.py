"""Reference calculations for tests/test_indicator_reference.py, written straight from the published formulas
(TradingView's Pine reference and built-in scripts, TA-Lib's C code, the indicators' authors) and, for the indicators
defined by their own description (the day, volume, levels, swing structure), from that description: one bar at a time
in plain Python lists. Nothing here imports app/trading/indicators.py: a value both agree on was reached twice,
independently. Also the bars they run on: NSE-like intraday bars made from a fixed seed."""

from __future__ import annotations

import math
import random
from datetime import date, datetime, timedelta, timezone

NAN = float("nan")
IST = timezone(timedelta(hours=5, minutes=30))


def ok(*v):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in v)


# --- building blocks (Pine: ta.sma, ta.ema, ta.rma, ta.wma, ta.highest, ta.lowest, ta.tr, ta.change) -------------------


def sma(x, n):
    out = [NAN] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1 : i + 1]
        if ok(*w):
            out[i] = sum(w) / n
    return out


def _exp(x, n, alpha):
    """Started from the SMA of the first n known values (TA-Lib's EMA, Pine's ta.rma)."""
    out = [NAN] * len(x)
    start = next((i for i, v in enumerate(x) if ok(v)), None)
    if start is None or start + n > len(x):
        return out
    prev = sum(x[start : start + n]) / n
    out[start + n - 1] = prev
    for i in range(start + n, len(x)):
        prev = alpha * x[i] + (1 - alpha) * prev
        out[i] = prev
    return out


def ema(x, n):
    return _exp(x, n, 2 / (n + 1))


def rma(x, n):
    return _exp(x, n, 1 / n)


def wma(x, n):
    out = [NAN] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1 : i + 1]
        if ok(*w):
            out[i] = sum((k + 1) * v for k, v in enumerate(w)) / (n * (n + 1) / 2)
    return out


def highest(x, n):
    return [max(x[i - n + 1 : i + 1]) if i >= n - 1 else NAN for i in range(len(x))]


def lowest(x, n):
    return [min(x[i - n + 1 : i + 1]) if i >= n - 1 else NAN for i in range(len(x))]


def tr(h, l, c, first_known=True):
    """ta.tr(true): high - low on the first bar; ta.tr: unknown there."""
    out = []
    for i in range(len(c)):
        if i == 0:
            out.append(h[0] - l[0] if first_known else NAN)
        else:
            out.append(max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
    return out


def chg(x, k=1):
    return [x[i] - x[i - k] if i >= k else NAN for i in range(len(x))]


def msum(x, n):
    return [sum(x[i - n + 1 : i + 1]) if i >= n - 1 and ok(*x[i - n + 1 : i + 1]) else NAN for i in range(len(x))]


def stdev(x, n, ddof=0):
    out = [NAN] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1 : i + 1]
        if ok(*w):
            m = sum(w) / n
            out[i] = math.sqrt(sum((v - m) ** 2 for v in w) / (n - ddof))
    return out


def linreg(x, n):
    """ta.linreg(x, n, 0): the least-squares line through the last n values, at the last."""
    out = [NAN] * len(x)
    xs = list(range(n))
    mx = (n - 1) / 2
    for i in range(n - 1, len(x)):
        w = x[i - n + 1 : i + 1]
        if not ok(*w):
            continue
        my = sum(w) / n
        b = sum((a - mx) * (y - my) for a, y in zip(xs, w)) / sum((a - mx) ** 2 for a in xs)
        out[i] = my + b * (n - 1 - mx)
    return out


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


# --- trend ------------------------------------------------------------------------------------------------------------


def hma(c, n):
    # ta.hma: wma(2 * wma(src, length / 2) - wma(src, length), round(sqrt(length)))
    half, full = wma(c, max(1, n // 2)), wma(c, n)
    return wma([2 * a - b for a, b in zip(half, full)], max(1, round(math.sqrt(n))))


def zlema(c, n):
    lag = max(1, (n - 1) // 2)
    return ema([c[i] + (c[i] - c[i - lag]) if i >= lag else NAN for i in range(len(c))], n)


def vwma(c, v, n):
    return [a / b if ok(a, b) and b else NAN for a, b in zip(sma([x * y for x, y in zip(c, v)], n), sma(v, n))]


def supertrend(h, l, c, n, mult):
    """Pine's pine_supertrend (ta.supertrend): returns (line, direction) with +1 = up (TradingView's -1)."""
    a = rma(tr(h, l, c), n)
    line, d = [NAN] * len(c), [NAN] * len(c)
    lo_b = up_b = NAN
    prev_dir = None
    prev_line = prev_up = NAN
    for i in range(len(c)):
        if not ok(a[i]):
            continue
        src = (h[i] + l[i]) / 2
        lower, upper = src - mult * a[i], src + mult * a[i]
        p_lo = lo_b if ok(lo_b) else 0.0
        p_up = up_b if ok(up_b) else 0.0
        pc = c[i - 1] if i else NAN
        lower = lower if (lower > p_lo or (ok(pc) and pc < p_lo)) else p_lo
        upper = upper if (upper < p_up or (ok(pc) and pc > p_up)) else p_up
        if prev_dir is None:
            tv_dir = 1
        elif prev_line == prev_up:
            tv_dir = -1 if c[i] > upper else 1
        else:
            tv_dir = 1 if c[i] < lower else -1
        st = lower if tv_dir == -1 else upper
        line[i], d[i] = st, -tv_dir
        lo_b, up_b, prev_dir, prev_line, prev_up = lower, upper, tv_dir, st, upper
    return line, d


def ichimoku(h, l, n1, n2, n3):
    # TradingView's built-in: leading spans plotted with offset = displacement - 1
    don = lambda n: [(a + b) / 2 if ok(a, b) else NAN for a, b in zip(highest(h, n), lowest(l, n))]  # noqa: E731
    conv, base, lead2 = don(n1), don(n2), don(n3)
    lead1 = [(a + b) / 2 if ok(a, b) else NAN for a, b in zip(conv, base)]
    off = n2 - 1
    shift = lambda x: [x[i - off] if i >= off else NAN for i in range(len(x))]  # noqa: E731
    return conv, base, shift(lead1), shift(lead2)


def vortex(h, l, c, n):
    vmp = msum([abs(h[i] - l[i - 1]) if i else NAN for i in range(len(c))], n)
    vmm = msum([abs(l[i] - h[i - 1]) if i else NAN for i in range(len(c))], n)
    s = msum(tr(h, l, c), n)
    return [a / b if ok(a, b) else NAN for a, b in zip(vmp, s)], [a / b if ok(a, b) else NAN for a, b in zip(vmm, s)]


def aroon(h, l, n):
    # TA-Lib: bars since the highest high / lowest low of the last n + 1 bars, the latest one on a tie
    up, dn = [NAN] * len(h), [NAN] * len(h)
    for i in range(n, len(h)):
        wh, wl = h[i - n : i + 1], l[i - n : i + 1]
        hi_at = max(k for k in range(n + 1) if wh[k] == max(wh))
        lo_at = max(k for k in range(n + 1) if wl[k] == min(wl))
        up[i], dn[i] = 100 * hi_at / n, 100 * lo_at / n
    return up, dn


# --- momentum -----------------------------------------------------------------------------------------------------------


def rsi(c, n):
    d = chg(c)
    up = rma([max(x, 0.0) if ok(x) else NAN for x in d], n)
    dn = rma([max(-x, 0.0) if ok(x) else NAN for x in d], n)
    return [100.0 if b == 0 else 0.0 if a == 0 else 100 - 100 / (1 + a / b) if ok(a, b) else NAN for a, b in zip(up, dn)]


def dmi(h, l, c, n):
    """Pine's DMI script: (+DI, -DI, ADX)."""
    up, down = chg(h), [-x if ok(x) else NAN for x in chg(l)]
    pdm = [NAN if not ok(u) else (u if u > d and u > 0 else 0.0) for u, d in zip(up, down)]
    mdm = [NAN if not ok(d) else (d if d > u and d > 0 else 0.0) for u, d in zip(up, down)]
    trur = rma(tr(h, l, c, first_known=False), n)
    plus = [100 * a / t if ok(a, t) else NAN for a, t in zip(rma(pdm, n), trur)]
    minus = [100 * a / t if ok(a, t) else NAN for a, t in zip(rma(mdm, n), trur)]
    dx = [abs(p - m) / (1 if p + m == 0 else p + m) if ok(p, m) else NAN for p, m in zip(plus, minus)]
    return plus, minus, [100 * x if ok(x) else NAN for x in rma(dx, n)]


def macd(c, fast, slow, sig):
    m = [a - b if ok(a, b) else NAN for a, b in zip(ema(c, fast), ema(c, slow))]
    s = ema(m, sig)
    return m, s


def tsi(c, long, short):
    pc = chg(c)
    num = ema(ema(pc, long), short)
    den = ema(ema([abs(x) if ok(x) else NAN for x in pc], long), short)
    return [100 * a / b if ok(a, b) and b else NAN for a, b in zip(num, den)]


def cmo(c, n):
    # ta.cmo: Chande's sums of the up and down changes
    d = chg(c)
    up = msum([max(x, 0.0) if ok(x) else NAN for x in d], n)
    dn = msum([max(-x, 0.0) if ok(x) else NAN for x in d], n)
    return [100 * (a - b) / (a + b) if ok(a, b) and a + b else NAN for a, b in zip(up, dn)]


def uo(h, l, c, f, m, s):
    bp = [c[i] - min(l[i], c[i - 1]) if i else NAN for i in range(len(c))]
    t = [max(h[i], c[i - 1]) - min(l[i], c[i - 1]) if i else NAN for i in range(len(c))]
    avg = lambda n: [a / b if ok(a, b) else NAN for a, b in zip(msum(bp, n), msum(t, n))]  # noqa: E731
    a1, a2, a3 = avg(f), avg(m), avg(s)
    return [100 * (4 * x + 2 * y + z) / 7 if ok(x, y, z) else NAN for x, y, z in zip(a1, a2, a3)]


def trix_tv_units(c, n):
    """TRIX in TradingView's units (x 10,000) on the close (TradingView takes the log first; TA-Lib gives %)."""
    e = ema(ema(ema(c, n), n), n)
    return [10000 * (e[i] / e[i - 1] - 1) if i and ok(e[i], e[i - 1]) else NAN for i in range(len(c))]


def squeeze_momentum(h, l, c, n):
    mid = [(a + b) / 2 if ok(a, b) else NAN for a, b in zip(highest(h, n), lowest(l, n))]
    avg = sma(c, n)
    return linreg([c[i] - (mid[i] + avg[i]) / 2 if ok(mid[i], avg[i]) else NAN for i in range(len(c))], n)


# --- volume -------------------------------------------------------------------------------------------------------------


def mfi(h, l, c, v, n):
    """TA-Lib's MFI: an unchanged typical price (within rounding) is neither flow."""
    tp = [(a + b + d) / 3 for a, b, d in zip(h, l, c)]
    pos, neg = [NAN] * len(c), [NAN] * len(c)
    for i in range(1, len(c)):
        d = tp[i] - tp[i - 1]
        if abs(d) <= 1e-9 * abs(tp[i]):
            d = 0.0
        pos[i], neg[i] = (tp[i] * v[i] if d > 0 else 0.0), (tp[i] * v[i] if d < 0 else 0.0)
    return [100 * a / (a + b) if ok(a, b) and a + b else NAN for a, b in zip(msum(pos, n), msum(neg, n))]


def cmf(h, l, c, v, n):
    ad = [0.0 if (c[i] == h[i] and c[i] == l[i]) or h[i] == l[i] else (2 * c[i] - l[i] - h[i]) / (h[i] - l[i]) * v[i] for i in range(len(c))]
    return [a / b if ok(a, b) and b else NAN for a, b in zip(msum(ad, n), msum(v, n))]


def efi(c, v, n):
    return ema([d * x if ok(d) else NAN for d, x in zip(chg(c), v)], n)


def pvt(c, v):
    out, acc = [], 0.0
    for i in range(len(c)):
        if i:
            acc += (c[i] - c[i - 1]) / c[i - 1] * v[i]
        out.append(acc)
    return out


def pvo(v, f, s):
    a, b = ema(v, f), ema(v, s)
    return [(x - y) / y * 100 if ok(x, y) and y else NAN for x, y in zip(a, b)]


def eom(h, l, v, n, div):
    hl2 = [(a + b) / 2 for a, b in zip(h, l)]
    raw = [div * (hl2[i] - hl2[i - 1]) * (h[i] - l[i]) / max(v[i], 1) if i else NAN for i in range(len(h))]
    return sma(raw, n)


def obv(c, v):
    out, acc = [], 0.0
    for i in range(len(c)):
        if i:
            acc += v[i] if c[i] > c[i - 1] else -v[i] if c[i] < c[i - 1] else 0.0
        out.append(acc)
    return out


def ist_day(t):
    return datetime.fromtimestamp(t, IST).date()


def ist_minute(t):
    d = datetime.fromtimestamp(t, IST)
    return d.hour * 60 + d.minute


def vwap_bands(t, h, l, c, v, m1):
    """TradingView's session VWAP (hlc3, restarting each IST day) and its standard-deviation band, the deviation
    taken the long way: the volume-weighted mean of the squared distances from the VWAP over today's bars so far."""
    out_v, out_u = [NAN] * len(c), [NAN] * len(c)
    start = 0
    for i in range(len(c)):
        if i and ist_day(t[i]) != ist_day(t[i - 1]):
            start = i
        tps = [(h[k] + l[k] + c[k]) / 3 for k in range(start, i + 1)]
        vs = v[start : i + 1]
        sv = sum(vs)
        if sv > 0:
            vw = sum(a * b for a, b in zip(tps, vs)) / sv
            out_v[i] = vw
            out_u[i] = vw + m1 * math.sqrt(sum(b * (a - vw) ** 2 for a, b in zip(tps, vs)) / sv)
    return out_v, out_u


# --- volatility ---------------------------------------------------------------------------------------------------------


def keltner(h, l, c, n, mult, atr_n):
    m, a = ema(c, n), rma(tr(h, l, c), atr_n)
    return [x + mult * y if ok(x, y) else NAN for x, y in zip(m, a)], m


def chop(h, l, c, n):
    s = msum(tr(h, l, c), n)
    hi, lo = highest(h, n), lowest(l, n)
    return [100 * math.log10(a / (b - d)) / math.log10(n) if ok(a, b, d) and b > d else NAN for a, b, d in zip(s, hi, lo)]


def bbands(c, n, k):
    m, s = sma(c, n), stdev(c, n)
    return [a + k * b if ok(a, b) else NAN for a, b in zip(m, s)], m, [a - k * b if ok(a, b) else NAN for a, b in zip(m, s)]


# --- levels and the day ---------------------------------------------------------------------------------------------------


def daily(t, o, h, l, c):
    """{IST day: (open, high, low, close)} from the bars."""
    out = {}
    for i in range(len(t)):
        d = ist_day(t[i])
        if d not in out:
            out[d] = [o[i], h[i], l[i], c[i]]
        else:
            r = out[d]
            r[1], r[2], r[3] = max(r[1], h[i]), min(r[2], l[i]), c[i]
    return out


def prev_day(t, o, h, l, c):
    days = daily(t, o, h, l, c)
    order = sorted(days)
    before = {d: days[order[k - 1]] if k else None for k, d in enumerate(order)}
    return [before[ist_day(x)] for x in t]


def pivots(p, kind):
    if p is None:
        return None
    _, h, l, c = p
    r = h - l
    if kind == "classic":
        pp = (h + l + c) / 3
        return {"p": pp, "r1": 2 * pp - l, "s1": 2 * pp - h, "r2": pp + r, "s2": pp - r, "r3": h + 2 * (pp - l), "s3": l - 2 * (h - pp)}
    if kind == "fibonacci":
        pp = (h + l + c) / 3
        return {"p": pp, "r1": pp + 0.382 * r, "s1": pp - 0.382 * r, "r2": pp + 0.618 * r, "s2": pp - 0.618 * r, "r3": pp + r, "s3": pp - r}
    if kind == "camarilla":
        return {"p": (h + l + c) / 3, "r1": c + r * 1.1 / 12, "s1": c - r * 1.1 / 12, "r2": c + r * 1.1 / 6, "s2": c - r * 1.1 / 6,
                "r3": c + r * 1.1 / 4, "s3": c - r * 1.1 / 4}
    pp = (h + l + 2 * c) / 4  # woodie
    return {"p": pp, "r1": 2 * pp - l, "s1": 2 * pp - h, "r2": pp + r, "s2": pp - r, "r3": h + 2 * (pp - l), "s3": l - 2 * (h - pp)}


# --- the indicators defined by their description ------------------------------------------------------------------------

OPEN, CLOSE = 9 * 60 + 15, 15 * 60 + 30


def atr14(h, l, c):
    return rma(tr(h, l, c), 14)


def session(t, interval):
    since, to, bar = [], [], []
    k = 0
    for i in range(len(t)):
        k = 1 if not i or ist_day(t[i]) != ist_day(t[i - 1]) else k + 1
        m = ist_minute(t[i])
        since.append(m - OPEN + interval)
        to.append(CLOSE - m - interval)
        bar.append(k)
    return since, to, bar


def price(o, h, l, c):
    out = {k: [] for k in ("change_pct", "body_pct", "range_pct", "upper_wick_pct", "lower_wick_pct")}
    for i in range(len(c)):
        r = h[i] - l[i]
        out["change_pct"].append((c[i] / c[i - 1] - 1) * 100 if i else NAN)
        out["body_pct"].append(abs(c[i] - o[i]) / r * 100 if r else NAN)
        out["range_pct"].append(r / c[i] * 100)
        out["upper_wick_pct"].append((h[i] - max(o[i], c[i])) / r * 100 if r else NAN)
        out["lower_wick_pct"].append((min(o[i], c[i]) - l[i]) / r * 100 if r else NAN)
    return out


def orb(t, h, l, interval, minutes):
    """High and low of the bars that start before 09:15 + N minutes, known once those minutes are over."""
    end = OPEN + minutes
    hi, lo = [NAN] * len(t), [NAN] * len(t)
    for i in range(len(t)):
        d = ist_day(t[i])
        if ist_minute(t[i]) + interval < end:
            continue
        inside = [k for k in range(len(t)) if ist_day(t[k]) == d and ist_minute(t[k]) < end]
        if inside:
            hi[i], lo[i] = max(h[k] for k in inside), min(l[k] for k in inside)
    return hi, lo


def day_so_far(t, o, h, l, c, prev):
    out = {k: [] for k in ("open", "high", "low", "change_pct", "range_position", "gap")}
    for i in range(len(t)):
        if not i or ist_day(t[i]) != ist_day(t[i - 1]):
            d_open, d_hi, d_lo = o[i], h[i], l[i]
        d_hi, d_lo = max(d_hi, h[i]), min(d_lo, l[i])
        pc = prev[i][3] if prev[i] else NAN
        out["open"].append(d_open)
        out["high"].append(d_hi)
        out["low"].append(d_lo)
        out["change_pct"].append((c[i] / pc - 1) * 100 if ok(pc) else NAN)
        out["range_position"].append((c[i] - d_lo) / (d_hi - d_lo) if d_hi > d_lo else NAN)
        out["gap"].append((d_open / pc - 1) * 100 if ok(pc) else NAN)
    return out


def donchian(h, l, n):
    """Of the n bars before this one."""
    up = [max(h[i - n : i]) if i >= n else NAN for i in range(len(h))]
    lo = [min(l[i - n : i]) if i >= n else NAN for i in range(len(l))]
    return up, lo


def rvol(v, n):
    return [v[i] / (sum(v[i - n : i]) / n) if i >= n and sum(v[i - n : i]) else NAN for i in range(len(v))]


def rvol_tod(t, v, days):
    """This bar's volume over the mean of the same time of day's volume on its previous `days` days (at least
    max(2, days // 3) of them)."""
    seen = {}
    out = []
    need = max(2, days // 3)
    for i in range(len(t)):
        m = ist_minute(t[i])
        prev = seen.get(m, [])[-days:]
        out.append(v[i] / (sum(prev) / len(prev)) if len(prev) >= need and sum(prev) else NAN)
        seen.setdefault(m, []).append(v[i])
    return out


def volume_z(v, n):
    out = []
    for i in range(len(v)):
        if i < n:
            out.append(NAN)
            continue
        w = v[i - n : i]
        m = sum(w) / n
        sd = math.sqrt(sum((x - m) ** 2 for x in w) / (n - 1))
        out.append((v[i] - m) / sd if sd else NAN)
    return out


def day_volume(t, v):
    today, vs = [], []
    by_minute = {}
    run = 0.0
    for i in range(len(t)):
        run = v[i] if not i or ist_day(t[i]) != ist_day(t[i - 1]) else run + v[i]
        m = ist_minute(t[i])
        prev = by_minute.get(m, [])[-10:]
        today.append(run)
        vs.append(run / (sum(prev) / len(prev)) if len(prev) >= 2 and sum(prev) else NAN)
        by_minute.setdefault(m, []).append(run)
    return today, vs


def vroc(v, n):
    return [(v[i] / v[i - n] - 1) * 100 if i >= n and v[i - n] > 0 else NAN for i in range(len(v))]


def hv(t, c, interval, n):
    per_year = math.sqrt(252 * 375 / interval)
    r = [math.log(c[i] / c[i - 1]) if i else NAN for i in range(len(c))]
    ann = []
    for i in range(len(c)):
        w = r[i - n + 1 : i + 1] if i >= n - 1 else []
        if len(w) == n and ok(*w):
            m = sum(w) / n
            ann.append(math.sqrt(sum((x - m) ** 2 for x in w) / n) * per_year * 100)
        else:
            ann.append(NAN)
    today = []
    for i in range(len(c)):
        rs = [r[k] for k in range(i, 0, -1) if ist_day(t[k]) == ist_day(t[i]) and ist_day(t[k - 1]) == ist_day(t[i])]
        today.append(math.sqrt(sum(x * x for x in rs) / len(rs)) * per_year * 100 if len(rs) > 1 else NAN)
    rank = []
    for i in range(len(c)):
        w = [round(x, 9) for x in ann[max(0, i - 99) : i + 1] if ok(x)]
        x = round(ann[i], 9) if ok(ann[i]) else NAN
        if len(w) < 20 or not ok(x):
            rank.append(NAN)
            continue
        less, same = sum(1 for y in w if y < x), sum(1 for y in w if y == x)
        rank.append((less + (same + 1) / 2) / len(w) * 100)
    return ann, today, rank


def ema_slope(c, a14, period, bars):
    e = ema(c, period)
    pct = [(e[i] - e[i - bars]) / e[i - bars] * 100 if i >= bars and ok(e[i], e[i - bars]) else NAN for i in range(len(c))]
    at = [(e[i] - e[i - bars]) / a14[i] if i >= bars and ok(e[i], e[i - bars], a14[i]) else NAN for i in range(len(c))]
    return pct, at


def quantile(w, q):
    """pandas' (linear) quantile."""
    s = sorted(w)
    pos = (len(s) - 1) * q
    lo = math.floor(pos)
    return s[lo] + (s[min(lo + 1, len(s) - 1)] - s[lo]) * (pos - lo)


def ribbon(c, a14, fastest, slowest, count):
    import numpy as np  # only to space the periods as the definition does
    periods = sorted({int(x) for x in np.round(np.geomspace(fastest, max(slowest, fastest + 1), count))})
    es = [ema(c, p) for p in periods]
    aligned, width = [], []
    for i in range(len(c)):
        vals = [e[i] for e in es]
        if not ok(*vals):
            aligned.append(NAN)
            width.append(NAN)
            continue
        aligned.append(1.0 if all(a > b for a, b in zip(vals, vals[1:])) else -1.0 if all(a < b for a, b in zip(vals, vals[1:])) else 0.0)
        width.append((max(vals) - min(vals)) / a14[i] if ok(a14[i]) else NAN)
    comp, expd = [], []
    for i in range(len(c)):
        w = [x for x in width[max(0, i - 99) : i + 1] if ok(x)]
        comp.append(1.0 if len(w) >= 30 and ok(width[i]) and width[i] <= quantile(w, 0.2) else 0.0)
        expd.append(1.0 if i >= 3 and ok(*width[i - 3 : i + 1]) and width[i] > width[i - 1] > width[i - 2] > width[i - 3] else 0.0)
    return aligned, width, comp, expd


def swing_points(h, l, k):
    """(confirmed at, bar, price, +1 high / -1 low): the highest (lowest) of the k bars each side, known k bars later."""
    out = []
    for i in range(k, len(h) - k):
        if h[i] == max(h[i - k : i + k + 1]):
            out.append((i + k, i, h[i], 1))
        if l[i] == min(l[i - k : i + k + 1]):
            out.append((i + k, i, l[i], -1))
    return sorted(out, key=lambda x: (x[0], -x[3]))


def swing(h, l, k):
    """The latest swing high (low) whose k bars after it have printed."""
    pts = swing_points(h, l, k)
    hi, lo = [NAN] * len(h), [NAN] * len(h)
    for t in range(len(h)):
        known = [p for p in pts if p[0] <= t]
        hs, ls = [p for p in known if p[3] == 1], [p for p in known if p[3] == -1]
        if hs:
            hi[t] = max(hs, key=lambda p: p[1])[2]
        if ls:
            lo[t] = max(ls, key=lambda p: p[1])[2]
    return hi, lo


def fib(h, l, k):
    pts = swing_points(h, l, k)
    keys = ("r382", "r500", "r618", "r786", "ext1272", "ext1618", "direction")
    out = {x: [NAN] * len(h) for x in keys}
    for t in range(len(h)):
        known = [p for p in pts if p[0] <= t]
        hs, ls = [p for p in known if p[3] == 1], [p for p in known if p[3] == -1]
        if not hs or not ls:
            continue
        # the last confirmed of each; of two confirmed together the later in the list (as confirmed in order)
        last_h, last_l = hs[-1], ls[-1]
        hi_p, lo_p = last_h[2], last_l[2]
        rng = hi_p - lo_p
        if rng <= 0:
            continue
        up = last_h[1] > last_l[1]
        for name, r in (("r382", 0.382), ("r500", 0.5), ("r618", 0.618), ("r786", 0.786)):
            out[name][t] = hi_p - r * rng if up else lo_p + r * rng
        for name, r in (("ext1272", 1.272), ("ext1618", 1.618)):
            out[name][t] = lo_p + r * rng if up else hi_p - r * rng
        out["direction"][t] = 1.0 if up else -1.0
    return out


def sweep(h, l, c, n):
    low, high = [], []
    for i in range(len(c)):
        if i < n:
            low.append(0.0)
            high.append(0.0)
            continue
        pl, ph = min(l[i - n : i]), max(h[i - n : i])
        low.append(1.0 if l[i] < pl and c[i] > pl else 0.0)
        high.append(1.0 if h[i] > ph and c[i] < ph else 0.0)
    return low, high


def divergence(h, l, x, n):
    bear, bull = [], []
    for i in range(len(h)):
        if i < n or not ok(*x[i - n : i + 1]):
            bear.append(0.0)
            bull.append(0.0)
            continue
        bear.append(1.0 if h[i] > max(h[i - n : i]) and x[i] < max(x[i - n : i]) else 0.0)
        bull.append(1.0 if l[i] < min(l[i - n : i]) and x[i] > min(x[i - n : i]) else 0.0)
    return bear, bull


def obv_from_second(c, v):
    out, acc = [], 0.0
    for i in range(len(c)):
        if i:
            acc += (v[i] if c[i] > c[i - 1] else -v[i] if c[i] < c[i - 1] else 0.0)
        out.append(acc)
    return out


def anchored_vwap(t, o, h, l, c, v, anchor, k):
    tp = [(a + b + d) / 3 for a, b, d in zip(h, l, c)]
    out = [NAN] * len(t)
    pts = swing_points(h, l, k) if anchor.startswith("swing") else []
    want = -1 if anchor == "swing_low" else 1
    for i in range(len(t)):
        if anchor.startswith("swing"):
            known = [p for p in pts if p[3] == want and p[0] <= i]
            if not known:
                continue
            at = known[-1][1]
        elif anchor == "week":
            wk = ist_day(t[i]).isocalendar()[:2]
            at = min(k2 for k2 in range(i + 1) if ist_day(t[k2]).isocalendar()[:2] == wk)
        else:  # gap: today's first bar, if it opened outside the previous day's range
            d = ist_day(t[i])
            at = min(k2 for k2 in range(i + 1) if ist_day(t[k2]) == d)
            prev = [k2 for k2 in range(at) if ist_day(t[k2]) == ist_day(t[at - 1])] if at else []
            if not prev or min(l[k2] for k2 in prev) <= o[at] <= max(h[k2] for k2 in prev):
                continue
        sv = sum(v[at : i + 1])
        out[i] = sum(a * b for a, b in zip(tp[at : i + 1], v[at : i + 1])) / sv if sv > 0 else NAN
    return out


def volume_profile(t, o, h, l, v, value_area):
    """Today's volume, each bar's spread evenly over the 0.1%-of-the-open price bins its range touches: the busiest bin
    (the first to get there on a tie) and the bins around it, the busier side first, until value_area% is held."""
    poc, vah, val = [NAN] * len(t), [NAN] * len(t), [NAN] * len(t)
    for i in range(len(t)):
        start = i
        while start and ist_day(t[start - 1]) == ist_day(t[i]):
            start -= 1
        base = o[start]
        width = max(base * 0.001, 0.05)
        hist = {}
        for k in range(start, i + 1):
            lo_b, hi_b = math.floor((l[k] - base) / width), math.floor((h[k] - base) / width)
            for b in range(lo_b, hi_b + 1):
                hist[b] = hist.get(b, 0.0) + v[k] / max(1, hi_b - lo_b + 1)
        total = sum(hist.values())
        if total <= 0:
            continue
        top = max(hist, key=hist.get)
        lo_k = hi_k = top
        acc = hist[top]
        while acc < total * value_area / 100:
            up, dn = hist.get(hi_k + 1, -1.0), hist.get(lo_k - 1, -1.0)
            if up < 0 and dn < 0:
                break
            if up >= dn:
                hi_k, acc = hi_k + 1, acc + max(up, 0)
            else:
                lo_k, acc = lo_k - 1, acc + max(dn, 0)
        poc[i], vah[i], val[i] = base + (top + 0.5) * width, base + (hi_k + 1) * width, base + lo_k * width
    return poc, vah, val


def fvg(h, l, a, min_atr):
    """The latest bullish (bearish) three-bar gap, open until a low (high) trades through its far side."""
    keys = ("bull", "bear", "bull_top", "bull_bottom", "bear_top", "bear_bottom", "in_bull", "in_bear")
    out = {x: [0.0 if not x.endswith(("top", "bottom")) else NAN for _ in h] for x in keys}
    gb = gs = None
    for t in range(len(h)):
        new_b = new_s = False
        if t >= 2 and ok(a[t]):
            if l[t] - h[t - 2] > min_atr * a[t]:
                gb, new_b = (l[t], h[t - 2]), True
            if l[t - 2] - h[t] > min_atr * a[t]:
                gs, new_s = (l[t - 2], h[t]), True
        out["bull"][t], out["bear"][t] = float(new_b), float(new_s)
        if gb and not new_b:
            if l[t] < gb[1]:
                gb = None
            elif l[t] <= gb[0]:
                out["in_bull"][t] = 1.0
        if gs and not new_s:
            if h[t] > gs[0]:
                gs = None
            elif h[t] >= gs[1]:
                out["in_bear"][t] = 1.0
        if gb:
            out["bull_top"][t], out["bull_bottom"][t] = gb
        if gs:
            out["bear_top"][t], out["bear_bottom"][t] = gs
    return out


def order_block(o, h, l, c, a, disp):
    """The last opposite bar before a bar whose body is at least `disp` ATR; it holds until a close through it."""
    keys = ("bull_top", "bull_bottom", "bear_top", "bear_bottom", "in_bull", "in_bear")
    out = {x: [NAN if not x.startswith("in_") else 0.0 for _ in c] for x in keys}
    out["in_bull"][0] = out["in_bear"][0] = 0.0
    bb = sb = None
    for t in range(1, len(c)):
        if ok(a[t]):
            body = c[t] - o[t]
            if body >= disp * a[t] and c[t - 1] < o[t - 1]:
                bb = (h[t - 1], l[t - 1])
            elif -body >= disp * a[t] and c[t - 1] > o[t - 1]:
                sb = (h[t - 1], l[t - 1])
        if bb and c[t] < bb[1]:
            bb = None
        if sb and c[t] > sb[0]:
            sb = None
        if bb:
            out["bull_top"][t], out["bull_bottom"][t] = bb
            out["in_bull"][t] = float(l[t] <= bb[0] and c[t] >= bb[1] and o[t] > bb[0])
        if sb:
            out["bear_top"][t], out["bear_bottom"][t] = sb
            out["in_bear"][t] = float(h[t] >= sb[1] and c[t] <= sb[0] and o[t] < sb[1])
    return out


def structure(h, l, c, k):
    """+1 once the last two swing highs and the last two swing lows both rise, -1 once both fall (kept until the other
    happens); a close through the last swing high (low) the first time: with the trend a break of structure, against
    it a change of character."""
    pts = swing_points(h, l, k)
    n = len(c)
    out = {x: [0.0] * n for x in ("trend", "bos_up", "bos_down", "choch_up", "choch_down")}
    out["last_high"], out["last_low"] = [NAN] * n, [NAN] * n
    state = 0.0
    broken_h = broken_l = None
    for t in range(n):
        known = [p for p in pts if p[0] <= t]
        hs, ls = [p[2] for p in known if p[3] == 1], [p[2] for p in known if p[3] == -1]
        if len(hs) >= 2 and len(ls) >= 2:
            if hs[-1] > hs[-2] and ls[-1] > ls[-2]:
                state = 1.0
            elif hs[-1] < hs[-2] and ls[-1] < ls[-2]:
                state = -1.0
        if hs and t and c[t] > hs[-1] >= c[t - 1] and broken_h != hs[-1]:
            out["choch_up" if state < 0 else "bos_up"][t] = 1.0
            broken_h = hs[-1]
        if ls and t and c[t] < ls[-1] <= c[t - 1] and broken_l != ls[-1]:
            out["choch_down" if state > 0 else "bos_down"][t] = 1.0
            broken_l = ls[-1]
        out["trend"][t] = state
        out["last_high"][t] = hs[-1] if hs else NAN
        out["last_low"][t] = ls[-1] if ls else NAN
    return out


def double_top_bottom(h, l, c, k, tol):
    """Two swing highs within tol% with swing lows between: armed at the lowest of those lows (the neckline); the
    signal is the first close below it (and the mirror image for a bottom)."""
    pts = swing_points(h, l, k)
    top, bot = [0.0] * len(c), [0.0] * len(c)
    hs, ls = [], []
    armed_t = armed_b = None
    j = 0
    for t in range(len(c)):
        while j < len(pts) and pts[j][0] <= t:
            p = pts[j]
            j += 1
            (hs if p[3] == 1 else ls).append(p)
            if p[3] == 1 and len(hs) >= 2 and ls and abs(hs[-1][2] / hs[-2][2] - 1) * 100 <= tol:
                mid = [q[2] for q in ls[-20:] if hs[-2][1] < q[1] < hs[-1][1]]
                armed_t = min(mid) if mid else armed_t
            if p[3] == -1 and len(ls) >= 2 and hs and abs(ls[-1][2] / ls[-2][2] - 1) * 100 <= tol:
                mid = [q[2] for q in hs[-20:] if ls[-2][1] < q[1] < ls[-1][1]]
                armed_b = max(mid) if mid else armed_b
        if t and armed_t is not None and c[t] < armed_t <= c[t - 1]:
            top[t], armed_t = 1.0, None
        if t and armed_b is not None and c[t] > armed_b >= c[t - 1]:
            bot[t], armed_b = 1.0, None
    return top, bot


def elder(h, l, c, n):
    e = ema(c, n)
    return [a - b if ok(b) else NAN for a, b in zip(h, e)], [a - b if ok(b) else NAN for a, b in zip(l, e)]


def rsi14(c):
    return rsi(c, 14)


# --- the bars -------------------------------------------------------------------------------------------------------------


def tick(x: float, size: float = 0.05) -> float:
    """On the NSE's 0.05 tick, as the exchange's prices are (the nearest double to the 2-decimal price)."""
    return round(round(x / size) * size, 2)


def nse_bars(seed: int = 5, sessions: int = 12, minutes: int = 5, price: float = 1250.0, start: date = date(2026, 11, 2)) -> list:
    """Intraday bars [epoch s, open, high, low, close, volume], oldest first: weekday sessions 09:15-15:30 IST, prices on
    the 0.05 tick, each bar opening at the last close and each day at a gap from it, trending and ranging stretches, a
    few flat bars (high = low) and bars with no volume, and the day's U-shaped volume."""
    rnd = random.Random(seed)
    out: list = []
    day, done, drift = start, 0, 0.0
    per_day = 375 // minutes
    vol = 0.0015 * math.sqrt(minutes / 5)
    while done < sessions:
        if day.weekday() < 5:
            price *= 1 + rnd.gauss(0, 0.006)
            t0 = int(datetime(day.year, day.month, day.day, 9, 15, tzinfo=IST).timestamp())
            for k in range(per_day):
                if rnd.random() < 0.05:
                    drift = rnd.choice((-1, 0, 0, 1)) * 0.4 * vol
                o = tick(price)
                if rnd.random() < 0.03:
                    h = lo = c = o
                else:
                    c = tick(o * (1 + drift + rnd.gauss(0, vol)))
                    h = tick(max(o, c) * (1 + abs(rnd.gauss(0, vol / 2))))
                    lo = tick(min(o, c) * (1 - abs(rnd.gauss(0, vol / 2))))
                u = 1 + 2.5 * ((k - per_day / 2) / (per_day / 2)) ** 2
                v = 0.0 if rnd.random() < 0.02 else float(int(20000 * u * rnd.lognormvariate(0, 0.5)))
                out.append([float(t0 + k * minutes * 60), o, h, lo, c, v])
                price = c
            done += 1
        day += timedelta(days=1)
    return out
