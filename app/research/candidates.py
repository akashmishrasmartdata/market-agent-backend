"""
Candidate strategies, the cost-adjusted portfolio backtest, the baselines and single-strategy selection (P3.6, P3.8,
P3.9).

* Candidates: the tests that passed training, validation and the 2026 check (edge.analyse), each also with the
  outcome-model filter when that filter improved the training out-of-fold trades (its 90% range above 0). Nothing else.
* Portfolio: every candidate's trades as one book with the trader's risk limits (app.trading.discovery.portfolio:
  0.5% risk a trade, 1.5% daily loss, 5 trades a day, 3 open, 3 losses in a row, 10% of the capital in a position,
  25% in a sector, 30 minutes after a loss on the same stock), then the numbers (discovery.metrics), charges x1.5 and
  x2, and 5 more basis points of slippage a side.
* Baselines on the same sessions: ATPS v1.0 (its rules as they are, the AI models off: there are no AI answers for
  2024-2025), the candidate's matched random entries, Nifty 50 bought and held, and not trading at all.
* Selection: a candidate must pass every gate of edge.GATES; if several do, the one with the best validation Sharpe
  (fixed in advance). If none does: NO VALID STRATEGY, and autonomous trading stays off. Even a selected candidate is
  only FROZEN for the forward test: it is not validated and cannot trade until the forward test, shadow paper and the
  owner's approval.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from app.trading import discovery as D

from . import edge as E
from . import store as S


def trades_of(ds: dict, mask: np.ndarray, kind: str = "stocks", quality: Optional[np.ndarray] = None) -> List[dict]:
    """Rows of the extracted dataset as the trade dicts discovery.portfolio reads."""
    idx = np.flatnonzero(mask)
    out = []
    for n, i in enumerate(idx):
        sym = str(ds["sym"][i])
        out.append({"symbol": sym if kind == "stocks" else f"{sym.lstrip('^')}FUT", "entry": float(ds["entry"][i]), "qty": int(ds["qty"][i]),
                    "entry_time": float(ds["t_entry"][i]), "exit_time": float(ds["t_exit"][i]), "net": float(ds["net"][i]),
                    "gross": float(ds["gross"][i]), "charges": float(ds["charges"][i]), "risk_rupees": float(ds["risk_rupees"][i]),
                    "r": float(ds["r"][i]), "quality": float(quality[n]) if quality is not None else 0.0, "side": int(ds["side"][i])})
    return out


def with_slippage(ts: List[dict], bps: float) -> List[dict]:
    """The same trades with `bps` more slippage on each side."""
    out = []
    for t in ts:
        extra = 2 * bps / 1e4 * t["entry"] * t["qty"]
        net = t["net"] - extra
        out.append({**t, "net": net, "gross": t["gross"] - extra, "r": net / t["risk_rupees"] if t["risk_rupees"] else 0.0})
    return out


def book(ts: List[dict], sessions: Sequence[int], sectors: Dict[str, str], rules: Optional[dict] = None) -> dict:
    """The trades through the trader's risk limits, then the numbers; and the stress tests. rules: changes to the limits
    (the index research assumes leverage, as P2: a NIFTY lot is worth more than the whole capital)."""
    b = D.portfolio(ts, sectors=sectors, rules=rules)
    m = D.metrics(b["trades"], sessions)
    out = {"metrics": m, "signals": len(ts), "refused": b["refused"], "suspended_on": b["suspended_on"],
           "violations": D.violations(b["trades"], rules)}
    for name, x in (("charges_x1_5", D.with_costs(ts, 1.5)), ("charges_x2", D.with_costs(ts, 2.0)), ("slippage_plus_5bps", with_slippage(ts, 5.0))):
        bb = D.portfolio(x, sectors=sectors, rules=rules)
        mm = D.metrics(bb["trades"], sessions)
        out[name] = {k: mm.get(k) for k in ("trades", "avg_r", "profit_factor", "sharpe", "max_dd_pct", "return_pct")}
    out["daily"] = D.daily(b["trades"], sessions)
    return out


def nifty_hold(store: S.Store, sessions: Sequence[int]) -> dict:
    """Nifty 50 bought at the first session's open and held (no charges): the market's own move."""
    if "^NSEI" not in store.files or not len(sessions):
        return {}
    md = store.daily("^NSEI")
    a = int(np.searchsorted(md.day, sessions[0]))
    b = int(np.searchsorted(md.day, sessions[-1], side="right")) - 1
    if a >= md.n or b < a:
        return {}
    ret = md.c[b] / md.o[a] - 1
    c = md.c[a:b + 1]
    dd = float((c / np.maximum.accumulate(c) - 1).min())
    return {"return_pct": round(ret * 100, 2), "max_dd_pct": round(dd * 100, 2), "from": S.day_text(md.day[a]), "to": S.day_text(md.day[b])}


# --- ATPS v1.0 on the same bars ------------------------------------------------------------------------------------------

def _closes(d: S.Bars) -> Dict[int, float]:
    """Official daily closes {IST day: close}, as backtest.closes_by_day gives them."""
    return {int(x): float(c) for x, c in zip(d.day, d.c) if np.isfinite(c)}


def _atps_job(job) -> List[dict]:
    """ATPS v1.0's trades on some stocks (runs in a research worker: edge._W holds the store)."""
    syms, start_ts, end_ts = job
    from app.trading import strategy as strategies
    from app.trading.indicators import Frame
    st = E._W["store"]
    sd = strategies.parse(D.definition("stocks", D.V10))
    regime = E._W.get("atps_regime")
    if regime is None and "^NSEI" in st.files:
        m = st.bars("^NSEI", "research", 5)
        regime = Frame(m.rows(), 5, "^NSEI")
        v = st.bars("^INDIAVIX", "research", 5) if "^INDIAVIX" in st.files else None
        E._W["atps_regime"] = regime
        E._W["atps_vix"] = Frame(v.rows(), 5, "^INDIAVIX") if v is not None and v.n else None
        E._W["atps_closes"] = {k: _closes(st.daily(k)) for k in ("^NSEI", "^INDIAVIX") if k in st.files}
    out: List[dict] = []
    for s in syms:
        b = st.bars(s, "research", 5)
        if b.n < 100:
            continue
        f = Frame(b.rows(), 5, s)
        closes = dict(E._W.get("atps_closes") or {})
        closes[s] = _closes(st.daily(s))
        data = D.Data("stocks", {sd.timeframe: {s: f}}, {"regime": E._W.get("atps_regime"), "vix": E._W.get("atps_vix"), "closes": closes,
                                                         "start_ts": start_ts}, {}, [], [], {})
        try:
            out += D.trades(sd, data, start_ts, end_ts)
        finally:
            f._cache.clear()
            f._higher.clear()
    return out


def atps_v10(root: str, legacy: bool, uni: E.Universe, days: Sequence[int], workers: int, start_ts: int, end_ts: int) -> List[dict]:
    parts = E.run_pool(_atps_job, [(c, start_ts, end_ts) for c in E.chunks(uni.symbols, 10)], workers, (root, legacy, uni, None, days))
    return sorted([t for p in parts for t in p], key=lambda t: (t["entry_time"], t["symbol"]))


# --- selection -------------------------------------------------------------------------------------------------------------

def gates(c: dict, snoop: dict, dsr: dict) -> List[str]:
    """What a candidate failed (empty = passed every gate)."""
    g = E.GATES["portfolio"]
    fails = []
    m = (c.get("books") or {}).get("valid", {}).get("metrics") or {}
    if not m.get("trades"):
        return ["no trades on the validation sessions after the risk limits"]
    if (m.get("profit_factor") or 0) < g["pf"]:
        fails.append(f"profit factor {m.get('profit_factor')} < {g['pf']}")
    if (m.get("sharpe") or -9) < g["sharpe"]:
        fails.append(f"Sharpe {m.get('sharpe')} < {g['sharpe']}")
    if abs(m.get("max_dd_pct") or 0) > g["max_dd_pct"]:
        fails.append(f"deepest drawdown {m.get('max_dd_pct')}% beyond {g['max_dd_pct']}%")
    s15 = c["books"]["valid"].get("charges_x1_5", {})
    if (s15.get("avg_r") or -9) <= g["cost_x1_5_avg_r_above"]:
        fails.append(f"with charges x1.5 the average is {s15.get('avg_r')} R")
    if (dsr.get("probability") or 0) < g["dsr_min"]:
        fails.append(f"deflated Sharpe probability {dsr.get('probability')} < {g['dsr_min']}")
    gs = E.GATES["snooping"]
    spa = (snoop.get("spa") or {}).get("spa_p")
    if spa is None or spa > gs["spa_p_max"]:
        fails.append(f"SPA p {spa} > {gs['spa_p_max']} (the best of all tests could be luck)")
    pbo = (snoop.get("pbo") or {}).get("pbo")
    if pbo is None or pbo > gs["pbo_max"]:
        fails.append(f"probability of backtest overfitting {pbo} > {gs['pbo_max']}")
    vb = c["books"]["valid"]
    rb = (c.get("random_books") or {}).get("valid", {}).get("metrics") or {}
    if rb.get("avg_r") is not None and (m.get("avg_r") or -9) <= rb["avg_r"]:
        fails.append("not better than its matched random entries")
    ab = (c.get("atps") or {}).get("valid", {}).get("metrics") or {}
    if ab.get("sharpe") is not None and (m.get("sharpe") or -9) <= ab["sharpe"]:
        fails.append("not better than ATPS v1.0")
    del vb
    return fails


def trial_sharpes(sc: dict, mask: np.ndarray, capital: float = D.CAPITAL) -> List[float]:
    """Each test's daily Sharpe on some sessions (every trade, before the risk limits): the trials the deflated Sharpe
    counts."""
    out = []
    for j in range(len(sc["tests"])):
        d = sc["agg"][j][mask][:, E.A["net_rupees"]] / capital
        if d.std() > 0:
            out.append(float(d.mean() / d.std(ddof=1)))
    return out


def dsr_of(book_valid: dict, trials: List[float]) -> dict:
    d = np.asarray(book_valid.get("daily", []), float)
    if len(d) < 10 or d.std() == 0:
        return {"probability": None, "note": "too few sessions"}
    return D.deflated_sharpe(float(d.mean() / d.std(ddof=1)), d, trials)


def choose(cands: List[dict]) -> Optional[dict]:
    ok = [c for c in cands if not c["fails"]]
    if not ok:
        return None
    return max(ok, key=lambda c: c["books"]["valid"]["metrics"].get("sharpe") or -9)


def verdict(chosen: Optional[dict], cands: List[dict]) -> dict:
    if chosen is None:
        return {"verdict": "NO VALID STRATEGY", "autonomous_trading": "stays disabled (REQUIRE_VALIDATED_STRATEGY)",
                "why": "no candidate passed every gate" if cands else "no test passed training, validation and the 2026 check"}
    return {"verdict": "CANDIDATE FROZEN FOR THE FORWARD TEST", "candidate": chosen["name"],
            "autonomous_trading": "stays disabled: the candidate is not validated until it passes the forward test from 18 Dec 2026, "
                                  "shadow paper and the owner's approval"}


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if k != "daily"}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if not math.isfinite(v) else round(v, 6)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return [jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x
