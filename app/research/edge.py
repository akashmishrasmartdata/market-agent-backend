"""
Trading Edge Discovery Engine (P3.4) and the statistical gates (P3.7).

    pass 1  every stock's features, then the cross-section (sector strength, ranks, breadth) at each bar time
    pass 2  every pre-registered rule x barrier on every stock (174 tests), with matched random entries for each
            (same stock, side, barrier and time of day, on another session within 60): sums per test and session
    train   each test on the TRAINING sessions: net R, day-clustered t, its edge over its random entries; Benjamini-
            Hochberg over all 174 (q 0.05), White's Reality Check / Hansen's SPA and PBO (CSCV) over all of them
    valid   opened only for the training survivors (if there are none, for the 10 best by training t, to show how a
            training result decays; nothing is chosen from them)
    dev     2026 (already reviewed in P2): a research-and-development check of whatever passed validation
Each opening is written in the audit with its time and the tests it showed, and the gates are fixed here (GATES)
before any result is read.
"""

from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import features as F
from . import hypotheses as HY
from . import labels as L
from . import stats as St
from . import store as S

AGG = ("n", "sum_r", "sum_r2", "wins", "pos_r", "neg_r", "gross_r", "cost_r", "n_target", "n_stop", "n_time", "bars", "net_rupees", "mfe_r", "mae_r")
A = {k: i for i, k in enumerate(AGG)}

GATES = {
    "train": {"fdr_q": 0.05, "min_trades": 200, "avg_r_above": 0.0, "random_fdr_q": 0.05},
    "valid": {"min_trades": 60, "avg_r_above": 0.0, "ci90_low_above": 0.0, "beats_random": True},
    "dev": {"avg_r_above": 0.0},
    "snooping": {"spa_p_max": 0.10, "pbo_max": 0.30},
    "portfolio": {"pf": 1.5, "sharpe": 1.0, "max_dd_pct": 10.0, "cost_x1_5_avg_r_above": 0.0, "dsr_min": 0.95},
}
DECAY_SHOW = 10


@dataclass
class Plan:
    train: Tuple[str, str]
    valid: Tuple[str, str]
    dev: Tuple[str, str]
    engineering: bool = False  # the periods moved onto 2026 data only to check that the engines run: no result means anything

    def bounds(self, which: str) -> Tuple[int, int]:
        a, b = getattr(self, which)
        return int(S.day_of(S.ist_midnight(a) + 3600)), int(S.day_of(S.ist_midnight(b) + 3600))

    def mask(self, days: np.ndarray, which: str) -> np.ndarray:
        lo, hi = self.bounds(which)
        return (days >= lo) & (days <= hi)


OFFICIAL = Plan(tuple(S.PERIODS["train"]), tuple(S.PERIODS["valid"]), tuple(S.PERIODS["dev"]))
ENGINEERING = Plan(("2026-01-01", "2026-06-30"), ("2026-07-01", "2026-09-30"), ("2026-10-01", "2026-12-17"), True)


@dataclass
class Universe:
    kind: str = "stocks"  # stocks | index
    symbols: List[str] = field(default_factory=list)
    minutes: int = 5
    segment: str = "equity_intraday"
    lots: Dict[str, int] = field(default_factory=dict)
    sizing: str = "risk"  # risk: the trader's rules; one_lot: index research


def tests_for(kind: str) -> List[Tuple[str, str]]:
    return [(h.id, b) for h in HY.H if kind == "stocks" or not h.stocks_only for b in L.BARRIERS]


# --- workers ----------------------------------------------------------------------------------------------------------------

_W: dict = {}


def _open_store(root: str, legacy: bool) -> S.Store:
    return S.Store.from_legacy(root) if legacy else S.Store(root)


def _init(root: str, legacy: bool, uni: Universe, cross_dir: Optional[str], days: Sequence[int], extra: Optional[dict] = None) -> None:
    _W.clear()
    st = _open_store(root, legacy)
    _W.update(store=st, uni=uni, cross_dir=cross_dir, days=np.asarray(days, dtype=np.int64), extra=extra or {})
    _W["mkt"] = st.bars("^NSEI", "research", uni.minutes) if "^NSEI" in st.files else None
    _W["mkt_d"] = st.daily("^NSEI") if "^NSEI" in st.files else None
    _W["vix_d"] = st.daily("^INDIAVIX") if "^INDIAVIX" in st.files else None


def _features(sym: str):
    st, uni = _W["store"], _W["uni"]
    b = st.bars(sym, "research", uni.minutes)
    path = st.bars(sym, "research", st.native_minutes) if st.native_minutes < uni.minutes else b
    f = F.compute(b, st.daily(sym), _W["mkt"], _W["mkt_d"], _W["vix_d"], st.calendar)
    bad = np.isin(b.day, np.asarray(sorted(b.bad_days), dtype=np.int64)) if b.bad_days else np.zeros(b.n, bool)
    ok = np.isfinite(f.atr) & ~bad
    return f, path, ok


def _cross(sym: str, f: F.Features) -> Dict[str, np.ndarray]:
    d = _W.get("cross_dir")
    if not d:
        return {}
    p = Path(d) / f"{S.safe_name(sym)}.npz"
    if not p.exists():
        return {}
    with np.load(p) as z:
        out = {k: z[k].astype(float) for k in z.files}
    return out if all(len(v) == f.n for v in out.values()) else {}


def _slip(f: F.Features) -> np.ndarray:
    if _W["uni"].segment != "equity_intraday":
        return np.full(f.n, L.BASE_SLIPPAGE_BPS)
    v = f.x["value_cr"]
    return np.select([~np.isfinite(v), v >= 100, v >= 25, v >= 5], [8.0, L.BASE_SLIPPAGE_BPS, 5.0, 8.0], 15.0)


def _label(f, path, idx, h: HY.Hypothesis, spec: L.Barrier, slip, sequential=True, tags=None):
    uni = _W["uni"]
    return L.label(f, path, idx, h.side, L.BARRIERS[spec] if isinstance(spec, str) else spec, uni.segment, uni.lots.get(f.symbol, 1), uni.sizing,
                   sequential, slip, tags=tags)


def _accumulate(agg: np.ndarray, lab: Dict[str, np.ndarray], days: np.ndarray, by_tag: bool = False) -> None:
    """Add trades to the sums of their session (by_tag: of the signal's session, for random entries)."""
    if not len(lab["r"]):
        return
    d = lab["tag"].astype(np.int64) if by_tag else S.day_of(lab["t_entry"].astype(np.int64))
    k = np.searchsorted(days, d)
    keep = (k < len(days)) & (days[np.minimum(k, len(days) - 1)] == d)
    if not keep.any():
        return
    k = k[keep]
    r = lab["r"][keep]
    D = len(days)
    vals = {"n": np.ones(len(r)), "sum_r": r, "sum_r2": r * r, "wins": (r > 0).astype(float), "pos_r": np.where(r > 0, r, 0.0),
            "neg_r": np.where(r < 0, -r, 0.0), "gross_r": lab["gross_r"][keep], "cost_r": lab["cost_r"][keep],
            "n_target": (lab["label"][keep] == 1).astype(float), "n_stop": (lab["label"][keep] == -1).astype(float),
            "n_time": (lab["label"][keep] == 0).astype(float), "bars": lab["bars"][keep], "net_rupees": lab["net"][keep],
            "mfe_r": lab["mfe_r"][keep], "mae_r": lab["mae_r"][keep]}
    for name, v in vals.items():
        agg[:, A[name]] += np.bincount(k, weights=v, minlength=D)


def _panel_job(syms: List[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    out = {}
    for s in syms:
        f, _, _ = _features(s)
        out[s] = (f.bars.t.copy(), F.panel_rows(f))
    return out


def _scan_job(job: Tuple[List[str], int]) -> dict:
    syms, seed = job
    uni = _W["uni"]
    days = _W["days"]
    tests = tests_for(uni.kind)
    agg = np.zeros((len(tests), len(days), len(AGG)))
    rnd = np.zeros_like(agg)
    syms_with = np.zeros(len(tests))
    secs = time.time()
    for s in syms:
        f, path, ok = _features(s)
        cross = _cross(s, f)
        ms = HY.masks(f, cross, uni.kind)
        slip = _slip(f)
        rng = np.random.default_rng([seed, int(hashlib.md5(s.encode()).hexdigest()[:8], 16)])
        for j, (rid, b) in enumerate(tests):
            h = HY.LIBRARY[rid]
            idx = np.flatnonzero(ms[rid] & ok)
            lab = _label(f, path, idx, h, b, slip)
            if len(lab["r"]):
                syms_with[j] += 1
                _accumulate(agg[j], lab, days)
                ridx, tags = L.matched_random(f, lab["i"].astype(np.int64), rng, k=1)
                keep = ok[ridx] if len(ridx) else np.zeros(0, bool)
                _accumulate(rnd[j], _label(f, path, ridx[keep], h, b, slip, sequential=False, tags=tags[keep]), days, by_tag=True)
    return {"agg": agg, "rnd": rnd, "syms_with": syms_with, "secs": time.time() - secs}


EXTRA_FEATURES = ("garch_ratio", "hmm_p_stress")


def _extract_job(job: Tuple[List[str], List[Tuple[str, str]], float, int]) -> dict:
    """Trades with their features: every trade of the `full` tests, and a seeded `sample` share of every other rule's
    trades at barrier B (for the outcome models)."""
    syms, full, sample, seed = job
    uni = _W["uni"]
    days = _W["days"]
    want = set(full)
    names = F.MODEL_FEATURES + list(EXTRA_FEATURES)
    rows: Dict[str, list] = {k: [] for k in ("X", "test", "rule", "barrier", "sym", "sampled", "random") + L.COLS}
    hmm = _W["extra"].get("hmm") or {}
    garch_params = _W["extra"].get("garch") or {}
    for s in syms:
        f, path, ok = _features(s)
        cross = _cross(s, f)
        ms = HY.masks(f, cross, uni.kind)
        slip = _slip(f)
        extra = {"garch_ratio": _garch_feature(s, f, garch_params.get(s)), "hmm_p_stress": _per_day(f, hmm)}
        rng = np.random.default_rng([seed, int(hashlib.md5(s.encode()).hexdigest()[:8], 16)])
        for rid, mk in ms.items():
            h = HY.LIBRARY[rid]
            idx = np.flatnonzero(mk & ok)
            for b in L.BARRIERS:
                keep_all = (rid, b) in want
                if not keep_all and b != "B":
                    continue
                lab = _label(f, path, idx, h, b, slip)
                n = len(lab["r"])
                if not n:
                    continue
                d = S.day_of(lab["t_entry"].astype(np.int64))
                inside = np.isin(d, days)
                pick = inside & (np.ones(n, bool) if keep_all else rng.random(n) < sample)
                if not pick.any():
                    continue
                parts = [(lab, pick, False)]
                if keep_all:  # the matched random entries of a test kept whole (the portfolio's random baseline)
                    ridx, tags = L.matched_random(f, lab["i"].astype(np.int64), rng, k=1)
                    keep = ok[ridx] if len(ridx) else np.zeros(0, bool)
                    rl = _label(f, path, ridx[keep], h, b, slip, sequential=False, tags=tags[keep])
                    if len(rl["r"]):
                        parts.append((rl, np.isin(S.day_of(rl["t_entry"].astype(np.int64)), days), True))
                for lb, pk, is_random in parts:
                    i = lb["i"].astype(np.int64)[pk]
                    X = np.column_stack([f.x[k][i] if k in f.x else (cross[k][i] if k in cross else (extra[k][i] if k in extra else np.full(len(i), np.nan)))
                                         for k in names]).astype(np.float32)
                    rows["X"].append(X)
                    rows["test"].append(np.full(len(i), f"{rid}|{b}"))
                    rows["rule"].append(np.full(len(i), rid))
                    rows["barrier"].append(np.full(len(i), b))
                    rows["sym"].append(np.full(len(i), s))
                    rows["sampled"].append(np.full(len(i), not keep_all))
                    rows["random"].append(np.full(len(i), is_random))
                    for k in L.COLS:
                        rows[k].append(lb[k][pk])
    out = {k: (np.concatenate(v) if v else np.zeros((0, len(names)) if k == "X" else 0)) for k, v in rows.items()}
    out["names"] = names
    return out


def _per_day(f: F.Features, by_day: Dict[int, float]) -> np.ndarray:
    if not by_day:
        return np.full(f.n, np.nan)
    days = np.asarray(sorted(by_day), dtype=np.int64)
    vals = np.asarray([by_day[d] for d in days])
    k = np.searchsorted(days, f.bars.day, side="left") - 1  # the value known before the session (the day before's)
    return np.where(k >= 0, vals[np.maximum(k, 0)], np.nan)


def _garch_feature(sym: str, f: F.Features, params: Optional[dict]) -> np.ndarray:
    """The GARCH(1,1) forecast of today's volatility (parameters fitted on training sessions only, the recursion run
    forward on returns before today) over the 20-day realised volatility."""
    if not params:
        return np.full(f.n, np.nan)
    return garch_ratio(_W["store"].daily(sym), f, params)


def garch_ratio(d: S.Bars, f: F.Features, params: dict) -> np.ndarray:
    if d.n < 30:
        return np.full(f.n, np.nan)
    r = np.diff(np.log(d.c)) * 100
    w, a, b, mu = params["omega"], params["alpha"], params["beta"], params.get("mu", 0.0)
    var = np.empty(len(r) + 1)
    var[0] = np.var(r[:250]) if len(r) > 20 else 1.0
    for t in range(len(r)):
        var[t + 1] = w + a * (r[t] - mu) ** 2 + b * var[t]
    fc = np.sqrt(var[1:]) * math.sqrt(252)  # known at the close of day t, for day t+1
    rv = F.roll(r, 20, "std") * math.sqrt(252)
    ratio = fc / rv
    days = d.day[1:]
    k = np.searchsorted(days, f.bars.day, side="left") - 1
    return np.where(k >= 0, ratio[np.maximum(k, 0)], np.nan)


def run_pool(fn: Callable, jobs: list, workers: int, init_args: tuple, progress: Optional[Callable[[int, int], None]] = None) -> list:
    if workers <= 1:
        _init(*init_args)
        out = []
        for i, j in enumerate(jobs):
            out.append(fn(j))
            if progress:
                progress(i + 1, len(jobs))
        return out
    out = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"), initializer=_init, initargs=init_args) as ex:
        futs = {ex.submit(fn, j): i for i, j in enumerate(jobs)}
        done = 0
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()
            done += 1
            if progress:
                progress(done, len(jobs))
    return out


def chunks(xs: Sequence[str], k: int) -> List[List[str]]:
    return [list(xs[i:i + k]) for i in range(0, len(xs), k)]


def build_cross(root: str, legacy: bool, uni: Universe, days: Sequence[int], workers: int, cross_dir: str, sectors: Dict[str, str],
                log: Callable[[str], None] = print) -> None:
    """Pass 1: the cross-sectional features of every stock, one file per stock in cross_dir."""
    parts = run_pool(_panel_job, chunks(uni.symbols, 10), workers, (root, legacy, uni, None, days))
    times, cols = {}, {}
    for p in parts:
        for s, (t, rows) in p.items():
            times[s], cols[s] = t, rows
    cs = F.cross_section(times, cols, sectors)
    Path(cross_dir).mkdir(parents=True, exist_ok=True)
    for s, d in cs.items():
        np.savez(Path(cross_dir) / f"{S.safe_name(s)}.npz", **{k: v.astype(np.float32) for k, v in d.items()})
    log(f"cross-section: {len(cs)} stocks, {len(np.unique(np.concatenate(list(times.values())))) if times else 0} bar times")


def scan(root: str, legacy: bool, uni: Universe, days: Sequence[int], workers: int, cross_dir: Optional[str], seed: int = 7,
         progress: Optional[Callable[[int, int], None]] = None) -> dict:
    """Pass 2: sums per test and session for every rule and its random entries."""
    jobs = [(c, seed) for c in chunks(uni.symbols, 8)]
    parts = run_pool(_scan_job, jobs, workers, (root, legacy, uni, cross_dir, days), progress)
    agg = sum(p["agg"] for p in parts)
    rnd = sum(p["rnd"] for p in parts)
    syms_with = sum(p["syms_with"] for p in parts)
    return {"tests": tests_for(uni.kind), "days": np.asarray(days, dtype=np.int64), "agg": agg, "rnd": rnd, "syms_with": syms_with,
            "cpu_secs": float(sum(p["secs"] for p in parts))}


def extract(root: str, legacy: bool, uni: Universe, days: Sequence[int], workers: int, cross_dir: Optional[str], full: List[Tuple[str, str]],
            sample: float, seed: int = 11, extra: Optional[dict] = None) -> dict:
    jobs = [(c, full, sample, seed) for c in chunks(uni.symbols, 8)]
    parts = run_pool(_extract_job, jobs, workers, (root, legacy, uni, cross_dir, days, extra))
    names = parts[0]["names"] if parts else []
    out = {"names": names}
    for k in parts[0] if parts else []:
        if k == "names":
            continue
        out[k] = np.concatenate([p[k] for p in parts if len(p[k])]) if any(len(p[k]) for p in parts) else parts[0][k]
    return out


# --- the analysis ----------------------------------------------------------------------------------------------------------

def summarise(a: np.ndarray, boot: bool = False, seed: int = 7) -> dict:
    """The numbers of one test over some sessions, from its sums (sessions x AGG)."""
    n = float(a[:, A["n"]].sum())
    out: dict = {"trades": int(n), "sessions_traded": int((a[:, A["n"]] > 0).sum()), "sessions": int(len(a))}
    if n == 0:
        return out
    tot = a.sum(0)
    t = St.day_t_agg(a[:, A["sum_r"]], a[:, A["n"]])
    out.update({"win_rate": tot[A["wins"]] / n, "avg_r": tot[A["sum_r"]] / n, "avg_gross_r": tot[A["gross_r"]] / n, "cost_r": tot[A["cost_r"]] / n,
                "pf_r": tot[A["pos_r"]] / tot[A["neg_r"]] if tot[A["neg_r"]] > 0 else None, "target_share": tot[A["n_target"]] / n,
                "stop_share": tot[A["n_stop"]] / n, "time_share": tot[A["n_time"]] / n, "avg_bars": tot[A["bars"]] / n,
                "net_rupees": tot[A["net_rupees"]], "avg_mfe_r": tot[A["mfe_r"]] / n, "avg_mae_r": tot[A["mae_r"]] / n,
                "trades_per_session": n / max(len(a), 1), "t": t["t"], "p": t["p"]})
    if boot:
        bt = St.boot_agg(a[:, A["sum_r"]], a[:, A["n"]], seed=seed)
        out["ci90"] = bt["ci"]
        out["p_boot"] = bt["p"]
    return out


def vs_random(a: np.ndarray, r: np.ndarray, seed: int = 7) -> dict:
    d = St.diff_agg(a[:, A["sum_r"]], a[:, A["n"]], r[:, A["sum_r"]], r[:, A["n"]], seed=seed)
    nr = float(r[:, A["n"]].sum())
    return {"random_avg_r": float(r[:, A["sum_r"]].sum() / nr) if nr else None, "edge_over_random": d["diff"], "edge_ci90": d["ci"], "edge_p": d["p"]}


class Audit:
    """When each period's results were opened, and for which tests."""

    def __init__(self) -> None:
        self.log: List[dict] = []

    def open(self, period: str, tests: List[str], why: str) -> None:
        self.log.append({"period": period, "opened_at": time.strftime("%Y-%m-%d %H:%M:%S"), "tests": tests, "why": why})


def analyse(sc: dict, plan: Plan, regimes: Optional[Dict[int, dict]] = None, seed: int = 7) -> dict:
    """The discovery report from the scan, opening the periods in order."""
    tests, days, agg, rnd = sc["tests"], sc["days"], sc["agg"], sc["rnd"]
    names = [f"{r}|{b}" for r, b in tests]
    audit = Audit()
    tr = plan.mask(days, "train")
    audit.open("train", names, "every pre-registered test")
    rows = []
    for j, (rid, b) in enumerate(tests):
        h = HY.LIBRARY[rid]
        s = summarise(agg[j][tr])
        s.update(vs_random(agg[j][tr], rnd[j][tr], seed) if s["trades"] else {})
        rows.append({"test": names[j], "rule": rid, "barrier": b, "area": h.area, "side": "long" if h.side > 0 else "short", "text": h.text,
                     "stocks": int(sc["syms_with"][j]), "train": s})
    g = GATES["train"]
    q = St.bh([r["train"].get("p") for r in rows], g["fdr_q"])
    qr = St.bh([r["train"].get("edge_p") for r in rows], g["random_fdr_q"])
    for j, r in enumerate(rows):
        r["train"]["q"] = float(q["q"][j])
        r["train"]["q_random"] = float(qr["q"][j])
        t = r["train"]
        r["train_pass"] = bool(t["trades"] >= g["min_trades"] and (t.get("avg_r") or 0) > g["avg_r_above"] and t["q"] <= g["fdr_q"]
                               and t["q_random"] <= g["random_fdr_q"] and (t.get("edge_over_random") or 0) > 0)
    # data snooping over everything tried (training sessions)
    used = [j for j in range(len(tests)) if agg[j][tr][:, A["n"]].sum() > 0]
    M = np.stack([agg[j][tr][:, A["sum_r"]] for j in used], axis=1) if used else np.zeros((int(tr.sum()), 0))
    snoop = {"spa": St.spa(M) if M.shape[1] else None, "pbo": St.pbo(M) if M.shape[1] > 1 else None, "tests_with_trades": len(used)}
    survivors = [r for r in rows if r["train_pass"]]
    shown = survivors or sorted([r for r in rows if r["train"]["trades"] >= GATES["train"]["min_trades"]],
                                key=lambda r: -(r["train"].get("t") or -1e9))[:DECAY_SHOW]
    va = plan.mask(days, "valid")
    if shown:
        audit.open("valid", [r["test"] for r in shown], "training survivors" if survivors else
                   f"no training survivor: the {len(shown)} best by training t, to measure decay (nothing is chosen from them)")
    gv = GATES["valid"]
    for r in shown:
        j = names.index(r["test"])
        v = summarise(agg[j][va], boot=True, seed=seed)
        v.update(vs_random(agg[j][va], rnd[j][va], seed) if v["trades"] else {})
        r["valid"] = v
        r["valid_pass"] = bool(r["train_pass"] and v["trades"] >= gv["min_trades"] and (v.get("avg_r") or 0) > gv["avg_r_above"]
                               and (v.get("ci90") or [None])[0] is not None and v["ci90"][0] > gv["ci90_low_above"] and (v.get("edge_over_random") or 0) > 0)
    dv = plan.mask(days, "dev")
    dev_shown = [r for r in shown if r.get("valid_pass")] or shown
    if dev_shown:
        audit.open("dev", [r["test"] for r in dev_shown], "passed validation" if any(r.get("valid_pass") for r in shown) else
                   "decay check of the same tests (2026, already reviewed in P2)")
    for r in dev_shown:
        j = names.index(r["test"])
        d = summarise(agg[j][dv], boot=True, seed=seed)
        d.update(vs_random(agg[j][dv], rnd[j][dv], seed) if d["trades"] else {})
        r["dev"] = d
        r["dev_pass"] = bool(r.get("valid_pass") and (d.get("avg_r") or -1) > GATES["dev"]["avg_r_above"])
    areas = _areas(rows)
    reg = _regimes(rows, sc, plan, regimes) if regimes else {}
    return {"plan": asdict(plan), "gates": GATES, "library_hash": HY.LIBRARY_HASH, "tests": len(tests), "rows": rows, "snooping": snoop,
            "survivors_train": [r["test"] for r in survivors], "survivors_valid": [r["test"] for r in rows if r.get("valid_pass")],
            "survivors_dev": [r["test"] for r in rows if r.get("dev_pass")], "areas": areas, "regimes": reg, "audit": audit.log,
            "sessions": {k: int(plan.mask(days, k).sum()) for k in ("train", "valid", "dev")}}


def _areas(rows: List[dict]) -> List[dict]:
    """Per research area on the training sessions: tests, trades, the best and the average, gross against net."""
    out = []
    for area in F.AREAS:
        rs = [r for r in rows if r["area"] == area and r["train"]["trades"]]
        if not rs:
            out.append({"area": area, "tests": 0})
            continue
        n = sum(r["train"]["trades"] for r in rs)
        best = max(rs, key=lambda r: r["train"].get("t") or -1e9)
        out.append({"area": area, "tests": len(rs), "trades": n,
                    "avg_r": sum(r["train"]["avg_r"] * r["train"]["trades"] for r in rs) / n,
                    "avg_gross_r": sum(r["train"]["avg_gross_r"] * r["train"]["trades"] for r in rs) / n,
                    "positive_gross": sum(1 for r in rs if r["train"]["avg_gross_r"] > 0), "positive_net": sum(1 for r in rs if r["train"]["avg_r"] > 0),
                    "best": best["test"], "best_avg_r": best["train"]["avg_r"], "best_t": best["train"].get("t"), "best_q": best["train"].get("q"),
                    "survivors": sum(1 for r in rs if r["train_pass"])})
    return out


def _regimes(rows: List[dict], sc: dict, plan: Plan, regimes: Dict[int, dict]) -> dict:
    """Each area's best training test by market regime (Nifty above / below its 50-day EMA, India VIX low / mid / high),
    training sessions only."""
    days = sc["days"]
    tr = plan.mask(days, "train")
    names = [f"{r}|{b}" for r, b in sc["tests"]]
    labels = {"trend": np.array([regimes.get(int(d), {}).get("trend") for d in days], dtype=object),
              "vix": np.array([regimes.get(int(d), {}).get("vix") for d in days], dtype=object)}
    out = {}
    for area in F.AREAS:
        rs = [r for r in rows if r["area"] == area and r["train"]["trades"]]
        if not rs:
            continue
        best = max(rs, key=lambda r: r["train"].get("t") or -1e9)
        a = sc["agg"][names.index(best["test"])]
        cell = {}
        for dim, lab in labels.items():
            for v in sorted({x for x in lab[tr] if x is not None}):
                m = tr & (lab == v)
                s = a[m]
                n = s[:, A["n"]].sum()
                cell[f"{dim}:{v}"] = {"trades": int(n), "avg_r": float(s[:, A["sum_r"]].sum() / n) if n else None}
        out[best["test"]] = cell
    return out


def regimes_of(store: S.Store) -> Dict[int, dict]:
    """Each session's regime from the session before: Nifty 50 above / below its 50-day EMA, India VIX in the bottom,
    middle or top third of its previous 250 sessions."""
    out: Dict[int, dict] = {}
    if "^NSEI" not in store.files:
        return out
    md = store.daily("^NSEI")
    e50 = F.ema(md.c, 50)
    vx = store.daily("^INDIAVIX") if "^INDIAVIX" in store.files else None
    vr = F.roll_rank(vx.c, 250) if vx is not None and vx.n else None
    for d in store.calendar:
        k = int(np.searchsorted(md.day, d)) - 1
        rec: dict = {}
        if k >= 0 and np.isfinite(e50[k]):
            rec["trend"] = "up" if md.c[k] > e50[k] else "down"
        if vr is not None:
            kv = int(np.searchsorted(vx.day, d)) - 1
            if kv >= 0 and np.isfinite(vr[kv]):
                rec["vix"] = "low" if vr[kv] < 1 / 3 else "high" if vr[kv] > 2 / 3 else "mid"
        out[int(d)] = rec
    return out


def save_scan(sc: dict, path: str) -> None:
    np.savez_compressed(path, agg=sc["agg"], rnd=sc["rnd"], days=sc["days"], syms_with=sc["syms_with"],
                        tests=np.asarray([f"{r}|{b}" for r, b in sc["tests"]]), cpu_secs=sc.get("cpu_secs", 0.0))


def load_scan(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        tests = [tuple(str(x).split("|")) for x in z["tests"]]
        return {"agg": z["agg"], "rnd": z["rnd"], "days": z["days"], "syms_with": z["syms_with"], "tests": tests, "cpu_secs": float(z["cpu_secs"])}
