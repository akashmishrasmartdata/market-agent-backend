"""
Freezing a candidate and the independent forward test (P3.10's first step, the owner's rule of 17 Dec 2026: every bar
from 18 December 2026 on is the forward test; the candidate's rules and models are frozen before it; nothing is
optimised on its results).

freeze() writes the candidate's rule, barrier, filter, threshold and models into one folder with the sha256 of each
file and of the hypothesis library's source. Frozen.verify() checks them all again: a changed file, a changed rule or
a changed library refuses the forward test (Store.forward_bars() calls it). score() reads forward bars only and gives
the numbers and the pre-registered forward gate; it never writes to the research or to the trading agent, and there
is no function that takes its results back into a selection.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from . import features as F
from . import hypotheses as HY
from . import labels as L
from . import stats as St
from . import store as S

FORWARD_GATE = {"min_trades": 60, "min_sessions": 40, "avg_r_above": 0.0, "ci90_low_above": 0.0, "pf": 1.3, "max_dd_pct": 10.0}


class FrozenError(Exception):
    pass


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Frozen:
    def __init__(self, folder: str) -> None:
        self.dir = Path(folder)
        self.manifest = json.loads((self.dir / "freeze.json").read_text())
        self.spec = json.loads((self.dir / "spec.json").read_text())

    def verify(self) -> None:
        for name, h in self.manifest["files"].items():
            p = self.dir / name
            if not p.exists() or _sha(p) != h:
                raise FrozenError(f"{name} changed after the freeze on {self.manifest['frozen_at']}: the forward test is refused")
        if self.spec.get("library_hash") != HY.LIBRARY_HASH:
            raise FrozenError("the hypothesis library changed after the freeze: the forward test is refused")

    def models(self) -> Optional[dict]:
        self.verify()
        p = self.dir / "models.pkl"
        if not p.exists():
            return None
        with p.open("rb") as f:
            return pickle.load(f)  # our own file, checked against its hash just above


def freeze(folder: str, spec: dict, models: Optional[dict] = None) -> Frozen:
    """Write the candidate (spec: rule, barrier, filter, threshold, universe, plan) and its models, then their hashes."""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    spec = {**spec, "library_hash": HY.LIBRARY_HASH, "forward_start": S.FORWARD_START, "forward_gate": FORWARD_GATE}
    (d / "spec.json").write_text(json.dumps(spec, indent=1, default=str))
    files = ["spec.json"]
    if models is not None:
        with (d / "models.pkl").open("wb") as f:
            pickle.dump(models, f)
        files.append("models.pkl")
    man = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {n: _sha(d / n) for n in files}}
    (d / "freeze.json").write_text(json.dumps(man, indent=1))
    return Frozen(folder)


def forward_trades(store: S.Store, frozen: Frozen, symbols: List[str], sectors: Dict[str, str]) -> List[dict]:
    """The frozen rule's trades on forward bars (entries from 18 Dec 2026 on), with its frozen filter."""
    frozen.verify()
    sp = frozen.spec
    h = HY.LIBRARY[sp["rule"]]
    spec = L.BARRIERS[sp["barrier"]]
    minutes = int(sp.get("minutes", 5))
    mk = store.forward_bars("^NSEI", frozen, minutes) if "^NSEI" in store.files else None
    md = store.daily("^NSEI") if "^NSEI" in store.files else None
    vx = store.daily("^INDIAVIX") if "^INDIAVIX" in store.files else None
    feats = {}
    for s in symbols:
        b = store.forward_bars(s, frozen, minutes)
        if b.n < 50:
            continue
        # daily bars up to the forward start come from daily(); later sessions' daily bars are built from the forward bars
        d = _daily_with_forward(store, s, frozen)
        feats[s] = (F.compute(b, d, mk, _daily_with_forward(store, "^NSEI", frozen) if md is not None else None, vx, store.calendar),
                    store.forward_bars(s, frozen, store.native_minutes) if store.native_minutes < minutes else b)
    cross = {}
    if sp.get("kind", "stocks") == "stocks" and feats:
        cs = F.cross_section({s: f.bars.t for s, (f, _) in feats.items()}, {s: F.panel_rows(f) for s, (f, _) in feats.items()}, sectors)
        cross = cs
    fit = frozen.models() if sp.get("filter") else None
    hmm_days: Dict[int, float] = {}
    if fit is not None and fit.get("hmm_params") and md is not None:
        from .models import _hmm_inputs, hmm_apply
        X, dd = _hmm_inputs(_daily_with_forward(store, "^NSEI", frozen))
        hmm_days = {int(d): float(p) for d, p in zip(dd, hmm_apply(fit["hmm_params"], X))}
    out: List[dict] = []
    for s, (f, path) in feats.items():
        mk_ = HY.masks(f, cross.get(s, {}), sp.get("kind", "stocks"))[h.id]
        idx = np.flatnonzero(mk_ & np.isfinite(f.atr) & (f.bars.t + minutes * 60 >= S.FORWARD_START_TS))
        lab = L.label(f, path, idx, h.side, spec, sp.get("segment", "equity_intraday"), 1, sp.get("sizing", "risk"))
        keep = np.ones(len(lab["r"]), bool)
        if fit is not None and len(lab["r"]):
            keep = _filter(fit, sp, f, cross.get(s, {}), lab, _daily_with_forward(store, s, frozen), hmm_days)
        for k in np.flatnonzero(keep):
            out.append({"symbol": s, **{c: float(lab[c][k]) for c in L.COLS}})
    return sorted(out, key=lambda t: t["t_entry"])


def _filter(fit: dict, sp: dict, f: F.Features, cross: Dict[str, np.ndarray], lab: dict, daily: S.Bars, hmm_days: Dict[int, float]) -> np.ndarray:
    """The frozen AI filter on forward trades: the same features, models, calibration and threshold as frozen."""
    from . import edge as E
    from . import models as MD
    i = lab["i"].astype(np.int64)
    gp = (fit.get("garch") or {}).get(f.symbol)
    extra = {"garch_ratio": E.garch_ratio(daily, f, gp) if gp else np.full(f.n, np.nan), "hmm_p_stress": E._per_day(f, hmm_days)}
    names = F.MODEL_FEATURES + list(E.EXTRA_FEATURES)
    X = np.column_stack([f.x[k][i] if k in f.x else (cross[k][i] if k in cross else extra[k][i]) for k in names]).astype(np.float32)
    n = len(i)
    ds = {"X": X, "names": names, "rule": np.full(n, sp["rule"]), "side": lab["side"], "barrier": np.full(n, sp["barrier"])}
    p = MD.predict(fit, ds, np.ones(n, bool))[sp["filter"]]
    return p >= float(sp["threshold"])


def _daily_with_forward(store: S.Store, sym: str, frozen: Frozen) -> S.Bars:
    """Daily bars: the stored ones before the forward start, then one per forward session from its 1-minute bars."""
    d = store.daily(sym)
    fb = store.forward_bars(sym, frozen, store.native_minutes, warmup_days=0)
    if not fb.n:
        return d
    day = fb.day
    starts = np.r_[0, np.flatnonzero(np.diff(day)) + 1]
    ends = np.r_[starts[1:], fb.n]
    rows = [[day[a] * 86400 - S.IST_OFFSET, fb.o[a], fb.h[a:b].max(), fb.l[a:b].min(), fb.c[b - 1], fb.v[a:b].sum()] for a, b in zip(starts, ends)]
    return S.Bars.from_rows(sym, np.r_[d.rows(), np.asarray(rows, float)] if len(rows) else d.rows(), 1440, d.key)


def score(trades: List[dict]) -> dict:
    """The forward numbers so far and the pre-registered gate: running until enough trades and sessions, then passed
    or failed."""
    if not trades:
        return {"trades": 0, "status": "running", "gate": FORWARD_GATE}
    r = np.array([t["r"] for t in trades])
    days = S.day_of(np.array([t["t_entry"] for t in trades], dtype=np.int64))
    s = St.summary(r, days)
    g = FORWARD_GATE
    enough = s["trades"] >= g["min_trades"] and s["sessions"] >= g["min_sessions"]
    ok = enough and s["avg_r"] > g["avg_r_above"] and (s.get("ci90") or [None])[0] is not None and s["ci90"][0] > g["ci90_low_above"] \
        and (s.get("pf_r") or 0) >= g["pf"]
    return {**s, "status": "running" if not enough else ("passed" if ok else "failed"), "gate": g}
