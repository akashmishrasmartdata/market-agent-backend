"""
The P3 research run, start to end (python -m app.research run ...). Every step's output goes into one folder:
scan.npz (sums per test and session), report.json (everything), report.md (the reports in words), and, only if a
candidate passes every gate, frozen/<name>/ for the forward test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from . import candidates as C
from . import edge as E
from . import forward as FW
from . import hypotheses as HY
from . import labels as L
from . import models as MD
from . import store as S

TARGET_TRAIN_ROWS = 250_000


def universe(store: S.Store, kind: str, limit: Optional[int] = None) -> E.Universe:
    if kind == "index":
        syms = [s for s in ("^NSEI", "^NSEBANK") if s in store.files]
        lots = {"^NSEI": 65, "^NSEBANK": 30}
        return E.Universe("index", syms, 5, "futures", lots, "one_lot")
    syms = [s for s in store.symbols("stocks") if (store.quality.get(s, {}).get("status") or "ok") != "bad"]
    return E.Universe("stocks", syms[:limit] if limit else syms, 5)


def run(root: str, out: str, kind: str = "stocks", workers: int = 4, engineering: bool = False, legacy: bool = False,
        limit: Optional[int] = None, seed: int = 7, log: Callable[[str], None] = print, scan_file: Optional[str] = None) -> dict:
    t0 = time.time()
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    store = S.Store.from_legacy(root) if legacy else S.Store(root)
    plan = E.ENGINEERING if engineering else E.OFFICIAL
    uni = universe(store, kind, limit)
    days = store.sessions("research")
    dd = np.asarray(days, dtype=np.int64)
    n_train = int(plan.mask(dd, "train").sum())
    if n_train < (100 if engineering else 300):
        raise S.DataError(f"only {n_train} training sessions in the data ({plan.train[0]} to {plan.train[1]}): import the 2024-2025 bars first")
    log(f"P3 run: {kind}, {len(uni.symbols)} instruments, {len(days)} sessions (train {n_train}, valid {int(plan.mask(dd, 'valid').sum())}, "
        f"dev {int(plan.mask(dd, 'dev').sum())}){' - ENGINEERING CHECK ON 2026 DATA, NOT A RESULT' if engineering else ''}")
    from app.trading.discovery import sectors_of
    sectors = sectors_of(uni.symbols) if kind == "stocks" else {}
    cross_dir = str(outp / "cross") if kind == "stocks" else None
    # 1-2. features, cross-section, every test
    if scan_file and Path(scan_file).exists():
        sc = E.load_scan(scan_file)
        log("scan: reused " + scan_file)
    else:
        if cross_dir:
            E.build_cross(root, legacy, uni, days, workers, cross_dir, sectors, log)
        last = [0.0]

        def prog(i, n):
            if time.time() - last[0] > 60 or i == n:
                last[0] = time.time()
                log(f"scan: {i}/{n} groups of stocks, {time.time() - t0:.0f} s")
        sc = E.scan(root, legacy, uni, days, workers, cross_dir, seed, prog)
        E.save_scan(sc, str(outp / "scan.npz"))
    # 3. discovery and the gates
    rep = E.analyse(sc, plan, E.regimes_of(store), seed)
    log(f"discovery: {rep['tests']} tests; training survivors {len(rep['survivors_train'])}, validation {len(rep['survivors_valid'])}, "
        f"2026 {len(rep['survivors_dev'])}; SPA p {((rep['snooping'] or {}).get('spa') or {}).get('spa_p')}, PBO {((rep['snooping'] or {}).get('pbo') or {}).get('pbo')}")
    # 4. GARCH / HMM (training sessions only), the trades with features
    train_end = plan.bounds("train")[1]
    extra = {}
    try:
        hmm, hmm_info = MD.hmm_filtered(store, train_end)
        extra["hmm"] = hmm
        rep["hmm"] = hmm_info
    except Exception as exc:  # noqa: BLE001
        rep["hmm"] = {"error": str(exc)[:200]}
    if kind == "stocks":
        extra["garch"] = MD.garch_params(store, uni.symbols, train_end)
        rep["garch"] = {"stocks_fitted": len(extra["garch"])}
    by_t = sorted([r for r in rep["rows"] if r["train"]["trades"] >= E.GATES["train"]["min_trades"]], key=lambda r: -(r["train"].get("t") or -1e9))
    focus = list(dict.fromkeys(rep["survivors_dev"] + [r["test"] for r in by_t[:3]] + [f"{r}|{b}" for r in HY.ABLATION_17 if r in HY.LIBRARY
                                                                                       and (kind == "stocks" or not HY.LIBRARY[r].stocks_only) for b in L.BARRIERS]))
    names = [f"{r}|{b}" for r, b in sc["tests"]]
    tr = plan.mask(sc["days"], "train")
    b_train = sum(float(sc["agg"][j][tr][:, E.A["n"]].sum()) for j, nm in enumerate(names) if nm.endswith("|B"))
    sample = min(1.0, TARGET_TRAIN_ROWS / max(b_train, 1.0))
    log(f"trades with features: {len(focus)} tests whole, {sample:.3f} of the rest at barrier B")
    ds = E.extract(root, legacy, uni, days, workers, cross_dir, [tuple(x.split("|")) for x in focus], sample, seed + 4, extra)
    rows_n = len(ds.get("r", []))
    log(f"  {rows_n} trades with features")
    # 5. outcome models: pooled training rows (barrier B, the sample share of every rule, random entries left out)
    ddays = S.day_of(ds["t_entry"].astype(np.int64)) if rows_n else np.zeros(0, np.int64)
    rng = np.random.default_rng(seed)
    pooled = (~ds["random"]) & (ds["barrier"] == "B") & (ds["sampled"] | (rng.random(rows_n) < sample)) if rows_n else np.zeros(0, bool)
    in_tr, in_va, in_dv = (plan.mask(ddays, k) for k in ("train", "valid", "dev"))
    ai: dict = {"not_run": MD.NOT_RUN}
    fit = None
    if (pooled & in_tr).sum() >= 1000:
        log(f"models: {int((pooled & in_tr).sum())} training trades")
        fit = MD.train(ds, pooled & in_tr, threads=max(workers, 1), seed=seed, log=log)
        ai.update({"oof": fit["oof_scores"], "thresholds": fit["threshold"], "importance": fit["importance"], "train_rows": fit["train_rows"],
                   "oof_rows": fit["oof_rows"], "folds": fit["folds"], "embargo_sessions": fit["embargo_sessions"]})
        ai["valid_pooled"] = MD.contribution(fit, ds, pooled & in_va, "validation, every rule (barrier B sample)", seed)
        ai["dev_pooled"] = MD.contribution(fit, ds, pooled & in_dv, "2026, every rule (barrier B sample)", seed)
        ai["by_test"] = {}
        for t in focus:
            m = (~ds["random"]) & (ds["test"] == t)
            ai["by_test"][t] = {"valid": MD.contribution(fit, ds, m & in_va, f"{t} validation", seed),
                                "dev": MD.contribution(fit, ds, m & in_dv, f"{t} 2026", seed)}
    else:
        ai["skipped"] = f"only {int((pooled & in_tr).sum())} training trades with features"
    rep["ai"] = ai
    rep["ablation_17"] = _ablation(rep, ai, kind)
    # 6. candidates, portfolio books, baselines
    sess = {k: [int(d) for d in sc["days"][plan.mask(sc["days"], k)]] for k in ("train", "valid", "dev")}
    bounds = {k: (S.ist_midnight(getattr(plan, k)[0]), S.ist_midnight(getattr(plan, k)[1]) + 86400) for k in ("train", "valid", "dev")}
    cands: List[dict] = []
    rules = {"leverage": True} if kind == "index" else None  # as P2: a NIFTY lot is worth more than the whole capital
    illustrate = not rep["survivors_dev"]
    for t in (rep["survivors_dev"] or [r["test"] for r in by_t[:3]]):
        c = {"name": t, "illustration_only": illustrate, "books": {}, "random_books": {}}
        for k in ("train", "valid", "dev"):
            pm = plan.mask(ddays, k)
            c["books"][k] = C.book(C.trades_of(ds, (~ds["random"]) & (ds["test"] == t) & pm, kind), sess[k], sectors, rules)
            c["random_books"][k] = C.book(C.trades_of(ds, ds["random"] & (ds["test"] == t) & pm, kind), sess[k], sectors, rules)
        cands.append(c)
        if fit is not None and not illustrate and fit["threshold"].get("ensemble") is not None and "oof_index" in fit:
            # the AI variant is decided on training out-of-fold trades only, never on validation
            from . import stats as St
            oi, op = fit["oof_index"], fit["oof_ensemble"]
            m = ds["test"][oi] == t
            thr = fit["threshold"]["ensemble"]
            if m.sum() >= 30 and (op[m] >= thr).sum() >= 10:
                rr, dd_ = ds["r"][oi][m].astype(float), ddays[oi][m]
                keep = op[m] >= thr
                d = St.diff_bootstrap(rr[keep], dd_[keep], rr, dd_, seed=seed)
                c["ai_oof"] = {"trades": int(m.sum()), "kept": int(keep.sum()), "improvement": d["diff"], "ci90": d["ci"]}
                if d["ci"][0] is not None and d["ci"][0] > 0:
                    c2 = {"name": t + "+AI", "illustration_only": False, "books": {}, "random_books": c["random_books"], "filter": "ensemble",
                          "threshold": thr}
                    for k in ("train", "valid", "dev"):
                        pm = (~ds["random"]) & (ds["test"] == t) & plan.mask(ddays, k)
                        pr = MD.predict(fit, ds, pm).get("ensemble", np.zeros(int(pm.sum())))
                        sel = pm.copy()
                        sel[pm] = pr >= thr
                        c2["books"][k] = C.book(C.trades_of(ds, sel, kind, pr[pr >= thr] * 100), sess[k], sectors, rules)
                    cands.append(c2)
    atps_books = {}
    if kind == "stocks":
        log("ATPS v1.0 on the same bars (AI models off)")
        at = C.atps_v10(root, legacy, uni, days, workers, bounds["train"][0], bounds["dev"][1])
        for k in ("train", "valid", "dev"):
            ts = [x for x in at if bounds[k][0] <= x["entry_time"] < bounds[k][1]]
            atps_books[k] = C.book(ts, sess[k], sectors)
    trials = C.trial_sharpes(sc, plan.mask(sc["days"], "train"))
    for c in cands:
        c["atps"] = atps_books
        c["dsr"] = C.dsr_of(c["books"]["valid"], trials)
        c["fails"] = C.gates(c, rep["snooping"], c["dsr"]) if not c["illustration_only"] else ["illustration only: did not pass training, validation and 2026"]
    chosen = C.choose([c for c in cands if not c["illustration_only"]])
    rep["candidates"] = [{k: v for k, v in c.items() if k != "atps"} for c in cands]
    rep["baselines"] = {"atps_v1_0": atps_books, "nifty_hold": {k: C.nifty_hold(store, sess[k]) for k in sess}, "no_trading": "0 R, 0 rupees"}
    rep["verdict"] = C.verdict(chosen, [c for c in cands if not c["illustration_only"]])
    if chosen is not None and not engineering:
        rule, barrier = chosen["name"].replace("+AI", "").split("|")
        mdl = None
        if chosen.get("filter") and fit is not None:
            mdl = {k: fit[k] for k in ("final", "calib", "threshold", "stack", "cols", "regs", "nogh", "keep_cols", "imputer", "isoforest", "anomaly_cut")}
            mdl.update({"garch": extra.get("garch"), "hmm_params": (rep.get("hmm") or {}).get("params")})
        fz = FW.freeze(str(outp / "frozen" / chosen["name"].replace("|", "_").replace("+", "_")),
                       {"rule": rule, "barrier": barrier, "kind": kind, "minutes": uni.minutes, "segment": uni.segment, "sizing": uni.sizing,
                        "filter": chosen.get("filter"), "threshold": chosen.get("threshold"), "plan": plan.__dict__,
                        "chosen_by": "best validation Sharpe among the candidates that passed every gate"}, mdl)
        rep["verdict"]["frozen"] = str(fz.dir)
    rep["meta"] = {"kind": kind, "instruments": len(uni.symbols), "sessions": len(days), "engineering": engineering, "seconds": round(time.time() - t0),
                   "scan_cpu_seconds": round(sc.get("cpu_secs", 0)), "trades_labelled": int(sc["agg"][:, :, E.A["n"]].sum()),
                   "random_labelled": int(sc["rnd"][:, :, E.A["n"]].sum()), "data_first": S.day_text(days[0]) if days else None,
                   "data_last": S.day_text(days[-1]) if days else None, "survivorship": "today's Nifty 500 members only (stocks that left the index or were delisted are missing)",
                   "index_futures": "expired contracts need Upstox Plus: index research on the Nifty 50 / Bank Nifty index (no volume, no basis)"}
    clean = C.jsonable(rep)
    (outp / "report.json").write_text(json.dumps(clean, indent=1))
    from . import report as R
    (outp / "report.md").write_text(R.markdown(clean))
    log(f"verdict: {rep['verdict']['verdict']} ({time.time() - t0:.0f} s) -> {outp / 'report.md'}")
    return clean


def _ablation(rep: dict, ai: dict, kind: str) -> List[dict]:
    """Requirement 17: the EMA core, with volume 1.5x and 2x, and each with the AI filter (ensemble), per period."""
    out = []
    rows = {r["test"]: r for r in rep["rows"]}
    for rid in HY.ABLATION_17:
        if rid not in HY.LIBRARY or (kind != "stocks" and HY.LIBRARY[rid].stocks_only):
            continue
        for b in L.BARRIERS:
            t = f"{rid}|{b}"
            r = rows.get(t)
            if not r:
                continue
            rec = {"test": t, "rule": rid, "barrier": b, "train": {k: r["train"].get(k) for k in ("trades", "avg_r", "avg_gross_r", "t", "q")}}
            bt = ai.get("by_test", {}).get(t, {})
            for k in ("valid", "dev"):
                c = bt.get(k) or {}
                ens = (c.get("models") or {}).get("ensemble") or {}
                rec[k] = {"trades": c.get("trades"), "avg_r": c.get("avg_r_all"), "with_ai_avg_r": ens.get("avg_r_kept"),
                          "with_ai_kept": ens.get("kept_share"), "ai_improvement": ens.get("improvement"), "ai_improvement_ci90": ens.get("improvement_ci90")}
            out.append(rec)
    return out
