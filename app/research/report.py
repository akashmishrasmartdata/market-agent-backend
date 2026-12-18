"""The P3 reports in words (report.md) from report.json: market pattern discovery, statistical significance, candidate
strategy comparison, portfolio backtest, AI model contribution, the EMA + volume + AI ablation, and the verdict."""

from __future__ import annotations

from typing import Any, List, Optional


def _f(x: Any, nd: int = 3, pct: bool = False) -> str:
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)) and not pct:
        return f"{x:,}"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return f"{v * 100:.1f}%" if pct else f"{v:+.{nd}f}" if nd and abs(v) < 1000 else f"{v:,.0f}"


def _n(x: Any, nd: int = 3) -> str:
    """Unsigned (probabilities, scores)."""
    if x is None:
        return "—"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _table(head: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def markdown(rep: dict) -> str:
    meta = rep.get("meta", {})
    v = rep.get("verdict", {})
    L: List[str] = []
    eng = meta.get("engineering")
    L.append("# P3: Data-Driven Trading Edge Discovery")
    if eng:
        L.append("\n> **ENGINEERING CHECK ON 2026 DATA ONLY.** The periods were moved onto the 2026 bars only to check that every engine "
                 "runs. Nothing below is a research result, and nothing may be chosen from it.\n")
    L.append(f"\n**Verdict: {v.get('verdict')}**. Autonomous trading {v.get('autonomous_trading')}.")
    if v.get("why"):
        L.append(f" ({v['why']})")
    L.append(f"\n\n{meta.get('kind')}: {meta.get('instruments')} instruments, {meta.get('sessions')} sessions from {meta.get('data_first')} to "
             f"{meta.get('data_last')}; {rep.get('tests')} pre-registered tests (library hash `{str(rep.get('library_hash'))[:12]}`), "
             f"{_f(meta.get('trades_labelled'))} trades labelled and as many matched random entries. "
             f"Sessions: training {rep['sessions']['train']}, validation {rep['sessions']['valid']}, 2026 {rep['sessions']['dev']}.")
    L.append(f"\n\nLimits: {meta.get('survivorship')}; {meta.get('index_futures')}.")
    # discovery
    L.append("\n\n## 1. Market pattern discovery (training sessions)\n")
    L.append(_table(["area", "tests", "trades", "avg net R", "avg gross R", "tests > 0 gross", "tests > 0 net", "best test", "best avg R", "best q", "passed"],
                    [[a["area"], a.get("tests", 0), _f(a.get("trades")), _f(a.get("avg_r")), _f(a.get("avg_gross_r")), a.get("positive_gross", "—"),
                      a.get("positive_net", "—"), a.get("best", "—"), _f(a.get("best_avg_r")), _n(a.get("best_q")), a.get("survivors", 0)]
                     for a in rep.get("areas", [])]))
    rows = sorted(rep.get("rows", []), key=lambda r: -(r["train"].get("t") or -1e9))[:15]
    L.append("\n\nThe 15 tests with the highest training t (net of all charges, sessions clustered):\n")
    L.append(_table(["test", "side", "trades", "win", "avg net R", "gross R", "cost R", "t", "q (BH)", "edge vs random", "q random", "passed"],
                    [[r["test"], r["side"], _f(r["train"]["trades"]), _f(r["train"].get("win_rate"), pct=True), _f(r["train"].get("avg_r")),
                      _f(r["train"].get("avg_gross_r")), _f(r["train"].get("cost_r")), _f(r["train"].get("t"), 2), _n(r["train"].get("q")),
                      _f(r["train"].get("edge_over_random")), _n(r["train"].get("q_random")), "yes" if r.get("train_pass") else "no"] for r in rows]))
    # significance
    sn = rep.get("snooping") or {}
    spa, pbo = sn.get("spa") or {}, sn.get("pbo") or {}
    L.append("\n\n## 2. Statistical significance\n")
    L.append(f"- Benjamini-Hochberg over all {rep.get('tests')} tests at q 0.05: {len(rep.get('survivors_train', []))} passed training "
             f"(with at least {rep['gates']['train']['min_trades']} trades, beating their matched random entries).")
    L.append(f"\n- Data snooping over the {sn.get('tests_with_trades')} tests with trades: White's Reality Check p {_n(spa.get('rc_p'))}, "
             f"Hansen's SPA p {_n(spa.get('spa_p'))} (lower {_n(spa.get('spa_p_lower'))}, upper {_n(spa.get('spa_p_upper'))}).")
    L.append(f"\n- Probability of backtest overfitting (CSCV, {pbo.get('splits')} splits): {_n(pbo.get('pbo'))}; the training-best test's "
             f"out-of-sample daily Sharpe averaged {_f(pbo.get('oos_of_is_best_mean'))} and was below zero in {_f(pbo.get('oos_of_is_best_below_zero'), pct=True)} of splits. "
             "(PBO says whether the ranking of the tests holds from one half of the sessions to the other, not whether any of them makes money: "
             "a low PBO with a negative out-of-sample Sharpe means the same tests keep losing least.)")
    L.append("\n\nThe periods were opened in this order:\n")
    for a in rep.get("audit", []):
        L.append(f"\n- {a['period']} at {a['opened_at']}: {len(a['tests'])} tests ({a['why']})")
    shown = [r for r in rep.get("rows", []) if r.get("valid")]
    if shown:
        pl = rep.get("plan") or {}
        L.append(f"\n\nValidation ({(pl.get('valid') or ['?', '?'])[0]} to {(pl.get('valid') or ['?', '?'])[1]}) and the dev period "
                 f"({(pl.get('dev') or ['?', '?'])[0]} to {(pl.get('dev') or ['?', '?'])[1]}) for the tests opened:\n")
        L.append(_table(["test", "train avg R", "valid trades", "valid avg R", "valid 90% range", "valid vs random", "2026 avg R", "passed"],
                        [[r["test"], _f(r["train"].get("avg_r")), _f(r["valid"].get("trades")), _f(r["valid"].get("avg_r")),
                          f"{_f((r['valid'].get('ci90') or [None, None])[0])} .. {_f((r['valid'].get('ci90') or [None, None])[1])}",
                          _f(r["valid"].get("edge_over_random")), _f((r.get("dev") or {}).get("avg_r")), "yes" if r.get("dev_pass") else "no"] for r in shown]))
    # candidates
    L.append("\n\n## 3. Candidate strategy comparison and portfolio backtest\n")
    cands = rep.get("candidates", [])
    if not cands:
        L.append("No candidate.")
    for c in cands:
        tag = " (illustration only: not a candidate)" if c.get("illustration_only") else ""
        L.append(f"\n### {c['name']}{tag}\n")
        L.append(_table(["period", "signals", "taken", "win", "avg net R", "PF", "Sharpe", "max DD %", "return %", "charges x1.5 avg R", "+5 bps avg R", "random avg R"],
                        [[k, _f(b.get("signals")), _f(b["metrics"].get("trades")), _f(b["metrics"].get("win_rate"), pct=True), _f(b["metrics"].get("avg_r")),
                          _f(b["metrics"].get("profit_factor"), 2), _f(b["metrics"].get("sharpe"), 2), _f(b["metrics"].get("max_dd_pct"), 2),
                          _f(b["metrics"].get("return_pct"), 2), _f((b.get("charges_x1_5") or {}).get("avg_r")), _f((b.get("slippage_plus_5bps") or {}).get("avg_r")),
                          _f(((c.get("random_books") or {}).get(k) or {}).get("metrics", {}).get("avg_r"))] for k, b in (c.get("books") or {}).items()]))
        if c.get("fails"):
            L.append("\n\nFailed: " + "; ".join(c["fails"]))
        if c.get("dsr"):
            L.append(f"\n\nDeflated Sharpe probability (validation): {_n(c['dsr'].get('probability'))}")
    base = rep.get("baselines", {})
    at = base.get("atps_v1_0") or {}
    if at:
        L.append("\n\n### Baselines\n")
        L.append(_table(["period", "ATPS v1.0 trades", "ATPS avg net R", "ATPS PF", "ATPS Sharpe", "ATPS max DD %", "Nifty 50 held %", "Nifty max DD %"],
                        [[k, _f(b["metrics"].get("trades")), _f(b["metrics"].get("avg_r")), _f(b["metrics"].get("profit_factor"), 2),
                          _f(b["metrics"].get("sharpe"), 2), _f(b["metrics"].get("max_dd_pct"), 2), _f((base.get("nifty_hold") or {}).get(k, {}).get("return_pct"), 2),
                          _f((base.get("nifty_hold") or {}).get(k, {}).get("max_dd_pct"), 2)] for k, b in at.items()]))
        L.append("\n\nATPS v1.0 runs with its rules as they are and the AI models off (there are no AI answers for 2024-2025).")
    # AI
    ai = rep.get("ai") or {}
    L.append("\n\n## 4. AI model contribution\n")
    if ai.get("skipped"):
        L.append(ai["skipped"])
    oof = ai.get("oof") or {}
    if oof:
        L.append(f"Trained on {_f(ai.get('train_rows'))} training trades (barrier B, every rule); out-of-fold answers for {_f(ai.get('oof_rows'))} "
                 f"({ai.get('folds')} walk-forward blocks, {ai.get('embargo_sessions')} sessions of embargo).\n\n")
        L.append(_table(["model", "AUC", "Brier", "Brier of the base rate", "log loss", "calibration error"],
                        [[m, _n(s.get("auc")), _n(s.get("brier"), 4), _n(s.get("brier_base"), 4), _n(s.get("log_loss"), 4), _n(s.get("ece"), 4)] for m, s in oof.items()]))
    for key, title in (("valid_pooled", "Validation"), ("dev_pooled", "2026")):
        c = ai.get(key) or {}
        if c.get("models"):
            L.append(f"\n\n{title}: {_f(c.get('trades'))} trades, all of them {_f(c.get('avg_r_all'))} R on average. Each model's filter:\n\n")
            L.append(_table(["filter", "kept", "avg R kept", "improvement", "90% range", "AUC"],
                            [[m, _f(r.get("kept_share"), pct=True), _f(r.get("avg_r_kept")), _f(r.get("improvement")),
                              f"{_f((r.get('improvement_ci90') or [None, None])[0])} .. {_f((r.get('improvement_ci90') or [None, None])[1])}",
                              _n((r.get("scores") or {}).get("auc"))] for m, r in c["models"].items()]))
            if c.get("deciles"):
                L.append("\n\nBy the ensemble's probability (deciles, low to high): what happened.\n\n")
                L.append(_table(["decile", "trades", "mean probability", "target first", "avg net R"],
                                [[d["decile"], _f(d["trades"]), _n(d["p_mean"]), _f(d["target_rate"], pct=True), _f(d["avg_r"])] for d in c["deciles"]]))
            if c.get("regression_ic"):
                ic = c["regression_ic"]
                L.append(f"\n\nRank correlation of the predictions with what happened: net R {_f(ic.get('net_r'))}, downside {_f(ic.get('mae_r'))}, "
                         f"bars held {_f(ic.get('bars'))}.")
    if ai.get("importance"):
        L.append("\n\nThe features LightGBM used most: " + ", ".join(f"{k} ({v:.1%})" for k, v in ai["importance"][:10]) + ".")
    for k, why in (ai.get("not_run") or {}).items():
        L.append(f"\n\n- {k}: {why}")
    # ablation 17
    ab = rep.get("ablation_17") or []
    if ab:
        L.append("\n\n## 5. EMA + volume + AI ablation (requirement 17)\n")
        L.append(_table(["test", "train trades", "train avg R", "train q", "valid avg R", "valid with AI", "AI kept", "2026 avg R", "2026 with AI"],
                        [[a["test"], _f(a["train"].get("trades")), _f(a["train"].get("avg_r")), _n(a["train"].get("q")), _f((a.get("valid") or {}).get("avg_r")),
                          _f((a.get("valid") or {}).get("with_ai_avg_r")), _f((a.get("valid") or {}).get("with_ai_kept"), pct=True),
                          _f((a.get("dev") or {}).get("avg_r")), _f((a.get("dev") or {}).get("with_ai_avg_r"))] for a in ab]))
    # regimes
    reg = rep.get("regimes") or {}
    if reg:
        L.append("\n\n## 6. By market regime (training; each area's best test)\n")
        keys = sorted({k for v in reg.values() for k in v})
        L.append(_table(["test"] + keys, [[t] + [f"{_f((v.get(k) or {}).get('avg_r'))} ({_f((v.get(k) or {}).get('trades'))})" for k in keys] for t, v in reg.items()]))
    L.append(f"\n\n---\nRun took {meta.get('seconds')} s (scan {meta.get('scan_cpu_seconds')} CPU s). Gates: `{rep.get('gates')}`\n")
    return "".join(L)


def short(rep: dict) -> Optional[str]:
    v = rep.get("verdict") or {}
    return f"{v.get('verdict')}: {v.get('why') or v.get('candidate') or ''}"
