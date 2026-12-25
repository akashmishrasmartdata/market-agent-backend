"""
Trade intelligence (app/tradeintel): what the recorder kept, read only. Trades with the market at their decision,
signals and rejected signals, the market snapshots and their parts, each day's results, post-trade analyses, results
by market condition, data quality, storage, exports (CSV / JSON / Parquet), the research dataset and the daily
suitability. Paper records only; nothing here trades, changes a strategy or is a validated prediction.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from datetime import date, timedelta
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel

from ..security import require_api_key
from ..tradeintel import analytics as A, features as F, records as R, research as RS, snapshot as S
from ..tradeintel.recorder import Settings, used_mb
from ..tradeintel.store import COLLECTIONS, MongoStore

router = APIRouter(prefix="/v1/tradeintel", dependencies=[Depends(require_api_key)], tags=["trade-intelligence"])

EXPORTS = {"trades": "strategy_trade_history", "legs": "trade_legs", "events": "trade_events", "signals": "strategy_signals",
           "rejected": "rejected_signals", "days": "daily_strategy_metrics", "learning": "trade_learning_records", "snapshots": "market_snapshots",
           "data_quality": "data_quality_events"}
PART_REFS = ("breadth", "sectors", "constituents", "chain_near", "chain_full", "indicators", "intelligence", "global", "news")
REF_COLL = {"breadth": "market_breadth_snapshots", "sectors": "sector_snapshots", "constituents": "constituent_snapshots", "chain_near": "option_chain_history",
            "chain_full": "option_chain_history", "chain_latest": "option_chain_history", "indicators": "indicator_snapshots",
            "intelligence": "intelligence_snapshots", "global": "global_market_history", "news": "news_sentiment_history"}


def _store(request: Request):
    return getattr(request.app.state, "trade_intel_store", None) or MongoStore()


def _span(frm: Optional[str], to: Optional[str]):
    try:
        return A.span(frm, to, A.today())
    except ValueError as exc:
        raise HTTPException(400, f"from / to must be dates like 2026-12-24, from not after to, at most {A.MAX_DAYS} days ({exc}).") from exc


def _strategies(request: Request) -> dict:
    t = getattr(request.app.state, "opt_trial", None)
    if t is not None:
        return {sid: s.name for sid, s in t.strats.items()}
    from ..trading import opt_strats

    return {sid: s.name for sid, s in opt_strats.ALL.items()}


def _sid(request: Request, sid: Optional[str]) -> Optional[str]:
    if sid and sid not in _strategies(request):
        raise HTTPException(404, f"No options trial strategy {sid!r}.")
    return sid or None


@router.get("/status")
async def status(request: Request) -> dict:
    """The recorder: running or not, this instance's lease, its queue, the last snapshot, errors, the storage guard,
    its settings, the sources it cannot reach and the definitions of every score."""
    r = getattr(request.app.state, "trade_intel", None)
    return {"running": bool(r and r.status.get("running")), "status": dict(r.status) if r else None, "settings": r.cfg.out() if r else None,
            "health": r.health() if r else None, "durability": DURABILITY,
            "unavailable": S.UNAVAILABLE_SOURCES, "point_in_time": "a snapshot holds only what was known at its time: live quotes so far, "
            "finished bars, daily bars before the day, opening ranges once ended, global quotes timed at or before it", "unverified_sectors": list(S.UNVERIFIED_SECTORS), "definitions": S.DEFINITIONS,
            "weights": {k: S.weights().get(k) for k in ("source", "as_of", "covers")}, "collections": list(COLLECTIONS), "note": A.NOTE,
            "why_not": None if r else "this server instance does not run the recorder (TRADE_INTEL off, no scheduler or no Upstox)"}


@router.get("/storage")
async def storage(request: Request) -> dict:
    """The database's size (conservatively: uncompressed data + indexes) against the budget (TI_QUOTA_MB), each
    collection's, the growth a session from the sizes kept at each close (or, before two closes, from the recorded
    sessions), when the guard's levels and the budget would be reached at that rate (trading days, NSE holidays not
    counted), the alerts and the archive."""
    st = _store(request)
    try:
        s = await st.stats()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"The database's size could not be read: {type(exc).__name__}: {exc}"[:300]) from exc
    r = getattr(request.app.state, "trade_intel", None)
    cfg = r.cfg if r else Settings()
    quota = cfg.quota_mb
    days = await _session_days(st)
    mine = sum(c.get("data_mb", 0) for c in (s.get("collections") or {}).values())
    used = used_mb(s)
    hist = await st.find("data_quality_events", {"kind": "storage_day"}, sort=[("day", -1)], limit=21)
    hist = sorted(hist, key=lambda x: x["day"])
    diffs = [b_["data"]["used_mb"] - a_["data"]["used_mb"] for a_, b_ in zip(hist, hist[1:]) if (b_.get("data") or {}).get("used_mb") is not None
             and (a_.get("data") or {}).get("used_mb") is not None]
    diffs = [x for x in diffs if x > 0]
    if len(diffs) >= 2:
        growth, how = round(statistics.median(diffs[-10:]), 2), f"the median growth between the last {min(len(diffs), 10)} closes (the whole database)"
    elif days:
        growth, how = round(mine / len(days), 2), f"trade intelligence's data over its {len(days)} recorded sessions (before two closes are kept)"
    else:
        growth, how = None, "nothing recorded yet"
    marks = {}
    for name, frac in (("alert_70", 0.7), ("raw_slowed", cfg.guard_pct), ("raw_stopped", cfg.stop_pct), ("critical_only", cfg.critical_pct), ("budget", 1.0)):
        left = frac * quota - used
        n = int(left // growth) if growth and left > 0 else (0 if left <= 0 else None)
        marks[name] = {"at_mb": round(frac * quota, 1), "sessions_left": n, "about": _after_sessions(n) if n is not None else None}
    alerts = await st.find("data_quality_events", {"kind": "storage_alert"}, sort=[("at", -1)], limit=10)
    arch = await st.find("archive_manifests", {}, sort=[("created_at", -1)], limit=200) if "archive_manifests" in COLLECTIONS else []
    return {**s, "used_mb": used, "quota_mb": quota, "pct": round(used / quota, 4) if quota else None, "trade_intel_mb": round(mine, 2), "sessions": len(days),
            "per_session_mb": growth, "growth_how": how, "sessions_left": marks["budget"]["sessions_left"], "projection": marks,
            "raw": (r.status.get("raw") if r else None), "level": ((r.status.get("storage") or {}).get("level") if r else None),
            "alerts": [{"day": a_["day"], "text": a_["text"], "severity": (a_.get("data") or {}).get("severity")} for a_ in alerts],
            "history": [{"day": h["day"], "used_mb": (h.get("data") or {}).get("used_mb")} for h in hist],
            "archive": _archive_status(arch),
            "note": "used_mb is uncompressed data + indexes (conservative). The guard: alerts at " + ", ".join(f"{100 * x:.0f}%" for x in cfg.alert_pcts)
                    + f"; raw series 3x less often at {100 * cfg.guard_pct:.0f}%, stopped at {100 * cfg.stop_pct:.0f}% (snapshots every 5 minutes), only the "
                    f"trial's records at {100 * cfg.critical_pct:.0f}%. Nothing is deleted without a verified archive and the owner's retention setting."}


async def _session_days(st) -> List[str]:
    rows = await st.find("data_quality_events", {"kind": "day_summary"}, fields=("day",))
    days = {x["day"] for x in rows}
    if not days:  # before the first close
        days = {d["day"] for d in await st.find("market_snapshots", {"kind": "periodic"}, fields=("day",))}
    return sorted(days)


def _after_sessions(n: int) -> str:
    """The date about n trading sessions from today (weekdays; NSE holidays not counted)."""
    d = A.today()
    k = 0
    while k < n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            k += 1
    return d.isoformat()


def _archive_status(rows: List[dict]) -> dict:
    versions = sum(1 for x in rows if x.get("kind") == "version")
    rows = [x for x in rows if x.get("kind") not in ("version", "lease")]  # each day's pointer (its latest verified version)
    if not rows:
        return {"configured": bool(os.environ.get("TI_ARCHIVE")), "files": 0, "note": "no archive written yet"}
    ok = [x for x in rows if x.get("verified")]
    return {"configured": True, "files": len(rows), "verified": len(ok), "raw_mb": round(sum(x.get("raw_mb") or 0 for x in rows), 2),
            "archive_mb": round(sum(x.get("bytes") or 0 for x in rows) / 1e6, 2), "last": rows[0].get("created_at"),
            "deleted_from_db": sum(1 for x in rows if x.get("deleted_at")), "file_versions": versions,
            "deleting_interrupted": sum(1 for x in rows if x.get("deleting") and not x.get("deleted_at"))}


DURABILITY = {
    "queue": "the trial's records wait in memory, in order, while the database cannot take them; the critical ones are never dropped for room",
    "wal": "every critical record (trades, legs, events, signals, rejections, evaluations) is first written to a local log (WAL in "
           "TI_SPOOL_DIR, one folder per run, flushed at once, fsync at most each second) and leaves it only when the database has "
           "acknowledged it; past the memory's room it stays in the WAL and is read back in order",
    "stop": "a stop writes the queue (10 s); what is left stays in the WAL",
    "restart_same_disk": "a new run claims a dead run's WAL (atomic rename, heartbeat, fencing: one claimer), copies its records to its own WAL "
                         "first, then writes them once (revision-checked: an older record never replaces a newer one)",
    "restart_new_disk": "without a persistent disk a deploy gets a new disk: the WAL is gone; trades are rebuilt from the trial's books, and an "
                        "earlier run's unwritten records are counted in a records_lost row (a Render persistent disk at TI_SPOOL_DIR keeps it)",
    "refused_record": "tried 3 times, then kept whole as JSON in a write_failed row",
    "quota": "Atlas over its quota refuses every write: handled as an outage; the guard stops the raw series well before",
    "market_snapshots": "taken only while they can be written; a missing minute is a gap row",
}


@router.get("/trades")
async def trades(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None,
                 result: Optional[str] = None, limit: int = Query(2000, ge=1, le=10000)) -> dict:
    """The trades of these days (oldest first) as flat rows with the market of each one's decision (m_*), and their summary."""
    f, t = _span(frm, to)
    rows = await A.trades_with_market(_store(request), f, t, _sid(request, sid), limit=limit)
    if result:
        rows = [r for r in rows if (r.get("result") or "").lower() == result.lower()]
    return {"from": f.isoformat(), "to": t.isoformat(), "sid": sid, "trades": rows, "count": len(rows), "summary": A.summary(rows),
            "paper_only": True, "note": A.NOTE}


@router.get("/trade")
async def trade(request: Request, id: str) -> dict:
    """One trade in full: its record, legs, events, premium marks (per minute), the market at its decision, entry, exit
    decision and exit (with their breadth, sectors and near-the-money chain), and its post-trade analysis."""
    st = _store(request)
    t = await st.get("strategy_trade_history", id)
    if not t:
        raise HTTPException(404, "No record of this trade (it is written within seconds of its entry, once trade intelligence runs).")
    legs = await st.find("trade_legs", {"trade_id": id}, sort=[("leg", 1)])
    events = await st.find("trade_events", {"trade_id": id}, sort=[("at", 1)])
    marks = await st.find("option_quote_history", {"trade_id": id}, sort=[("at", 1)])
    learn = await st.get("trade_learning_records", id)
    market = {}
    for k in ("signal_snapshot_id", "decision_snapshot_id", "entry_snapshot_id", "exit_decision_snapshot_id", "exit_snapshot_id"):
        if t.get(k):
            market[k.replace("_snapshot_id", "")] = await _snapshot(st, t[k], ("breadth", "sectors", "chain_near"))
    return {"trade": t, "legs": legs, "events": events, "marks": marks, "market": market, "learning": learn, "paper_only": True}


async def _snapshot(st, sid: str, parts: tuple) -> Optional[dict]:
    m = await st.get("market_snapshots", sid)
    if m is None:
        return None
    m["parts"] = {}
    for p in parts:
        rid = (m.get("refs") or {}).get(p) or ((m.get("refs") or {}).get("chain_latest") if p == "chain_near" else None)
        if rid:
            d = await st.get(REF_COLL[p], rid)
            if p == "constituents" and d is not None:
                d = {k: v for k, v in d.items() if k not in ("columns", "format", "n")} | {"members": S.rows_of(d)}  # stored as columns
            m["parts"][p] = d
    return m


@router.get("/snapshot")
async def snapshot(request: Request, id: Optional[str] = None, at: Optional[float] = None, parts: str = "breadth,sectors,chain_near") -> dict:
    """One market snapshot (by id, or the last one at or before `at`, epoch seconds) with the parts asked
    (breadth, sectors, constituents, chain_near, chain_full, indicators, intelligence, global, news)."""
    st = _store(request)
    want = tuple(p for p in parts.split(",") if p in PART_REFS)
    if id is None:
        if at is None:
            raise HTTPException(400, "Give id or at.")
        rows = await st.find("market_snapshots", {"at": {"$lte": at + 0.5}, "kind": {"$in": ["periodic", "pre_open", "close"]}}, sort=[("at", -1)], limit=1,
                             fields=("_id",))
        if not rows:
            raise HTTPException(404, "No snapshot at or before that time.")
        id = rows[0]["_id"]
    m = await _snapshot(st, id, want)
    if m is None:
        raise HTTPException(404, "No such snapshot.")
    return m


@router.get("/snapshots")
async def snapshots(request: Request, day: Optional[str] = None) -> dict:
    """A session's snapshots in a line each (time, NIFTY futures, VIX, regime, breadth, sentiment, PCR, what was missing)."""
    d = day or A.today().isoformat()
    rows = await _store(request).find("market_snapshots", {"day": d}, sort=[("at", 1)],
                                      fields=("_id", "kind", "time", "at", "nifty", "regime", "breadth", "sentiment", "options", "missing"))
    out = []
    for m in rows:
        n = m.get("nifty") or {}
        out.append({"id": m["_id"], "kind": m.get("kind"), "time": m.get("time"), "at": m.get("at"), "fut": (n.get("future") or {}).get("ltp"),
                    "fut_change_pct": (n.get("future") or {}).get("change_pct"), "vix": (n.get("vix") or {}).get("ltp"),
                    "regime": (m.get("regime") or {}).get("primary"), "labels": (m.get("regime") or {}).get("labels"),
                    "pct_up": (m.get("breadth") or {}).get("pct_up"), "sentiment": (m.get("sentiment") or {}).get("overall"),
                    "pcr": (m.get("options") or {}).get("pcr_oi"), "missing": len(m.get("missing") or [])})
    return {"day": d, "snapshots": out, "count": len(out)}


@router.get("/signals")
async def signals(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None) -> dict:
    f, t = _span(frm, to)
    rows = await _store(request).find("strategy_signals", A.day_filter(f, t, _sid(request, sid)), sort=[("at", 1)])
    return {"from": f.isoformat(), "to": t.isoformat(), "signals": rows, "count": len(rows)}


@router.get("/rejected")
async def rejected(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None) -> dict:
    """Signals not traded: why, the flags (margin, liquidity, spread, data, risk...) and NIFTY's movement afterwards. A
    rejected signal's would-be P&L is never added to a book's P&L. rejected lists every refusal; count and flags leave
    out a signal traded at a later look (traded_later)."""
    f, t = _span(frm, to)
    rows = await _store(request).find("rejected_signals", A.day_filter(f, t, _sid(request, sid)), sort=[("at", 1)])
    never = [r for r in rows if r.get("later") != "traded"]  # a signal refused at first and traded at a later look is not counted
    flags = {k: sum(1 for r in never if (r.get("flags") or {}).get(k)) for k in R.FLAGS}
    return {"from": f.isoformat(), "to": t.isoformat(), "rejected": rows, "count": len(never), "traded_later": len(rows) - len(never), "flags": flags}


@router.get("/days")
async def days(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None) -> dict:
    f, t = _span(frm, to)
    rows = await _store(request).find("daily_strategy_metrics", A.day_filter(f, t, _sid(request, sid)), sort=[("day", 1), ("sid", 1)])
    return {"from": f.isoformat(), "to": t.isoformat(), "days": rows, "count": len(rows)}


@router.get("/learning")
async def learning(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None) -> dict:
    f, t = _span(frm, to)
    rows = await _store(request).find("trade_learning_records", A.day_filter(f, t, _sid(request, sid)), sort=[("day", 1)])
    return {"from": f.isoformat(), "to": t.isoformat(), "learning": rows, "count": len(rows),
            "note": "observations from the recorded data, not proven causes; no trade or strategy is changed by them"}


@router.get("/analytics")
async def analytics(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None,
                    by: str = "strategy,regime,vix,breadth,sentiment,dte,time,weekday,exit") -> dict:
    """Closed trades' results by market condition at their decision: every group's trades, wins, win rate (with its
    95% interval), net, average, profit factor and drawdown. A group under FEW trades: no conclusion."""
    f, t = _span(frm, to)
    rows = await A.trades_with_market(_store(request), f, t, _sid(request, sid), closed_only=True)
    dims = [d for d in by.split(",") if d in A.DIMENSIONS]
    return {"from": f.isoformat(), "to": t.isoformat(), "sid": sid, "summary": A.summary(rows), "by": A.by_market(rows, dims),
            "dimensions": {k: v[0] for k, v in A.DIMENSIONS.items()}, "few": A.FEW, "note": A.NOTE}


@router.get("/data-quality")
async def data_quality(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None) -> dict:
    f, t = _span(frm, to)
    rows = await _store(request).find("data_quality_events", A.day_filter(f, t), sort=[("at", -1)], limit=2000)
    return {"from": f.isoformat(), "to": t.isoformat(), "events": rows, "count": len(rows)}


def _groups(text: Optional[str]) -> Optional[List[str]]:
    if not text:
        return None
    gs = [g.strip() for g in text.split(",") if g.strip()]
    bad = [g for g in gs if g not in set(A.FEATURE_GROUPS.values())]
    if bad:
        raise HTTPException(400, f"feature_groups are among {', '.join(sorted(set(A.FEATURE_GROUPS.values())))} (not {', '.join(bad)}).")
    return gs


def _regime_ok(r: dict, regime: Optional[str]) -> bool:
    return A.regime_ok(r, regime)


async def _export_meta(st, dataset: str, rows: List[dict], f, t, sid: Optional[str], filters: dict, ds: Optional[dict] = None) -> dict:
    """What a file says about itself: its schema version, the feature definitions and regime rules, the strategies'
    versions, the source times its rows span and their data quality."""
    def span_of(key: str) -> Optional[List[float]]:
        xs = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return [min(xs), max(xs)] if xs else None

    vq = {"sid": sid} if sid else {}
    versions = await st.find("strategy_versions", vq, sort=[("first_seen", 1)], limit=500,
                             fields=("_id", "sid", "version", "rules_hash", "engine", "first_seen", "name", "verified", "source_status"))
    days = await st.find("data_quality_events", {**A.day_filter(f, t), "kind": "day_summary"}, sort=[("day", 1)], fields=("day", "data"))
    complete = [r.get("market_complete") for r in rows if r.get("market_complete") is not None]
    return {
        "schema": f"tradeintel/{dataset}", "schema_version": A.DATASET_VERSION if dataset in ("ml", "trades") else R.VERSION,
        "record_version": R.VERSION, "features_version": F.VERSION, "created_at": time.time(),
        "from": f.isoformat(), "to": t.isoformat(), "sid": sid, "filters": filters, "rows": len(rows),
        "feature_definitions": A.feature_definitions() if dataset in ("ml", "trades") else None,
        "regime_rules": F.REGIME_RULES if dataset in ("ml", "trades", "snapshots") else None,
        "strategy_versions": versions,
        "source_timestamps": {"entry_at": span_of("entry_at"), "exit_at": span_of("exit_at"), "decision_snapshot_at": span_of("m_at"), "at": span_of("at")},
        "data_quality": {"rows_with_complete_market_record": sum(1 for x in complete if x), "rows_with_gaps": sum(1 for x in complete if x is False),
                         "sessions": [{"day": d["day"], "coverage_pct": (d.get("data") or {}).get("coverage_pct"), "gaps": (d.get("data") or {}).get("gaps")}
                                      for d in days],
                         **({"left_out": ds.get("left_out"), "purged": len(ds.get("purged") or []), "status": ds.get("status")} if ds else {})},
        "dataset_id": ds.get("id") if ds else None,
        "paper_only": True, "note": A.NOTE + " Missing values stay missing (never zero); no value was made up.",
    }


@router.get("/export")
async def export(request: Request, dataset: str = "trades", format: str = "csv", frm: Optional[str] = Query(None, alias="from"),
                 to: Optional[str] = None, sid: Optional[str] = None, regime: Optional[str] = None, feature_groups: Optional[str] = None,
                 complete_only: bool = False, family: Optional[str] = None, train: float = Query(0.6, gt=0, lt=1),
                 valid: float = Query(0.2, ge=0, lt=1), embargo_days: int = Query(1, ge=0, le=10), meta: bool = False,
                 source: str = "paper") -> Response:
    """A file of these days' records: dataset = trades (flat, with the market at the decision) | legs | events | signals |
    rejected | days | learning | snapshots | data_quality | ml (the research dataset; family = one of the model families
    for its prepared matrix); format = csv | json | parquet. Filters: sid, the dates, regime (an entry regime class),
    feature_groups (ml: these groups' features only), complete_only (trades whose market record has no gap). A Parquet
    file carries its metadata (schema version, feature definitions, strategy versions, source times, data quality) in
    the file; a JSON one with meta=true."""
    if dataset not in EXPORTS and dataset != "ml":
        raise HTTPException(400, f"dataset is one of {', '.join(list(EXPORTS) + ['ml'])}.")
    if format not in ("csv", "json", "parquet"):
        raise HTTPException(400, "format is csv, json or parquet.")
    if family and (dataset != "ml" or family not in RS.FAMILIES):
        raise HTTPException(400, f"family is for dataset=ml, one of {', '.join(RS.FAMILIES)}.")
    if dataset == "ml" and train + valid >= 1:
        raise HTTPException(400, "train + valid must leave a test part (under 1).")
    if source not in A.SOURCES or (source != "paper" and dataset not in ("trades", "ml")):
        raise HTTPException(400, "source is paper, or shadow for dataset=trades | ml (hypothetical trades, never pooled with paper).")
    groups = _groups(feature_groups)
    f, t = _span(frm, to)
    sid = _sid(request, sid)
    st = _store(request)
    ds = None
    filters = {"regime": regime, "feature_groups": groups, "complete_only": complete_only, "family": family, "source": source}
    if dataset == "trades":
        rows = [r for r in await A.trades_with_market(st, f, t, sid, limit=100000, source=source)
                if _regime_ok(r, regime) and (not complete_only or r.get("market_complete") is not False)]
    elif dataset == "ml":
        ds = A.dataset(await A.trades_with_market(st, f, t, sid, closed_only=True, limit=100000, source=source), train, valid, embargo_days,
                       complete_only=complete_only, feature_groups=groups, regime=regime, source=source)
        rows = RS.model_matrix(ds, family)["rows"] if family else ds["rows"]
        filters.update({"train": train, "valid": valid, "embargo_days": embargo_days})
    else:
        q = A.day_filter(f, t, None if dataset in ("snapshots", "data_quality") else sid)
        rows = await st.find(EXPORTS[dataset], q, sort=[("at", 1)] if dataset not in ("days",) else [("day", 1)], limit=200000)
    name = f"tradeintel-{dataset}{'-shadow' if source == 'shadow' else ''}{'-' + family if family else ''}{'-' + sid if sid else ''}-{f.isoformat()}-to-{t.isoformat()}.{format}"
    head = {"Content-Disposition": f'attachment; filename="{name}"'}
    if format == "csv":
        return Response(A.to_csv(rows), media_type="text/csv; charset=utf-8", headers=head)
    info = await _export_meta(st, dataset, rows, f, t, sid, filters, ds) if (format == "parquet" or meta) else None
    if format == "json":
        body = {"meta": info, "rows": rows} if meta else rows
        return Response(json.dumps(body, default=str), media_type="application/json", headers=head)
    try:
        body = A.to_parquet(rows, info)
    except ImportError as exc:
        raise HTTPException(501, "Parquet needs pyarrow on the server (pyarrow in requirements.txt: install it); CSV and JSON work without it.") from exc
    return Response(body, media_type="application/vnd.apache.parquet", headers=head)


def _ds_params(f, t, sid, train, valid, embargo_days, regime, groups, complete_only, pit_strict, normal_only, kind, feature_time, folds, source) -> dict:
    return {"from": f.isoformat(), "to": t.isoformat(), "sid": sid, "train": train, "valid": valid, "embargo_days": embargo_days, "regime": regime,
            "feature_groups": groups, "complete_only": complete_only, "pit_strict": pit_strict, "normal_only": normal_only, "kind": kind,
            "feature_time": feature_time, "folds": folds, "source": source}


async def _make_dataset(request: Request, frm, to, sid, train, valid, embargo_days, regime, feature_groups, complete_only, pit_strict, normal_only,
                        kind, feature_time, folds, source, frozen_id=None, with_params: bool = False):
    if train + valid >= 1:
        raise HTTPException(400, "train + valid must leave a test part (under 1).")
    if kind not in (None, "normal", "manual", "rebuilt", "all"):
        raise HTTPException(400, "kind is normal, manual, rebuilt or all.")
    if feature_time not in ("decision", "fill"):
        raise HTTPException(400, "feature_time is decision or fill.")
    if source not in A.SOURCES:
        raise HTTPException(400, f"source is one of {', '.join(A.SOURCES)}.")
    groups = _groups(feature_groups)
    f, t = _span(frm, to)
    sid = _sid(request, sid)
    st = _store(request)
    frozen = None
    if frozen_id:
        kept = await st.get("ml_dataset_versions", frozen_id)
        if not kept or not kept.get("split_of"):
            raise HTTPException(404, f"no kept dataset {frozen_id} with its split (POST /dataset/freeze keeps one).")
        frozen = kept["split_of"]
    ds = A.dataset(await A.trades_with_market(st, f, t, sid, closed_only=True, limit=100000, source=source), train, valid, embargo_days,
                   complete_only=complete_only, feature_groups=groups, regime=regime, pit_strict=pit_strict, normal_only=normal_only, frozen=frozen,
                   feature_time=feature_time, folds=folds, kind=kind, source=source)
    if with_params:
        return ds, _ds_params(f, t, sid, train, valid, embargo_days, regime, groups, complete_only, pit_strict, normal_only, kind, feature_time, folds, source)
    return ds


@router.get("/dataset")
async def dataset(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None,
                  train: float = Query(0.6, gt=0, lt=1), valid: float = Query(0.2, ge=0, lt=1), embargo_days: int = Query(1, ge=0, le=10),
                  rows: bool = False, regime: Optional[str] = None, feature_groups: Optional[str] = None, complete_only: bool = False,
                  pit_strict: bool = True, normal_only: bool = True, frozen_id: Optional[str] = None, kind: Optional[str] = None,
                  feature_time: str = "decision", folds: int = Query(0, ge=0, le=10), source: str = "paper") -> dict:
    """The research dataset (point in time: features from each trade's decision snapshot only, complete before the
    decision; split by day, oldest first, with an embargo between the parts). Its description, and its rows with
    rows=true. Defaults are for training: pit_strict (only rows whose point in time is verified: the unverified v1 rows
    are left out) and normal_only (no manual exits or rebuilt trades; kind=manual | rebuilt gives those apart, kind=all
    every trade, research only). feature_time: decision (default: no feature known only at the fill) or fill. folds:
    walk-forward folds. source: paper (default) or shadow (hypothetical trades, never pooled with paper). frozen_id: a
    kept dataset's split (its trades keep their parts; newer ones are "new", later ones for a kept day "late").
    INSUFFICIENT DATA until there are enough sessions and trades; no model is trained or used here."""
    ds = await _make_dataset(request, frm, to, sid, train, valid, embargo_days, regime, feature_groups, complete_only, pit_strict, normal_only,
                             kind, feature_time, folds, source, frozen_id)
    ds["readiness"] = RS.readiness(ds)
    if not rows:
        ds = {**ds, "rows": len(ds["rows"])}
    return ds


@router.get("/dataset/matrix")
async def dataset_matrix(request: Request, family: str, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                         sid: Optional[str] = None, label: str = "y_win", train: float = Query(0.6, gt=0, lt=1), valid: float = Query(0.2, ge=0, lt=1),
                         embargo_days: int = Query(1, ge=0, le=10), regime: Optional[str] = None, feature_groups: Optional[str] = None,
                         complete_only: bool = False, rows: bool = False) -> dict:
    """The research dataset prepared for one model family (logistic_regression, random_forest, xgboost, lightgbm,
    catboost): categoricals, missing values and scaling as that family takes them, every parameter fitted on the train
    part only. No model is trained here."""
    if family not in RS.FAMILIES:
        raise HTTPException(400, f"family is one of {', '.join(RS.FAMILIES)}.")
    if train + valid >= 1:
        raise HTTPException(400, "train + valid must leave a test part (under 1).")
    groups = _groups(feature_groups)
    f, t = _span(frm, to)
    ds = A.dataset(await A.trades_with_market(_store(request), f, t, _sid(request, sid), closed_only=True, limit=100000), train, valid, embargo_days,
                   complete_only=complete_only, feature_groups=groups, regime=regime)
    if label not in ds["labels"]:
        raise HTTPException(400, f"label is one of {', '.join(ds['labels'])}.")
    mx = RS.model_matrix(ds, family, label)
    if not rows:
        mx = {**mx, "rows": len(mx["rows"])}
    return {**mx, "splits": ds["splits"], "readiness": RS.readiness(ds)}


@router.get("/ml/readiness")
async def ml_readiness(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None) -> dict:
    """Which research stage the recorded data allows (prediction stays DISABLED), how independent the trades are and the
    validation plan a model would have to pass."""
    f, t = _span(frm, to or None)
    if frm is None:
        f = t - timedelta(days=A.MAX_DAYS - 1)
    ds = A.dataset(await A.trades_with_market(_store(request), f, t, _sid(request, sid), closed_only=True, limit=100000))
    return {**RS.readiness(ds), "from": f.isoformat(), "to": t.isoformat(), "dataset_status": ds["status"], "why": ds["why"],
            "metrics": {"brier": "mean of (p - y)^2", "log_loss": "mean of -[y log p + (1 - y) log(1 - p)]",
                        "calibration": "observed win rate in each predicted-probability bin", "expected_net": "the average net of the trades a threshold keeps",
                        "psi": "population stability index of a feature between train and recent sessions (> 0.25: drifted)"}}


@router.get("/features")
async def features(request: Request) -> dict:
    """Every feature of the research dataset (category, unit, definition, point-in-time rule), the regime classes'
    rules, the feature groups and the model families' preparation."""
    return {"features": A.feature_definitions(), "regime_rules": F.REGIME_RULES, "regime_classes": F.REGIME_CLASSES,
            "groups": sorted(set(A.FEATURE_GROUPS.values())),
            "dataset_version": A.DATASET_VERSION, "features_version": F.VERSION, "families": RS.FAMILIES,
            "retrospective": "the retrospective day classes (retro_day) are kept in the learning records only: never a feature"}


@router.post("/dataset/version")
async def dataset_version(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None,
                          train: float = Query(0.6, gt=0, lt=1), valid: float = Query(0.2, ge=0, lt=1), embargo_days: int = Query(1, ge=0, le=10),
                          regime: Optional[str] = None, feature_groups: Optional[str] = None, complete_only: bool = False,
                          pit_strict: bool = True, normal_only: bool = True, kind: Optional[str] = None, feature_time: str = "decision",
                          folds: int = Query(0, ge=0, le=10), source: str = "paper") -> dict:
    """Keeps this dataset's description in ml_dataset_versions (how to make it again, which trades it holds and in
    which part, and its rows' SHA-256; not its rows: POST /dataset/freeze keeps those). The same dataset gives the same
    id: it is kept once. POST /dataset/verify makes it again and compares."""
    st = _store(request)
    ds, params = await _make_dataset(request, frm, to, sid, train, valid, embargo_days, regime, feature_groups, complete_only, pit_strict,
                                     normal_only, kind, feature_time, folds, source, with_params=True)
    new = await st.add_new("ml_dataset_versions", A.dataset_meta(ds, params))
    return {"id": ds["id"], "new": new, "rows": len(ds["rows"]), "status": ds["status"], "splits": ds["splits"], "content_sha256": ds["content_sha256"]}


@router.post("/dataset/verify")
async def dataset_verify(request: Request, id: str) -> dict:
    """Makes a kept dataset again from the records (its own parameters and its kept split) and compares: the same
    trades, the same parts and the same rows' SHA-256, or what differs (a record changed or added since)."""
    st = _store(request)
    kept = await st.get("ml_dataset_versions", id)
    if not kept:
        raise HTTPException(404, f"no kept dataset {id}.")
    p = kept.get("params") or {}
    f, t = _span(p.get("from"), p.get("to"))
    src = p.get("source") or "paper"
    # a dataset kept before Phase 3 was made with pit_strict / normal_only off: its own parameters are used, never the new defaults
    ds = A.dataset(await A.trades_with_market(st, f, t, p.get("sid"), closed_only=True, limit=100000, source=src), p.get("train", 0.6), p.get("valid", 0.2),
                   p.get("embargo_days", 1), complete_only=p.get("complete_only", False), feature_groups=p.get("feature_groups") or None,
                   regime=p.get("regime"), pit_strict=p.get("pit_strict", False), normal_only=p.get("normal_only", False), frozen=kept.get("split_of"),
                   feature_time=p.get("feature_time") or "decision", folds=p.get("folds") or 0, kind=p.get("kind"), source=src)
    stored = await A.load_frozen(st, id) if kept.get("rows_stored") or kept.get("state") else None
    now_split = {r["trade_id"]: r["split"] for r in ds["rows"]}
    was = kept.get("split_of") or {k: None for k in kept.get("trade_ids") or []}
    gone = sorted(set(was) - set(now_split))
    added = sorted(set(now_split) - set(was))
    moved = sorted(k for k in set(was) & set(now_split) if was[k] is not None and was[k] != now_split[k])
    same_rows = [r for r in ds["rows"] if r["trade_id"] in was]
    sha = A.rows_sha256(same_rows)
    return {"id": id, "kept_sha256": kept.get("content_sha256"), "now_sha256_of_kept_trades": sha,
            "same": bool(kept.get("content_sha256")) and sha == kept.get("content_sha256") and not gone and not moved,
            "missing_trades": gone, "new_trades": added, "moved_split": moved, "late_trades": ds.get("late"),
            "frozen_rows": None if stored is None else {"ok": stored["ok"], "problems": stored["problems"], "rows": len(stored["rows"]), "state": kept.get("state")},
            "note": "new trades never enter the kept parts (they are 'new'); a different SHA-256 with the same trades means a kept record changed "
                    "(for example a trade's post-trade marks were merged after the dataset was kept)"}


@router.get("/datasets")
async def datasets(request: Request) -> dict:
    rows = await _store(request).find("ml_dataset_versions", {}, sort=[("created_at", -1)], limit=200,
                                      fields=("_id", "version", "created_at", "params", "rows", "sessions", "splits", "status"))
    models = await _store(request).find("ml_model_versions", {}, sort=[("created_at", -1)], limit=200)
    return {"datasets": rows, "models": models,
            "note": "no model is trained yet: a model needs enough independent sessions and trades, and stays in research (it never trades)"}


@router.post("/dataset/freeze")
async def dataset_freeze(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None,
                         train: float = Query(0.6, gt=0, lt=1), valid: float = Query(0.2, ge=0, lt=1), embargo_days: int = Query(1, ge=0, le=10),
                         regime: Optional[str] = None, feature_groups: Optional[str] = None, complete_only: bool = False,
                         pit_strict: bool = True, normal_only: bool = True, kind: Optional[str] = None, feature_time: str = "decision",
                         folds: int = Query(0, ge=0, le=10), source: str = "paper", confirm: bool = False) -> dict:
    """Freezes this dataset: its exact rows (dataset_rows, chunks with their own SHA-256), its feature schema, every
    row's part and the rows' SHA-256, written once and never replaced (a trade recorded later never changes it; it
    shows as "late" or "new" against it). confirm=true. Nothing is trained."""
    if not confirm:
        raise HTTPException(400, "A freeze needs confirm=true (it writes the dataset's rows once; they are never replaced).")
    st = _store(request)
    ds, params = await _make_dataset(request, frm, to, sid, train, valid, embargo_days, regime, feature_groups, complete_only, pit_strict,
                                     normal_only, kind, feature_time, folds, source, with_params=True)
    if not ds["rows"]:
        raise HTTPException(409, "No rows to freeze for these settings (" + "; ".join(ds.get("why") or ["no closed trades"]) + ").")
    out = await A.freeze(st, ds, params)
    if not out.get("ok"):  # never reported as frozen when it does not verify (Phase 3.1)
        raise HTTPException(409, f"The dataset was not frozen: {out.get('id')} is {out.get('state')}, its rows did not verify after they were "
                                 "written (" + "; ".join(out.get("problems") or ["unknown"]) + "). Nothing is served from it; freeze it again.")
    return {**out, "status": ds["status"], "splits": ds["splits"], "schema": ds.get("schema"), "for_training": ds.get("for_training"),
            "note": "frozen for research (VERIFIED); no model is trained, promoted or used"}


@router.get("/dataset/frozen")
async def dataset_frozen(request: Request, id: str, rows: bool = False, format: Optional[str] = None) -> Response:
    """A frozen dataset's description and its exact rows with the integrity check (every chunk's SHA-256, the whole
    rows' SHA-256 and the count). format = csv | json | parquet gives the rows as a file (the integrity is checked
    first: a dataset that fails it is not served as a file)."""
    got = await A.load_frozen(_store(request), id)
    if got["meta"] is None:
        raise HTTPException(404, f"no kept dataset {id}.")
    if format:
        if format not in ("csv", "json", "parquet"):
            raise HTTPException(400, "format is csv, json or parquet.")
        if not got["ok"]:
            raise HTTPException(409, "The frozen dataset fails its integrity check: " + "; ".join(got["problems"]))
        head = {"Content-Disposition": f'attachment; filename="tradeintel-frozen-{id.replace(":", "-")}.{format}"'}
        m = got["meta"]
        info = {"dataset_id": id, "version": m.get("version"), "content_sha256": m.get("content_sha256"), "params": m.get("params"),
                "schema": m.get("schema"), "splits": m.get("splits"), "frozen_at": m.get("frozen_at"), "status": m.get("status"),
                "validation": "NOT VALIDATED", "features": m.get("features")}
        if format == "csv":
            return Response(A.to_csv(got["rows"]), media_type="text/csv; charset=utf-8", headers=head)
        if format == "json":
            return Response(json.dumps({"meta": info, "rows": got["rows"]}, default=str), media_type="application/json", headers=head)
        try:
            return Response(A.to_parquet(got["rows"], info), media_type="application/vnd.apache.parquet", headers=head)
        except ImportError as exc:
            raise HTTPException(501, "Parquet needs pyarrow on the server; CSV and JSON work without it.") from exc
    body = {"meta": {k: v for k, v in got["meta"].items() if k not in ("trade_ids", "split_of", "row_ids")}, "ok": got["ok"], "problems": got["problems"],
            "rows": got["rows"] if rows else len(got["rows"])}
    return Response(json.dumps(body, default=str), media_type="application/json")


@router.get("/dataset/pit")
async def dataset_pit(request: Request, trade_id: str, source: str = "paper") -> dict:
    """One trade's point-in-time check: its decision time, when each source was known (the market snapshot, the
    contracts' chain, the strategy's earlier exits) and each feature group's state (verified, after_decision, at_fill
    or none). A group not verified is left empty in the dataset."""
    if source not in A.SOURCES:
        raise HTTPException(400, f"source is one of {', '.join(A.SOURCES)}.")
    st = _store(request)
    doc = await st.get(A.SOURCES[source], trade_id)
    if not doc:
        raise HTTPException(404, f"no {source} trade {trade_id}.")
    d = date.fromisoformat(doc["day"])
    rows = await A.trades_with_market(st, d, d, doc.get("sid"), limit=100000, source=source)
    mine = next((r for r in rows if r.get("trade_id") == trade_id), None)
    if mine is None:
        raise HTTPException(404, f"trade {trade_id} has no row.")
    sh = A.strategy_history(rows, strict=True).get(trade_id) or {}
    groups = A.feature_pit(mine, sh)
    return {"trade_id": trade_id, "sid": mine.get("sid"), "version_id": mine.get("version_id"), "book_id": mine.get("book_id"),
            "decision_at": mine.get("decision_at"), "decision_at_source": mine.get("decision_at_source"), "entry_at": mine.get("entry_at"),
            "fill_at": mine.get("fill_at"), "quote_at": mine.get("quote_at"), "exit_decision_at": mine.get("exit_decision_at"),
            "exit_fill_at": mine.get("exit_fill_at"),
            "snapshot": {"id": mine.get("m_snapshot_id"), "at": mine.get("m_at"), "available_at": mine.get("m_available_at"), "state": A.pit_state(mine)},
            "contract_available_at": mine.get("c_available_at"), "strategy_history": {"state": sh.get("_state"), "available_at": sh.get("_prior_max_avail"),
                                                                                      "earlier_unknown": sh.get("_unknown")},
            "outcome_available_at": mine.get("outcome_available_at"), "groups": groups,
            "note": "the strategy-history check here uses the same day's trades only; the dataset checks every earlier trade"}


@router.get("/evaluations")
async def evaluations(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None,
                      mode: str = "paper", changes: bool = False) -> dict:
    """Every look of each strategy (also those with no trade): how many, each status's count (NO_SIGNAL, STALE_DATA,
    OUTSIDE_ENTRY_WINDOW, SIGNAL_GENERATED, TRADE_EXECUTED, ...), the most frequent reasons, and the minutes each was
    switched on. changes=true adds each status change with its decision snapshot and regime. A strategy exposes its
    state, not each condition's result: none is invented."""
    if mode not in ("paper", "shadow"):
        raise HTTPException(400, "mode is paper or shadow.")
    f, t = _span(frm, to)
    st = _store(request)
    q = A.day_filter(f, t, _sid(request, sid))
    docs = await st.find("strategy_evaluations", q, sort=[("day", 1)], limit=50000)
    evs = [d for d in docs if d.get("kind") == "evaluations" and (d.get("mode") or "paper") == mode]
    av = [d for d in docs if d.get("kind") == "availability"]
    names = _strategies(request)
    out: Dict[str, dict] = {}
    for d in evs:
        g = out.setdefault(d["sid"], {"sid": d["sid"], "name": names.get(d["sid"], d["sid"]), "days": {}})
        day = g["days"].setdefault(d["day"], {"books": {}, "availability": None})
        tot = R.eval_totals([d])
        if changes:
            tot["changes"] = [c for part in (d.get("runs") or {}).values() for c in part.get("changes") or []]
        day["books"][d.get("book_id") or "?"] = tot
    av_by: Dict[tuple, List[dict]] = {}
    for d in av:  # since 3.1 one record a strategy version and book: a day's are added up (by_book splits them)
        av_by.setdefault((d["sid"], d["day"]), []).append(d)
    for (sid_, day_), ds_ in av_by.items():
        g = out.setdefault(sid_, {"sid": sid_, "name": names.get(sid_, sid_), "days": {}})
        g["days"].setdefault(day_, {"books": {}, "availability": None})["availability"] = R.avail_totals(ds_, _session_minutes(day_))
    for g in out.values():
        tot = R.eval_totals([d for d in evs if d["sid"] == g["sid"]])
        g["totals"] = tot
        g["sessions"] = len(g["days"])
        g["no_trade_sessions"] = sum(1 for x in g["days"].values() if not any(b.get("executions") for b in x["books"].values()))
        g["minutes_on"] = sum((x.get("availability") or {}).get("minutes_on", 0) for x in g["days"].values())
        g["minutes_unobserved"] = sum((x.get("availability") or {}).get("minutes_unobserved") or 0 for x in g["days"].values())
    shown = [g for g in out.values() if g["totals"]["looks"] or g["minutes_on"]]  # a strategy off all along: not listed
    return {"from": f.isoformat(), "to": t.isoformat(), "mode": mode, "strategies": sorted(shown, key=lambda g: g["sid"]),
            "off_all_along": sorted(g["sid"] for g in out.values() if g not in shown),
            "statuses": "POSITION_ALREADY_OPEN, STRATEGY_OFF, BOOK_OUTDATED, MISSING_DATA, MAX_TRADES_REACHED, OUTSIDE_ENTRY_WINDOW, STALE_DATA, "
                        "NO_SIGNAL, DAY_FILTERED, DONE_FOR_DAY, SIGNAL_GENERATED, TRADE_EXECUTED, INSUFFICIENT_MARGIN, LOW_LIQUIDITY, "
                        "CONTRACT_UNAVAILABLE, RULE_NOT_MET, ENTRY_REFUSED, SYSTEM_ERROR",
            "note": "looks (one a look), signals (SIGNAL_GENERATED) and executions (TRADE_EXECUTED) are counted apart; outcomes are what came of "
                    "each signal in its look. Counts of looks, not opportunities: one setup seen in many looks is one opportunity. Unobserved "
                    "minutes: the recorder sampled nothing (down or not holding the lease), never counted as no-trade time. Recorded since "
                    "the Phase 3 recorder (earlier days have none)"}


def _session_minutes(day: str) -> int:
    """The session's minutes up to now (a past day: all of them; today: so far)."""
    today = A.today().isoformat()
    if day < today:
        return R.SESSION_MINUTES
    if day > today:
        return 0
    m = S.minute_of(time.time())
    return max(0, min(R.SESSION_MINUTES, m - (9 * 60 + 15)))


async def _research_rows(request: Request, frm, to, source: str, sid: Optional[str] = None) -> tuple:
    if source not in A.SOURCES:
        raise HTTPException(400, f"source is one of {', '.join(A.SOURCES)} (never pooled: a shadow trade is hypothetical).")
    f, t = _span(frm, to)
    rows = await A.trades_with_market(_store(request), f, t, _sid(request, sid), closed_only=True, limit=100000, source=source)
    return f, t, rows


def _by(by: str):
    try:
        return RS.group_key(by)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/matrix")
async def research_matrix(request: Request, dim: str = "volatility", frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                          by: str = "strategy", source: str = "paper", sid: Optional[str] = None) -> dict:
    """Strategies (by strategy | version | book) x one market dimension's classes at entry (trend, trend_strength,
    structure, volatility, vix, opening, breadth, concentration, sector, iv_level, iv_change, pcr, liquidity, sentiment,
    news, session, expiry, dte, weekday): each cell's trades, sessions, win rate with its 95% interval, net, average,
    profit factor, max drawdown, charges, expectancy with a day-block bootstrap interval, risk-adjusted return and
    record completeness. Net after charges. NOT VALIDATED: research only."""
    f, t, rows = await _research_rows(request, frm, to, source, sid)
    try:
        m = RS.matrix(rows, dim, _by(by), _strategies(request))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**m, "from": f.isoformat(), "to": t.isoformat(), "by": by, "source": source, "dimensions": {k: v[0] for k, v in RS.MATRIX_DIMS.items()},
            "hypothetical": source == "shadow"}


@router.get("/report")
async def research_report(request: Request, period: str = "day", frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                          by: str = "strategy", source: str = "paper") -> dict:
    """Results by period (day | week | month | all = the dates given, a custom range) and strategy, net after charges,
    with each strategy's switched-on sessions without a trade and the recorder's downtime (gaps) in the period."""
    if period not in ("day", "week", "month", "all"):
        raise HTTPException(400, "period is day, week, month or all.")
    f, t, rows = await _research_rows(request, frm, to, source)
    st = _store(request)
    rep = RS.period_report(rows, period, _by(by))
    on = await st.find("daily_strategy_metrics", A.day_filter(f, t), fields=("sid", "day", "on", "trades", "evaluations", "availability"), limit=200000)
    gaps = await st.find("data_quality_events", {**A.day_filter(f, t), "kind": {"$in": list(DOWNTIME_KINDS)}}, fields=("day", "kind", "at"), limit=100000)
    pk = (lambda d: "all") if period == "all" else (lambda d: RS.period_key(d, period))
    traded = {(r["day"], r.get("sid")) for r in rows if r.get("day")}
    down_days = {g["day"] for g in gaps if g.get("kind") in RECORDER_DOWN_KINDS}
    missing_days = {g["day"] for g in gaps if g.get("kind") in MISSING_DATA_KINDS}
    have = {r["period"] for r in rep}
    for d in sorted({x["day"] for x in on if x.get("on")}):  # sessions on with no trade at all still show (and are classified below: Phase 3.2)
        if pk(d) not in have:
            have.add(pk(d))
            rep.append({"period": pk(d), "strategies": {}, "total": {"trades": 0, "status": "NO TRADES"}})
    for item in rep:
        no_trade: Dict[str, int] = {}
        downtime: Dict[str, int] = {}
        missing: Dict[str, int] = {}
        unknown: Dict[str, int] = {}
        for x in on:  # a session the strategy was switched on and did not trade: a no-trade session only when it was watched with its data
            if not (x.get("on") and pk(x["day"]) == item["period"] and (x["day"], x["sid"]) not in traded):
                continue
            how = session_class(x, x["day"] in down_days, x["day"] in missing_days)
            box = {"no_trade": no_trade, "downtime": downtime, "missing_data": missing, "unknown": unknown}[how]
            box[x["sid"]] = box.get(x["sid"], 0) + 1
        item["no_trade_sessions"] = no_trade
        item["downtime_sessions"] = downtime
        item["missing_data_sessions"] = missing
        item["unknown_sessions"] = unknown
        item["data_gaps"] = {k: sum(1 for g in gaps if g.get("kind") == k and pk(g["day"]) == item["period"]) for k in sorted({g.get("kind") for g in gaps})}
    rep.sort(key=lambda r: r["period"], reverse=True)
    return {"from": f.isoformat(), "to": t.isoformat(), "period": period, "by": by, "source": source, "periods": rep, "validation": "NOT VALIDATED",
            "hypothetical": source == "shadow", "session_rule": SESSION_RULE,
            "note": "net after charges; a session a strategy was switched on without a trade is a no-trade session only when the recorder watched "
                    "it with its data; otherwise it is downtime, missing data or unknown (never counted as a day the strategy chose not to trade)"}


RECORDER_DOWN_KINDS = ("gap", "db_outage", "wal_unavailable", "records_lost", "write_failed", "close_day_failed")
MISSING_DATA_KINDS = ("missing",)
DOWNTIME_KINDS = RECORDER_DOWN_KINDS + MISSING_DATA_KINDS + ("unresolved_exit",)  # listed in data_gaps
UNOBSERVED_MAX = 15  # minutes of a session the recorder may miss before the session is downtime
MISSING_LOOKS_MAX = 0.10  # share of a session's looks with MISSING_DATA or STALE_DATA before it is missing data
SESSION_RULE = (f"downtime: a recorder gap, database outage or lost records that day, or more than {UNOBSERVED_MAX} unobserved minutes; "
                "unknown: otherwise, no availability recorded for it or not one look of the strategy recorded; "
                f"missing data: otherwise, a 'missing' data-quality row that day or at least {int(MISSING_LOOKS_MAX * 100)}% of its looks with "
                "MISSING_DATA or STALE_DATA; no-trade: watched with its data and no trade")


def session_class(day_doc: dict, recorder_down: bool, missing_row: bool) -> str:
    """A switched-on session without a trade (Phase 3.1): "downtime", "unknown" (Phase 3.2: nothing shows it was
    watched: no availability recorded, or zero looks), "missing_data" or "no_trade" (SESSION_RULE)."""
    av = day_doc.get("availability") or {}
    if recorder_down or (av.get("minutes_unobserved") or 0) > UNOBSERVED_MAX:
        return "downtime"
    ev = day_doc.get("evaluations") or {}
    looks = int(ev.get("looks") or 0)
    if not av or av.get("minutes_unobserved") is None or looks == 0:
        return "unknown"
    bad = sum(int((ev.get("counts") or {}).get(k) or 0) for k in ("MISSING_DATA", "STALE_DATA"))
    if missing_row or (looks and bad / looks >= MISSING_LOOKS_MAX):
        return "missing_data"
    return "no_trade"


@router.get("/rolling")
async def research_rolling(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, window: int = Query(20, ge=5, le=200),
                           by: str = "strategy", source: str = "paper", sid: Optional[str] = None) -> dict:
    """Each strategy's closed trades in exit order with its cumulative net, drawdown, and the rolling expectancy,
    profit factor and drawdown of its last `window` trades (net after charges). NOT VALIDATED."""
    f, t, rows = await _research_rows(request, frm, to, source, sid)
    return {"from": f.isoformat(), "to": t.isoformat(), "window": window, "by": by, "source": source, "series": RS.rolling(rows, window, _by(by)),
            "validation": "NOT VALIDATED", "hypothetical": source == "shadow"}


@router.get("/model/suitability")
async def model_suitability(request: Request) -> dict:
    """The strategy suitability model's answer for each strategy now. No model is trained: every prediction is null,
    model_status INSUFFICIENT_DATA (or NO_MODEL_TRAINED), execution_allowed false. Nothing here reaches a strategy, a
    paper book or the trading engine."""
    st = _store(request)
    snap = await st.find("market_snapshots", {"kind": {"$in": ["periodic", "close"]}}, sort=[("at", -1)], limit=1)
    m = snap[0] if snap else None
    regime = {k: (v or [None, None])[1] for k, v in ((m or {}).get("regime2") or {}).items()} if m else None
    t = A.today()
    ds = A.dataset(await A.trades_with_market(st, t - timedelta(days=A.MAX_DAYS - 1), t, None, closed_only=True, limit=100000))
    vers = {}
    tr = getattr(request.app.state, "opt_trial", None)
    if tr is not None:
        vers = {sid: R.version_id(s) for sid, s in tr.strats.items()}
    return {"outputs": [RS.suitability_output(sid, vers.get(sid), regime, ds["status"]) for sid in _strategies(request)],
            "market_snapshot_id": (m or {}).get("_id"), "market_at": (m or {}).get("at"), "dataset_status": ds["status"], "why": ds.get("why"),
            "model_auto_promote": False, "predictions": "DISABLED",
            "note": "an interface only: no model is trained, promoted or applied; a future model would stay in research until the owner approves"}


@router.get("/suitability")
async def suitability(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                      at: Optional[float] = None) -> dict:
    """Each strategy's past paper trades in market conditions like now's (the latest snapshot, or the last one at or
    before `at`): counts and results by condition. INSUFFICIENT DATA under NEED_TRADES trades; never a validated
    prediction and never used by any strategy or the trading engine."""
    st = _store(request)
    f, t = _span(frm, to or None)
    if frm is None:
        f = t.replace(year=t.year - 1)
    rows = await A.trades_with_market(st, f, t, None, closed_only=True, limit=100000)
    q = {"kind": {"$in": ["periodic", "close"]}}
    if at is not None:
        q["at"] = {"$lte": at + 0.5}
    snap = await st.find("market_snapshots", q, sort=[("at", -1)], limit=1)
    m = snap[0] if snap else None
    dte = ((m or {}).get("options") or {}).get("calendar_days_to_expiry")
    return {**A.suitability(rows, m, _strategies(request), dte), "from": f.isoformat(), "to": t.isoformat(), "checked_at": time.time()}


@router.get("/predictions")
async def predictions(request: Request) -> dict:
    """Model predictions (strategy_predictions): none until a model is trained and validated on enough independent data."""
    rows = await _store(request).find("strategy_predictions", {}, sort=[("day", -1)], limit=500)
    return {"predictions": rows, "status": "INSUFFICIENT DATA" if not rows else "research only",
            "note": "no prediction is used by a strategy or the trading engine; predictions are research only"}


# --- the preliminary ranking (P2 of the owner's review of 24 Dec 2026) ---------------------------------------------------


@router.get("/ranking")
async def ranking(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, period: str = "all",
                  weights: Optional[str] = None, by: str = "version") -> dict:
    """The strategies compared on their paper trades: net expectancy (with a day-block bootstrap interval), return on
    capital, profit factor, drawdown, regime consistency, risk-adjusted return, win rate and execution, each a
    percentile among the strategies that pass the gates (enough trades, complete market records), then weighted
    (weights=net_expectancy:25,return_on_capital:15,...). period = day | week | month | all (the dates given). PRELIMINARY:
    never a validated choice, never used by a strategy or the trading engine; one day's result never picks the best.
    by = version (default: each strategy's rules version on its own) | book (version and paper book) | strategy (all
    versions pooled). Gates, not scores: trades, sessions, the market records' completeness and point in time."""
    if period not in ("day", "week", "month", "all"):
        raise HTTPException(400, "period is day, week, month or all.")
    try:
        w = RS.parse_weights(weights)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    from ..trading import opt_trial as O

    f, t = _span(frm, to)
    st = _store(request)
    names = _strategies(request)
    key = _by(by)
    trades = await A.trades_with_market(st, f, t, None, limit=100000)
    sigs = await st.find("strategy_signals", A.day_filter(f, t), sort=[("at", 1)], limit=200000)
    rej = await st.find("rejected_signals", A.day_filter(f, t), sort=[("at", 1)], limit=200000)
    # the sessions each strategy / version / version and book was switched on (a day on without a trade is a 0 return).
    # Phase 3.1: a version's (or a book's) own sessions, never the strategy's other versions' or books' days
    on_sets: Dict[str, set] = {}

    def _on(sid_: str, ver: Optional[str], book: Optional[str], day_: str) -> None:
        on_sets.setdefault(sid_, set()).add(day_)
        if ver:
            on_sets.setdefault(f"{sid_}|{ver}", set()).add(day_)
            if book:
                on_sets.setdefault(f"{sid_}|{ver}|{book}", set()).add(day_)

    for x in await st.find("strategy_evaluations", {**A.day_filter(f, t), "kind": "availability"}, limit=200000):
        if x.get("version_id") and R.avail_totals([x])["minutes_on"] > 0:  # since 3.1: one record a version and book
            _on(x["sid"], x["version_id"], x.get("book_id") or "?", x["day"])
    day_docs = await st.find("daily_strategy_metrics", A.day_filter(f, t), fields=("sid", "day", "on", "version_id", "evaluations", "availability"),
                             limit=200000)
    for x in day_docs:
        if x.get("on"):  # before 3.1 (and the strategy's own days): the version at the close, the book not known
            _on(x["sid"], x.get("version_id"), None, x["day"])
    # Phase 3.2: a switched-on day without a trade is a 0 only when it was a no-trade session (watched with its data):
    # a downtime, missing-data or unknown session (or one not closed yet) is left out of the daily returns
    gaps = await st.find("data_quality_events", {**A.day_filter(f, t), "kind": {"$in": list(DOWNTIME_KINDS)}}, fields=("day", "kind"), limit=100000)
    down_days = {g["day"] for g in gaps if g.get("kind") in RECORDER_DOWN_KINDS}
    missing_days = {g["day"] for g in gaps if g.get("kind") in MISSING_DATA_KINDS}
    watched = {(x["sid"], x["day"]) for x in day_docs if x.get("on") and session_class(x, x["day"] in down_days, x["day"] in missing_days) == "no_trade"}
    days_on = {k: sorted(d for d in v if (k.split("|")[0], d) in watched) for k, v in on_sets.items()}
    keys = sorted({RS.period_key(r["day"], period) for r in trades + sigs if r.get("day")}) if period != "all" else ["all"]
    out = []
    for k in keys[-60:]:
        def inside(r: dict) -> bool:
            return period == "all" or (r.get("day") and RS.period_key(r["day"], period) == k)
        tr, sg, rj = {}, {}, {}
        for src, dst in ((trades, tr), (sigs, sg), (rej, rj)):
            for r in src:
                if inside(r):
                    dst.setdefault(key(r), []).append(r)
        groups = set(tr) | ({sid for sid in names} if by == "strategy" else set())
        gnames = {g: names.get(g.split("|")[0], g) + ("" if by == "strategy" else " · " + " · ".join(x[:10] for x in g.split("|")[1:])) for g in groups}
        metrics = {g: RS.strategy_metrics(tr.get(g, []), sg.get(g, []), rj.get(g, []), O.CAPITAL,
                                          [d for d in days_on.get(g, []) if period == "all" or RS.period_key(d, period) == k] or None)
                   for g in groups}
        out.append({"period": k, **RS.rank(metrics, gnames, w)})
    closed = [r for r in trades if not r.get("open") and r.get("net") is not None]
    return {"status": "PRELIMINARY", "from": f.isoformat(), "to": t.isoformat(), "period": period, "by": by, "periods": out[::-1], "weights": w,
            "default_weights": RS.DEFAULT_WEIGHTS, "metrics": RS.METRIC_DEFS, "capital_each": O.CAPITAL,
            "overlap": RS.overlap(RS.trades_by(closed)), "sample": {"trades": len(closed), "days": len({r["day"] for r in closed})},
            "warning": "Abhi kisi bhi strategy ki profitability validated nahi hai: this ranking is research only and never selects a strategy."}


# --- SHADOW mode's records ------------------------------------------------------------------------------------------------


@router.get("/shadow")
async def shadow(request: Request, frm: Optional[str] = Query(None, alias="from"), to: Optional[str] = None, sid: Optional[str] = None) -> dict:
    """The shadow mode's signals and hypothetical trades (shadow_signals / shadow_trades): what a strategy's own rules
    would have done, with no paper trade. HYPOTHETICAL: never in a paper book's or any portfolio's P&L."""
    f, t = _span(frm, to)
    st = _store(request)
    q = A.day_filter(f, t, _sid(request, sid))
    trades = await st.find("shadow_trades", q, sort=[("entry_at", 1)], limit=20000)
    sigs = await st.find("shadow_signals", q, sort=[("at", 1)], limit=50000)
    closed = [x for x in trades if not x.get("open") and x.get("net") is not None]
    by: dict = {}
    for x in closed:
        g = by.setdefault(x["sid"], {"sid": x["sid"], "name": x.get("strategy_name"), "trades": 0, "wins": 0, "net": 0.0})
        g["trades"] += 1
        g["wins"] += 1 if x["net"] > 0 else 0
        g["net"] = round(g["net"] + x["net"], 2)
    return {"from": f.isoformat(), "to": t.isoformat(), "hypothetical": True, "trades": trades, "signals": sigs,
            "by_strategy": sorted(by.values(), key=lambda g: g["sid"]), "count": len(trades),
            "note": "HYPOTHETICAL outcomes of SHADOW mode (the strategy's own rules, the paper trial's simulated fills and charges, no paper "
                    "trade): kept apart from the paper books, the analytics and the research dataset of paper trades."}


# --- the archive -------------------------------------------------------------------------------------------------------------


def _archiver(request: Request):
    from ..tradeintel.archive import Archiver

    r = getattr(request.app.state, "trade_intel", None)
    if r is not None and getattr(r, "archiver", None) is not None:
        return r.archiver
    a = getattr(request.app.state, "trade_intel_archiver", None)
    if a is None:
        try:
            a = Archiver(_store(request))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        request.app.state.trade_intel_archiver = a
    return a


@router.get("/archive")
async def archive(request: Request) -> dict:
    """The archive's setting (TI_ARCHIVE, off by default), the retention (none by default: nothing is ever deleted) and
    the day files written, each with its rows, size, compression and check."""
    a = _archiver(request)
    rows = await _store(request).find("archive_manifests", {}, sort=[("created_at", -1)], limit=500)
    return {**a.out(), "files": [x for x in rows if x.get("kind") not in ("version", "lease")], "versions": [x for x in rows if x.get("kind") == "version"],
            "summary": _archive_status(rows),
            "note": "Each file is read back and checked (rows and SHA-256) when written. Records leave the database only with the owner's "
                    "TI_RETENTION_DAYS set, only the retention collections (never trades, signals, events, versions or analyses), and only after "
                    "the file is read and checked again and matches the database's records."}


class ArchiveRunIn(BaseModel):
    confirm: bool = False


@router.post("/archive/run")
async def archive_run(body: ArchiveRunIn, request: Request) -> dict:
    """Archives now the days not archived yet (confirm: true). The retention runs only if the owner set one."""
    if not body.confirm:
        raise HTTPException(400, "An archive run needs confirm: true.")
    a = _archiver(request)
    if a.target is None:
        raise HTTPException(409, "TI_ARCHIVE is off: set it (dir:/path, s3://bucket/prefix or atlas) to archive.")
    done = await a.run(time.time())
    return {"files": done, "verified": sum(1 for m in done if m.get("verified")), **a.out()}


class ArchiveRestoreIn(BaseModel):
    collection: str
    day: str
    apply: bool = False
    confirm: bool = False


@router.post("/archive/restore")
async def archive_restore(body: ArchiveRestoreIn, request: Request) -> dict:
    """A day's archived records back into the database from its verified file: apply=false (default) says what it
    would do; apply=true with confirm=true adds only the records missing from the database (never over one there) and
    checks the day against its manifest."""
    if body.apply and not body.confirm:
        raise HTTPException(400, "A restore needs confirm: true with apply: true.")
    a = _archiver(request)
    if a.target is None:
        raise HTTPException(409, "TI_ARCHIVE is off: no archive to restore from.")
    try:
        return await a.restore(body.collection, body.day, time.time(), apply=body.apply)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/archive/read")
async def archive_read(request: Request, collection: str, day: str, limit: int = Query(100, ge=1, le=5000)) -> dict:
    """A day's archived records of a collection, read from its file and checked against its manifest."""
    a = _archiver(request)
    if a.target is None:
        raise HTTPException(409, "TI_ARCHIVE is off: no archive to read.")
    try:
        docs, man = await a.read(collection, day)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"manifest": man, "rows": docs[:limit], "count": len(docs), "check": "rows and SHA-256 match the manifest"}
