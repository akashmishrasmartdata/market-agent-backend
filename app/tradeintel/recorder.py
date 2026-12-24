"""
The recorder: the market every minute of the session (whether or not a strategy is on) and the trial's records, in
the background. Nothing here trades, and a failure here never blocks the trial: the trial only calls the note_*
methods, which put a record in a bounded queue in memory and return at once; this loop writes them.

Market recording (one server instance: the lease tradeintel:lease):
- every SNAP_S (60 s): one Upstox quotes read (NIFTY futures, spot, India VIX, the sector indices, the NIFTY 50) ->
  market_snapshots (the core and its references), market_breadth_snapshots, constituent_snapshots, sector_snapshots,
  market_regime_history; the nearest expiry's chain (Upstox's chain, shared with the trial's own reads) ->
  option_chain_history "near" (ATM +-NEAR_STRIKES) every minute, "full" every FULL_CHAIN_S, the next expiry every
  NEXT_CHAIN_S;
- every INDICATORS_S (300 s): the futures' indicators on 1m-1h and NIFTY's daily bars -> indicator_snapshots; the 13
  intelligence engines -> intelligence_snapshots;
- every GLOBAL_S (900 s): global markets (Yahoo) -> global_market_history; every NEWS_S: the news sentiment and new
  headlines -> news_sentiment_history;
- once before the open (pre_open) and once after the close (close);
- after the close: daily_strategy_metrics, each signal's subsequent movement, post-trade analyses, the day's data quality.

The trial's records (any instance running the trial): strategy_versions, strategy_signals, rejected_signals,
strategy_trade_history, trade_legs, trade_events, option_quote_history (the traded options' premium and order book
every MARK_S while a trade is open, its depth every DEPTH_S), trade_learning_records. A trade references its market
by id: signal_snapshot_id / decision_snapshot_id (the last snapshot at or before the entry: what was known) and
entry_snapshot_id (taken right after it, for the record); the same at the exit.

Storage guard: the database's size is read every hour; past GUARD_PCT of QUOTA_MB the raw series are written less
often, past STOP_PCT they stop (trades, signals and days are always written). Each change is a data_quality_events row.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import tempfile
import time
import uuid
from collections import deque
from datetime import date, datetime, timedelta
from typing import Any, Deque, Dict, List, Optional, Tuple

from . import durable as D, features as F, records as R, snapshot as S
from .store import RAW

logger = logging.getLogger("tradeintel.recorder")
LEASE_KEY = "tradeintel:lease"
LEASE_S = 90.0
QUEUE_MAX = D.QUEUE_MAX
GAP_S = 150.0  # no periodic snapshot for longer than this (at the normal cadence): a gap row
SENTIMENT_TIMEOUT_S = 8.0
EVENT_REUSE_S = 10.0  # an event snapshot serves every event within this many seconds


def _env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


class Settings:
    def __init__(self) -> None:
        self.on = os.environ.get("TRADE_INTEL", "on").lower() not in ("0", "off", "false", "no")
        self.snap_s = _env("TI_SNAP_S", 60)
        self.constituents_s = _env("TI_CONSTITUENTS_S", 300)  # every member's row (the core snapshot has the breadth every minute)
        self.detail_s = _env("TI_DETAIL_S", 300)  # the full breadth (top / bottom lists, sectors) and sector documents
        self.near_chain_s = _env("TI_NEAR_CHAIN_S", 60)
        self.full_chain_s = _env("TI_FULL_CHAIN_S", 300)
        self.next_chain_s = _env("TI_NEXT_CHAIN_S", 900)
        self.indicators_s = _env("TI_INDICATORS_S", 300)
        self.global_s = _env("TI_GLOBAL_S", 900)
        self.news_s = _env("TI_NEWS_S", 300)
        self.mark_s = _env("TI_MARK_S", 5)
        self.depth_s = _env("TI_DEPTH_S", 60)
        self.quota_mb = _env("TI_QUOTA_MB", 480)  # MongoDB Atlas's free cluster holds 512 MB
        self.guard_pct = _env("TI_GUARD_PCT", 0.8)
        self.stop_pct = _env("TI_STOP_PCT", 0.95)
        self.member_daily_per_snap = int(_env("TI_MEMBER_DAILY_PER_SNAP", 10))
        self.critical_pct = _env("TI_CRITICAL_PCT", 0.98)  # past it only the trial's records are written (no market snapshot)
        self.alert_pcts = tuple(float(x) for x in os.environ.get("TI_ALERT_PCTS", "0.7,0.8,0.9,0.95").split(",") if x.strip())
        spool = os.environ.get("TI_SPOOL_DIR", os.path.join(tempfile.gettempdir(), "tradeintel-spool"))  # the queue's local copy (durable.py)
        self.spool_dir = None if spool.strip().lower() in ("", "off", "none") else spool

    def out(self) -> dict:
        return dict(self.__dict__)


def _sid8(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


class Recorder:
    def __init__(self, feed, store, cache, trial=None, sentiment=None, yahoo=None, settings: Optional[Settings] = None) -> None:
        self.feed, self.store, self.cache, self.trial = feed, store, cache, trial
        self.sentiment, self.yahoo = sentiment, yahoo
        self.cfg = settings or Settings()
        self.owner = f"ti-{uuid.uuid4().hex[:8]}"
        self._q: Deque[tuple] = deque()
        self._task: Optional[asyncio.Task] = None
        self.started_at: Optional[float] = None  # this run's first look (its run row)
        self.status: Dict[str, Any] = {"running": False, "loops": 0, "last_at": None, "last_error": None, "errors": 0, "lease": None,
                                       "snapshots": 0, "written": 0, "dropped": 0, "queue": 0, "raw": "on", "storage": None, "note": None,
                                       "pushed": 0, "outage_since": None, "storage_full": False, "spooled": 0, "from_spool": 0, "lost_known": 0,
                                       "rebuilt": 0, "gaps_today": 0, "last_snapshot_at": None}
        self.spool = D.Spool(self.cfg.spool_dir, self.owner)
        self._n_marks = 0  # premium marks waiting in the queue
        self._room: Dict[str, dict] = {}  # collection -> records not kept for room (written as a gap row once the database is back)
        self._outage_since: Optional[float] = None
        self._outage_full = False
        self._spooled_at = 0.0
        self._spooled = False
        self._run_at = 0.0
        self._runs_at = 0.0
        self._reconcile_at = 0.0
        self._last_periodic: Optional[float] = None
        self._span: Optional[Tuple[int, int]] = None
        self._alerted: set = set()
        self._hist: List[dict] = []  # the day's minutes (features.history_entry) for the changes over 5 / 15 minutes
        self._hist_loaded: Optional[str] = None
        self.archiver = None  # archive.Archiver, made at the first run after a close
        self._archived_day: Optional[str] = None
        self._chain_ring: List[dict] = []  # the last near-the-money chains (contract features at an entry)
        self._vix_daily: Optional[List[list]] = None
        self._due: Dict[str, float] = {}
        self._latest: Dict[str, Tuple[float, str]] = {}  # kind -> (at, id) of the last written doc of each part
        self._snaps: List[Tuple[float, str]] = []  # the day's periodic snapshots (at, id), oldest first (for the decision snapshot)
        self._day: Optional[str] = None
        self._fut: Optional[dict] = None
        self._fut_open_oi: Optional[float] = None
        self._member_daily: Dict[str, List[list]] = {}
        self._spot_daily: List[list] = []
        self._fut_daily: List[list] = []
        self._samples: Dict[str, List[float]] = {}
        self._sample_min: Optional[int] = None
        self._ranks: Optional[Dict[str, int]] = None
        self._seen_news: set = set()
        self._events_wanted: List[dict] = []
        self._event_snap: Optional[Tuple[float, str]] = None
        self._marks: Dict[str, dict] = {}
        self._signals: Dict[str, dict] = {}  # open signal key -> its doc (a retried signal is the same signal)
        self._sig_n: Dict[str, int] = {}
        self._versions_day: Optional[str] = None
        self._pre_day: Optional[str] = None
        self._closed_day: Optional[str] = None
        self._catchup_day: Optional[str] = None
        self._flush_fails = 0  # the database unreachable: consecutive failed writes (the next flush waits 2 ** n s, at most 60)
        self._flush_wait_until = 0.0
        self._storage_at = 0.0
        self._raw_level = 0  # 0 normal, 1 raw slowed, 2 raw stopped and snapshots every 5 minutes, 3 the trial's records only (the storage guard)
        self._chain: Optional[dict] = None
        self._chain_at: Optional[float] = None
        self._next_chain: Optional[dict] = None
        self._ind: Dict[str, dict] = {}
        self._news: Optional[dict] = None
        self._news_raw: Optional[dict] = None
        self._glob: Optional[dict] = None
        self._lease_until = 0.0
        self._bad_sectors: Dict[str, str] = {}  # sector -> the day Upstox refused its key (not asked again that day)

    # --- what the trial calls (synchronous, never raises) ---------------------------------------------------------------

    def _push(self, op: str, coll: str, doc: Any) -> None:
        """Into the queue, in order. Past QUEUE_MAX only the critical records (durable.CRITICAL) are kept, up to
        CRITICAL_MAX; the premium marks only up to MARKS_MAX. A record not kept is counted, and written as a gap row."""
        self.status["pushed"] += 1
        n = len(self._q)
        marks = coll == "option_quote_history"
        if n >= D.CRITICAL_MAX or (marks and self._n_marks >= D.MARKS_MAX) or (n >= D.QUEUE_MAX and coll not in D.CRITICAL):
            self.status["dropped"] += 1
            at = doc.get("at") if isinstance(doc, dict) else None
            g = self._room.setdefault(coll, {"n": 0, "from": at or time.time(), "to": None, "critical": coll in D.CRITICAL})
            g["n"] += 1
            g["to"] = at or time.time()
            if coll in D.CRITICAL:
                logger.error("trade intelligence: the queue is full (%d): a %s record was not kept", n, coll)
            return
        if marks:
            self._n_marks += 1
        self._q.append((op, coll, doc, 0))

    def _left(self, coll: str) -> None:
        if coll == "option_quote_history":
            self._n_marks = max(0, self._n_marks - 1)

    def decision_snapshot(self, now: float) -> Optional[str]:
        """The last periodic snapshot taken at or before `now` (what was known at the decision), or None."""
        for at, sid in reversed(self._snaps):
            if at <= now + 0.5:
                return sid
        return None

    def _want_event_snapshot(self, now: float, coll: str, _id: str, field: str, doc: Optional[dict] = None) -> None:
        """doc: the record kept in memory (a signal, written again at its retries): it gets the reference too."""
        self._events_wanted.append({"at": now, "coll": coll, "id": _id, "field": field, "doc": doc})

    def note_versions(self, strats: Dict[str, Any], engine_version: str, now: float) -> None:
        d = S.day_of(now)
        if self._versions_day == d:
            return
        self._versions_day = d
        for s in strats.values():
            try:
                self._push("add_new", "strategy_versions", R.version_doc(s, engine_version, now))
            except Exception as exc:  # noqa: BLE001
                self._note_error("strategy version", exc)

    def note_signal(self, sid: str, s, sig: dict, now: float, st_before: dict, fut_ltp: Optional[float]) -> Optional[str]:
        try:
            d = S.day_of(now)
            key = f"{sid}:{d}:{st_before.get('trades', 0)}:{_sid8(str(sig.get('why')) + str(sig.get('plan')))}"
            doc = self._signals.get(key)
            if doc is None:
                n = self._sig_n.get(f"{sid}:{d}", 0) + 1
                self._sig_n[f"{sid}:{d}"] = n
                doc = R.signal_doc(f"sig:{sid}:{d}:{n}:{_sid8(key)}", s, sid, sig, now, self.decision_snapshot(now), st_before, fut_ltp)
                self._signals[key] = doc
                self._want_event_snapshot(now, "strategy_signals", doc["_id"], "event_snapshot_id", doc)
            doc["attempts"] += 1
            doc["last_at"] = now
            if doc["attempts"] == 1:  # its retries are written by note_signal_result (and the day's close)
                self._push("put", "strategy_signals", dict(doc))
            return key
        except Exception as exc:  # noqa: BLE001
            self._note_error("signal", exc)
            return None

    def note_signal_result(self, key: Optional[str], trade_id: Optional[str], why: Optional[str], final: bool, now: float) -> None:
        doc = self._signals.get(key or "")
        if doc is None:
            return
        try:
            if trade_id:
                if doc.get("outcome") == "retrying":  # its earlier rejections stay, marked as traded in the end
                    self._push("merge", "rejected_signals", (doc["_id"], {"later": "traded", "trade_id": trade_id, "traded_at": now}))
                doc.update({"outcome": "traded", "trade_id": trade_id, "rejection": None})
                self._signals.pop(key, None)
                self._push("merge", "strategy_trade_history", (trade_id, {"signal_id": doc["_id"], "signal_at": doc["at"], "signal_snapshot_id": doc["snapshot_id"]}))
            else:
                outcome = "rejected" if final else "retrying"
                changed = outcome != doc.get("outcome") or R.flags_of(why) != R.flags_of(doc.get("rejection"))
                doc.update({"outcome": outcome, "rejection": why, "rejected_at": now})
                if final:
                    self._signals.pop(key, None)
                if not (final or changed or _due(doc["attempts"])):
                    return  # the same rejection again: written at the 1st, 2nd, 4th, 8th ... and every 60th try, and at the close
                self._push("put", "rejected_signals", R.rejected_doc(doc, why or "not entered", final, now))
            self._push("put", "strategy_signals", dict(doc))
        except Exception as exc:  # noqa: BLE001
            self._note_error("signal result", exc)

    def note_trade_open(self, sid: str, s, pos: dict, now: float, book_id: Optional[str], engine_version: str) -> None:
        try:
            refs = {"decision_snapshot_id": self.decision_snapshot(now)}
            doc = R.trade_doc(s, sid, pos, True, book_id, engine_version, refs)
            try:
                doc["entry_contract"] = F.contract_features(self._chain_ring, pos.get("legs") or [], now)
            except Exception as exc:  # noqa: BLE001
                self._note_error("contract features", exc)
            self._push("trade", "strategy_trade_history", doc)
            self._push("put_many", "trade_legs", R.leg_docs(pos["id"], sid, pos))
            self._push("put", "trade_events", self._event_doc(sid, pos["id"], pos.get("day"), "entry", now, pos.get("why") or "",
                                                              {"legs": [(l.get("side"), l.get("symbol"), l.get("qty"), l.get("entry")) for l in pos.get("legs") or []]}))
            self._marks[pos["id"]] = {"sid": sid, "day": pos.get("day"), "mfe": None, "mae": None, "mfe_at": None, "mae_at": None, "n": 0, "last": 0.0,
                                      "depth_at": 0.0, "buf": None, "stops": [l.get("stop") for l in pos.get("legs") or []], "stop_rs": pos.get("stop_rs")}
            self._want_event_snapshot(now, "strategy_trade_history", pos["id"], "entry_snapshot_id")
        except Exception as exc:  # noqa: BLE001
            self._note_error("trade open", exc)

    def note_mark(self, sid: str, pos: dict, pnl: Optional[float], quotes: Dict[str, Any], fut_ltp: Optional[float], now: float) -> None:
        """One look at an open trade: its P&L (for MFE / MAE), its legs' premium and book, and any stop change."""
        try:
            m = self._marks.setdefault(pos["id"], {"sid": sid, "day": pos.get("day"), "mfe": None, "mae": None, "mfe_at": None, "mae_at": None, "n": 0,
                                                   "last": 0.0, "depth_at": 0.0, "buf": None, "stops": [l.get("stop") for l in pos.get("legs") or []],
                                                   "stop_rs": pos.get("stop_rs"), "resumed": True})
            if pnl is not None:
                if m["mfe"] is None or pnl > m["mfe"]:
                    m["mfe"], m["mfe_at"] = round(pnl, 2), now
                if m["mae"] is None or pnl < m["mae"]:
                    m["mae"], m["mae_at"] = round(pnl, 2), now
            stops = [l.get("stop") for l in pos.get("legs") or []]
            if stops != m["stops"] or pos.get("stop_rs") != m["stop_rs"]:
                self._push("put", "trade_events", self._event_doc(sid, pos["id"], pos.get("day"), "stop_change", now,
                                                                  f"stops {m['stops']} -> {stops}; trade stop {m['stop_rs']} -> {pos.get('stop_rs')}",
                                                                  {"legs_before": m["stops"], "legs_after": stops, "rs_before": m["stop_rs"], "rs_after": pos.get("stop_rs")}))
                m["stops"], m["stop_rs"] = stops, pos.get("stop_rs")
            if self._raw_level >= 2 or now - m["last"] < self._mark_every():
                return
            m["last"] = now
            m["n"] += 1
            minute = int(now // 60)
            buf = m["buf"]
            if buf is not None and buf["minute"] != minute:
                self._flush_marks(pos["id"], m)
                buf = None
            if buf is None:
                legs = pos.get("legs") or []
                buf = m["buf"] = {"minute": minute, "keys": [l.get("key") for l in legs], "symbols": [l.get("symbol") for l in legs], "t": [], "pnl": [],
                                  "fut": [], "legs": [{"ltp": [], "bid": [], "ask": [], "bid_qty": [], "ask_qty": []} for _ in legs], "depth": []}
            buf["t"].append(round(now - minute * 60, 1))
            buf["pnl"].append(None if pnl is None else round(pnl, 2))
            buf["fut"].append(fut_ltp)
            for i, k in enumerate(buf["keys"]):
                q = quotes.get(k)
                lg = buf["legs"][i]
                lg["ltp"].append(getattr(q, "ltp", None))
                lg["bid"].append(getattr(q, "bid", None))
                lg["ask"].append(getattr(q, "ask", None))
                lg["bid_qty"].append(q.bids[0][1] if q is not None and q.bids else None)
                lg["ask_qty"].append(q.asks[0][1] if q is not None and q.asks else None)
            if now - m["depth_at"] >= self.cfg.depth_s:
                m["depth_at"] = now
                buf["depth"].append({"t": round(now - minute * 60, 1), "legs": [{"bids": list(getattr(quotes.get(k), "bids", []) or []),
                                                                                  "asks": list(getattr(quotes.get(k), "asks", []) or [])} for k in buf["keys"]]})
        except Exception as exc:  # noqa: BLE001
            self._note_error("mark", exc)

    def _flush_marks(self, trade_id: str, m: dict) -> None:
        buf = m.get("buf")
        if not buf or not buf["t"]:
            return
        at = buf["minute"] * 60
        self._push("put", "option_quote_history", {"_id": f"{trade_id}:{buf['minute']}" + (f":{self.owner}" if m.get("resumed") else ""), "trade_id": trade_id, "sid": m["sid"], "day": m["day"], "at": at,
                                                   "time": S.ist(at).strftime("%H:%M"), "symbols": buf["symbols"], "keys": buf["keys"], "t_offset_s": buf["t"],
                                                   "pnl": buf["pnl"], "fut": buf["fut"], "legs": buf["legs"], "depth": buf["depth"],
                                                   "source": "the trial's own quotes (Upstox full market quotes), every look"})
        self._push("extremes", "strategy_trade_history", (trade_id, {"mfe": m["mfe"], "mfe_at": m["mfe_at"], "mae": m["mae"], "mae_at": m["mae_at"]},
                                                          len(buf["t"])))
        m["buf"] = None

    def note_trade_close(self, sid: str, s, trade: dict, quotes: Dict[str, Any], now: float, book_id: Optional[str], engine_version: str) -> None:
        try:
            m = self._marks.pop(trade["id"], None) or {}
            if m:
                self._flush_marks(trade["id"], m)
            mids = {}
            for l in trade.get("legs") or []:
                q = quotes.get(l.get("key") or "")
                if q is not None and getattr(q, "bid", None) and getattr(q, "ask", None):
                    mids[l["key"]] = round((q.bid + q.ask) / 2, 2)
            refs = {"exit_decision_snapshot_id": self.decision_snapshot(now)}
            doc = R.trade_doc(s, sid, trade, False, book_id, engine_version, refs, marks=m, exit_mids=mids)
            self._push("trade", "strategy_trade_history", doc)
            self._push("legs_close", "trade_legs", R.leg_docs(trade["id"], sid, trade, mids))
            for i, l in enumerate(trade.get("legs") or []):
                self._push("put", "trade_events", self._event_doc(sid, trade["id"], trade.get("day"), "leg_exit", l.get("exit_at") or now,
                                                                  f"{l.get('symbol')} @ {l.get('exit')}: {l.get('exit_reason')}", {"leg": i}, n=i))
            self._push("put", "trade_events", self._event_doc(sid, trade["id"], trade.get("day"), "exit", now, trade.get("exit_reason") or "",
                                                              {"net": trade.get("net"), "manual": bool(trade.get("manual"))}))
            self._want_event_snapshot(now, "strategy_trade_history", trade["id"], "exit_snapshot_id")
            self._push("learn", "trade_learning_records", {"trade_id": trade["id"], "after": now + 5})
        except Exception as exc:  # noqa: BLE001
            self._note_error("trade close", exc)

    def note_event(self, sid: str, trade_id: Optional[str], day: str, kind: str, text: str, now: float, data: Optional[dict] = None) -> None:
        try:
            self._push("put", "trade_events", self._event_doc(sid, trade_id, day, kind, now, text, data or {}))
        except Exception as exc:  # noqa: BLE001
            self._note_error("event", exc)

    @staticmethod
    def _event_doc(sid: str, trade_id: Optional[str], day: Optional[str], kind: str, at: float, text: str, data: dict, n: int = 0) -> dict:
        return {"_id": f"{trade_id or sid}:{kind}:{int(at * 1000)}:{n}", "sid": sid, "trade_id": trade_id, "day": day, "kind": kind, "at": at,
                "time": S.ist(at).strftime("%H:%M:%S"), "text": str(text)[:500], "data": data}

    def _mark_every(self) -> float:
        return self.cfg.mark_s * (3 if self._raw_level >= 1 else 1)

    def _note_error(self, where: str, exc: Exception) -> None:
        self.status["errors"] += 1
        self.status["last_error"] = f"{where}: {type(exc).__name__}: {exc}"[:300]
        logger.warning("trade intelligence %s: %s", where, exc)

    # --- the loop ------------------------------------------------------------------------------------------------------

    def start(self) -> None:
        if self._task is None and self.cfg.on:
            self._task = asyncio.create_task(self._run(), name="tradeintel-recorder")
            self.status["running"] = True

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._task = None
        for tid, m in list(self._marks.items()):
            self._flush_marks(tid, m)  # the minute so far (after the restart the rest of it goes under its own id)
        self._flush_wait_until = 0.0  # one last try, whatever the wait
        try:
            await asyncio.wait_for(self.flush(time.time(), budget_s=10.0), 12.0)
        except Exception:  # noqa: BLE001
            pass
        spooled = 0
        if self._outage_since is not None and self._q:  # the outage outlived this run: said in the records it leaves
            since, now = self._outage_since, time.time()
            self._q.append(("put", "data_quality_events", {
                "_id": f"dq:outage:{self.owner}", "day": S.day_of(since), "at": since, "time": S.ist(since).strftime("%H:%M:%S"), "kind": "db_outage",
                "text": f"the database {'was over its storage quota' if self._outage_full else 'could not be written'} from "
                        f"{S.ist(since).strftime('%H:%M:%S')} until run {self.owner} stopped ({now - since:.0f} s later); its {len(self._q)} waiting records "
                        "were spooled", "data": {"from": since, "to": now, "seconds": round(now - since, 1), "quota": self._outage_full, "queue": len(self._q),
                                                 "ended_by_stop": True}}, 0))
        try:
            if self._q:
                spooled = self.spool.save(list(self._q))  # what could not be written: for the next start on this disk
            else:
                self.spool.clear()
        except Exception as exc:  # noqa: BLE001
            self._note_error("spool", exc)
        try:
            await asyncio.wait_for(self._write_run(time.time(), ended=True, spooled=spooled), 3.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            await self.cache.release_lease(LEASE_KEY, self.owner)
        except Exception:  # noqa: BLE001
            pass
        self.status["running"] = False

    async def _run(self) -> None:
        await asyncio.sleep(3)
        try:
            await self.store.ensure()
        except Exception as exc:  # noqa: BLE001
            self._note_error("indexes", exc)
        await self.recover(time.time())
        while True:
            wait = 5.0
            try:
                wait = await self.tick(time.time())
                self.status["loops"] += 1
                self.status["last_at"] = time.time()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the recorder never stops the server
                self._note_error("loop", exc)
            await asyncio.sleep(max(1.0, min(30.0, wait)))

    async def tick(self, now: float) -> float:
        if self.started_at is None:
            self.started_at = now
        await self.flush(now)
        if now - self._run_at >= 60:
            await self._write_run(now)
        if now - self._runs_at >= 600:
            await self._check_runs(now)
        if now - self._reconcile_at >= 300:
            self._reconcile_at = now
            await self.reconcile(now)
        if self.feed is None:
            return 30.0
        span = await self._session(now)
        self._span = span
        d = S.day_of(now)
        if d != self._day:
            self._new_day(d)
        if span is None:
            self.status["note"] = f"NSE is closed on {d}"
            return 300.0
        m = S.minute_of(now)
        if m < span[0] - 15:
            self.status["note"] = "before the session"
            return 30.0
        if not await self._lease(now):
            self._events_wanted = [w for w in self._events_wanted if now - w["at"] < 120]  # the other instance takes its own
            return 15.0
        if self.trial is not None:
            self.note_versions(self.trial.strats, self._engine_version(), now)
        if self._catchup_day != d:
            self._catchup_day = d
            await self.catch_up(now)
        if m < span[0]:
            if self._pre_day != d and m >= span[0] - 10:
                await self.snapshot(now, "pre_open")
                self._pre_day = d
            return 30.0
        if m >= span[1]:
            if self._closed_day != d and m >= span[1] + 1:
                await self.close_day(now)
            if self._closed_day == d and self._archived_day != d and m >= span[1] + 10:
                await self.archive_run(now)
            return 30.0
        if self._raw_level >= 3:
            self._events_wanted = []  # no market snapshot is written past the critical level
        elif self._events_wanted:
            await self._event_snapshots(now)
        if now >= self._due.get("snap", 0) and self._raw_level < 3:
            self._due["snap"] = now + self.cfg.snap_s * (5 if self._raw_level == 2 else 1)
            await self.snapshot(now, "periodic")
        await self.flush(now)
        if now - self._storage_at >= (900 if (self.status.get("storage") or {}).get("pct", 0) >= 0.9 else 3600):
            self._storage_at = now
            await self.storage_guard(now)
        return 2.0 if (self._q or self._events_wanted) else min(5.0, max(1.0, self._due.get("snap", now + 5) - now))

    async def archive_run(self, now: float) -> None:
        """After the close: the days older than TI_ARCHIVE_AFTER_DAYS archived and checked (archive.py), when an archive
        target is set; the retention, only when the owner set one. A failure is said in the status and never stops the
        recorder; nothing is ever deleted without a verified file."""
        self._archived_day = S.day_of(now)
        try:
            if self.archiver is None:
                from .archive import Archiver

                self.archiver = Archiver(self.store)
            if self.archiver.target is None:
                self.status["archive"] = "off (TI_ARCHIVE is not set: nothing is archived or deleted)"
                return
            done = await self.archiver.run(now)
            ok = sum(1 for m in done if m.get("verified"))
            self.status["archive"] = f"{ok} of {len(done)} day files archived and verified at {S.ist(now).strftime('%H:%M')}" if done else "up to date"
        except Exception as exc:  # noqa: BLE001
            self.status["archive"] = f"failed: {type(exc).__name__}: {exc}"[:240]
            self._note_error("archive", exc)

    def _new_day(self, d: str) -> None:
        self._day = d
        self._snaps, self._samples, self._sample_min, self._ranks = [], {}, None, None
        self._member_daily, self._spot_daily, self._fut_daily, self._fut_open_oi = {}, [], [], None
        self._signals, self._sig_n, self._seen_news = {}, {}, set()
        self._due = {}
        self._last_periodic = None
        self.status["gaps_today"] = 0
        self._hist, self._hist_loaded, self._chain_ring, self._vix_daily = [], None, [], None

    def _engine_version(self) -> str:
        from ..trading import opt_trial

        return opt_trial.VERSION

    async def _session(self, now: float) -> Optional[Tuple[int, int]]:
        if self.trial is not None:
            span, _ = await self.trial.session(now)
            return span
        span, _ = await self.feed.timings(S.ist(now).date())
        if not span:
            return None
        a, b = (S.ist(x.timestamp()) for x in span)
        return a.hour * 60 + a.minute, b.hour * 60 + b.minute

    async def _lease(self, now: float) -> bool:
        take = getattr(self.cache, "take_lease", None)
        if take is None:
            self.status["lease"] = "held (no lease store)"
            return True
        if now < self._lease_until - LEASE_S / 2:
            return True
        ok = await take(LEASE_KEY, self.owner, now, now + LEASE_S)
        self._lease_until = now + LEASE_S if ok else 0.0
        self.status["lease"] = "held" if ok else "another server instance records the market"
        return ok

    # --- never losing a record silently (durable.py) --------------------------------------------------------------

    async def recover(self, now: float) -> None:
        """At a start: the spool files another run left on this disk go first in the queue (their own order); then the
        runs that ended without their last write are found (_check_runs)."""
        if self.started_at is None:
            self.started_at = now
        try:
            claimed = await asyncio.to_thread(self.spool.claim)
        except Exception as exc:  # noqa: BLE001
            self._note_error("spool claim", exc)
            claimed = []
        self._from_spool = {}
        for owner, items in reversed(claimed):  # the newest file first in, so the oldest ends at the head
            for it in reversed(items):
                self._q.appendleft(it)
            self._from_spool[owner] = len(items)
        self._n_marks = sum(1 for it in self._q if it[1] == "option_quote_history")
        n = sum(self._from_spool.values())
        self.status["from_spool"] = n
        if n:
            self._push("put", "data_quality_events", {"_id": f"dq:spool:{self.owner}", "day": S.day_of(now), "at": now, "time": S.ist(now).strftime("%H:%M:%S"),
                                                      "kind": "spool_recovered", "text": f"{n} records an earlier run could not write were read back from "
                                                      f"this server's spool and written now", "data": {"runs": self._from_spool}})
        await self._check_runs(now)

    async def _write_run(self, now: float, ended: bool = False, spooled: int = 0) -> None:
        """This run's counts (dq:recorder_run:<owner>), every minute and at its stop: how a run that never wrote its
        last one is known to have lost records."""
        self._run_at = now
        if self.started_at is None:
            self.started_at = now
        crit = sum(1 for it in self._q if it[1] in D.CRITICAL)
        st = self.status
        try:
            await self.store.put("data_quality_events", {
                "_id": f"dq:recorder_run:{self.owner}", "kind": "recorder_run", "day": S.day_of(self.started_at), "at": self.started_at,
                "time": S.ist(self.started_at).strftime("%H:%M:%S"), "owner": self.owner, "started_at": self.started_at, "last_at": now,
                "pushed": st["pushed"], "written": st["written"], "dropped": st["dropped"], "pending": len(self._q), "pending_critical": crit,
                "spooled": spooled, "ended": ended, "end": "clean" if ended else None,
                "text": f"recorder run {self.owner}: {st['written']} records written, {len(self._q)} waiting" + (", stopped" if ended else "")})
        except Exception as exc:  # noqa: BLE001
            self._note_error("run row", exc)

    async def _check_runs(self, now: float) -> None:
        """Earlier runs that ended without their last write (a crash or a forced stop): at least the records they had
        waiting then were never written, unless this run read them from the spool. A records_lost row says how many."""
        self._runs_at = now
        try:
            runs = await self.store.find("data_quality_events", {"kind": "recorder_run", "ended": False})
        except Exception as exc:  # noqa: BLE001
            self._note_error("earlier runs", exc)
            return
        spool = getattr(self, "_from_spool", {}) or {}
        for r in runs:
            if r.get("owner") == self.owner or now - (r.get("last_at") or 0) < 180:
                continue  # this run, or one still running (a deploy overlaps two for a while)
            try:
                await self.store.merge("data_quality_events", r["_id"], {"ended": True, "end": "unclean", "closed_by": self.owner, "closed_at": now})
                pend, crit = r.get("pending") or 0, r.get("pending_critical") or 0
                if r.get("owner") in spool:
                    continue  # its records came back from the spool
                if pend:
                    self.status["lost_known"] += pend
                    last = S.ist(r.get("last_at") or now).strftime("%d %b %H:%M:%S")
                    await self._dq(now, "records_lost", f"at least {pend} records ({crit} trades, signals or events) were waiting at {last} in run "
                                   f"{r.get('owner')} and were never written: that server stopped without writing them (a crash or a forced stop) and its "
                                   "spool was not on this disk. Trades are rebuilt from the trial's own books; that time's signals and premium marks are lost.",
                                   {"owner": r.get("owner"), "pending": pend, "pending_critical": crit, "last_at": r.get("last_at")})
            except Exception as exc:  # noqa: BLE001
                self._note_error("earlier runs", exc)

    async def reconcile(self, now: float, days: int = 3) -> List[str]:
        """Every trade and open position of the trial's books (the last `days`) against strategy_trade_history: one
        that is not there, or there still open though its book closed it, is written again from the book, marked
        `rebuilt` with what could not be rebuilt. Only on the instance whose trial holds the books' lease, and only for
        a change older than a minute (its own record may still be on its way). Returns the trades rebuilt."""
        t = self.trial
        if t is None or not getattr(t, "loaded", False) or not getattr(t, "books", None) or getattr(t, "_lease_until", 0) <= now:
            return []
        try:
            since = (S.ist(now).date() - timedelta(days=days)).isoformat()
            want: Dict[str, Tuple[str, dict, bool]] = {}
            for sid, b in t.books.items():
                for tr in b.get("trades") or []:
                    if tr.get("id") and (tr.get("day") or "") >= since and (tr.get("closed_at") or now) < now - 60:
                        want[tr["id"]] = (sid, tr, False)
                pos = b.get("position")
                if pos and pos.get("id") and (pos.get("opened_at") or now) < now - 60:
                    want[pos["id"]] = (sid, pos, True)
            if not want:
                return []
            queued = {d.get("_id") for op, coll, d, _ in self._q if coll == "strategy_trade_history" and op == "trade" and isinstance(d, dict)}
            have = {d["_id"]: d for d in await self.store.find("strategy_trade_history", {"_id": {"$in": list(want)}}, fields=("open",))}
            done: List[str] = []
            for _id, (sid, tr, open_) in want.items():
                cur = have.get(_id)
                if _id in queued or (cur is not None and (open_ or cur.get("open") is False)):
                    continue
                self._rebuild(sid, tr, open_, cur is not None, now)
                done.append(_id)
            if done:
                self.status["rebuilt"] += len(done)
                self._push("put", "data_quality_events", {"_id": f"dq:rebuilt:{int(now * 1000)}", "day": S.day_of(now), "at": now, "time": S.ist(now).strftime("%H:%M:%S"),
                                                          "kind": "rebuilt", "text": f"{len(done)} trade records rebuilt from the trial's books (they were not in the "
                                                          "database, or not as closed): " + ", ".join(done)[:400], "data": {"trades": done}})
            return done
        except Exception as exc:  # noqa: BLE001
            self._note_error("reconcile", exc)
            return []

    def _rebuild(self, sid: str, tr: dict, open_: bool, had_open: bool, now: float) -> None:
        t = self.trial
        s = t.strats.get(sid)
        book = t.book_id(sid) if hasattr(t, "book_id") else None
        doc = R.trade_doc(s, sid, tr, open_, book, self._engine_version(), {})
        doc["rebuilt"] = {"at": now, "by": self.owner, "why": ("its close was not in the database" if had_open else "it was not in the database")
                          + " (lost with a server stop); written again from the trial's own book",
                          "not_rebuilt": ["the premium marks while it was missing", "the MFE / MAE of that time", "the event snapshots",
                                          "the signal record" if not had_open else "nothing else"]}
        self._push("trade", "strategy_trade_history", doc)
        self._push("put_many" if open_ else "legs_close", "trade_legs", R.leg_docs(tr["id"], sid, tr))
        if not had_open:
            self._push("put", "trade_events", self._event_doc(sid, tr["id"], tr.get("day"), "entry", tr.get("opened_at") or now, tr.get("why") or "",
                                                              {"rebuilt": True}))
        if not open_:
            for i, l in enumerate(tr.get("legs") or []):
                self._push("put", "trade_events", self._event_doc(sid, tr["id"], tr.get("day"), "leg_exit", l.get("exit_at") or tr.get("closed_at") or now,
                                                                  f"{l.get('symbol')} @ {l.get('exit')}: {l.get('exit_reason')}", {"leg": i, "rebuilt": True}, n=i))
            self._push("put", "trade_events", self._event_doc(sid, tr["id"], tr.get("day"), "exit", tr.get("closed_at") or now, tr.get("exit_reason") or "",
                                                              {"net": tr.get("net"), "rebuilt": True}))
            self._push("learn", "trade_learning_records", {"trade_id": tr["id"], "after": now})

    def health(self, now: Optional[float] = None) -> List[dict]:
        """What to look at after a deploy (GET /v1/tradeintel/status): each check ok / warn / fail with its facts."""
        now = now or time.time()
        st = self.status
        out: List[dict] = []

        def add(name: str, state: str, text: str) -> None:
            out.append({"check": name, "state": state, "text": text})

        add("loop", "ok" if st.get("running") and st.get("last_at") and now - st["last_at"] < 120 else "fail",
            f"last look {now - st['last_at']:.0f} s ago" if st.get("last_at") else "not looked yet")
        span = self._span
        m = S.minute_of(now)
        in_session = bool(span) and span[0] + 2 <= m < span[1]
        last = st.get("last_snapshot_at")
        if in_session:
            age = now - last if last else None
            add("market snapshots", "ok" if age is not None and age < GAP_S else "fail",
                f"last {age:.0f} s ago" if age is not None else f"none yet today ({st.get('lease') or 'no lease'})")
        else:
            add("market snapshots", "ok", "outside the session" + (f"; last at {S.ist(last).strftime('%d %b %H:%M')}" if last else ""))
        add("gaps today", "ok" if not st.get("gaps_today") else "warn", f"{st.get('gaps_today') or 0} gaps of over {GAP_S:.0f} s")
        add("database", "fail" if st.get("outage_since") else "ok",
            f"cannot be written since {S.ist(st['outage_since']).strftime('%H:%M:%S')} ({len(self._q)} records waiting)" if st.get("outage_since")
            else f"{len(self._q)} records waiting")
        lvl = (st.get("storage") or {})
        pct = lvl.get("pct")
        add("storage", "fail" if st.get("storage_full") or (pct or 0) >= 0.95 else "warn" if (pct or 0) >= 0.7 else "ok",
            "over the quota: Atlas refuses writes" if st.get("storage_full") else f"{100 * pct:.0f}% of the budget" if pct is not None else "not read yet")
        add("records kept", "ok" if not st.get("dropped") and not st.get("lost_known") else "warn",
            f"{st.get('dropped') or 0} not kept here, {st.get('lost_known') or 0} known lost by earlier runs, {st.get('rebuilt') or 0} trades rebuilt")
        return out

    # --- writing ------------------------------------------------------------------------------------------------------

    async def flush(self, now: float, budget_s: float = 8.0) -> None:
        """Writes the queued records in order for at most `budget_s` (durable.py). A failed write stays at the head of
        the queue, so a later version of a record never goes before an earlier one. The database unreachable, slow or
        over its quota is waited out (2, 4 ... 60 s between tries; the queue is spooled every minute meanwhile); a
        record it refuses is tried 3 times, then a write_failed row keeps it (a critical one whole, as JSON). A
        post-trade analysis waits for its moment at the back."""
        if time.time() < self._flush_wait_until:
            await self._spool_if_due()
            self.status["queue"] = len(self._q)
            return
        end = time.time() + budget_s
        later: List[tuple] = []
        while self._q and time.time() < end:
            op, coll, doc, tries = self._q.popleft()
            try:
                await self._write(op, coll, doc, now)
                self.status["written"] += 1
                self._left(coll)
                self._flush_fails = 0
                if self._outage_since is not None:
                    await self._outage_over(now)
            except _NotYet:
                later.append((op, coll, doc, tries))
            except Exception as exc:  # noqa: BLE001
                self._note_error(f"write {coll}", exc)
                full = D.is_quota_full(exc)
                if full or D.is_transient(exc):
                    self._outage(full)
                    self._q.appendleft((op, coll, doc, tries))
                elif tries < 2:
                    self._q.appendleft((op, coll, doc, tries + 1))
                else:
                    self.status["dropped"] += 1
                    self._left(coll)
                    data = D.dead_letter(op, coll, doc) if coll in D.CRITICAL else {"op": op, "collection": coll}
                    await self._dq(now, "write_failed", f"{coll}: {type(exc).__name__}: {exc}"[:300], data)
                    continue  # that record kept in its row; the rest goes on
                break
        self._q.extend(later)
        if self._outage_since is not None:
            await self._spool_if_due()
        elif self._spooled and not self._q:
            self.spool.clear()
            self._spooled = False
        if self._room and self._outage_since is None:
            await self._room_rows(now)
        self.status["queue"] = len(self._q)

    def _outage(self, full: bool) -> None:
        self._flush_fails += 1
        self._flush_wait_until = time.time() + min(60.0, 2.0 ** self._flush_fails)
        if self._outage_since is None:
            self._outage_since = time.time()
            self.status["outage_since"] = self._outage_since
        if full:
            self._outage_full = True
            self.status["storage_full"] = True
            self._raw_level = 3  # Atlas takes no write: nothing but the trial's records is tried again
            self.status["raw"] = "stopped (the database is over its storage quota)"

    async def _outage_over(self, now: float) -> None:
        since, full = self._outage_since, self._outage_full
        self._outage_since, self._outage_full = None, False
        self.status["outage_since"] = None
        if full:
            self.status["storage_full"] = False
            self._storage_at = 0.0  # the storage guard reads the size again at the next look (it sets the level)
        secs = time.time() - (since or time.time())
        await self._dq(now, "db_outage", f"the database {'was over its storage quota' if full else 'could not be written'} for {secs:.0f} s "
                       f"(from {S.ist(since).strftime('%H:%M:%S') if since else '?'}); the trial's records waited in the queue"
                       + (" and its spool" if self._spooled else "") + "; market snapshots of that time were not taken (see the gap rows)",
                       {"from": since, "to": time.time(), "seconds": round(secs, 1), "quota": full, "queue": len(self._q)})

    async def _spool_if_due(self) -> None:
        if not self.spool.folder or not self._q or time.time() - self._spooled_at < D.SPOOL_EVERY_S:
            return
        self._spooled_at = time.time()
        try:
            self.status["spooled"] = await asyncio.to_thread(self.spool.save, list(self._q))
            self._spooled = True
        except Exception as exc:  # noqa: BLE001
            self._note_error("spool", exc)

    async def _room_rows(self, now: float) -> None:
        room, self._room = self._room, {}
        for coll, g in room.items():
            span = f"{S.ist(g['from']).strftime('%d %b %H:%M')} to {S.ist(g['to']).strftime('%H:%M')}" if g.get("from") and g.get("to") else ""
            await self._dq(now, "gap", f"{g['n']} {coll} records were not kept ({span}): the queue was full while the database could not be written",
                           {"collection": coll, "records": g["n"], "from": g.get("from"), "to": g.get("to"), "critical": g.get("critical"), "why": "queue_full"})

    async def _write(self, op: str, coll: str, doc: Any, now: float) -> None:
        st = self.store
        if op == "put":
            await st.put(coll, doc)
        elif op == "put_many":
            await st.put_many(coll, doc)
        elif op == "add_new":
            await st.add_new(coll, doc)
        elif op == "merge":
            await st.merge(coll, doc[0], doc[1])
        elif op == "extremes":  # a minute of marks: the extremes so far and how many marks (added: a restart keeps the count)
            _id, ex, n = doc
            cur = await st.get(coll, _id) or {}
            upd: Dict[str, Any] = {"marks": (cur.get("marks") or 0) + n}
            if ex["mfe"] is not None and (cur.get("mfe_rs") is None or ex["mfe"] > cur["mfe_rs"]):
                upd["mfe_rs"], upd["mfe_at"] = ex["mfe"], ex["mfe_at"]
            if ex["mae"] is not None and (cur.get("mae_rs") is None or ex["mae"] < cur["mae_rs"]):
                upd["mae_rs"], upd["mae_at"] = ex["mae"], ex["mae_at"]
            await st.merge(coll, _id, upd)
        elif op == "trade":  # the open position or the closed trade: what is already there is kept
            cur = await st.get(coll, doc["_id"]) or {}
            await st.put(coll, await self._trade_merged(doc, cur))
        elif op == "shadow_trade":  # a hypothetical trade (shadow.py): its references and extremes kept, as for a paper trade
            cur = await st.get(coll, doc["_id"]) or {}
            if doc.get("open") and cur.get("open") is False:
                return
            for k in TRADE_KEEP:
                if doc.get(k) is None and cur.get(k) is not None:
                    doc[k] = cur[k]
            if doc.get("decision_snapshot_id") is None and doc.get("entry_at"):
                doc["decision_snapshot_id"] = await self._snapshot_before(doc["entry_at"])
            for k, at_k, better in (("mfe_rs", "mfe_at", max), ("mae_rs", "mae_at", min)):
                cands = [(v, at) for v, at in ((doc.get(k), doc.get(at_k)), (cur.get(k), cur.get(at_k))) if v is not None]
                if doc.get("net") is not None:
                    cands.append((doc["net"], doc.get("exit_at")))
                doc[k], doc[at_k] = better(cands, key=lambda c: c[0]) if cands else (None, None)
            await st.put(coll, doc)
        elif op == "legs_close":
            have = {d["_id"]: d for d in await st.find(coll, {"trade_id": doc[0]["trade_id"]})} if doc else {}
            for d in doc:
                if have.get(d["_id"], {}).get("initial_stop") is not None:
                    d["initial_stop"] = have[d["_id"]]["initial_stop"]
            await st.put_many(coll, doc)
        elif op == "learn":
            if now < doc["after"]:
                raise _NotYet()  # its exit snapshot first
            await self._learn(doc["trade_id"])
        else:
            raise ValueError(f"unknown op {op}")

    async def _trade_merged(self, doc: dict, cur: dict) -> dict:
        """A trade's record over the one written before (the open position, its marks, a merge, or the same record before
        a restart): the references, the first signal time and the stops at the entry are kept; MFE / MAE are the
        extremes of both (and the exit's own P&L) with their times; the marks count is the larger."""
        if doc.get("open") and cur.get("open") is False:
            return cur  # a closed trade is never made open again (a late or rebuilt open record)
        for k in TRADE_KEEP + ("rebuilt",):
            if doc.get(k) is None and cur.get(k) is not None:
                doc[k] = cur[k]
        if cur.get("signal_at") is not None:
            doc["signal_at"] = cur["signal_at"]
        if (cur.get("initial_stop") or {}).get("legs") is not None:
            doc["initial_stop"] = cur["initial_stop"]  # as at the entry (the trade's stops may have moved since)
        if doc.get("decision_snapshot_id") is None and doc.get("entry_at"):
            doc["decision_snapshot_id"] = await self._snapshot_before(doc["entry_at"])
        if not doc.get("open") and doc.get("exit_decision_snapshot_id") is None and doc.get("exit_at"):
            doc["exit_decision_snapshot_id"] = await self._snapshot_before(doc["exit_at"])
        for k, at_k, better in (("mfe_rs", "mfe_at", max), ("mae_rs", "mae_at", min)):
            cands = [(v, at) for v, at in ((doc.get(k), doc.get(at_k)), (cur.get(k), cur.get(at_k))) if v is not None]
            if doc.get("net") is not None:
                cands.append((doc["net"], doc.get("exit_at")))  # the exit itself is a mark
            doc[k], doc[at_k] = better(cands, key=lambda c: c[0]) if cands else (None, None)
        marks = [x for x in (doc.get("marks"), cur.get("marks")) if x is not None]
        doc["marks"] = max(marks) if marks else None
        await self._completeness(doc)
        return doc

    async def _completeness(self, doc: dict) -> None:
        """market_complete / data_gaps: whether the trade's market and premium path were recorded (a trade is kept
        whatever; the dataset can leave out the incomplete ones)."""
        gaps: List[str] = []
        dec = await self.store.get("market_snapshots", doc["decision_snapshot_id"]) if doc.get("decision_snapshot_id") else None
        if dec is None:
            gaps.append("no market snapshot at or before the entry")
        elif doc.get("entry_at") and doc["entry_at"] - dec.get("at", 0) > GAP_S:
            gaps.append(f"the last market snapshot before the entry is {doc['entry_at'] - dec['at']:.0f} s older than it")
        if not doc.get("open"):
            if not doc.get("exit_decision_snapshot_id"):
                gaps.append("no market snapshot at or before the exit")
            held = doc.get("held_s") or 0
            want = held / self.cfg.mark_s if held else 0
            if want >= 12 and (doc.get("marks") or 0) < 0.5 * want:
                gaps.append(f"premium marks cover about {100 * (doc.get('marks') or 0) / want:.0f}% of the trade")
        if doc.get("rebuilt"):
            gaps.append("rebuilt from the trial's book: " + ", ".join(doc["rebuilt"].get("not_rebuilt") or []))
        doc["market_complete"] = not gaps
        doc["data_gaps"] = gaps

    async def _snapshot_before(self, at: float) -> Optional[str]:
        """The last periodic snapshot at or before `at` (what was known then), from the database: after a restart the
        recorder's own list of the day's snapshots is empty."""
        rows = await self.store.find("market_snapshots", {"day": S.day_of(at), "kind": {"$in": ["periodic", "pre_open"]}, "at": {"$lte": at + 0.5}},
                                     sort=[("at", -1)], limit=1, fields=("_id",))
        return rows[0]["_id"] if rows else None

    async def _dq(self, now: float, kind: str, text: str, data: Optional[dict] = None) -> None:
        try:
            await self.store.put("data_quality_events", {"_id": f"dq:{int(now * 1000)}:{_sid8(kind + text)}", "day": S.day_of(now), "at": now,
                                                         "time": S.ist(now).strftime("%H:%M:%S"), "kind": kind, "text": text, "data": data or {}})
        except Exception:  # noqa: BLE001 - the database itself failing: the status says so
            pass

    # --- the market ------------------------------------------------------------------------------------------------------

    async def _future(self, now: float) -> Optional[dict]:
        t = self.trial
        if t is not None and getattr(t, "_fut", None) and t._fut.get("expires_ms", 0) > now * 1000:
            self._fut = t._fut
        if self._fut is None or self._fut.get("expires_ms", 0) <= now * 1000:
            self._fut = await self.feed.future()
        return self._fut

    async def _bars(self, fut: dict, now: float) -> List[list]:
        t = self.trial
        if t is not None and getattr(t, "_rows", None) and now - getattr(t, "_rows_at", 0) < 90 and (t._fut or {}).get("key") == fut["key"]:
            return t._rows
        return await self.feed.bars(fut["key"], fut.get("contract", ""))

    async def _daily_inputs(self, fut: Optional[dict], now: float, missing: List[str]) -> None:
        today = S.ist(now).date()
        if not self._spot_daily:
            try:
                self._spot_daily = await self.feed.daily(S.SECTORS.get("NIFTY 50", "NSE_INDEX|Nifty 50"), today)
            except Exception as exc:  # noqa: BLE001
                missing.append(f"NIFTY daily bars: {exc}"[:160])
        if fut and not self._fut_daily:
            t = self.trial
            if t is not None and getattr(t, "_daily", None):
                self._fut_daily = t._daily
            else:
                try:
                    self._fut_daily = await self.feed.daily(fut["key"], today)
                except Exception as exc:  # noqa: BLE001
                    missing.append(f"futures daily bars: {exc}"[:160])
        if self._vix_daily is None:
            try:
                self._vix_daily = await self.feed.daily("NSE_INDEX|India VIX", today)
            except Exception as exc:  # noqa: BLE001 - its percentile stays unknown today
                self._vix_daily = []
                missing.append(f"India VIX daily bars: {exc}"[:160])
        todo = [mb.key for mb in S.members() if mb.key not in self._member_daily][: self.cfg.member_daily_per_snap]
        for k in todo:
            try:
                self._member_daily[k] = await self.feed.daily(k, today)
            except Exception:  # noqa: BLE001 - its daily EMAs and relative volume stay unknown today
                self._member_daily[k] = []

    async def _chains(self, now: float, missing: List[str]) -> None:
        try:
            exps = await self.feed.expiries()
            from ..trading.opt_trial import pick_expiry

            near = pick_expiry(exps, S.ist(now).date(), "nearest")
            if near:
                c = await self.feed.chain(near["date"])
                self._chain, self._chain_at = {**c, "expiry": near["date"]}, now  # the feed's cached chain is not changed
            if now >= self._due.get("next_chain", 0):
                later = [e for e in exps if e["date"] > (near or {}).get("date", "")]
                if later:
                    n = await self.feed.chain(later[0]["date"])
                    n = self._next_chain = {**n, "expiry": later[0]["date"]}
                    self._due["next_chain"] = now + self.cfg.next_chain_s * (3 if self._raw_level else 1)
                    if self._raw_level < 2:
                        await self._raw("option_chain_history", {"_id": f"oc:next:{later[0]['date']}:{self._stamp(now)}", "day": S.day_of(now), "at": now,
                                                                 "kind": "next", "expiry": later[0]["date"], **(S.chain_doc(n) or {})}, latest=False)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"option chain: {exc}"[:160])

    def _stamp(self, now: float) -> str:
        return f"{S.day_of(now)}:{S.ist(now).strftime('%H%M%S')}"

    async def _raw(self, coll: str, doc: dict, latest: bool = True) -> Optional[str]:
        if self._raw_level >= 2 and coll in RAW:
            return None
        await self.store.put(coll, doc)
        if latest:
            self._latest[coll] = (doc["at"], doc["_id"])
        return doc["_id"]

    def _latest_id(self, coll: str, now: float) -> Optional[str]:
        hit = self._latest.get(coll)
        return hit[1] if hit and hit[0] <= now + 0.5 else None

    async def _quotes(self, fut: Optional[dict], d: str, missing: List[str]) -> Dict[str, Any]:
        """One quotes read for NIFTY futures, spot, India VIX, the sector indices Upstox is known to answer and the
        NIFTY 50; the sector keys not verified yet are asked apart (an unknown key must never cost the whole read)."""
        sure = [k for n, k in S.SECTORS.items() if n not in S.UNVERIFIED_SECTORS]
        keys = ([fut["key"]] if fut else []) + ["NSE_INDEX|Nifty 50", "NSE_INDEX|India VIX"] + sure + [mb.key for mb in S.members()]
        q: Dict[str, Any] = {}
        try:
            q = await self.feed.quotes(keys)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"quotes: {exc}"[:160])
            return q
        ask = [n for n in S.UNVERIFIED_SECTORS if self._bad_sectors.get(n) != d]
        if ask:
            try:
                q.update(await self.feed.quotes([S.SECTORS[n] for n in ask]))
            except Exception as exc:  # noqa: BLE001 - not asked again today
                for n in ask:
                    self._bad_sectors[n] = d
                await self._dq(time.time(), "source", f"Upstox did not answer the sector keys {', '.join(S.SECTORS[n] for n in ask)}: {exc}"[:300])
        return q

    async def snapshot(self, now: float, kind: str = "periodic") -> Optional[str]:
        """Reads the market and writes one snapshot: its core in market_snapshots (every minute), its parts in their
        collections at their own cadence (Settings). kind: periodic | pre_open | close | event (right after a signal,
        an entry or an exit: quotes only, the slower parts referenced as last read)."""
        missing: List[str] = []
        d = S.day_of(now)
        stamp = self._stamp(now)
        sid = f"ms:{stamp}:{kind[0]}"
        periodic = kind in ("periodic", "close", "pre_open")
        slow = 3 if self._raw_level else 1
        fut = None
        try:
            fut = await self._future(now)
        except Exception as exc:  # noqa: BLE001
            missing.append(f"futures contract: {exc}"[:160])
        if periodic:
            await self._daily_inputs(fut, now, missing)
        q = await self._quotes(fut, d, missing)
        rows: List[list] = []
        if fut:
            try:
                rows = await self._bars(fut, now)
            except Exception as exc:  # noqa: BLE001
                missing.append(f"futures bars: {exc}"[:160])
        if periodic and kind != "pre_open":
            await self._chains(now, missing)
        futp = S.quote_part(q.get(fut["key"])) if fut else None
        if futp is not None:
            futp["contract"] = fut.get("contract")
            if self._fut_open_oi is None and futp.get("oi") and kind != "pre_open":
                self._fut_open_oi = futp["oi"]
        spot, vix = S.quote_part(q.get("NSE_INDEX|Nifty 50")), S.quote_part(q.get("NSE_INDEX|India VIX"))
        for name, part in (("NIFTY futures", futp), ("NIFTY spot", spot), ("India VIX", vix)):
            if part is None:
                missing.append(name)
        minute = int(now // 60)
        if periodic and kind != "pre_open" and self._sample_min != minute:  # the members' minute samples (their intraday EMAs)
            self._sample_min = minute
            for mb in S.members():
                qq = q.get(mb.key)
                if qq is not None and getattr(qq, "ltp", None):
                    self._samples.setdefault(mb.key, []).append(float(qq.ltp))
        cons = S.constituents(q, self._member_daily, self._samples, now, (spot or {}).get("prev_close"))
        br = S.breadth(cons, (spot or {}).get("change"))
        if br is None:
            missing.append("NIFTY 50 breadth")
        sec, sec_missing = S.sectors_part(q, (spot or {}).get("change_pct"), self._ranks)
        if sec is not None:
            ranks = sec.pop("ranks", None)
            if periodic:
                self._ranks = ranks
        if sec_missing:
            missing.append("sector indices not answered: " + ", ".join(sec_missing))
        # indicators and the engines: every INDICATORS_S (and at the close); the others refer to the last ones
        if periodic and rows and (now >= self._due.get("ind", 0) or kind == "close"):
            self._due["ind"] = now + self.cfg.indicators_s * slow
            try:
                self._ind, _ = await asyncio.to_thread(S.indicators, rows, self._spot_daily, now)
                if self._raw_level < 2:
                    await self._raw("indicator_snapshots", {"_id": f"ind:{stamp}", "day": d, "at": now, "snapshot_id": sid,
                                                            "source": "NIFTY futures' finished 1-minute bars (1m-1h); NIFTY spot's daily bars before today (1d)",
                                                            "timeframes": self._ind})
            except Exception as exc:  # noqa: BLE001
                missing.append(f"indicators: {type(exc).__name__}: {exc}"[:160])
            try:
                intel = await asyncio.to_thread(S.intelligence, rows, now)
                if intel is not None and self._raw_level < 2:
                    await self._raw("intelligence_snapshots", {"_id": f"intel:{stamp}", "day": d, "at": now, "snapshot_id": sid, **intel})
            except Exception as exc:  # noqa: BLE001
                missing.append(f"intelligence engines: {type(exc).__name__}: {exc}"[:160])
        if not self._ind:
            missing.append("indicators (not computed yet today)")
        opts = S.options_part(self._chain, self._chain_at, self._next_chain, list(getattr(self.trial, "iv_hist", []) or []), now, futp, self._fut_open_oi)
        if self._chain is None and kind != "pre_open":
            missing.append("option chain")
        # news: the sentiment service's latest (it keeps its own cache); events use the last read
        if self.sentiment is None:
            missing.append("news sentiment: not connected")
        elif periodic:
            try:
                self._news_raw = await asyncio.wait_for(self.sentiment.sentiment(None), SENTIMENT_TIMEOUT_S)
                self._news = S.news_part(self._news_raw)
                self._news["read_at"] = now
            except Exception as exc:  # noqa: BLE001
                self._news_raw = None
                missing.append(f"news sentiment: {type(exc).__name__}")
        news = self._news if self._news and now - self._news.get("read_at", 0) < 900 else None
        if periodic and now >= self._due.get("global", 0) and self.yahoo is not None:
            self._due["global"] = now + self.cfg.global_s
            try:
                gq = await asyncio.wait_for(self.yahoo._live_raw(list(S.GLOBAL.values())), 20.0)
                glob, gmiss = S.global_part(gq, now)
                if gmiss:
                    missing.append("global markets not answered: " + ", ".join(gmiss))
                if glob:
                    self._glob = {"at": now, "markets": glob}
                    if self._raw_level < 2:
                        await self._raw("global_market_history", {"_id": f"gl:{stamp}", "day": d, "at": now, "markets": glob,
                                                                  "unavailable": S.UNAVAILABLE_SOURCES, "source": "Yahoo Finance (each market's latest trade, with its time)"})
            except Exception as exc:  # noqa: BLE001
                missing.append(f"global markets: {type(exc).__name__}")
        glob = (self._glob or {}).get("markets") if self._glob and now - self._glob["at"] < 3 * self.cfg.global_s else None
        regime = S.regime_labels(self._ind, futp, vix, opts, getattr(self.trial, "event_today", None), (news or {}).get("shock"))
        sent = S.sentiment_part(news, self._ind, opts, br, glob, sec)
        sent.pop("news_detail", None)
        tm = S.ist(now)
        core = {
            "_id": sid, "v": S.VERSION, "kind": kind, "day": d, "at": now, "time": tm.strftime("%H:%M:%S"), "weekday": tm.strftime("%A"),
            "minutes_open": S.minute_of(now) - S.OPEN_MIN,
            "nifty": {"future": futp, "spot": spot, "vix": vix, "basis": S._r(futp["ltp"] - spot["ltp"]) if futp and spot else None,
                      "levels": S.levels(rows, self._fut_daily or self._spot_daily, now) if rows else None,
                      "spot_levels": S.levels([], self._spot_daily, now) if self._spot_daily else None,
                      "volume": S.volume_part(rows, now) if rows else None, "realized": S.realized(rows, self._spot_daily, now) if rows else None},
            "regime": regime, "options": opts, "sentiment": sent, "news": news,
            "breadth": None if br is None else {k: br.get(k) for k in S.BREADTH_CORE}
                       | {"top_gainers": [x["symbol"] for x in br["top_gainers"]], "top_losers": [x["symbol"] for x in br["top_losers"]],
                          "top_contributors": [x["symbol"] for x in br["top_contributors"]],
                          "top_negative_contributors": [x["symbol"] for x in br["top_negative_contributors"]]},
            "sectors": None if sec is None else {"strongest": sec["strongest"], "weakest": sec["weakest"],
                                                 "change_pct": {r["sector"]: r["change_pct"] for r in sec["rows"]}},
            "global": None if not glob else {n: v.get("change_pct") for n, v in glob.items()},
            "event": getattr(self.trial, "event_today", None), "missing": missing, "refs": {},
        }  # the sources never reachable (S.UNAVAILABLE_SOURCES) and the point-in-time rule are in /v1/tradeintel/status
        try:
            if kind == "periodic":
                await self._load_hist(d, now)
            feats = F.market_features(core, rows, self._ind, cons, self._hist, self._chain, self._spot_daily, self._vix_daily or [], now)
            reg = F.regime(core, feats, rows, self._ind, now, core["event"])
            core["features"] = feats
            core["regime2"] = {k: [v.get("value"), v.get("class")] for k, v in reg.items()}
            h = F.history_entry(core, self._chain)
            core["h"] = {k: v for k, v in h.items() if k != "at"}
            if kind == "periodic":
                self._hist = [x for x in self._hist if now - x["at"] <= F.HIST_MIN * 60] + [h]
        except Exception as exc:  # noqa: BLE001 - the snapshot goes on without them
            missing.append(f"features: {type(exc).__name__}: {exc}"[:160])
        if periodic and self._chain is not None and kind != "pre_open" and self._chain_at and (not self._chain_ring or self._chain_ring[-1]["at"] < self._chain_at):
            near = S.chain_doc(self._chain, S.NEAR_STRIKES)
            if near:
                self._chain_ring = (self._chain_ring + [{"at": self._chain_at, **near}])[-20:]
        base = {"day": d, "at": now, "snapshot_id": sid}
        if self._raw_level < 2 and (periodic or kind == "event"):
            detail = kind != "periodic" or now >= self._due.get("detail", 0)
            if detail and kind == "periodic":
                self._due["detail"] = now + self.cfg.detail_s * slow
            if br is not None and detail:
                core["refs"]["breadth"] = await self._raw("market_breadth_snapshots", {"_id": f"br:{stamp}:{kind[0]}", **base, **br,
                                                                                     "weights": {k: S.weights().get(k) for k in ("source", "as_of", "covers")}})
            if sec is not None and detail:
                core["refs"]["sectors"] = await self._raw("sector_snapshots", {"_id": f"sec:{stamp}:{kind[0]}", **base, **sec})
            if kind != "periodic" or now >= self._due.get("cons", 0):
                if kind == "periodic":
                    self._due["cons"] = now + self.cfg.constituents_s * slow
                core["refs"]["constituents"] = await self._raw("constituent_snapshots", {"_id": f"cs:{stamp}:{kind[0]}", **base, **S.columns(cons)})
            if periodic:
                await self._raw("market_regime_history", {"_id": f"rg:{stamp}", **base, **regime})
            if periodic and self._chain is not None and kind != "pre_open":
                exp = self._chain.get("expiry")
                if now >= self._due.get("full_chain", 0) or kind == "close":
                    self._due["full_chain"] = now + self.cfg.full_chain_s * slow
                    core["refs"]["chain_full"] = await self._raw("option_chain_history", {"_id": f"oc:full:{exp}:{stamp}", **base, "kind": "full", "expiry": exp,
                                                                                          "chain_at": self._chain_at, **(S.chain_doc(self._chain) or {})})
                if now >= self._due.get("near_chain", 0):
                    self._due["near_chain"] = now + self.cfg.near_chain_s * slow
                    core["refs"]["chain_near"] = await self._raw("option_chain_history", {"_id": f"oc:near:{exp}:{stamp}", **base, "kind": "near", "expiry": exp,
                                                                                          "chain_at": self._chain_at, **(S.chain_doc(self._chain, S.NEAR_STRIKES) or {})})
            if periodic and self._news_raw is not None and now >= self._due.get("news", 0):
                self._due["news"] = now + self.cfg.news_s
                await self._raw("news_sentiment_history", {"_id": f"ns:{stamp}", **base, "kind": "aggregate", **(news or {})})
                for h in S.headlines(self._news_raw, now):
                    hid = "nh:" + _sid8(h["title"])
                    if hid not in self._seen_news:
                        self._seen_news.add(hid)
                        await self.store.add_new("news_sentiment_history", {"_id": hid, "day": d, "at": now, "kind": "headline", **h})
        for coll, key in (("indicator_snapshots", "indicators"), ("intelligence_snapshots", "intelligence"), ("global_market_history", "global"),
                          ("news_sentiment_history", "news"), ("market_breadth_snapshots", "breadth"), ("sector_snapshots", "sectors"),
                          ("constituent_snapshots", "constituents")):
            core["refs"].setdefault(key, self._latest_id(coll, now))
        core["refs"]["chain_latest"] = core["refs"].get("chain_near") or self._latest_id("option_chain_history", now)
        if kind == "periodic":
            await self._gap_check(now, d)
        await self.store.put("market_snapshots", core)
        self._latest["market_snapshots"] = (now, sid)
        self.status["snapshots"] += 1
        self.status["last_snapshot_at"] = now
        if kind == "periodic":
            self._last_periodic = now
        if periodic:
            self._snaps.append((now, sid))
            self._snaps = self._snaps[-600:]
        if missing and kind == "periodic" and S.minute_of(now) % 15 == 0:
            await self._dq(now, "missing", "; ".join(missing)[:600], {"snapshot_id": sid})
        return sid

    async def _load_hist(self, d: str, now: float) -> None:
        """After a restart: the day's last minutes from the database (their cores' h), so the changes over 5 / 15
        minutes are known again at once."""
        if self._hist_loaded == d:
            return
        self._hist_loaded = d
        if self._hist:
            return
        try:
            rows = await self.store.find("market_snapshots", {"day": d, "kind": "periodic", "at": {"$gte": now - F.HIST_MIN * 60, "$lte": now}},
                                         sort=[("at", 1)], fields=("at", "h"))
            self._hist = [{"at": r["at"], **(r.get("h") or {})} for r in rows if r.get("h")]
        except Exception as exc:  # noqa: BLE001
            self._note_error("history", exc)

    def _open_ts(self, d: str) -> Optional[float]:
        if not self._span:
            return None
        return datetime.combine(date.fromisoformat(d), datetime.min.time(), tzinfo=S.IST).timestamp() + self._span[0] * 60

    async def _gap_check(self, now: float, d: str) -> None:
        """A gap row when the last periodic snapshot (this run's, or the database's after a restart, or the open) is
        older than GAP_S at the normal cadence: the recorder was not running here, not holding the lease, or the
        database or Upstox failed. The snapshot itself goes on."""
        if self._last_periodic is None:
            rows = await self.store.find("market_snapshots", {"day": d, "kind": "periodic"}, sort=[("at", -1)], limit=1, fields=("at",))
            op = self._open_ts(d)
            self._last_periodic = rows[0]["at"] if rows else (op - self.cfg.snap_s if op else None)
        last = self._last_periodic
        limit = max(GAP_S, 2.5 * self.cfg.snap_s * (5 if self._raw_level == 2 else 1))
        if last is not None and now - last > limit:
            self.status["gaps_today"] += 1
            await self._dq(now, "gap", f"no market snapshot from {S.ist(last).strftime('%H:%M')} to {S.ist(now).strftime('%H:%M')} "
                           f"({(now - last) / 60:.0f} minutes): the recorder was not running here, not holding the lease, or the database or Upstox failed",
                           {"from": last, "to": now, "minutes": round((now - last) / 60, 1), "why": "no_snapshot"})

    @staticmethod
    def day_gaps(ats: List[float], open_ts: Optional[float], close_ts: Optional[float], limit: float = GAP_S) -> Tuple[List[list], Optional[float]]:
        """The day's holes over `limit` between periodic snapshots (and from the open, to the close), and the share of
        the session's minutes covered."""
        ats = sorted(ats)
        pts = ([open_ts - 60] if open_ts else []) + ats + ([close_ts] if close_ts else [])
        holes = [[a, b] for a, b in zip(pts, pts[1:]) if b - a > limit]
        cover = None
        if open_ts and close_ts and close_ts > open_ts:
            mins = {int((x - open_ts) // 60) for x in ats if open_ts - 30 <= x < close_ts}
            cover = round(100.0 * len(mins) / ((close_ts - open_ts) / 60), 1)
        return holes, cover

    async def _event_snapshots(self, now: float) -> None:
        """A snapshot right after a signal, an entry or an exit (one serves every event within EVENT_REUSE_S)."""
        wanted, self._events_wanted = self._events_wanted, []
        try:
            if self._event_snap is None or now - self._event_snap[0] > EVENT_REUSE_S:
                sid = await self.snapshot(now, "event")
                self._event_snap = (now, sid)
            sid = self._event_snap[1]
            for w in wanted:
                fields = {w["field"]: sid, w["field"].replace("_id", "_after_s"): round(now - w["at"], 1)}
                if w.get("doc") is not None:
                    w["doc"].update(fields)
                self._push("merge", w["coll"], (w["id"], fields))
        except Exception as exc:  # noqa: BLE001
            self._note_error("event snapshot", exc)

    # --- after the close ------------------------------------------------------------------------------------------------

    async def close_day(self, now: float, day: Optional[str] = None) -> None:
        """The day's close, once (its day_summary row, kept by a stable id, says it ran; a restart after the close finds
        it): the close snapshot, every strategy's metrics, each signal's outcome and subsequent NIFTY move, the post-trade
        analyses left, the day's summary. day: a recent day the server was down at its close (catch_up): the same, but
        without a close snapshot or the subsequent moves (that market is gone; never made up)."""
        today = S.day_of(now)
        d = day or today
        catch_up = d != today
        if not catch_up:
            self._closed_day = d  # tried once a day: a failure is caught up the next day
        try:
            await self._close_day(now, d, catch_up)
        except Exception as exc:  # noqa: BLE001
            self._note_error("close day", exc)
            await self._dq(now, "close_day_failed", f"{d}: {type(exc).__name__}: {exc}"[:300], {"day": d})

    async def _close_day(self, now: float, d: str, catch_up: bool) -> None:
        summary_id = f"dq:day_summary:{d}"
        if await self.store.get("data_quality_events", summary_id):
            return
        await self.reconcile(now)  # a trade the database lacks, from the trial's books, before the day's numbers
        for doc in list(self._signals.values()):  # the signals still being retried: their last attempt (in order, before the reads)
            if doc.get("day") == d:
                self._push("put", "strategy_signals", dict(doc))
                if doc.get("outcome") == "retrying":
                    self._push("put", "rejected_signals", R.rejected_doc(doc, doc.get("rejection") or "not entered", False, doc.get("rejected_at") or now))
        close_id = None
        if not catch_up:
            have = await self.store.find("market_snapshots", {"day": d, "kind": "close"}, sort=[("at", -1)], limit=1, fields=("_id",))
            if have:
                close_id = have[0]["_id"]
            else:
                try:
                    close_id = await self.snapshot(now, "close")
                except Exception as exc:  # noqa: BLE001
                    self._note_error("close snapshot", exc)
        await self.flush(now, budget_s=20.0)
        trades = await self.store.find("strategy_trade_history", {"day": d})
        sigs = await self.store.find("strategy_signals", {"day": d})
        rej = await self.store.find("rejected_signals", {"day": d})
        t = self.trial
        strats = t.strats if t else {}
        if catch_up:  # who was on that day: the books that ran it (their last few days' state is kept)
            on = {sid for sid, b in (t.books if t else {}).items() if d in (b.get("state") or {})}
        else:
            on = {sid for sid in strats if t.is_on(sid)}
        sids = sorted({x["sid"] for x in trades} | {x["sid"] for x in sigs} | on)  # every strategy switched on: a day with no trade too
        for sid in sids:
            s = strats.get(sid)
            st = (((t.books.get(sid) if t else None) or {}).get("state") or {}).get(d) if t else None
            doc = R.day_metrics(d, sid, s, [x for x in trades if x["sid"] == sid], sum(1 for x in sigs if x["sid"] == sid),
                                sum(1 for x in rej if x["sid"] == sid and x.get("final")), st, close_id)
            doc["on"] = sid in on
            await self.store.put("daily_strategy_metrics", doc)
        for x in sigs:
            if x.get("outcome") in ("pending", "retrying"):
                x["outcome"] = "not entered (retried until the strategy's own rules stopped it)" if x["outcome"] == "retrying" else "not resolved"
                await self.store.merge("strategy_signals", x["_id"], {"outcome": x["outcome"]})
        moves = 0
        retro = None
        if not catch_up:
            rows: List[list] = []
            try:
                fut = await self._future(now)
                rows = await self._bars(fut, now) if fut else []
            except Exception as exc:  # noqa: BLE001
                self._note_error("close bars", exc)
            for coll, docs in (("strategy_signals", sigs), ("rejected_signals", rej)):
                for x in docs:
                    mv = R.subsequent_move(rows, x["at"], x.get("fut_ltp"))
                    if mv is not None:
                        moves += 1
                        await self.store.merge(coll, x["_id"], {"subsequent": mv})
            try:
                last = await self.store.find("market_snapshots", {"day": d, "kind": {"$in": ["periodic", "close"]}}, sort=[("at", -1)], limit=1, fields=("breadth",))
                retro = F.retro_day(rows, d, ((last[0].get("breadth") or {}).get("pct_up")) if last else None)
            except Exception as exc:  # noqa: BLE001
                self._note_error("retrospective", exc)
        have = {x["_id"] for x in await self.store.find("trade_learning_records", {"day": d}, fields=("_id",))}
        learned = 0
        for x in trades:
            if not x.get("open") and x["_id"] not in have:
                await self._learn(x["_id"])
                learned += 1
        if retro is not None:  # the day as it turned out: kept apart from the entry-time regime (never a feature)
            for x in await self.store.find("trade_learning_records", {"day": d}, fields=("_id",)):
                await self.store.merge("trade_learning_records", x["_id"], {"retro_day": retro})
        ats = [x["at"] for x in await self.store.find("market_snapshots", {"day": d, "kind": "periodic"}, fields=("at",))]
        n = len(ats)
        span = self._span if not catch_up else None
        op = self._open_ts(d) if span else None
        holes, cover = self.day_gaps(ats, op, op + (span[1] - span[0]) * 60 if op else None)
        text = f"{n} periodic snapshots, {len(trades)} trades, {len(sigs)} signals, {len(rej)} rejected"
        if cover is not None:
            text += f"; {cover}% of the session's minutes have a snapshot" + (f", {len(holes)} gaps" if holes else "")
        if catch_up:
            text += ("; closed on " + today_text(now) + " (the server was not running at this day's close): no close snapshot, "
                     "and the signals' subsequent moves not computed")
        await self.store.put("data_quality_events", {"_id": summary_id, "day": d, "at": now, "time": S.ist(now).strftime("%H:%M:%S"), "kind": "day_summary",
                                                     "text": text, "data": {"snapshots": n, "trades": len(trades), "signals": len(sigs), "rejected": len(rej),
                                                                            "subsequent_moves": moves, "analyses_added": learned, "caught_up": catch_up,
                                                                            "close_snapshot_id": close_id, "coverage_pct": cover, "retro_day": retro,
                                                                            "gaps": [[S.ist(a).strftime("%H:%M"), S.ist(b).strftime("%H:%M")] for a, b in holes],
                                                                            "incomplete_trades": sum(1 for x in trades if x.get("market_complete") is False)}})
        if not catch_up:
            try:
                st = await self.store.stats()
                await self.store.put("data_quality_events", {"_id": f"dq:storage_day:{d}", "day": d, "at": now, "time": S.ist(now).strftime("%H:%M:%S"),
                                                             "kind": "storage_day", "text": f"{used_mb(st):.1f} MB at the close",
                                                             "data": {"used_mb": used_mb(st), "data_mb": st.get("data_mb"), "index_mb": st.get("index_mb"),
                                                                      "storage_mb": st.get("storage_mb"),
                                                                      "trade_intel_mb": round(sum(c.get("data_mb", 0) for c in (st.get("collections") or {}).values()), 3)}})
            except Exception as exc:  # noqa: BLE001
                self._note_error("storage day", exc)

    async def catch_up(self, now: float, days: int = 7) -> List[str]:
        """The recent days (the last `days`) with periodic snapshots but no day_summary: the server was not running at
        their close. Their close work now (close_day(day=...)). Returns those days."""
        out: List[str] = []
        today = S.ist(now).date()
        for i in range(days, 0, -1):
            d = (today - timedelta(days=i)).isoformat()
            try:
                if await self.store.get("data_quality_events", f"dq:day_summary:{d}"):
                    continue
                if not await self.store.find("market_snapshots", {"day": d, "kind": "periodic"}, limit=1, fields=("_id",)):
                    continue
            except Exception as exc:  # noqa: BLE001
                self._note_error("catch up", exc)
                return out
            await self.close_day(now, day=d)
            out.append(d)
        return out

    async def _learn(self, trade_id: str) -> None:
        t = await self.store.get("strategy_trade_history", trade_id)
        if not t or t.get("open"):
            return
        entry = await self.store.get("market_snapshots", t.get("decision_snapshot_id") or "") if t.get("decision_snapshot_id") else None
        exit_ = None
        for k in ("exit_snapshot_id", "exit_decision_snapshot_id"):
            if t.get(k):
                exit_ = await self.store.get("market_snapshots", t[k])
                if exit_:
                    break
        chain_in = await self._chain_at_or_before(t.get("expiry"), t.get("entry_at"))
        chain_out = await self._chain_at_or_before(t.get("expiry"), t.get("exit_at"))
        await self.store.put("trade_learning_records", R.learning_doc(t, entry, exit_, chain_in, chain_out))

    async def _chain_at_or_before(self, expiry: Optional[str], at: Optional[float]) -> Optional[dict]:
        if not expiry or not at:
            return None
        rows = await self.store.find("option_chain_history", {"expiry": expiry, "at": {"$lte": at + 0.5, "$gte": at - 900}}, sort=[("at", -1)], limit=1)
        return rows[0] if rows else None

    # --- storage -------------------------------------------------------------------------------------------------------

    async def storage_guard(self, now: float) -> dict:
        """The database's size against the budget (TI_QUOTA_MB), conservatively: uncompressed data plus indexes. An
        alert row at each of TI_ALERT_PCTS crossed (once a day each); from GUARD_PCT the raw series are written 3x less
        often, from STOP_PCT they stop and the snapshot cores are every 5 minutes, from CRITICAL_PCT only the trial's
        records are written. Atlas's free tier refuses every write past 512 MB (the trial's own saves too), so these
        stop well before it. Nothing is deleted (archive.py copies; deleting needs the owner's retention setting)."""
        try:
            st = await self.store.stats()
        except Exception as exc:  # noqa: BLE001
            self._note_error("storage", exc)
            return {}
        used = used_mb(st)
        q = self.cfg.quota_mb
        frac = used / q if q else 0.0
        level = 3 if frac >= self.cfg.critical_pct else 2 if frac >= self.cfg.stop_pct else 1 if frac >= self.cfg.guard_pct else 0
        if self.status.get("storage_full"):
            level = 3
        what = {0: "normal", 1: "raw series 3x less often", 2: "raw series stopped, market snapshots every 5 minutes",
                3: "only the trial's records (trades, signals, events) are written"}
        if level != self._raw_level:
            await self._dq(now, "storage_guard", f"the database holds {used:.0f} MB of {q:.0f} ({100 * frac:.0f}%): {what[level]}",
                           {"used_mb": used, "level": level, "pct": round(frac, 4)})
            self._raw_level = level
        d = S.day_of(now)
        for a_ in sorted(self.cfg.alert_pcts):
            key = f"{d}:{a_}"
            if frac >= a_ and key not in self._alerted:
                self._alerted.add(key)
                act = ("raise TI_QUOTA_MB after moving to a larger Atlas tier, or archive the raw series (archive.py) and set a retention"
                       if a_ >= 0.9 else "plan the storage: a larger tier or the archive")
                try:
                    await self.store.put("data_quality_events", {"_id": f"dq:storage_alert:{d}:{int(a_ * 100)}", "day": d, "at": now,
                                                                 "time": S.ist(now).strftime("%H:%M:%S"), "kind": "storage_alert",
                                                                 "text": f"storage at {100 * frac:.0f}% of the {q:.0f} MB budget (alert level {100 * a_:.0f}%): {act}",
                                                                 "data": {"used_mb": used, "pct": round(frac, 4), "level_pct": a_, "severity": "critical" if a_ >= 0.9 else "warning"}})
                except Exception as exc:  # noqa: BLE001
                    self._note_error("storage alert", exc)
        self.status["raw"] = {0: "on", 1: "slowed", 2: "stopped", 3: "stopped (only the trial's records)"}[level]
        self.status["storage"] = {"used_mb": used, "quota_mb": q, "pct": round(frac, 4), "level": level, "what": what[level], "at": now,
                                  "alert": max([a_ for a_ in self.cfg.alert_pcts if frac >= a_], default=None)}
        return st


def used_mb(st: dict) -> float:
    """The database's size for the budget, conservatively: uncompressed data + indexes (or the stored size + indexes,
    whichever is larger)."""
    idx = st.get("index_mb") or 0
    return round(max((st.get("data_mb") or 0) + idx, (st.get("storage_mb") or 0) + idx), 2)


TRADE_KEEP = ("signal_id", "signal_snapshot_id", "decision_snapshot_id", "entry_snapshot_id", "entry_snapshot_after_s", "exit_snapshot_id",
              "exit_snapshot_after_s", "exit_decision_snapshot_id", "entry_contract")


def today_text(now: float) -> str:
    return S.ist(now).strftime("%d %b %Y %H:%M IST")


def _due(n: int) -> bool:
    """A retried signal is written again at its 1st, 2nd, 4th, 8th ... attempt and at every 60th."""
    return n <= 2 or (n & (n - 1)) == 0 or n % 60 == 0


class _NotYet(Exception):
    pass
