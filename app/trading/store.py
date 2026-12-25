"""
The trading agent's database helpers: a key-value cache that survives restarts, the activity log, the learning
samples and the strategies (the built-in ones are added on first use and keep the user's edits afterwards).
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional

from sqlalchemy import delete, func, select

from .. import config, db
from . import markets as markets_mod
from . import strategy as strategies

logger = logging.getLogger("trading.store")


def clean(x: Any) -> Any:
    """JSON-safe: NaN and infinities become null, numpy numbers plain ones."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except (AttributeError, ValueError):
            pass
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


class Cache:
    async def get(self, key: str) -> Optional[Any]:
        async with db.sessions()() as s:
            row = await s.get(db.TradingCache, key)
            return None if row is None else row.value

    async def put(self, key: str, value: Any) -> None:
        async with db.sessions()() as s:
            row = await s.get(db.TradingCache, key)
            if row is None:
                s.add(db.TradingCache(key=key, value=clean(value)))
            else:
                row.value = clean(value)
            await s.commit()

    async def prefix(self, prefix: str) -> Dict[str, Any]:
        """Every entry whose key starts with `prefix`."""
        async with db.sessions()() as s:
            rows = (await s.execute(select(db.TradingCache).where(db.TradingCache.key.like(prefix + "%")))).scalars().all()
            return {r.key: r.value for r in rows}

    async def drop_prefix(self, prefix: str, keep: Iterable[str] = ()) -> int:
        async with db.sessions()() as s:
            res = await s.execute(delete(db.TradingCache).where(db.TradingCache.key.like(prefix + "%"), db.TradingCache.key.not_in(list(keep) or [""])))
            await s.commit()
            return res.rowcount or 0

    async def take_lease(self, key: str, owner: str, now: float, until: float) -> bool:
        """Takes (or renews) the lease `key` for `owner` when it is free, expired or already its own, in one atomic
        step (two server instances can never both hold it); False while another owner's lease runs."""
        from pymongo.errors import DuplicateKeyError

        coll = db.mongo().coll(db.TradingCache.__tablename__)
        try:
            await coll.find_one_and_update(
                {"_id": key, "$or": [{"value.owner": owner}, {"value.owner": None}, {"value.until": {"$lte": now}}]},
                {"$set": {"value": {"owner": owner, "until": until, "at": now}, "updated_at": datetime.now(timezone.utc)}},
                upsert=True,
            )
        except DuplicateKeyError:  # the lease is there and is another owner's, still running
            return False
        return True

    async def release_lease(self, key: str, owner: str) -> None:
        coll = db.mongo().coll(db.TradingCache.__tablename__)
        await coll.update_one({"_id": key, "value.owner": owner}, {"$set": {"value": {"owner": None, "until": 0, "at": time.time()}}})

    # --- fenced writes (the options trial, app/trading/opt_trial.py): only the lease's holder writes its books --------
    # The lease's epoch is a number kept beside its value (the document's own "epoch" field, so take_lease and
    # release_lease, which set the value only, never lose it). take_lease_fenced moves it up each time the lease passes
    # to an owner that did not hold it (take_lease, unchanged, leaves it). A fenced entry keeps the epoch of its last
    # write ("fence", beside its value): get() reads the value as always, and an entry written before fences existed
    # has none (any epoch may write it). put_fenced also checks the lease's owner, so a holder that lost the lease
    # writes nothing more, whichever way it was taken.

    async def take_lease_fenced(self, key: str, owner: str, now: float, until: float) -> Optional[int]:
        """take_lease, in the same one atomic step, and the lease's epoch then: the same while `owner` renews its own
        lease, one more when it passes to `owner` from another owner (or from none). None while another owner's lease
        runs (nothing changes)."""
        from pymongo import ReturnDocument
        from pymongo.errors import DuplicateKeyError

        coll = db.mongo().coll(db.TradingCache.__tablename__)
        try:
            doc = await coll.find_one_and_update(
                {"_id": key, "$or": [{"value.owner": owner}, {"value.owner": None}, {"value.until": {"$lte": now}}]},
                [{"$set": {"epoch": {"$cond": [{"$eq": ["$value.owner", owner]}, {"$ifNull": ["$epoch", 1]}, {"$add": [{"$ifNull": ["$epoch", 0]}, 1]}]},
                           "value": {"$literal": {"owner": owner, "until": until, "at": now}}, "updated_at": datetime.now(timezone.utc)}}],
                upsert=True, return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:  # the lease is there and is another owner's, still running
            return None
        return int(doc["epoch"])

    async def put_fenced(self, key: str, value: Any, lease_key: str, owner: str, epoch: int) -> bool:
        """put, only while `owner` still holds the lease `lease_key` at `epoch`, and never over a write made under a
        later epoch (the entry's fence is compared and set with the value in one atomic step). False: nothing written."""
        from pymongo.errors import DuplicateKeyError

        from ..mongo import json_value

        doc = json_value(clean(value))  # as put stores it (a JSON column), taken before any wait
        coll = db.mongo().coll(db.TradingCache.__tablename__)
        lease = await coll.find_one({"_id": lease_key}, {"value": 1, "epoch": 1})
        if not lease or (lease.get("value") or {}).get("owner") != owner or lease.get("epoch") != epoch:
            return False
        try:
            await coll.update_one({"_id": key, "$or": [{"fence": {"$exists": False}}, {"fence": {"$lte": epoch}}]},
                                  {"$set": {"value": doc, "fence": epoch, "updated_at": datetime.now(timezone.utc)}}, upsert=True)
        except DuplicateKeyError:  # written meanwhile under a later epoch (another instance holds the lease now)
            return False
        return True

    async def raise_fence(self, keys: Iterable[str], epoch: int) -> None:
        """From now on these entries refuse a fenced write of an epoch below `epoch` (a new holder of the lease, before
        it reads them: a write of the holder before it lands either before this, and is read, or is refused)."""
        coll = db.mongo().coll(db.TradingCache.__tablename__)
        await coll.update_many({"_id": {"$in": list(keys)}}, {"$max": {"fence": int(epoch)}})


# Live entries, exits and risk stops also go to the server log, so the host's log keeps a copy if the database is lost.
LOGGED_KINDS = ("entry", "exit", "risk", "manage")


async def event(agent_id: str, mode: str, kind: str, message: str, symbol: Optional[str] = None, data: Optional[dict] = None, at: Optional[float] = None) -> None:
    when = datetime.fromtimestamp(at, timezone.utc) if at else db.now()
    if mode == "live" and kind in LOGGED_KINDS:
        logger.info("trade %s [%s] %s", kind, agent_id[:8], message)
    try:
        async with db.sessions()() as s:
            s.add(db.TradingEvent(agent_id=agent_id, mode=mode, kind=kind, symbol=symbol, message=message[:2000], data=clean(data) if data else None, at=when))
            await s.commit()
    except Exception:  # noqa: BLE001 - the log must never stop trading
        logger.exception("could not record a trading event")


# --- strategies ------------------------------------------------------------------------------------------------------------


async def ensure_builtins() -> None:
    """Adds the built-ins a database lacks, and brings a stored built-in's description up to the code's when its rules
    are the code's (a description once left out conditions its rules have); rules someone changed stay as they are."""
    async with db.sessions()() as s:
        have = set((await s.execute(select(db.TradingStrategy.id))).scalars().all())
        for key, d in strategies.BUILTINS.items():
            if key not in have:
                sd = strategies.builtin(key)
                row = db.TradingStrategy(id=key, name=sd.name, source="builtin", definition=sd.model_dump(mode="json"))
                s.add(row)
                await add_version(s, row, "the built-in rules")
        trial_ids = set(strategies.TRIAL_IDS)
        for row in (await s.execute(select(db.TradingStrategy).where(db.TradingStrategy.source == "builtin"))).scalars().all():
            if row.id in trial_ids and row.id in have:
                # The strategy trial's rules live in the code (trial.py): a stored one that differs takes the code's as
                # its next version; the earlier versions stay (restorable), and the switch goes OFF, so that no new,
                # unvalidated version ever trades on an old switch (the owner switches it on again). A strategy the owner
                # set back to an earlier version keeps it: the code's rules do not overwrite a restore.
                code = strategies.builtin(row.id).model_dump(mode="json")
                if row.definition != code:
                    last = (await s.execute(select(db.TradingStrategyVersion.why).where(db.TradingStrategyVersion.strategy_id == row.id)
                                            .order_by(db.TradingStrategyVersion.version.desc()).limit(1))).scalar()
                    if (last or "").startswith("restored version"):
                        continue
                    was_on = bool(row.trading)
                    row.definition, row.name = code, code["name"]
                    v = await add_version(s, row, TRIAL_UPGRADE_WHY)
                    row.trading = False
                    if was_on:
                        row.status_note = f"new rules (version {v}): switched off until you switch it on again"
                continue
            if row.id in strategies.BUILTINS and row.id in have:
                text = stale_description(row.id, row.definition)
                if text is not None:
                    row.definition = {**row.definition, "description": text}
        if config.RETIRE_OLD_STRATEGIES:
            await _retire_old(s)
        await s.commit()


TRIAL_UPGRADE_WHY = "the strategy trial's rules, corrected (23 Dec 2026: next-session fills, history kept, sources checked)"
RETIRED = "retired"
RETIRED_NOTE = ("retired on 23 Dec 2026: the Strategies page keeps ATPS (stocks, NIFTY / BANKNIFTY), NIFTY Options 5-Layer and the "
                "strategy trial's eleven")
RETIRE_MARK = "strategies:retired:2026-12-23"  # the owner's own strategies retired once (their ids, to restore them)


async def _retire_old(s) -> None:
    """The owner's decision of 23 Dec 2026 (config.RETIRE_OLD_STRATEGIES): every built-in but the kept ones is retired
    (off, out of the list, never traded), at every start, so a new database does the same; the owner's own strategies
    of before that day are retired once (later ones are not touched). Nothing is deleted: a retired strategy keeps its
    rules, versions and trades (RETIRE_MARK lists the owner's own ones and how they were, to set them back)."""
    keep = set(strategies.KEPT_IDS)
    for row in (await s.execute(select(db.TradingStrategy).where(db.TradingStrategy.source == "builtin"))).scalars().all():
        if row.id not in keep and row.status != RETIRED:
            row.status, row.status_note, row.trading = RETIRED, RETIRED_NOTE, False
    mark = await s.get(db.TradingCache, RETIRE_MARK)
    if mark is None:
        mine = (await s.execute(select(db.TradingStrategy).where(db.TradingStrategy.source != "builtin"))).scalars().all()
        ids = []
        for row in mine:
            if row.status != RETIRED:
                ids.append({"id": row.id, "status": row.status, "trading": row.trading})
                row.status, row.status_note, row.trading = RETIRED, RETIRED_NOTE, False
        s.add(db.TradingCache(key=RETIRE_MARK, value={"at": db.now().isoformat(), "own": ids}))


def is_retired(r: Any) -> bool:
    return getattr(r, "status", None) == RETIRED


def stale_description(key: str, stored) -> Optional[str]:
    """The code's description of built-in `key` when the stored definition has its rules but another description."""
    code = strategies.builtin(key).model_dump(mode="json")
    try:
        mine = strategies.parse(dict(stored or {})).model_dump(mode="json")
    except strategies.StrategyError:
        return None
    if mine.get("description") == code.get("description"):
        return None
    same = {k: v for k, v in mine.items() if k != "description"} == {k: v for k, v in code.items() if k != "description"}
    return code.get("description") if same else None


async def add_version(s, row: db.TradingStrategy, why: str) -> int:
    """Records the strategy's current rules as its next version (in the caller's session; committed with it)."""
    last = (await s.execute(select(func.max(db.TradingStrategyVersion.version)).where(db.TradingStrategyVersion.strategy_id == row.id))).scalar()
    v = int(last or 0) + 1
    s.add(db.TradingStrategyVersion(strategy_id=row.id, version=v, name=row.name, definition=row.definition, why=why[:500]))
    row.version = v
    return v


async def versions(sid: str) -> List[db.TradingStrategyVersion]:
    """Its versions, newest first; a strategy from before versions were kept gets its current rules as version 1."""
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.TradingStrategyVersion).where(db.TradingStrategyVersion.strategy_id == sid)
                                .order_by(db.TradingStrategyVersion.version.desc()))).scalars().all()
        if rows:
            return list(rows)
        row = await s.get(db.TradingStrategy, sid)
        if row is None:
            return []
        await add_version(s, row, "the rules when versions started being kept")
        await s.commit()
        if row.backtest:
            await note_version_backtest(sid, row.definition, row.backtest)
        return list((await s.execute(select(db.TradingStrategyVersion).where(db.TradingStrategyVersion.strategy_id == sid))).scalars().all())


async def note_version_backtest(sid: str, definition: dict, score: dict) -> None:
    """A backtest of a strategy's saved rules is kept with the version those rules are."""
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.TradingStrategyVersion).where(db.TradingStrategyVersion.strategy_id == sid)
                                .order_by(db.TradingStrategyVersion.version.desc()).limit(1))).scalars().all()
        if rows and rows[0].definition == definition:
            rows[0].backtest = clean({k: score.get(k) for k in ("verdict", "why", "trades", "win_rate", "avg_r", "profit_factor", "net_rupees", "max_drawdown_r", "at", "setup")})
            await s.commit()


async def load_strategies(ids: Optional[List[str]] = None) -> Dict[str, db.TradingStrategy]:
    await ensure_builtins()
    async with db.sessions()() as s:
        q = select(db.TradingStrategy)
        if ids is not None:
            q = q.where(db.TradingStrategy.id.in_(ids or [""]))
        return {r.id: r for r in (await s.execute(q)).scalars().all()}


def is_on(r: Any) -> bool:
    """Whether the owner switched this strategy on for the auto traders (Strategies page). Every strategy starts off."""
    return bool(getattr(r, "trading", None))


def is_validated(r: Any) -> bool:
    """Whether its last backtest validated it (unvalidated ones paper-trade at half size, TraderConfig.unvalidated)."""
    return (getattr(r, "backtest", None) or {}).get("verdict") == "validated"


# Shadow monitoring (engine.needs_validation): the would-be trades of the switched-on strategies that may not paper-trade
# on their own, kept apart from the paper portfolio and its trades (newest last, at most SHADOW_KEEP per strategy).
SHADOW_KEY = "governance:shadow:"  # + strategy id
SHADOW_KEEP = 2000
# An index signal's option, priced on the contract's own bars, and the 5m setups behind it (NIFTY Options 5-Layer).
SHADOW_OPTION_FIELDS = ("option_symbol", "option_entry", "option_gross_r", "option_cost_r", "option_exit_reason", "option_exit", "setups")


async def add_shadow_trades(cache: "Cache", sid: str, agent_id: Optional[str], rows: List[dict]) -> None:
    key = SHADOW_KEY + sid
    have = await cache.get(key) or []
    for r in rows:
        have.append({k: r.get(k) for k in ("symbol", "side", "day", "entry_minute", "timeframe", "r", "cost_r", "rr", "exit_reason",
                                             "label_target_first", "regime")}
                    | {k: r[k] for k in SHADOW_OPTION_FIELDS if k in r} | {"agent": agent_id, "version": r.get("version")})
    await cache.put(key, have[-SHADOW_KEEP:])


def shadow_net(r: dict) -> Optional[float]:
    """A would-be trade's result in R after costs: on the option premium when it was priced on the contract's own bars
    (an index signal buys an option), else on the watched price (engine.shadow_outcome already took its costs off)."""
    if r.get("option_gross_r") is not None:
        return float(r["option_gross_r"]) - float(r.get("option_cost_r") or 0)
    return None if r.get("r") is None else float(r["r"])


def shadow_summary(rows: List[dict]) -> dict:
    """The shadow record in R after costs. Each row's r already has its costs taken off (engine.shadow_outcome); an
    option trade priced on its own bars counts on the premium (shadow_net)."""
    net = [x for x in (shadow_net(r) for r in rows) if x is not None]
    wins = [x for x in net if x > 0]
    losses = [-x for x in net if x < 0]
    days = sorted({r.get("day") for r in rows if r.get("day")})
    return {"trades": len(net), "sessions": len(days), "from": days[0] if days else None, "to": days[-1] if days else None,
            "win_rate": round(len(wins) / len(net), 4) if net else None, "avg_net_r": round(sum(net) / len(net), 4) if net else None,
            "total_net_r": round(sum(net), 3) if net else None,
            "profit_factor": round(sum(wins) / sum(losses), 3) if losses and wins else (None if not net else (0.0 if not wins else None)),
            "priced_on_option_premiums": sum(1 for r in rows if r.get("option_gross_r") is not None),
            "note": "Would-be trades of a strategy watched in shadow only: never placed, so no fill, slippage or queue is real. "
                    "In R after the estimated costs (on the option premium where it was priced); not a validation."}


def switch_refusal(r: Any, sd: Optional[strategies.StrategyDef] = None) -> Optional[str]:
    """Why this strategy may not be switched on (None: it may)."""
    if sd is None:
        try:
            sd = strategies.parse(r.definition)
        except strategies.StrategyError as exc:
            return f"its rules do not read ({exc})"
    if is_retired(r):
        return "it is retired (23 Dec 2026: only ATPS, NIFTY Options 5-Layer and the strategy trial's eleven are kept)"
    if sd.own_book:
        return None  # the strategy trial's own paper book, not the auto trader's (app/trading/trial.py)
    if sd.swing:
        return "it holds overnight (a swing strategy), and the risk rules allow no overnight positions"
    return None


async def switched_on() -> List[str]:
    """The strategies the owner switched on for the auto traders, built-ins first in their usual order. The strategy
    trial's (own_book) are not theirs: they trade in their own paper books (trial.py)."""
    rows = await load_strategies()
    order = list(strategies.BUILTINS)
    on = [r for r in rows.values() if is_on(r) and not (r.definition or {}).get("own_book")]
    on.sort(key=lambda r: (r.id not in order, order.index(r.id) if r.id in order else 0, str(r.created_at or "")))
    return [r.id for r in on]


def strategy_out(r: db.TradingStrategy, live: Optional[dict] = None) -> dict:
    sd = None
    err = None
    try:
        sd = strategies.parse(r.definition)
    except strategies.StrategyError as exc:
        err = str(exc)
    bt = r.backtest or {}
    return {
        "id": r.id, "name": r.name, "source": r.source, "status": r.status, "status_note": r.status_note, "definition": r.definition,
        # The owner's switch (Strategies page): on a single-strategy server only switched-on strategies trade.
        "trading": is_on(r), "switch_refusal": switch_refusal(r, sd) if sd is not None else (f"its rules do not read ({err})" if err else None),
        "validated": is_validated(r),
        "markets": markets_mod.of(r),  # where it trades: {"index": "all" | [ids], "stocks": "all" | [symbols]}
        "timeframe": r.definition.get("timeframe"), "instruments": r.definition.get("instruments", "stocks"), "direction": r.definition.get("direction"),
        "description": r.definition.get("description", ""), "rules": sd.rules_text() if sd else None, "live_only": bool(sd and sd.live_only),
        "error": err, "backtest": bt or None, "verdict": bt.get("verdict") if bt else ("live only" if sd and sd.live_only else "not tested"),
        "live": live, "updated_at": r.updated_at.isoformat() if r.updated_at else None, "version": r.version,
        # The predefined library's code and concept (app/intelligence/library.py), and how it uses each intelligence engine.
        "library": _library().get(r.id), "intelligence": dict(sd.intelligence) if sd else {}, "intelligence_tf": sd.intelligence_tf if sd else None,
        # The strategy trial's (app/trading/trial.py): it trades in its own paper book, not in the auto trader.
        "own_book": bool(sd and sd.own_book), "rotation": sd.rotation.model_dump() if sd and sd.rotation else None,
        "trial": sd.trial.model_dump() if sd and sd.trial else None,  # its kind, category, source check and pending items
    }


def _library() -> dict:
    from ..intelligence.library import BY_ID  # here: the intelligence package imports the trading modules

    return BY_ID


# --- learning samples ------------------------------------------------------------------------------------------------------


async def samples(limit: int = 20000) -> List[dict]:
    async with db.sessions()() as s:
        rows = (await s.execute(select(db.TradingSample).order_by(db.TradingSample.created_at.desc()).limit(limit))).scalars().all()
    out = []
    for r in reversed(rows):
        d = dict(r.data)
        d.setdefault("source", r.source)
        d.setdefault("strategy", r.strategy_id)
        d.setdefault("saved_at", db.aware(r.created_at).timestamp() if r.created_at else None)
        out.append(d)
    return out


async def add_samples(rows: List[dict], source: str, strategy_id: str, agent_id: Optional[str] = None, replace_backtest: bool = False) -> None:
    async with db.sessions()() as s:
        if replace_backtest:
            await s.execute(delete(db.TradingSample).where(db.TradingSample.source == "backtest", db.TradingSample.strategy_id == strategy_id))
        for d in rows:
            s.add(db.TradingSample(source=source, agent_id=agent_id, strategy_id=strategy_id, trade_id=d.get("trade_id"), data=clean(d)))
        await s.commit()


def sample_of(t: dict, source: str) -> dict:
    """The learning sample of a backtest trade (the engine builds live ones from the trade row)."""
    keep = ("symbol", "side", "regime", "snapshot", "r", "mfe_r", "mae_r", "entry_minute", "minutes", "path", "cost_r", "reason", "rr", "label_target_first")
    d = {k: t.get(k) for k in keep}
    d["exit_reason"] = t.get("reason")
    d["source"] = source
    if t.get("entry_time"):
        d["day"] = datetime.fromtimestamp(int(t["entry_time"]), timezone(timedelta(hours=5, minutes=30))).date().isoformat()
    if source == "backtest":
        d.pop("path")  # proposals use live and replay paths only; backtests have their own hindsight
    return d
