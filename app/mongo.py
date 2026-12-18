"""
MongoDB storage for the models in db.py, used when MONGODB_URL is set (otherwise SQLAlchemy runs them on SQL as
before).

The code reads and writes the database through SQLAlchemy's session API and statements. This module runs those same
statements on MongoDB, so the trading, learning, alert and agent code is identical for both databases:

  a table             a collection of the same name; a row is a document; the primary key is _id, every other column
                      a field of the same name
  values              datetimes as BSON dates in UTC (millisecond precision); dates as "YYYY-MM-DD" strings (sortable,
                      BSON has no date-only type); JSON columns as embedded documents, stored the way a SQL JSON column
                      stores them (string keys, lists for tuples)
  where               a MongoDB filter: == != < <= > >=, in_, not_in, is_(None / True / False), is_not, like 'x%',
                      and_, or_, not_, column against column
  order_by, limit     sort and limit on the server
  count               count_documents on the server
  sum, max, min, avg, coalesce, case, group_by and the one join (schedules + agents): worked out here from the
                      matching documents
  update / delete     update_many / delete_many; rowcount = documents matched / deleted; col + n becomes $inc; columns
                      with onupdate get their new value as in SQL
  unique constraints  unique indexes (a nullable column only where it has a value); a duplicate raises IntegrityError,
                      as SQL does
  ON DELETE CASCADE   a parent's children are deleted with it
  with_for_update     an in-process lock on those documents until the session ends (one backend process; claims that
                      must hold across processes use conditional updates instead, see scheduler.claim_due)

Changes are written when the session flushes: before each query, at flush() and at commit(). There is no
multi-document transaction: what a flush wrote stays even if a later step of the same session fails.
A statement or expression this module does not handle raises NotImplementedError naming it, never a wrong answer.
"""

from __future__ import annotations

import asyncio
import json
import re
import weakref
from datetime import date, datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pymongo import ASCENDING, DESCENDING, AsyncMongoClient, InsertOne, UpdateOne
from pymongo.errors import BulkWriteError, CollectionInvalid, DuplicateKeyError
from sqlalchemy import JSON, Boolean, Date, DateTime, Float, Integer, String, Table, Text
from sqlalchemy.exc import IntegrityError, MultipleResultsFound, NoResultFound
from sqlalchemy.sql import operators as ops
from sqlalchemy.sql.dml import Delete, Update
from sqlalchemy.sql.elements import (
    BinaryExpression,
    BindParameter,
    BooleanClauseList,
    Case,
    Cast,
    ColumnClause,
    False_,
    Grouping,
    Label,
    Null,
    True_,
    UnaryExpression,
)
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.selectable import Join, ScalarSelect, Select

AGGREGATES = {"count", "sum", "max", "min", "avg"}
COMPARE = {ops.eq: "$eq", ops.ne: "$ne", ops.lt: "$lt", ops.le: "$lte", ops.gt: "$gt", ops.ge: "$gte"}
SWAPPED = {ops.eq: ops.eq, ops.ne: ops.ne, ops.lt: ops.gt, ops.le: ops.ge, ops.gt: ops.lt, ops.ge: ops.le}

# The last values written or read for each loaded or saved object (its snapshot): what is compared at flush to find
# the fields that changed. Weak, so objects are forgotten with the code that held them.
_snapshots: "weakref.WeakKeyDictionary[Any, dict]" = weakref.WeakKeyDictionary()


class Unsupported(NotImplementedError):
    def __init__(self, what: str, expr: Any = None) -> None:
        super().__init__(f"MongoDB storage does not handle {what}" + (f": {expr}" if expr is not None else ""))


# --- tables, columns and values -------------------------------------------------------------------------------------


class Models:
    """The tables of db.py, their model classes and the ON DELETE CASCADE links between them."""

    def __init__(self, base) -> None:
        self.tables: Dict[str, Table] = {t.name: t for t in base.metadata.sorted_tables}
        self.classes: Dict[str, type] = {m.local_table.name: m.class_ for m in base.registry.mappers}
        self.children: Dict[str, List[Tuple[str, str]]] = {}
        for t in base.metadata.sorted_tables:
            for fk in t.foreign_keys:
                if (fk.ondelete or "").upper() == "CASCADE":
                    self.children.setdefault(fk.column.table.name, []).append((t.name, fk.parent.name))

    def table(self, t: Any) -> Table:
        return self.tables[t.name]

    def column(self, col: Any):
        """The real Column behind an expression's (annotated) column."""
        return self.tables[col.table.name].c[col.name]


def pk_column(table: Table):
    cols = list(table.primary_key.columns)
    if len(cols) != 1:
        raise Unsupported(f"a primary key of {len(cols)} columns", table.name)
    return cols[0]


def field(col) -> str:
    return "_id" if col.primary_key else col.name


def _utc(v: datetime) -> datetime:
    return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v.astimezone(timezone.utc)


def json_value(v: Any) -> Any:
    """What a SQL JSON column would store and give back: string keys, lists for tuples."""
    return None if v is None else json.loads(json.dumps(v))


def to_bson(col, v: Any) -> Any:
    if v is None:
        return None
    t = col.type
    if isinstance(t, DateTime):
        return _utc(v) if isinstance(v, datetime) else v
    if isinstance(t, Date):
        if isinstance(v, datetime):
            v = v.date()
        return v.isoformat() if isinstance(v, date) else v
    if isinstance(t, JSON):
        return json_value(v)
    return v


def from_bson(col, v: Any) -> Any:
    if v is None:
        return None
    t = col.type
    if isinstance(t, DateTime) and isinstance(v, datetime):
        return _utc(v)
    if isinstance(t, Date) and isinstance(v, str):
        return date.fromisoformat(v)
    return v


def to_doc(table: Table, obj: Any) -> dict:
    return {field(c): to_bson(c, getattr(obj, c.key)) for c in table.columns}


def values_of(table: Table, doc: dict) -> dict:
    return {c.key: from_bson(c, doc.get(field(c))) for c in table.columns}


def _bson_type(col) -> str:
    t = col.type
    if isinstance(t, (String, Text, Date)):
        return "string"
    if isinstance(t, (Integer, Float)):
        return "number"
    if isinstance(t, DateTime):
        return "date"
    if isinstance(t, Boolean):
        return "bool"
    return "object"


# --- expressions -----------------------------------------------------------------------------------------------------


def _inner(e: Any) -> Any:
    """Drops the wrappers that do not change a value: (...), labels, ORM attributes."""
    while True:
        if hasattr(e, "__clause_element__") and not isinstance(e, type):
            inner = e.__clause_element__()
            if inner is e:
                return e
            e = inner
        elif isinstance(e, (Grouping, Label)):
            e = e.element
        else:
            return e


def _is_column(e: Any) -> bool:
    return isinstance(e, ColumnClause) and isinstance(getattr(e, "table", None), Table)


def _param(e: Any) -> Any:
    e = _inner(e)
    if isinstance(e, BindParameter):
        return e.effective_value
    if isinstance(e, Null):
        return None
    if isinstance(e, True_):
        return True
    if isinstance(e, False_):
        return False
    raise Unsupported("this value in a filter", e)


def _like(pattern: str) -> str:
    return "^" + "".join(".*" if ch == "%" else "." if ch == "_" else re.escape(ch) for ch in pattern) + "$"


def _is_aggregate(e: Any) -> bool:
    e = _inner(e)
    if isinstance(e, FunctionElement):
        if e.name in AGGREGATES:
            return True
        return any(_is_aggregate(c) for c in e.clauses.clauses)
    if isinstance(e, (BinaryExpression,)):
        return _is_aggregate(e.left) or _is_aggregate(e.right)
    return False


class Expr:
    """Expressions turned into MongoDB filters (on the server) or worked out here on rows ({table: {column: value}})."""

    def __init__(self, models: Models) -> None:
        self.models = models

    # -- filters on the server --

    def filter(self, e: Any, subs: Optional[Dict[int, List[Any]]] = None) -> dict:
        """subs: the values of the subqueries in it (id of the subquery -> values), run beforehand by the session."""
        if e is None:
            return {}
        e = _inner(e)
        if isinstance(e, BooleanClauseList):
            parts = [self.filter(c, subs) for c in e.clauses]
            parts = [p for p in parts if p]
            if e.operator is ops.and_:
                return {} if not parts else parts[0] if len(parts) == 1 else {"$and": parts}
            if e.operator is ops.or_:
                return {"$or": parts} if parts else {"_id": {"$exists": False}}
            raise Unsupported("this combination", e)
        if isinstance(e, True_):
            return {}
        if isinstance(e, False_):
            return {"_id": {"$exists": False}}
        if isinstance(e, UnaryExpression) and e.operator is ops.inv:
            return {"$nor": [self.filter(e.element, subs)]}
        if _is_column(e):
            return {field(e): True}
        if not isinstance(e, BinaryExpression):
            raise Unsupported("this filter", e)
        left, right, op = _inner(e.left), _inner(e.right), e.operator
        if _is_column(left) and _is_column(right):
            if op not in COMPARE:
                raise Unsupported("this comparison of two columns", e)
            return {"$expr": {COMPARE[op]: [f"${field(left)}", f"${field(right)}"]}}
        if not _is_column(left) and _is_column(right):
            if op not in SWAPPED:
                raise Unsupported("this filter", e)
            left, right, op = right, left, SWAPPED[op]
        if not _is_column(left):
            raise Unsupported("a filter that is not on a column", e)
        col, f = self.models.column(left), field(left)
        if isinstance(right, ScalarSelect) and op in (ops.in_op, ops.not_in_op) and subs is not None and id(right) in subs:
            val = subs[id(right)]
        else:
            val = _param(right)
        if op is ops.is_:
            return {f: None if val is None else val}
        if op is ops.is_not:
            return {f: {"$ne": val}}
        if op is ops.eq:
            return {f: to_bson(col, val)}
        if op is ops.ne:
            return {f: {"$nin": [to_bson(col, val), None]}}  # SQL: a NULL is never "different"
        if op in COMPARE:
            return {f: {COMPARE[op]: to_bson(col, val)}}
        if op is ops.in_op:
            return {f: {"$in": [to_bson(col, v) for v in val or []]}}
        if op is ops.not_in_op:
            return {f: {"$nin": [to_bson(col, v) for v in val or []] + [None]}}
        if op is ops.like_op:
            return {f: {"$regex": _like(val)}}
        if op is ops.not_like_op:
            return {f: {"$not": re.compile(_like(val))}}
        raise Unsupported(f"the operator {getattr(op, '__name__', op)}", e)

    def sort(self, clauses: Sequence[Any]) -> Optional[List[Tuple[str, int]]]:
        """[(field, direction)] on the server, or None when some ordering must be worked out here."""
        out = []
        for c in clauses:
            c, direction = _inner(c), ASCENDING
            if isinstance(c, UnaryExpression) and c.modifier in (ops.desc_op, ops.asc_op):
                direction = DESCENDING if c.modifier is ops.desc_op else ASCENDING
                c = _inner(c.element)
            if not _is_column(c):
                return None
            out.append((field(c), direction))
        return out

    # -- worked out here --

    def value(self, e: Any, row: Dict[str, dict]) -> Any:
        e = _inner(e)
        if _is_column(e):
            return row[e.table.name].get(e.key)
        if isinstance(e, (BindParameter, Null, True_, False_)):
            return _param(e)
        if isinstance(e, Cast):
            return self.value(e.clause, row)
        if isinstance(e, BooleanClauseList):
            vals = [self.value(c, row) for c in e.clauses]
            if e.operator is ops.and_:
                return all(vals)
            if e.operator is ops.or_:
                return any(vals)
            raise Unsupported("this combination", e)
        if isinstance(e, UnaryExpression):
            if e.operator is ops.inv:
                return not self.value(e.element, row)
            if e.modifier in (ops.desc_op, ops.asc_op):
                return self.value(e.element, row)
            raise Unsupported("this expression", e)
        if isinstance(e, Case):
            for cond, result in e.whens:
                if self.value(cond, row):
                    return self.value(result, row)
            return None if e.else_ is None else self.value(e.else_, row)
        if isinstance(e, BinaryExpression):
            op = e.operator
            a = self.value(e.left, row)
            if op in (ops.in_op, ops.not_in_op):
                vals = _param(e.right) or []
                return a is not None and ((a in vals) == (op is ops.in_op))
            b = self.value(e.right, row)
            if op is ops.is_:
                return a is b if b is None or isinstance(b, bool) else a == b
            if op is ops.is_not:
                return a is not b if b is None or isinstance(b, bool) else a != b
            if a is None or b is None:
                return None if op in (ops.add, ops.sub, ops.mul, ops.truediv) else False  # SQL NULL
            if op in (ops.like_op, ops.not_like_op):
                hit = re.match(_like(b), str(a)) is not None
                return hit if op is ops.like_op else not hit
            fn = {ops.eq: lambda: a == b, ops.ne: lambda: a != b, ops.lt: lambda: a < b, ops.le: lambda: a <= b, ops.gt: lambda: a > b,
                  ops.ge: lambda: a >= b, ops.add: lambda: a + b, ops.sub: lambda: a - b, ops.mul: lambda: a * b, ops.truediv: lambda: a / b}.get(op)
            if fn is None:
                raise Unsupported(f"the operator {getattr(op, '__name__', op)}", e)
            return fn()
        if isinstance(e, FunctionElement):
            raise Unsupported("a function outside an aggregate query", e)
        raise Unsupported("this expression", e)

    def aggregate(self, e: Any, rows: List[Dict[str, dict]]) -> Any:
        e = _inner(e)
        if isinstance(e, FunctionElement):
            args = list(e.clauses.clauses)
            name = e.name
            if name == "count":
                if not args or (isinstance(_inner(args[0]), ColumnClause) and _inner(args[0]).name == "*"):
                    return len(rows)
                return sum(1 for r in rows if self.value(args[0], r) is not None)
            if name in ("sum", "max", "min", "avg"):
                vals = [v for v in (self.value(args[0], r) for r in rows) if v is not None]
                if not vals:
                    return None
                return {"sum": sum, "max": max, "min": min, "avg": lambda xs: sum(xs) / len(xs)}[name](vals)
            if name == "coalesce":
                for a in args:
                    v = self.aggregate(a, rows)
                    if v is not None:
                        return v
                return None
            raise Unsupported(f"the function {name}", e)
        if isinstance(e, BinaryExpression) and _is_aggregate(e):
            a, b = self.aggregate(e.left, rows), self.aggregate(e.right, rows)
            if a is None or b is None:
                return None
            fn = {ops.add: lambda: a + b, ops.sub: lambda: a - b, ops.mul: lambda: a * b, ops.truediv: lambda: a / b}.get(e.operator)
            if fn is None:
                raise Unsupported("this aggregate expression", e)
            return fn()
        if isinstance(e, (BindParameter, Null, True_, False_)):
            return _param(e)
        return self.value(e, rows[0]) if rows else None


def _sort_rows(items: List[Any], keys: List[Tuple[Any, bool]]) -> List[Any]:
    """Sorts by several keys (key function, descending), NULLs last going up and first going down (as PostgreSQL)."""
    for key, desc in reversed(keys):
        # (is NULL, value): going up the NULLs come last; reversed (going down) they come first
        items.sort(key=lambda it, key=key: (key(it) is None, key(it)), reverse=desc)
    return items


# --- results ----------------------------------------------------------------------------------------------------------


class ScalarResult:
    def __init__(self, values: List[Any]) -> None:
        self._values = values

    def all(self) -> List[Any]:
        return list(self._values)

    def first(self) -> Any:
        return self._values[0] if self._values else None

    def one(self) -> Any:
        if len(self._values) != 1:
            raise (NoResultFound if not self._values else MultipleResultsFound)(f"expected one row, got {len(self._values)}")
        return self._values[0]

    def one_or_none(self) -> Any:
        if len(self._values) > 1:
            raise MultipleResultsFound(f"expected at most one row, got {len(self._values)}")
        return self._values[0] if self._values else None

    def unique(self) -> "ScalarResult":
        seen, out = set(), []
        for v in self._values:
            if id(v) not in seen:
                seen.add(id(v))
                out.append(v)
        return ScalarResult(out)

    def __iter__(self):
        return iter(self._values)


class Result:
    def __init__(self, rows: Optional[List[tuple]] = None, rowcount: int = -1) -> None:
        self._rows = rows or []
        self.rowcount = rowcount

    def scalars(self) -> ScalarResult:
        return ScalarResult([r[0] for r in self._rows])

    def all(self) -> List[tuple]:
        return list(self._rows)

    def first(self) -> Optional[tuple]:
        return self._rows[0] if self._rows else None

    def one(self) -> tuple:
        return ScalarResult(self._rows).one()

    def one_or_none(self) -> Optional[tuple]:
        return ScalarResult(self._rows).one_or_none()

    def scalar_one(self) -> Any:
        return self.one()[0]

    def scalar_one_or_none(self) -> Any:
        row = self.one_or_none()
        return None if row is None else row[0]

    def scalar(self) -> Any:
        return self._rows[0][0] if self._rows else None

    def __iter__(self):
        return iter(self._rows)


# --- the session --------------------------------------------------------------------------------------------------


def _integrity(exc: Exception) -> IntegrityError:
    return IntegrityError("MongoDB write", {}, exc)


def _duplicate(exc: BulkWriteError) -> bool:
    return any(err.get("code") == 11000 for err in (exc.details or {}).get("writeErrors", []))


class MongoSession:
    """What the code uses of SQLAlchemy's AsyncSession, on MongoDB (see the module docstring)."""

    def __init__(self, store: "MongoStore") -> None:
        self.store = store
        self.models = store.models
        self.expr = Expr(store.models)
        self._identity: Dict[Tuple[str, Any], Any] = {}
        self._new: List[Any] = []
        self._deleted: List[Any] = []
        self._held: List[asyncio.Lock] = []

    async def __aenter__(self) -> "MongoSession":
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.close()

    # -- objects --

    def _key(self, obj: Any) -> Tuple[str, Any]:
        table = obj.__table__
        return table.name, getattr(obj, pk_column(table).key)

    def _load(self, cls: type, values: dict) -> Any:
        table = cls.__table__
        key = (table.name, values[pk_column(table).key])
        obj = self._identity.get(key)
        if obj is None:
            obj = cls(**values)
            _snapshots[obj] = to_doc(table, obj)
            self._identity[key] = obj
        return obj

    def add(self, obj: Any) -> None:
        if obj in _snapshots:  # saved before (maybe in another session): changes become an update
            self._identity[self._key(obj)] = obj
        elif not any(o is obj for o in self._new):
            self._new.append(obj)

    def add_all(self, objs: Iterable[Any]) -> None:
        for o in objs:
            self.add(o)

    async def delete(self, obj: Any) -> None:
        if any(o is obj for o in self._new):
            self._new = [o for o in self._new if o is not obj]
        else:
            self._deleted.append(obj)

    async def get(self, cls: type, pk: Any) -> Any:
        await self._autoflush()
        table = cls.__table__
        obj = self._identity.get((table.name, pk))
        if obj is not None:
            return obj
        doc = await self.store.coll(table.name).find_one({"_id": to_bson(pk_column(table), pk)})
        return None if doc is None else self._load(cls, values_of(table, doc))

    async def refresh(self, obj: Any) -> None:
        table = obj.__table__
        doc = await self.store.coll(table.name).find_one({"_id": to_bson(pk_column(table), getattr(obj, pk_column(table).key))})
        if doc is None:
            raise NoResultFound(f"{table.name} {getattr(obj, pk_column(table).key)} no longer exists")
        for k, v in values_of(table, doc).items():
            setattr(obj, k, v)
        _snapshots[obj] = to_doc(table, obj)

    # -- writing --

    def _defaults(self, obj: Any, table: Table) -> None:
        for c in table.columns:
            if getattr(obj, c.key) is None and c.default is not None:
                setattr(obj, c.key, c.default.arg(None) if c.default.is_callable else c.default.arg)

    async def _autoflush(self) -> None:
        if self._new or self._deleted or any(self._changes(o) for o in self._identity.values()):
            await self.flush()

    def _changes(self, obj: Any) -> dict:
        snap = _snapshots.get(obj)
        if snap is None:
            return {}
        now = to_doc(obj.__table__, obj)
        return {k: v for k, v in now.items() if k != "_id" and snap.get(k, ...) != v}

    async def flush(self) -> None:
        writes: Dict[str, list] = {}
        saved: List[Any] = []
        for obj in self._new:
            table = obj.__table__
            self._defaults(obj, table)
            writes.setdefault(table.name, []).append(InsertOne(to_doc(table, obj)))
            saved.append(obj)
        deleted = {id(o) for o in self._deleted}
        for obj in list(self._identity.values()):
            if id(obj) in deleted:
                continue
            diff = self._changes(obj)
            if not diff:
                continue
            table = obj.__table__
            for c in table.columns:  # onupdate (updated_at), unless set by the code itself
                if c.onupdate is not None and field(c) not in diff:
                    setattr(obj, c.key, c.onupdate.arg(None) if c.onupdate.is_callable else c.onupdate.arg)
            diff = self._changes(obj)
            writes.setdefault(table.name, []).append(UpdateOne({"_id": to_bson(pk_column(table), getattr(obj, pk_column(table).key))}, {"$set": diff}))
            saved.append(obj)
        for name, ops_ in writes.items():
            try:
                await self.store.coll(name).bulk_write(ops_, ordered=True)
            except BulkWriteError as exc:
                if _duplicate(exc):
                    raise _integrity(exc) from exc
                raise
        for obj in saved:
            _snapshots[obj] = to_doc(obj.__table__, obj)
            self._identity[self._key(obj)] = obj
        self._new = []
        by_table: Dict[str, list] = {}
        for obj in self._deleted:
            by_table.setdefault(obj.__table__.name, []).append(to_bson(pk_column(obj.__table__), getattr(obj, pk_column(obj.__table__).key)))
            self._identity.pop(self._key(obj), None)
            _snapshots.pop(obj, None)
        self._deleted = []
        for name, ids in by_table.items():
            await self.store.delete_ids(name, ids)

    async def commit(self) -> None:
        await self.flush()

    async def rollback(self) -> None:
        """Forgets what was not written yet; loaded objects go back to their last saved values."""
        self._new, self._deleted = [], []
        for obj in self._identity.values():
            snap = _snapshots.get(obj)
            if snap is not None:
                for k, v in values_of(obj.__table__, snap).items():
                    setattr(obj, k, v)

    async def close(self) -> None:
        for lock in self._held:
            if lock.locked():
                lock.release()
        self._held = []
        self._identity, self._new, self._deleted = {}, [], []

    # -- statements --

    async def execute(self, stmt: Any, params: Any = None) -> Result:
        if params:
            raise Unsupported("statement parameters")
        await self._autoflush()
        if isinstance(stmt, Select):
            return await self._select(stmt)
        if isinstance(stmt, Update):
            return await self._update(stmt)
        if isinstance(stmt, Delete):
            return await self._delete(stmt)
        raise Unsupported(f"a {type(stmt).__name__} statement", stmt)

    async def scalar(self, stmt: Any) -> Any:
        return (await self.execute(stmt)).scalar()

    async def scalars(self, stmt: Any) -> ScalarResult:
        return (await self.execute(stmt)).scalars()

    async def _where(self, clause: Any) -> dict:
        """The MongoDB filter of a WHERE clause; its subqueries (x IN (SELECT ...)) are run first."""
        subs: Dict[int, List[Any]] = {}
        todo = [clause] if clause is not None else []
        while todo:
            e = todo.pop()
            if isinstance(e, ScalarSelect):
                subs[id(e)] = [row[0] for row in (await self._select(e.element)).all()]
                continue
            todo.extend(e.get_children())
        return self.expr.filter(clause, subs)

    async def _select(self, stmt: Select) -> Result:
        descs = stmt.column_descriptions
        exprs = [d["expr"] for d in descs]
        entity = [isinstance(e, type) and hasattr(e, "__table__") for e in exprs]
        froms = stmt.get_final_froms()
        group = list(stmt._group_by_clauses)
        order = list(stmt._order_by_clauses)
        limit, offset = stmt._limit, stmt._offset
        aggregate = bool(group) or any(_is_aggregate(e) for e, ent in zip(exprs, entity) if not ent)
        if len(froms) != 1:
            raise Unsupported(f"a query over {len(froms)} tables", stmt)
        if isinstance(froms[0], Join):
            return self._finish(await self._join_rows(froms[0], stmt.whereclause), exprs, entity, group, order, limit, offset, aggregate)
        if not isinstance(froms[0], Table):
            raise Unsupported("this FROM", froms[0])
        table = self.models.table(froms[0])
        coll = self.store.coll(table.name)
        flt = await self._where(stmt.whereclause)
        if aggregate and not group and len(exprs) == 1:
            e = _inner(exprs[0])
            if isinstance(e, FunctionElement) and e.name == "count" and (not e.clauses.clauses or getattr(_inner(e.clauses.clauses[0]), "name", "") == "*"):
                return Result([(await coll.count_documents(flt),)])
        sort = self.expr.sort(order)
        server_order = not aggregate and sort is not None
        if stmt._for_update_arg is not None:
            flt = await self._lock(table, flt, sort, limit if server_order else None, stmt._for_update_arg.skip_locked)
        kwargs: Dict[str, Any] = {}
        if server_order:
            if sort:
                kwargs["sort"] = sort
            if offset:
                kwargs["skip"] = offset
            if limit:
                kwargs["limit"] = limit
        docs = [d async for d in coll.find(flt, **kwargs)]
        rows = [{table.name: values_of(table, d)} for d in docs]
        if server_order:
            return Result([tuple(self._load(e, r[table.name]) if ent else self.expr.value(e, r) for e, ent in zip(exprs, entity)) for r in rows])
        return self._finish(rows, exprs, entity, group, order, limit, offset, aggregate)

    def _finish(self, rows: List[Dict[str, dict]], exprs, entity, group, order, limit, offset, aggregate) -> Result:
        """Grouping, aggregates, ordering and limits worked out here."""
        if aggregate:
            if group:
                buckets: Dict[tuple, list] = {}
                for r in rows:
                    buckets.setdefault(tuple(repr(self.expr.value(g, r)) for g in group), []).append(r)
                groups = list(buckets.values())
            else:
                groups = [rows]  # an aggregate without GROUP BY is always one row
            if any(entity):
                raise Unsupported("a whole row next to an aggregate")
            items = [(g, tuple(self.expr.aggregate(e, g) for e in exprs)) for g in groups]
            keys = [(lambda it, c=c: self.expr.aggregate(_unwrap_order(c), it[0]), _is_desc(c)) for c in order]
            items = _sort_rows(items, keys)
            out = [row for _, row in items]
        else:
            keys = [(lambda r, c=c: self.expr.value(_unwrap_order(c), r), _is_desc(c)) for c in order]
            rows = _sort_rows(list(rows), keys)
            out = [tuple(self._load(e, r[e.__table__.name]) if ent else self.expr.value(e, r) for e, ent in zip(exprs, entity)) for r in rows]
        if offset:
            out = out[offset:]
        if limit is not None:
            out = out[:limit]
        return Result(out)

    async def _join_rows(self, join: Join, where: Any) -> List[Dict[str, dict]]:
        """An inner join of two tables on equal columns, worked out here (used for small tables only)."""
        if not isinstance(join.left, Table) or not isinstance(join.right, Table) or join.isouter:
            raise Unsupported("this join", join)
        left, right = self.models.table(join.left), self.models.table(join.right)
        lrows = [values_of(left, d) async for d in self.store.coll(left.name).find({})]
        rrows = [values_of(right, d) async for d in self.store.coll(right.name).find({})]
        out = []
        for lv in lrows:
            for rv in rrows:
                row = {left.name: lv, right.name: rv}
                if self.expr.value(join.onclause, row) and (where is None or self.expr.value(where, row)):
                    out.append(row)
        return out

    async def _lock(self, table: Table, flt: dict, sort, limit, skip_locked: bool) -> dict:
        """with_for_update: takes this process's lock on each matching document (skip_locked: leaves the busy ones),
        then the documents are read again so they are current."""
        coll = self.store.coll(table.name)
        kwargs: Dict[str, Any] = {"projection": {"_id": 1}}
        if sort:
            kwargs["sort"] = sort
        if limit:
            kwargs["limit"] = limit
        ids = [d["_id"] async for d in coll.find(flt, **kwargs)]
        got = []
        for i in ids:
            lock = self.store.lock(table.name, i)
            if lock in self._held:
                got.append(i)
                continue
            if skip_locked and lock.locked():
                continue
            await lock.acquire()
            self._held.append(lock)
            got.append(i)
        return {"$and": [flt, {"_id": {"$in": got}}]} if flt else {"_id": {"$in": got}}

    async def _update(self, stmt: Update) -> Result:
        table = self.models.table(stmt.table)
        sets: Dict[str, Any] = {}
        incs: Dict[str, Any] = {}
        given = set()
        for k, v in stmt._values.items():
            col = table.c[getattr(k, "key", k)]
            given.add(col.name)
            v = _inner(v)
            if isinstance(v, (BindParameter, Null, True_, False_)):
                sets[field(col)] = to_bson(col, _param(v))
            elif isinstance(v, BinaryExpression) and v.operator in (ops.add, ops.sub) and _is_column(_inner(v.left)) and _inner(v.left).name == col.name:
                n = _param(v.right)
                incs[field(col)] = n if v.operator is ops.add else -n
            else:
                raise Unsupported("this value in an UPDATE", v)
        for c in table.columns:
            if c.onupdate is not None and c.name not in given:
                sets[field(c)] = to_bson(c, c.onupdate.arg(None) if c.onupdate.is_callable else c.onupdate.arg)
        change: Dict[str, Any] = {}
        if sets:
            change["$set"] = sets
        if incs:
            change["$inc"] = incs
        if not change:
            return Result(rowcount=0)
        try:
            res = await self.store.coll(table.name).update_many(await self._where(stmt.whereclause), change)
        except DuplicateKeyError as exc:
            raise _integrity(exc) from exc
        return Result(rowcount=res.matched_count)

    async def _delete(self, stmt: Delete) -> Result:
        table = self.models.table(stmt.table)
        flt = await self._where(stmt.whereclause)
        if self.models.children.get(table.name):
            ids = [d["_id"] async for d in self.store.coll(table.name).find(flt, projection={"_id": 1})]
            return Result(rowcount=await self.store.delete_ids(table.name, ids))
        res = await self.store.coll(table.name).delete_many(flt)
        return Result(rowcount=res.deleted_count)


def _unwrap_order(c: Any) -> Any:
    c = _inner(c)
    if isinstance(c, UnaryExpression) and c.modifier in (ops.desc_op, ops.asc_op):
        return c.element
    return c


def _is_desc(c: Any) -> bool:
    c = _inner(c)
    return isinstance(c, UnaryExpression) and c.modifier is ops.desc_op


# --- the connection -------------------------------------------------------------------------------------------------


class MongoStore:
    """The connection. An AsyncMongoClient only works on the event loop it was made on, so there is one per loop (the
    server has one loop; tests and scripts may run several)."""

    def __init__(self, url: str, default_db: str, base) -> None:
        self.url, self.default_db = url, default_db
        self.models = Models(base)
        self._clients: Dict[Any, AsyncMongoClient] = {}
        self._locks: Dict[Tuple[Any, str, Any], asyncio.Lock] = {}
        self.setup: Optional[Dict[str, Any]] = None  # what init() found and made (shown by /health)

    @property
    def client(self) -> AsyncMongoClient:
        loop = asyncio.get_running_loop()
        c = self._clients.get(loop)
        if c is None:
            for old in [k for k in self._clients if k.is_closed()]:
                del self._clients[old]
            c = self._clients[loop] = AsyncMongoClient(
                self.url, tz_aware=True, tzinfo=timezone.utc, serverSelectionTimeoutMS=15000, appname="market-agent"
            )
        return c

    @property
    def db(self):
        return self.client.get_default_database(default=self.default_db)

    def coll(self, name: str):
        return self.db[name]

    def lock(self, table: str, _id: Any) -> asyncio.Lock:
        return self._locks.setdefault((asyncio.get_running_loop(), table, _id), asyncio.Lock())

    def session(self) -> MongoSession:
        return MongoSession(self)

    async def delete_ids(self, table: str, ids: List[Any]) -> int:
        """Deletes these documents and, first, their ON DELETE CASCADE children."""
        if not ids:
            return 0
        for child, fk in self.models.children.get(table, []):
            kids = [d["_id"] async for d in self.coll(child).find({fk: {"$in": ids}}, projection={"_id": 1})]
            await self.delete_ids(child, kids)
        res = await self.coll(table).delete_many({"_id": {"$in": ids}})
        return res.deleted_count

    async def init(self) -> Dict[str, Any]:
        """Makes sure the database is there, then its indexes. MongoDB keeps no empty database: one that holds no
        collection does not exist yet. So this checks the database's collections, makes every missing one (which
        makes the database itself when it is new) and then the indexes for the models' indexes and unique
        constraints. Returns what it found and made, also kept in self.setup."""
        have = set(await self.db.list_collection_names())
        made: List[str] = []
        for name in self.models.tables:
            if name in have:
                continue
            try:
                await self.db.create_collection(name)
            except CollectionInvalid:  # another start of the backend made it meanwhile
                pass
            made.append(name)
        for table in self.models.tables.values():
            coll = self.coll(table.name)
            specs = []
            for idx in table.indexes:
                specs.append((idx.name, list(idx.columns), bool(idx.unique)))
            for con in table.constraints:
                cols = list(getattr(con, "columns", []))
                if con.__class__.__name__ == "UniqueConstraint" and cols:
                    specs.append((con.name or f"uq_{table.name}_{'_'.join(c.name for c in cols)}", cols, True))
            for name, cols, unique in specs:
                if any(c.primary_key for c in cols) and len(cols) == 1:
                    continue
                kwargs: Dict[str, Any] = {"name": name}
                if unique:
                    kwargs["unique"] = True
                    nullable = [c for c in cols if c.nullable]
                    if nullable:
                        kwargs["partialFilterExpression"] = {field(c): {"$type": _bson_type(c)} for c in nullable}
                await coll.create_index([(field(c), ASCENDING) for c in cols], **kwargs)
        self.setup = {
            "database": self.db.name,
            "existed": bool(have),  # false = the database was made by this start
            "collections": len(self.models.tables),
            "made_now": made,
        }
        return self.setup

    async def ping(self) -> None:
        await self.client.admin.command("ping")

    async def drop_all(self) -> None:
        for name in self.models.tables:
            await self.coll(name).drop()

    async def close(self) -> None:
        """Closes this loop's client (the clients of loops that have ended are only let go)."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        c = self._clients.pop(loop, None)
        if c is not None:
            await c.close()
        self._clients.clear()
        self._locks.clear()
