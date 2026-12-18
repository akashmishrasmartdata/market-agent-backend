"""
Historical Market Data Engine (P3.1).

* Import: the 1-minute and daily bars the outside download kit saved (one file per symbol per month,
  <folder>/<SYMBOL>/<YYYY-MM>.json.gz and <SYMBOL>/1d.json.gz). Those files come from another machine, so they are
  untrusted: an archive is unpacked member by member into a new empty folder (no absolute paths, no "..", no links,
  only the expected file names, size limits, a cap on decompressed size), every file is parsed as plain JSON and every
  bar checked, nothing in them is ever run.
* Cleaning: time order, duplicates, bars outside 09:15-15:30 IST, impossible prices (open/close outside high/low are
  repaired and counted, non-positive or non-finite prices dropped), volume never negative.
* Corporate actions: Upstox's daily bars come adjusted for splits and bonuses (RELIANCE's 1:1 bonus of 28 Oct 2024 is
  already in them); each session of 1-minute bars is scaled to its daily bar when they differ by a split ratio
  (align_to_daily). Splits and bonus issues still found in the daily bars (an overnight drop that matches a split ratio with
  the volume rising by about the same ratio), or listed by the owner in corporate_actions.csv (symbol,ex_date,ratio),
  are adjusted backwards (prices / ratio, volume x ratio). An overnight gap that looks like one but is not confirmed is
  not adjusted: its sessions are marked so no event is taken across it.
* Quality report per symbol: sessions present / expected, bars per session, duplicates, repairs, extreme one-minute
  moves, zero-volume share, months Upstox refused, adjustments.
* Periods (the owner's decision, 17 Dec 2026): train 2024-01-01..2025-06-30, chronological validation
  2025-07-01..2025-12-31, dev (2026, already reviewed in P2: research and development validation only)
  2026-01-01..2026-12-17, forward from 2026-12-18. Store.bars() never returns a bar from the forward period: only
  Store.forward_bars() does, and only for a candidate frozen by forward.freeze() whose files still match their hash.
* Index futures: Upstox gives expired contracts only with Upstox Plus, which the owner does not have, so futures exist
  from Sep 2026 (live contracts) only; 2024-2025 index research uses the Nifty 50 / Bank Nifty index itself (no volume,
  no basis). continuous() joins contracts with back-adjusted rolls when more contracts exist.
* Constituents: Nifty 500 membership in the past is not available here. The universe on each day is point in time by
  liquidity (pit_universe: listed long enough, median traded value of the previous 60 sessions above a floor), from
  today's 496 members: stocks that left the index (or were delisted) before today are missing, so a survivorship bias
  remains and is stated in the reports.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import tarfile
import time
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

IST_OFFSET = 19800
IST = timezone(timedelta(seconds=IST_OFFSET))
OPEN_MIN = 9 * 60 + 15  # 09:15 IST, the first 1-minute bar
CLOSE_MIN = 15 * 60 + 30  # 15:30 IST (the last 1-minute bar starts at 15:29)
SESSION_1M = CLOSE_MIN - OPEN_MIN  # 375 bars in a full session

FORWARD_START = "2026-12-18"
PERIODS: Dict[str, Tuple[str, Optional[str]]] = {
    "train": ("2024-01-01", "2025-06-30"),
    "valid": ("2025-07-01", "2025-12-31"),
    "dev": ("2026-01-01", "2026-12-17"),
    "forward": (FORWARD_START, None),
}
RESEARCH_PERIODS = ("train", "valid", "dev")

# The split / bonus ratios an overnight move is matched against (bonus a:b = (a+b)/b; consolidations below 1).
RATIOS = (1.25, 4 / 3, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 10.0, 20.0, 0.5, 0.2, 0.1)
EXTREME_1M = 0.10  # a one-minute move this large (not at the open) is flagged
MAX_FILE = 64 << 20  # bytes, compressed, one file
MAX_JSON = 32 << 20  # bytes, decompressed, one file (a month of 1-minute bars is about 0.5 MB)
MAX_TOTAL = 40 << 30  # bytes, compressed, a whole archive
MAX_FILES = 200_000
NAME = re.compile(r"^(?:[A-Za-z0-9_.\-]+/)*?(?P<sym>[A-Za-z0-9&_.\-^]{1,40})/(?P<file>\d{4}-\d{2}|1d)\.json\.gz$")
TS_MIN, TS_MAX = 1_400_000_000, 1_900_000_000  # 2014 .. 2030


class DataError(Exception):
    pass


class ForwardDataError(Exception):
    """Research code asked for forward-test bars."""


def ist_midnight(d: str) -> int:
    """The epoch second at 00:00 IST of a yyyy-mm-dd date."""
    y, m, dd = (int(x) for x in d.split("-"))
    return int(datetime(y, m, dd, tzinfo=IST).timestamp())


FORWARD_START_TS = ist_midnight(FORWARD_START)


def period_bounds(name: str) -> Tuple[int, int]:
    """[start, end) epoch seconds of a period; "research" is train + valid + dev."""
    if name == "research":
        return ist_midnight(PERIODS["train"][0]), FORWARD_START_TS
    if name not in PERIODS:
        raise DataError(f"unknown period {name!r} (train, valid, dev, research, forward)")
    a, b = PERIODS[name]
    end = ist_midnight(b) + 86400 if b else 4_000_000_000
    return ist_midnight(a), end


def day_of(ts) -> np.ndarray:
    """IST day number (days since 1970-01-01 in IST)."""
    return (np.asarray(ts, dtype=np.int64) + IST_OFFSET) // 86400


def day_text(d: int) -> str:
    return (date(1970, 1, 1) + timedelta(days=int(d))).isoformat()


def safe_name(sym: str) -> str:
    """A file name for a symbol (M&M -> M%26M, ^NSEI -> %5ENSEI), reversible."""
    return re.sub(r"[^A-Za-z0-9_\-]", lambda m: f"%{ord(m.group()):02X}", sym)


def symbol_of(name: str) -> str:
    return re.sub(r"%([0-9A-F]{2})", lambda m: chr(int(m.group(1), 16)), name)


@dataclass
class Bars:
    """Bars of one instrument, oldest first: t = bar start (epoch s), open, high, low, close, volume."""
    symbol: str
    t: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray  # noqa: E741
    c: np.ndarray
    v: np.ndarray
    minutes: int = 1  # 1440 = daily
    key: str = ""
    bad_days: frozenset = field(default_factory=frozenset)  # sessions with an unexplained split-like gap nearby

    @classmethod
    def from_rows(cls, symbol: str, rows, minutes: int = 1, key: str = "") -> "Bars":
        a = np.asarray(rows, dtype=float).reshape(-1, 6) if len(rows) else np.zeros((0, 6))
        return cls(symbol, a[:, 0].astype(np.int64), a[:, 1].copy(), a[:, 2].copy(), a[:, 3].copy(), a[:, 4].copy(), a[:, 5].copy(), minutes, key)

    @property
    def n(self) -> int:
        return len(self.t)

    @property
    def day(self) -> np.ndarray:
        return day_of(self.t)

    @property
    def minute(self) -> np.ndarray:
        return ((self.t + IST_OFFSET) % 86400) // 60

    def rows(self) -> np.ndarray:
        return np.column_stack([self.t.astype(float), self.o, self.h, self.l, self.c, self.v])

    def take(self, idx) -> "Bars":
        return Bars(self.symbol, self.t[idx], self.o[idx], self.h[idx], self.l[idx], self.c[idx], self.v[idx], self.minutes, self.key, self.bad_days)

    def between(self, start_ts: int, end_ts: int) -> "Bars":
        i, j = np.searchsorted(self.t, [start_ts, end_ts])
        return self.take(slice(int(i), int(j)))


# --- reading and checking the kit's files --------------------------------------------------------------------------------

def _read_json_gz(raw: bytes) -> dict:
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as g:
        data = g.read(MAX_JSON + 1)
    if len(data) > MAX_JSON:
        raise DataError("file too large when unpacked")
    rec = json.loads(data.decode("utf-8"))
    if not isinstance(rec, dict) or not isinstance(rec.get("bars"), list):
        raise DataError("not a bars file")
    return rec


def parse_rows(bars: list) -> np.ndarray:
    """[[t, o, h, l, c, v], ...] -> (n, 6) floats; every row six finite numbers, t a plausible epoch second."""
    if not bars:
        return np.zeros((0, 6))
    if not all(isinstance(r, list) and len(r) == 6 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in r) for r in bars):
        raise DataError("a bar is not six numbers")
    a = np.asarray(bars, dtype=float)
    if not np.isfinite(a).all():
        raise DataError("a bar has a value that is not a number")
    if (a[:, 0] < TS_MIN).any() or (a[:, 0] > TS_MAX).any():
        raise DataError("a bar time is outside 2014-2030")
    return a


def clean(a: np.ndarray, daily: bool = False) -> Tuple[np.ndarray, dict]:
    """Time order, no duplicates (the last copy kept), session minutes only (intraday), positive prices, open/close
    inside high/low (repaired), volume >= 0. Returns the rows and what was done."""
    info = {"rows_in": int(len(a)), "duplicates": 0, "out_of_order": 0, "outside_session": 0, "bad_price": 0, "repaired_ohlc": 0, "negative_volume": 0}
    if not len(a):
        return a, info
    info["out_of_order"] = int((np.diff(a[:, 0]) < 0).sum())
    a = a[np.argsort(a[:, 0], kind="stable")]
    keep = np.r_[a[1:, 0] != a[:-1, 0], True]  # the last of equal times
    info["duplicates"] = int((~keep).sum())
    a = a[keep]
    if not daily:
        m = ((a[:, 0].astype(np.int64) + IST_OFFSET) % 86400) // 60
        inside = (m >= OPEN_MIN) & (m < CLOSE_MIN)
        info["outside_session"] = int((~inside).sum())
        a = a[inside]
    ok = (a[:, 1:5] > 0).all(axis=1)
    info["bad_price"] = int((~ok).sum())
    a = a[ok].copy()
    hi = np.maximum.reduce([a[:, 2], a[:, 1], a[:, 4]])
    lo = np.minimum.reduce([a[:, 3], a[:, 1], a[:, 4]])
    info["repaired_ohlc"] = int(((hi != a[:, 2]) | (lo != a[:, 3])).sum())
    a[:, 2], a[:, 3] = hi, lo
    info["negative_volume"] = int((a[:, 5] < 0).sum())
    a[:, 5] = np.maximum(a[:, 5], 0)
    info["rows_out"] = int(len(a))
    return a, info


# --- corporate actions ---------------------------------------------------------------------------------------------------

def detect_splits(d: np.ndarray, known: Sequence[Tuple[int, float]] = ()) -> Tuple[List[dict], List[int]]:
    """Splits / bonuses in daily rows (t, o, h, l, c, v): the owner's list first (ex-date day number, ratio), then an
    overnight move previous close / open that matches a ratio within 4% with the volume of the next 5 sessions at least
    3/4 of that ratio times the previous 20 sessions' and the rupees traded about the same (a crash does not multiply the
    shares traded). Returns the
    adjustments (day, ratio, how found) and the days of unexplained split-like gaps (moves over 25% overnight)."""
    out: List[dict] = []
    gaps: List[int] = []
    if len(d) < 2:
        return out, gaps
    days = day_of(d[:, 0])
    known_days = {int(k): float(r) for k, r in known}
    for k, r in known_days.items():
        out.append({"day": k, "date": day_text(k), "ratio": r, "how": "owner's list"})
    for i in range(1, len(d)):
        if int(days[i]) in known_days:
            continue
        move = d[i - 1, 4] / d[i, 1]
        if 0.8 < move < 1.25:
            continue
        best = min(RATIOS, key=lambda r: abs(move / r - 1))
        vol_before = np.median(d[max(0, i - 20):i, 5]) if i >= 5 else 0.0
        vol_after = np.median(d[i:i + 5, 5])
        held = abs(d[min(i + 4, len(d) - 1), 4] * best / d[i - 1, 4] - 1) < 0.25  # the new level holds for a week
        # shares traded scale by the ratio (at least 3/4 of it) while the rupees traded stay within 2x either way
        vr = vol_after / vol_before if vol_before > 0 else 0.0
        vol_ok = vol_before > 0 and (vr >= 0.75 * best if best > 1 else vr <= 1.5 * best) and 0.5 <= vr / best <= 2.0
        if abs(move / best - 1) < 0.04 and held and vol_ok:
            out.append({"day": int(days[i]), "date": day_text(days[i]), "ratio": float(best), "how": "found in the bars (price and volume)"})
        else:
            gaps.append(int(days[i]))
    out.sort(key=lambda x: x["day"])
    return out, gaps


def adjust(a: np.ndarray, splits: Sequence[dict]) -> np.ndarray:
    """Prices before each ex-date divided by the ratio, volumes multiplied (the latest prices stay as traded)."""
    if not len(a) or not splits:
        return a
    a = a.copy()
    days = day_of(a[:, 0])
    for s in splits:
        before = days < s["day"]
        a[before, 1:5] /= s["ratio"]
        a[before, 5] *= s["ratio"]
    return a


def align_to_daily(a1: np.ndarray, d1: np.ndarray, tol: float = 0.03) -> Tuple[np.ndarray, List[dict], List[int]]:
    """Upstox's daily bars come adjusted for splits and bonuses; its 1-minute bars may not. Each session's last
    1-minute close is compared with that day's daily close (they differ a little anyway: NSE's close is the average of
    the last 30 minutes): a session off by a split ratio (within 2%) is scaled to the daily bars (prices x factor,
    volume / factor); a session off by more than `tol` for no such reason is returned as unexplained."""
    if not len(a1) or not len(d1):
        return a1, [], []
    days1 = day_of(a1[:, 0])
    dd = day_of(d1[:, 0])
    ud, first = np.unique(days1, return_index=True)
    last = np.r_[first[1:], len(a1)] - 1
    a1 = a1.copy()
    applied: Dict[float, List[int]] = {}
    odd: List[int] = []
    for d, i0, i1 in zip(ud, first, last):
        k = int(np.searchsorted(dd, d))
        if k >= len(dd) or dd[k] != d:
            continue
        f = d1[k, 4] / a1[i1, 4]
        if abs(f - 1) <= tol:
            continue
        r = min(RATIOS, key=lambda x: abs(f * x - 1))
        if abs(f * r - 1) < 0.02:
            a1[i0:i1 + 1, 1:5] /= r
            a1[i0:i1 + 1, 5] *= r
            applied.setdefault(round(r, 4), []).append(int(d))
        else:
            odd.append(int(d))
    notes = [{"ratio": r, "sessions": len(ds), "first": day_text(min(ds)), "last": day_text(max(ds)), "how": "1-minute bars scaled to the adjusted daily bars"}
             for r, ds in applied.items()]
    return a1, notes, odd


def read_actions(path: Optional[str]) -> Dict[str, List[Tuple[int, float]]]:
    """corporate_actions.csv: symbol, ex_date (yyyy-mm-dd), ratio (2 for a 1:1 bonus or a 2-for-1 split)."""
    out: Dict[str, List[Tuple[int, float]]] = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                r = float(row["ratio"])
                if not (0.01 < r < 100):
                    raise ValueError
                out.setdefault(row["symbol"].strip(), []).append((int(day_of(ist_midnight(row["ex_date"].strip()) + 3600)), r))
            except (KeyError, ValueError):
                continue
    return out


# --- import --------------------------------------------------------------------------------------------------------------

def _members(src: str) -> Iterable[Tuple[str, bytes]]:
    """(relative path, bytes) of every regular file of an archive or folder, with the archive checks."""
    total = count = 0

    def check(name: str, size: int) -> None:
        nonlocal total, count
        if name.startswith(("/", "\\")) or ".." in Path(name).parts or ":" in name:
            raise DataError(f"unsafe path in the archive: {name[:80]}")
        if size > MAX_FILE:
            raise DataError(f"{name[:80]} is larger than {MAX_FILE >> 20} MB")
        total += size
        count += 1
        if total > MAX_TOTAL or count > MAX_FILES:
            raise DataError("the archive is larger than expected")

    if os.path.isdir(src):
        root = Path(src)
        for p in sorted(root.rglob("*")):
            if p.is_symlink():
                raise DataError(f"a link in the folder: {p.name}")
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                check(rel, p.stat().st_size)
                yield rel, p.read_bytes()
    elif zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                if (info.external_attr >> 16) & 0o170000 == 0o120000:
                    raise DataError(f"a link in the archive: {info.filename[:80]}")
                check(info.filename, info.compress_size)
                if info.file_size > MAX_FILE:
                    raise DataError(f"{info.filename[:80]} is too large unpacked")
                yield info.filename, z.read(info)
    elif tarfile.is_tarfile(src):
        with tarfile.open(src) as t:
            for m in t:
                if m.isdir():
                    continue
                if not m.isfile():
                    raise DataError(f"not a regular file in the archive: {m.name[:80]}")
                check(m.name, m.size)
                f = t.extractfile(m)
                yield m.name, f.read() if f else b""
    else:
        raise DataError("not a folder, zip or tar archive")


def import_p3(src: str, dest: str, symbols: Dict[str, dict], actions_csv: Optional[str] = None, first_day: str = "2024-01-01") -> dict:
    """Read the kit's files from `src` (an archive or folder; untrusted), keep only the expected symbols' files, check
    and clean every bar, adjust splits, and write one compressed file per symbol (dest/bars/<name>.npz) plus
    dest/quality.json and dest/manifest.json. `symbols`: the kit's todo.json ({symbol: key or {"key": ...}})."""
    dest_p = Path(dest)
    (dest_p / "bars").mkdir(parents=True, exist_ok=True)
    expected = {s: (v if isinstance(v, str) else v.get("key", "")) for s, v in symbols.items()}
    months: Dict[str, List[np.ndarray]] = {}
    daily: Dict[str, np.ndarray] = {}
    refused: Dict[str, List[str]] = {}
    keys: Dict[str, str] = {}
    problems: List[str] = []
    ignored = 0
    for name, raw in _members(src):
        m = NAME.match(name.replace("\\", "/"))
        if not m or m.group("sym") not in expected:
            ignored += 1
            continue
        sym, which = m.group("sym"), m.group("file")
        try:
            rec = _read_json_gz(raw)
            if rec.get("symbol") != sym or (expected[sym] and rec.get("key") not in (expected[sym], None)):
                raise DataError("its symbol or instrument key is not the expected one")
            unit = "1d" if which == "1d" else "1m"
            if rec.get("unit") != unit:
                raise DataError(f"unit {rec.get('unit')!r}, expected {unit}")
            a = parse_rows(rec["bars"])
            if unit == "1m" and len(a):
                y, mo = (int(x) for x in which.split("-"))
                lo = ist_midnight(f"{y:04d}-{mo:02d}-01")
                hi = ist_midnight(f"{y + (mo == 12):04d}-{(mo % 12) + 1:02d}-01")
                if (a[:, 0] < lo).any() or (a[:, 0] >= hi).any():
                    raise DataError("bars outside the file's month")
        except (DataError, ValueError, OSError, EOFError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            problems.append(f"{sym} {which}: {exc}")
            continue
        keys[sym] = str(rec.get("key") or expected[sym])
        if rec.get("refused"):
            refused.setdefault(sym, []).append(which)
        if which == "1d":
            daily[sym] = a
        else:
            months.setdefault(sym, []).append(a)
    actions = read_actions(actions_csv)
    quality: Dict[str, dict] = {}
    manifest: Dict[str, dict] = {}
    first_ts = ist_midnight(first_day)
    for sym in sorted(set(months) | set(daily)):
        a1, info1 = clean(np.concatenate(months.get(sym) or [np.zeros((0, 6))]))
        a1 = a1[a1[:, 0] >= first_ts] if len(a1) else a1
        dd, infod = clean(daily.get(sym, np.zeros((0, 6))), daily=True)
        splits, gaps = detect_splits(dd, actions.get(sym, ())) if len(dd) else ([], [])
        a1, dd = adjust(a1, splits), adjust(dd, splits)
        a1, scaled, odd = align_to_daily(a1, dd)
        gaps = sorted(set(gaps) | set(odd))
        out = dest_p / "bars" / f"{safe_name(sym)}.npz"
        np.savez_compressed(out, m1=a1, d1=dd, gaps=np.asarray(gaps, dtype=np.int64),
                            meta=np.frombuffer(json.dumps({"symbol": sym, "key": keys.get(sym, ""), "splits": splits}).encode(), dtype=np.uint8))
        quality[sym] = {"intraday": info1, "daily": infod, "splits": splits, "intraday_scaled": scaled,
                        "unexplained_gaps": [day_text(g) for g in gaps],
                        "refused_months": sorted(refused.get(sym, []))}
        manifest[sym] = {"file": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "bars_1m": int(len(a1)), "bars_1d": int(len(dd))}
    calendar = _calendar(dest_p, manifest)
    for sym in quality:
        quality[sym].update(_coverage(dest_p, manifest[sym]["file"], calendar))
    missing = sorted(set(expected) - set(manifest))
    summary = {"symbols": len(manifest), "expected": len(expected), "missing": missing, "ignored_files": ignored, "problems": problems,
               "sessions": len(calendar), "first": day_text(min(calendar)) if calendar else None, "last": day_text(max(calendar)) if calendar else None,
               "with_splits": sorted(s for s, q in quality.items() if q["splits"]), "imported_at": int(time.time())}
    (dest_p / "quality.json").write_text(json.dumps({"summary": summary, "symbols": quality}, indent=1))
    (dest_p / "manifest.json").write_text(json.dumps({"files": manifest, "calendar": sorted(calendar)}, indent=1))
    return summary


def _calendar(root: Path, manifest: Dict[str, dict]) -> List[int]:
    """Trading sessions: the days the Nifty 50 index has bars (else days at least half the stocks have bars)."""
    if "^NSEI" in manifest:
        with np.load(root / "bars" / manifest["^NSEI"]["file"]) as z:
            if len(z["m1"]):
                return sorted(int(x) for x in np.unique(day_of(z["m1"][:, 0])))
    seen: Dict[int, int] = {}
    for m in manifest.values():
        with np.load(root / "bars" / m["file"]) as z:
            for d in np.unique(day_of(z["m1"][:, 0])) if len(z["m1"]) else []:
                seen[int(d)] = seen.get(int(d), 0) + 1
    half = max(1, len(manifest) // 2)
    return sorted(d for d, k in seen.items() if k >= half)


def _coverage(root: Path, file: str, calendar: Sequence[int]) -> dict:
    with np.load(root / "bars" / file) as z:
        a = z["m1"]
    if not len(a):
        return {"sessions": 0, "sessions_expected": 0, "bars_per_session_median": 0, "extreme_1m_moves": 0, "zero_volume_share": None, "status": "no bars"}
    days = day_of(a[:, 0])
    present = np.unique(days)
    cal = np.asarray([d for d in calendar if present[0] <= d <= present[-1]])
    per = np.bincount(np.searchsorted(present, days), minlength=len(present))
    ret = np.abs(a[1:, 4] / a[:-1, 4] - 1)
    same_day = days[1:] == days[:-1]
    extreme = int(((ret > EXTREME_1M) & same_day).sum())
    share = float(len(present) / max(len(cal), 1))
    med = int(np.median(per))
    status = "ok" if share >= 0.95 and med >= 300 else "thin" if share >= 0.8 else "bad"
    return {"sessions": int(len(present)), "sessions_expected": int(len(cal)), "session_share": round(share, 4), "bars_per_session_median": med,
            "extreme_1m_moves": extreme, "zero_volume_share": round(float((a[:, 5] <= 0).mean()), 4), "status": status}


# --- reading for research ------------------------------------------------------------------------------------------------

class Store:
    """The imported bars. bars() and daily() never return a bar from 18 Dec 2026 on (the forward test)."""

    def __init__(self, root: str) -> None:
        self.root = Path(root)
        man = json.loads((self.root / "manifest.json").read_text())
        self.files: Dict[str, dict] = man["files"]
        self.calendar: List[int] = [int(d) for d in man.get("calendar", [])]
        q = self.root / "quality.json"
        self.quality: Dict[str, dict] = json.loads(q.read_text())["symbols"] if q.exists() else {}
        self._legacy: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {}

    @classmethod
    def from_legacy(cls, folder: str, symbols: Optional[Sequence[str]] = None) -> "Store":
        """The P2 / Nifty 500 cache (<SYMBOL>.json with 5-minute and daily bars, Dec 2025 - Dec 2026): for building
        and checking the engines only; it is all 2026 (dev) data. Files are read when a symbol is asked for."""
        st = cls.__new__(cls)
        st.root, st.files, st.quality, st._legacy = Path(folder), {}, {}, {}
        for p in sorted(Path(folder).glob("*.json")):
            if symbols and p.stem not in symbols:
                continue
            st.files[p.stem] = {"file": p.name, "legacy": True}
        cal: set = set()
        for sym in (["^NSEI"] if "^NSEI" in st.files else list(st.files)):
            m, _, _, _, _ = st._raw(sym)
            cal |= {int(x) for x in np.unique(day_of(m[:, 0]))} if len(m) else set()
        st.calendar = sorted(cal)
        return st

    @property
    def native_minutes(self) -> int:
        """1 for the imported P3 bars, 5 for the dev cache."""
        return 5 if any(v.get("legacy") for v in self.files.values()) else 1

    def symbols(self, kind: str = "stocks") -> List[str]:
        idx = {"^NSEI", "^INDIAVIX", "^NSEBANK"}
        if kind == "stocks":
            return sorted(s for s in self.files if s not in idx and "FUT_" not in s)
        if kind == "index":
            return sorted(s for s in self.files if s in idx)
        if kind == "futures":
            return sorted(s for s in self.files if "FUT_" in s)
        return sorted(self.files)

    def _raw(self, sym: str) -> Tuple[np.ndarray, np.ndarray, int, List[int], str]:
        if sym not in self.files:
            raise DataError(f"no bars for {sym}")
        if self.files[sym].get("legacy"):
            if sym not in self._legacy:
                rec = json.loads((self.root / self.files[sym]["file"]).read_text())
                m5, _ = clean(parse_rows(rec.get("5m") or []))
                d1, _ = clean(parse_rows(rec.get("1d") or []), daily=True)
                self._legacy = {sym: (m5, d1, 5)}  # one at a time (memory)
            m, d, mins = self._legacy[sym]
            return m, d, mins, [], ""
        with np.load(self.root / "bars" / self.files[sym]["file"]) as z:
            meta = json.loads(bytes(z["meta"]).decode())
            return z["m1"], z["d1"], 1, [int(x) for x in z["gaps"]], meta.get("key", "")

    def bars(self, sym: str, period: str = "research", minutes: int = 1) -> Bars:
        """Intraday bars of a period (research = train + valid + dev), at `minutes` (resampled from the stored ones)."""
        if period == "forward":
            raise ForwardDataError("forward-test bars are read only through forward_bars() for a frozen candidate")
        start, end = period_bounds(period)
        return self._intraday(sym, start, min(end, FORWARD_START_TS), minutes)

    def bars_with_warmup(self, sym: str, period: str, minutes: int = 1, warmup_days: int = 30) -> Bars:
        """A period's bars with `warmup_days` calendar days before it (for indicators); still never forward bars."""
        if period == "forward":
            raise ForwardDataError("forward-test bars are read only through forward_bars() for a frozen candidate")
        start, end = period_bounds(period)
        return self._intraday(sym, start - warmup_days * 86400, min(end, FORWARD_START_TS), minutes)

    def forward_bars(self, sym: str, frozen, minutes: int = 1, warmup_days: int = 30) -> Bars:
        """Forward-test bars (with warm-up before 18 Dec) for a frozen candidate whose files still match their hash."""
        frozen.verify()
        return self._intraday(sym, FORWARD_START_TS - warmup_days * 86400, 4_000_000_000, minutes)

    def _intraday(self, sym: str, start: int, end: int, minutes: int) -> Bars:
        m, _, mins, gaps, key = self._raw(sym)
        a = m[(m[:, 0] >= start) & (m[:, 0] < end)] if len(m) else m
        b = Bars.from_rows(sym, a, mins, key)
        b.bad_days = frozenset(_near(gaps, 3))
        if minutes != mins:
            b = resample(b, minutes)
        return b

    def daily(self, sym: str, end_ts: Optional[int] = None) -> Bars:
        """Daily bars up to (not including) end_ts, never past the forward start."""
        _, d, _, gaps, key = self._raw(sym)
        end = min(end_ts or FORWARD_START_TS, FORWARD_START_TS)
        b = Bars.from_rows(sym, d[d[:, 0] < end] if len(d) else d, 1440, key)
        b.bad_days = frozenset(_near(gaps, 3))
        return b

    def sessions(self, period: str = "research") -> List[int]:
        if period == "forward":
            raise ForwardDataError("forward sessions are read only by forward.py")
        a, b = period_bounds(period)
        lo, hi = day_of(a), day_of(min(b, FORWARD_START_TS) - 1)
        return [d for d in self.calendar if lo <= d <= hi]


def _near(days: Sequence[int], k: int) -> List[int]:
    return [d + i for d in days for i in range(-1, k + 1)]


def resample(b: Bars, minutes: int) -> Bars:
    """Bars of `minutes` from finer ones, aligned to 09:15 IST within each session (open first, close last, high max,
    low min, volume summed; a bucket exists when at least one finer bar does). t = the bucket's start."""
    if minutes == b.minutes or not b.n:
        return Bars(b.symbol, b.t, b.o, b.h, b.l, b.c, b.v, minutes, b.key, b.bad_days)
    if minutes % b.minutes:
        raise DataError(f"cannot make {minutes}-minute bars from {b.minutes}-minute ones")
    day = b.day
    bucket = (b.minute - OPEN_MIN) // minutes
    gid = day * 1000 + bucket
    starts = np.r_[0, np.flatnonzero(np.diff(gid)) + 1]
    ends = np.r_[starts[1:], b.n]
    t = (day[starts] * 86400 - IST_OFFSET + (OPEN_MIN + bucket[starts] * minutes) * 60).astype(np.int64)
    return Bars(b.symbol, t, b.o[starts], np.maximum.reduceat(b.h, starts), np.minimum.reduceat(b.l, starts), b.c[ends - 1],
                np.add.reduceat(b.v, starts), minutes, b.key, b.bad_days)


def continuous(contracts: Sequence[Tuple[Bars, int]], roll_sessions: int = 2) -> Tuple[Bars, np.ndarray, List[dict]]:
    """One futures series from contracts (bars, expiry epoch s), oldest expiry first: the front contract until
    `roll_sessions` sessions before its expiry (or the session its next contract trades more), then the next one.
    Earlier prices are shifted by the gap between the two contracts at the roll (difference adjustment, so rupee
    moves stay right). Returns the series, the contract index of each bar, and the rolls."""
    cs = sorted(contracts, key=lambda x: x[1])
    if not cs:
        raise DataError("no contracts")
    by_day = []
    for b, _ in cs:
        dv: Dict[int, float] = {}
        for d, v in zip(b.day, b.v):
            dv[int(d)] = dv.get(int(d), 0.0) + float(v)
        by_day.append(dv)
    days = sorted(set().union(*[set(x) for x in by_day]))
    choice: Dict[int, int] = {}
    k = 0
    for i, d in enumerate(days):
        while k < len(cs) - 1:
            exp_day = int(day_of(cs[k][1]))
            left = sum(1 for x in days[i:] if x <= exp_day)
            nxt = by_day[k + 1].get(d, 0.0)
            if left <= roll_sessions or nxt > by_day[k].get(d, 0.0) or d > exp_day:
                k += 1
            else:
                break
        if d in by_day[k]:
            choice[d] = k
    parts, which, rolls = [], [], []
    for k, (b, _) in enumerate(cs):
        mask = np.array([choice.get(int(d)) == k for d in b.day], dtype=bool)
        if mask.any():
            parts.append(b.take(mask))
            which.append(np.full(int(mask.sum()), k))
    out_rows = [p.rows() for p in parts]
    for i in range(1, len(parts)):
        new_b = cs[which[i][0]][0]
        t_last = parts[i - 1].t[-1]  # the old contract's last bar in the series
        j = int(np.searchsorted(new_b.t, t_last, side="right")) - 1
        gap = float((new_b.c[j] if j >= 0 else parts[i].o[0]) - parts[i - 1].c[-1])
        for r in out_rows[:i]:
            r[:, 1:5] += gap
        rolls.append({"date": day_text(day_of(parts[i].t[0])), "from": parts[i - 1].symbol, "to": new_b.symbol, "gap": round(gap, 2)})
    rows = np.concatenate(out_rows) if out_rows else np.zeros((0, 6))
    return Bars.from_rows(cs[0][0].symbol.split("_")[0] + "_CONT", rows, cs[0][0].minutes), np.concatenate(which) if which else np.zeros(0, int), rolls


def pit_universe(store: Store, days: Sequence[int], symbols: Optional[Sequence[str]] = None, min_value_cr: float = 5.0,
                 lookback: int = 60, min_history: int = 60) -> Dict[int, List[str]]:
    """The stocks tradable on each day, from information before that day only: at least `min_history` earlier daily
    bars and a median daily traded value (close x volume) over the previous `lookback` sessions of at least
    `min_value_cr` crore rupees."""
    out: Dict[int, List[str]] = {int(d): [] for d in days}
    want = np.asarray(sorted(out), dtype=np.int64)
    for sym in symbols or store.symbols("stocks"):
        d = store.daily(sym)
        if d.n < min_history:
            continue
        dd = d.day
        value = d.c * d.v / 1e7
        for x in want:
            i = int(np.searchsorted(dd, x))  # bars before day x: [0, i)
            if i < min_history:
                continue
            if float(np.median(value[max(0, i - lookback):i])) >= min_value_cr:
                out[int(x)].append(sym)
    return out
