"""
Custom indicators as formulas over the catalog: a strategy operand {"formula": "(ema(9) - ema(21)) / atr(14) * 100"}.

What a formula may hold (nothing else is accepted; there is no eval):
  numbers; price fields (close, open, high, low, volume, hl2, hlc3, ohlc4); + - * / and brackets;
  any catalog indicator called by its key, numbers in the order of its parameters or by name, plus out="..." for
  another output: ema(9), rsi(14), atr(14), vwap(), macd(12, 26, 9, out="hist"), bbands(20, 2, out="upper"),
  ema(20, source="hl2");
  helpers: abs(x), max(a, b), min(a, b), prev(x, n) (n bars ago), change(x, n) (x minus n bars ago),
  avg(x, n) (mean of the last n bars), highest(x, n), lowest(x, n), sum(x, n).
Every value at a bar uses that bar and earlier ones only, like the indicators themselves.
"""

from __future__ import annotations

import ast
from functools import lru_cache
from typing import List, Tuple

import numpy as np
import pandas as pd

from .indicators import REGISTRY, Frame

PRICE = ("close", "open", "high", "low", "volume", "hl2", "hlc3", "ohlc4")
HELPERS = {"abs": 1, "max": 2, "min": 2, "prev": 2, "change": 2, "avg": 2, "highest": 2, "lowest": 2, "sum": 2}
MAX_LEN = 400
MAX_NODES = 80
OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}


class FormulaError(ValueError):
    pass


def _num(node: ast.AST, what: str) -> float:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_num(node.operand, what)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    raise FormulaError(f"{what} must be a plain number")


def _build(node: ast.AST, count: List[int]) -> tuple:
    count[0] += 1
    if count[0] > MAX_NODES:
        raise FormulaError(f"the formula is too long (at most {MAX_NODES} parts)")
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return ("num", float(node.value))
        raise FormulaError(f"{node.value!r} is not a number")
    if isinstance(node, ast.Name):
        if node.id in PRICE:
            return ("price", node.id)
        if node.id in REGISTRY:
            return _indicator(node.id, [], [], count)
        raise FormulaError(f"unknown name {node.id!r}: use a price field ({', '.join(PRICE)}) or an indicator such as ema(20)")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = _build(node.operand, count)
        return ("neg", inner) if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.BinOp):
        op = OPS.get(type(node.op))
        if op is None:
            raise FormulaError("only + - * / are allowed")
        return ("bin", op, _build(node.left, count), _build(node.right, count))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise FormulaError("call an indicator or a helper by its name, e.g. ema(9) or avg(close, 5)")
        name = node.func.id
        if name in HELPERS:
            if node.keywords:
                raise FormulaError(f"{name}() takes no named values")
            want = HELPERS[name]
            if len(node.args) != want:
                raise FormulaError(f"{name}() takes {want} value{'s' if want > 1 else ''}")
            if name in ("abs",):
                return ("fn", name, [_build(node.args[0], count)], 0)
            if name in ("max", "min"):
                return ("fn", name, [_build(node.args[0], count), _build(node.args[1], count)], 0)
            n = _num(node.args[1], f"{name}()'s bar count")
            if not (1 <= n <= 500) or n != int(n):
                raise FormulaError(f"{name}()'s bar count is a whole number from 1 to 500")
            return ("fn", name, [_build(node.args[0], count)], int(n))
        if name in REGISTRY:
            return _indicator(name, node.args, node.keywords, count)
        raise FormulaError(f"unknown indicator or helper {name!r}")
    raise FormulaError("only numbers, price fields, indicators, helpers and + - * / are allowed")


def _indicator(key: str, args, keywords, count: List[int]) -> tuple:
    spec = REGISTRY[key]
    params: dict = {}
    numeric = [p for p in spec.params if not p.choices]
    if len(args) > len(numeric):
        raise FormulaError(f"{key}() takes at most {len(numeric)} number{'s' if len(numeric) != 1 else ''} ({', '.join(p.name for p in numeric) or 'none'})")
    for p, a in zip(numeric, args):
        params[p.name] = _num(a, f"{key}()'s {p.name}")
    out = None
    for kw in keywords:
        if kw.arg == "out":
            if not (isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)):
                raise FormulaError(f'{key}(): out is a name in quotes, e.g. out="hist"')
            out = kw.value.value
            continue
        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            params[kw.arg] = kw.value.value
        else:
            params[kw.arg] = _num(kw.value, f"{key}()'s {kw.arg}")
    try:
        params = spec.resolve(params)
    except ValueError as exc:
        raise FormulaError(str(exc)) from None
    outs = [o for o, _ in spec.outputs]
    out = out or outs[0]
    if out not in outs:
        raise FormulaError(f"{key}() has no output {out!r} (it has {', '.join(outs)})")
    return ("ind", key, tuple(sorted(params.items())), out)


@lru_cache(maxsize=512)
def compile_formula(text: str) -> tuple:
    """The formula's checked tree; FormulaError with a plain reason when it is not allowed."""
    text = (text or "").strip()
    if not text:
        raise FormulaError("the formula is empty")
    if len(text) > MAX_LEN:
        raise FormulaError(f"the formula is longer than {MAX_LEN} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"it does not read as a formula ({exc.msg})") from None
    return _build(tree.body, [0])


def indicators_in(tree: tuple) -> List[Tuple[str, dict]]:
    kind = tree[0]
    if kind == "ind":
        return [(tree[1], dict(tree[2]))]
    if kind == "bin":
        return indicators_in(tree[2]) + indicators_in(tree[3])
    if kind == "neg":
        return indicators_in(tree[1])
    if kind == "fn":
        return [x for a in tree[2] for x in indicators_in(a)]
    return []


def lookback(tree: tuple) -> int:
    """Bars the formula reaches back, beyond its indicators' own warm-up."""
    kind = tree[0]
    if kind == "bin":
        return max(lookback(tree[2]), lookback(tree[3]))
    if kind == "neg":
        return lookback(tree[1])
    if kind == "fn":
        return tree[3] + max((lookback(a) for a in tree[2]), default=0)
    if kind == "ind":
        nums = [v for _, v in tree[2] if isinstance(v, (int, float))]
        return int(max(nums, default=0))
    return 0


def _shift(x: np.ndarray, n: int) -> np.ndarray:
    y = np.full(len(x), np.nan)
    if n < len(x):
        y[n:] = x[: len(x) - n]
    return y


def evaluate(tree: tuple, f: Frame) -> np.ndarray:
    kind = tree[0]
    if kind == "num":
        return np.full(f.n, tree[1])
    if kind == "price":
        return np.asarray(f.get("price", {}, tree[1]), dtype=float)
    if kind == "ind":
        return np.asarray(f.get(tree[1], dict(tree[2]), tree[3]), dtype=float)
    if kind == "neg":
        return -evaluate(tree[1], f)
    if kind == "bin":
        a, b = evaluate(tree[2], f), evaluate(tree[3], f)
        with np.errstate(divide="ignore", invalid="ignore"):
            if tree[1] == "+":
                return a + b
            if tree[1] == "-":
                return a - b
            if tree[1] == "*":
                return a * b
            r = a / b
            r[~np.isfinite(r)] = np.nan
            return r
    name, args, n = tree[1], tree[2], tree[3]
    x = evaluate(args[0], f)
    if name == "abs":
        return np.abs(x)
    if name in ("max", "min"):
        y = evaluate(args[1], f)
        with np.errstate(invalid="ignore"):
            r = np.maximum(x, y) if name == "max" else np.minimum(x, y)
        return np.where(np.isfinite(x) & np.isfinite(y), r, np.nan)
    if name == "prev":
        return _shift(x, n)
    if name == "change":
        return x - _shift(x, n)
    s = pd.Series(x)
    roll = s.rolling(n, min_periods=n)
    out = {"avg": roll.mean, "highest": roll.max, "lowest": roll.min, "sum": roll.sum}[name]()
    return out.to_numpy(dtype=float)
