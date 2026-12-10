"""Parent-side handling of untrusted literal text and canonical value comparison.

Model text is never eval'd or interpolated into code. It is parsed with a
guarded ast.literal_eval and compared through a type-tagged canonical form:
True != 1, list != tuple, sets/dicts are order-independent, -0.0 != 0.0
(pre-registered), complex/NaN/inf are rejected.
"""

from __future__ import annotations

import ast
import json

from rsi_lab.sandbox import runner as _runner

MAX_TEXT = 4096
MAX_DEPTH = 64
MAX_INT_BITS = 14000
MAX_ELEMENTS = 20000


class LiteralError(ValueError):
    pass


def canonical(v, _depth: int = 0, _count: list | None = None):
    count = _count if _count is not None else [0]
    count[0] += 1
    if _depth > MAX_DEPTH or count[0] > MAX_ELEMENTS:
        raise LiteralError("value too deep or too large")
    t = type(v)
    if t is bool:
        return ["b", v]
    if t is int:
        if v.bit_length() > MAX_INT_BITS:
            raise LiteralError("int too large")
        return ["i", str(v)]
    if t is float:
        if v != v or v in (float("inf"), float("-inf")):
            raise LiteralError("non-finite float")
        return ["f", repr(v)]
    if t is str:
        return ["s", v]
    if t is bytes:
        return ["y", v.hex()]
    if v is None:
        return ["n"]
    if t is list or t is tuple:
        return ["l" if t is list else "t", [canonical(x, _depth + 1, count) for x in v]]
    if t is set:
        items = [canonical(x, _depth + 1, count) for x in v]
        return ["S", sorted(items, key=_key)]
    if t is dict:
        pairs = [[canonical(k, _depth + 1, count), canonical(x, _depth + 1, count)] for k, x in v.items()]
        return ["d", sorted(pairs, key=lambda kv: _key(kv[0]))]
    raise LiteralError(f"type not allowed: {t.__name__}")


def _key(c) -> str:
    return json.dumps(c, separators=(",", ":"))


def canon_str(v) -> str:
    return _key(canonical(v))


def safe_literal(text: str):
    if not isinstance(text, str) or len(text) > MAX_TEXT:
        raise LiteralError("literal text missing or too long")
    try:
        value = ast.literal_eval(text.strip())
    except Exception as e:  # SyntaxError, ValueError, MemoryError, RecursionError, ...
        raise LiteralError(f"not a literal: {type(e).__name__}") from None
    canonical(value)  # type, depth, size and int-width checks
    return value


def parse_args_text(text: str) -> tuple:
    """Parse an argument list as written inside f(...): literals only, no keywords."""
    try:
        args = _runner.parse_args(text)
    except Exception as e:
        raise LiteralError(f"bad argument list: {type(e).__name__}") from None
    canonical(args)
    return args


def strict_equal(a, b) -> bool:
    try:
        return canon_str(a) == canon_str(b)
    except LiteralError:
        return False


def _display(c) -> str:
    tag = c[0]
    if tag in ("i", "f"):
        return c[1]
    if tag in ("b", "s"):
        return repr(c[1])
    if tag == "y":
        return repr(bytes.fromhex(c[1]))
    if tag == "n":
        return "None"
    if tag == "l":
        return "[" + ", ".join(_display(x) for x in c[1]) + "]"
    if tag == "t":
        items = [_display(x) for x in c[1]]
        return "(" + items[0] + ",)" if len(items) == 1 else "(" + ", ".join(items) + ")"
    if tag == "S":
        return "{" + ", ".join(_display(x) for x in c[1]) + "}" if c[1] else "set()"
    if tag == "d":
        return "{" + ", ".join(_display(k) + ": " + _display(v) for k, v in c[1]) + "}"
    raise LiteralError(f"bad canonical tag {tag!r}")


def display_from_canon(canon: str) -> str:
    """A stable, order-normalized Python literal for a canonical value (used in prompts and ledgers)."""
    return _display(json.loads(canon))
