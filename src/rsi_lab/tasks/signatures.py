"""Task fingerprints: normalized-AST hash (syntax) and behavior signatures (what a program does).

Behavior probes are drawn from a SECRET per-step RNG so the proposer cannot
memorize them; the same probes also feed the determinism check in validate.py.
"""

from __future__ import annotations

import ast
import hashlib
import random
import string


class _Bound(ast.NodeVisitor):
    def __init__(self):
        self.names: list[str] = []

    def add(self, n):
        if n and n != "f" and n not in self.names:
            self.names.append(n)

    def visit_arg(self, node):
        self.add(node.arg)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Store):
            self.add(node.id)

    def visit_FunctionDef(self, node):
        self.add(node.name)
        self.generic_visit(node)

    def visit_ClassDef(self, node):
        self.add(node.name)
        self.generic_visit(node)


class _Rename(ast.NodeTransformer):
    def __init__(self, mapping):
        self.m = mapping

    def visit_Name(self, node):
        node.id = self.m.get(node.id, node.id)
        return node

    def visit_arg(self, node):
        node.arg = self.m.get(node.arg, node.arg)
        node.annotation = None
        return node

    def _strip_doc(self, node):
        body = node.body
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]

    def visit_FunctionDef(self, node):
        node.name = self.m.get(node.name, node.name)
        node.returns = None
        self._strip_doc(node)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node):
        node.name = self.m.get(node.name, node.name)
        self._strip_doc(node)
        self.generic_visit(node)
        return node


def ast_hash(program: str) -> str:
    try:
        tree = ast.parse(program)
    except (SyntaxError, ValueError, RecursionError):
        return hashlib.sha256(("unparseable:" + program).encode()).hexdigest()
    b = _Bound()
    b.visit(tree)
    tree = _Rename({n: f"v{i}" for i, n in enumerate(b.names)}).visit(tree)
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(getattr(tree.body[0], "value", None), ast.Constant):
        tree.body = tree.body[1:]
    return hashlib.sha256(ast.dump(tree, annotate_fields=False, include_attributes=False).encode()).hexdigest()


def _sk(v) -> str:
    t = type(v)
    if t in (bool, int, float, str, bytes):
        return t.__name__
    if v is None:
        return "None"
    if t is list:
        return f"list[{_sk(v[0])}]" if v else "list[]"
    if t is tuple:
        return "tuple[" + ",".join(_sk(x) for x in v) + "]"
    if t is set:
        return f"set[{_sk(min(v, key=repr))}]" if v else "set[]"
    if t is dict:
        if not v:
            return "dict[]"
        k = next(iter(v))
        return f"dict[{_sk(k)}:{_sk(v[k])}]"
    return t.__name__


def type_skeleton(args: tuple) -> str:
    return "(" + ",".join(_sk(a) for a in args) + ")"


def _gen(example, rng: random.Random, depth: int = 0):
    t = type(example)
    if t is bool:
        return rng.random() < 0.5
    if t is int:
        hi = max(20, min(abs(example) * 2, 1000))
        return rng.randint(-3, hi)
    if t is float:
        return round(rng.uniform(-10, 10), 2)
    if t is str:
        alphabet = "".join(sorted(set(example))) + string.ascii_lowercase[:6]
        return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, min(12, len(example) + 3))))
    if t is bytes:
        return bytes(rng.randrange(256) for _ in range(rng.randint(0, 6)))
    if example is None:
        return None
    if depth > 3:
        return example
    if t is list:
        proto = example[0] if example else 0
        return [_gen(proto, rng, depth + 1) for _ in range(rng.randint(0, 6))]
    if t is tuple:
        return tuple(_gen(x, rng, depth + 1) for x in example)
    if t is set:
        proto = min(example, key=repr) if example else 0
        out = set()
        for _ in range(rng.randint(0, 6)):
            try:
                out.add(_gen(proto, rng, depth + 1))
            except TypeError:
                pass
        return out
    if t is dict:
        if not example:
            return {}
        k = next(iter(example))
        out = {}
        for _ in range(rng.randint(0, 4)):
            try:
                out[_gen(k, rng, depth + 1)] = _gen(example[k], rng, depth + 1)
            except TypeError:
                pass
        return out
    return example


def probe_inputs(args: tuple, rng: random.Random, k: int) -> list[str]:
    """k type-matched argument lists (as f(...) argument text) from a secret RNG."""
    out = []
    for _ in range(k * 4):
        if len(out) >= k:
            break
        text = ", ".join(repr(_gen(a, rng)) for a in args)
        if len(text) <= 400:
            out.append(text)
    return out


def behavior_signature(skeleton: str, outcomes: list[str]) -> str:
    return hashlib.sha256((skeleton + "|" + "|".join(outcomes)).encode()).hexdigest()
