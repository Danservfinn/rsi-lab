"""Trusted runner executed INSIDE the Seatbelt sandbox (stdlib only, self-contained).

The parent passes this file's source with ``python -S -P -B -c``, so nothing else
is read from the repo. It reads one JSON job from stdin, runs one untrusted
program, and writes exactly one result line to fd 1:

    <MARK><json>\n      with json = {"nonce": ..., "results": [...], "policy_error": ...}

Security notes (see docs/DESIGN.md):
- Seatbelt is the security boundary. The policy here is defense in depth and a
  task-quality filter; it is NOT relied on to stop a determined escape.
- The parent never trusts a verdict from here: it receives reprs and compares
  canonical values itself. Hidden gold outputs are never sent in.
- Timeouts use ITIMER_PROF (CPU time) and the handler calls os._exit, so user
  code cannot catch them.
"""

import ast
import io
import json
import os
import resource
import signal
import sys
import types

MARK = "@@RSI_RESULT@@"
EXIT_TIMEOUT = 124
EXIT_BAD_JOB = 3
MAX_JOB_BYTES = 2_000_000
MAX_PROGRAM_CHARS = 4000
MAX_INPUT_CHARS = 500
MAX_AST_NODES = 4000
MAX_REPR_CHARS = 2000
MAX_INT_BITS = 14000
MAX_DEPTH = 64
MAX_ELEMENTS = 20000

# ---------------------------------------------------------------- policy tables

ALLOWED_DUNDER_METHODS = frozenset({
    "__init__", "__repr__", "__str__", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "__hash__", "__len__", "__iter__", "__next__", "__getitem__", "__setitem__", "__delitem__",
    "__contains__", "__bool__", "__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__",
    "__mod__", "__neg__", "__abs__", "__radd__", "__rmul__", "__call__",
})
BANNED_ATTR_PREFIXES = ("gi_", "cr_", "ag_", "f_", "tb_", "co_")
BANNED_ATTRS = frozenset({"mro", "format_map"})
BANNED_NAMES = frozenset({
    "eval", "exec", "compile", "open", "input", "getattr", "setattr", "delattr", "hasattr", "globals",
    "locals", "vars", "dir", "id", "hash", "help", "breakpoint", "memoryview", "exit", "quit",
    "attrgetter", "methodcaller", "Formatter", "get_type_hints", "BaseException", "SystemExit",
    "KeyboardInterrupt", "GeneratorExit",
})

# Proxy modules: name -> allowlisted public attributes (None = every public name).
TASK_MODULES = {
    "math": None,
    "itertools": None,
    "functools": ("reduce", "lru_cache", "cache", "partial", "cmp_to_key"),
    "collections": ("deque", "Counter", "defaultdict", "OrderedDict", "namedtuple"),
    "heapq": ("heappush", "heappop", "heapify", "heappushpop", "heapreplace", "nlargest", "nsmallest", "merge"),
    "bisect": ("bisect", "bisect_left", "bisect_right", "insort", "insort_left", "insort_right"),
    "string": ("ascii_letters", "ascii_lowercase", "ascii_uppercase", "digits", "hexdigits", "octdigits",
               "punctuation", "whitespace", "printable"),
    "re": ("compile", "match", "fullmatch", "search", "findall", "finditer", "sub", "subn", "split", "escape",
           "IGNORECASE", "I", "MULTILINE", "M", "DOTALL", "S", "VERBOSE", "X", "ASCII", "A"),
    "operator": ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "neg", "pos", "abs", "and_", "or_",
                 "xor", "not_", "inv", "invert", "lshift", "rshift", "lt", "le", "eq", "ne", "ge", "gt",
                 "itemgetter", "concat", "contains", "countOf", "indexOf", "truth", "is_", "is_not"),
    "fractions": ("Fraction",),
    "copy": ("copy", "deepcopy"),
}
# Evals of model-written code (e.g. HumanEval) need a few more modules.
EVAL_MODULES = dict(TASK_MODULES)
EVAL_MODULES.update({
    "typing": ("List", "Tuple", "Dict", "Set", "Optional", "Any", "Union", "Iterable", "Iterator",
               "Callable", "Sequence", "Mapping", "FrozenSet", "Deque", "DefaultDict"),
    "hashlib": ("md5", "sha1", "sha256", "sha512"),
    "string": TASK_MODULES["string"] + ("capwords",),
    "statistics": ("mean", "median", "mode", "stdev", "pstdev", "variance", "pvariance"),
    "decimal": ("Decimal",),
})

SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes", "callable", "chr", "classmethod",
    "complex", "dict", "divmod", "enumerate", "filter", "float", "format", "frozenset", "hex", "int",
    "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min", "next", "object", "oct", "ord",
    "pow", "property", "range", "repr", "reversed", "round", "set", "slice", "sorted", "staticmethod", "str",
    "sum", "super", "tuple", "zip",
    "Exception", "ArithmeticError", "AssertionError", "AttributeError", "IndexError", "KeyError",
    "LookupError", "NameError", "NotImplementedError", "OverflowError", "RecursionError", "RuntimeError",
    "StopIteration", "TypeError", "ValueError", "ZeroDivisionError", "UnboundLocalError",
    "True", "False", "None", "NotImplemented", "Ellipsis",
)


class PolicyError(Exception):
    pass


# ---------------------------------------------------------------- AST policy

def _is_dunder(name):
    return len(name) > 4 and name.startswith("__") and name.endswith("__")


class _Checker(ast.NodeVisitor):
    def __init__(self, allow_private, modules):
        self.allow_private = allow_private
        self.modules = modules
        self.class_depth = 0

    def module(self, name):
        if name not in self.modules:
            raise PolicyError(f"module not allowed: {name}")

    def ident(self, name, what):
        if name is None:
            return
        if name in BANNED_NAMES:
            raise PolicyError(f"banned name {what}: {name}")
        if name.startswith("_") and name != "_":
            if _is_dunder(name) or not self.allow_private:
                raise PolicyError(f"underscore {what}: {name}")

    def generic_visit(self, node):
        if isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await, ast.TryStar,
                             ast.TypeAlias)):
            raise PolicyError(f"construct not allowed: {type(node).__name__}")
        super().generic_visit(node)

    def visit_Name(self, node):
        self.ident(node.id, "name")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        attr = node.attr
        if attr.startswith(BANNED_ATTR_PREFIXES) or attr in BANNED_ATTRS:
            raise PolicyError(f"banned attribute: {attr}")
        self.ident(attr, "attribute")
        self.generic_visit(node)

    def visit_Call(self, node):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "format":
            recv = func.value
            if not (isinstance(recv, ast.Constant) and isinstance(recv.value, str)):
                raise PolicyError(".format on a non-constant string")
            try:
                fields = [fld for _, fld, _, _ in __import__("string").Formatter().parse(recv.value)]
            except ValueError:
                raise PolicyError("malformed format string")
            if any(fld and ("." in fld or "[" in fld) for fld in fields):
                raise PolicyError("format field with attribute/index access")
        self.generic_visit(node)

    def visit_Constant(self, node):
        if (isinstance(node.value, str) and "__" in node.value) or (isinstance(node.value, bytes) and b"__" in node.value):
            raise PolicyError("string constant containing '__'")
        self.generic_visit(node)

    def visit_Import(self, node):
        for a in node.names:
            self.module(a.name)
            self.ident(a.asname, "alias")
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.level:
            raise PolicyError("relative import")
        self.module(node.module)
        for a in node.names:
            if a.name == "*":
                raise PolicyError("star import")
            self.ident(a.name, "import name")
            self.ident(a.asname, "alias")
        self.generic_visit(node)

    def visit_FunctionDef(self, node):
        if self.class_depth and _is_dunder(node.name):
            if node.name not in ALLOWED_DUNDER_METHODS:
                raise PolicyError(f"dunder method not allowed: {node.name}")
        else:
            self.ident(node.name, "function")
        saved, self.class_depth = self.class_depth, 0
        self.generic_visit(node)
        self.class_depth = saved

    def visit_ClassDef(self, node):
        self.ident(node.name, "class")
        if node.keywords:
            raise PolicyError("class keywords (metaclass) not allowed")
        self.class_depth += 1
        self.generic_visit(node)
        self.class_depth -= 1

    def visit_arg(self, node):
        self.ident(node.arg, "argument")
        self.generic_visit(node)

    def visit_keyword(self, node):
        self.ident(node.arg, "keyword")
        self.generic_visit(node)

    def visit_alias(self, node):
        self.generic_visit(node)

    def visit_ExceptHandler(self, node):
        if node.type is None:
            raise PolicyError("bare except")
        for t in ast.walk(node.type):
            if isinstance(t, ast.Name) and t.id in ("BaseException", "SystemExit", "KeyboardInterrupt"):
                raise PolicyError("catching BaseException")
        self.ident(node.name, "exception name")
        self.generic_visit(node)

    def visit_Try(self, node):
        for stmt in node.finalbody:
            for sub in ast.walk(stmt):
                if isinstance(sub, (ast.Return, ast.Break, ast.Continue)):
                    raise PolicyError("return/break/continue inside finally")
        self.generic_visit(node)

    def visit_TypeVar(self, node):
        self.ident(node.name, "type parameter")
        self.generic_visit(node)

    def visit_ParamSpec(self, node):
        self.ident(node.name, "type parameter")
        self.generic_visit(node)

    def visit_TypeVarTuple(self, node):
        self.ident(node.name, "type parameter")
        self.generic_visit(node)

    def visit_Global(self, node):
        for n in node.names:
            self.ident(n, "global")

    def visit_Nonlocal(self, node):
        for n in node.names:
            self.ident(n, "nonlocal")

    def visit_MatchAs(self, node):
        self.ident(node.name, "match name")
        self.generic_visit(node)

    def visit_MatchStar(self, node):
        self.ident(node.name, "match star")
        self.generic_visit(node)

    def visit_MatchMapping(self, node):
        self.ident(node.rest, "match rest")
        self.generic_visit(node)

    def visit_MatchClass(self, node):
        for a in node.kwd_attrs:
            if a.startswith("_") or a.startswith(BANNED_ATTR_PREFIXES) or a in BANNED_ATTRS:
                raise PolicyError(f"match class attribute not allowed: {a}")
        self.generic_visit(node)


class _StripAnnotations(ast.NodeTransformer):
    def visit_arg(self, node):
        node.annotation = None
        return node

    def visit_FunctionDef(self, node):
        node.returns = None
        self.generic_visit(node)
        return node

    def visit_AnnAssign(self, node):
        if node.value is None:
            return ast.Pass()
        return ast.Assign(targets=[node.target], value=node.value, lineno=node.lineno)


def check_program(source, allow_private=False, modules=None):
    if len(source) > MAX_PROGRAM_CHARS:
        raise PolicyError("program too long")
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise PolicyError(f"syntax: {type(e).__name__}")
    tree = ast.fix_missing_locations(_StripAnnotations().visit(tree))
    n = 0
    for _ in ast.walk(tree):
        n += 1
        if n > MAX_AST_NODES:
            raise PolicyError("program too large")
    _Checker(allow_private, modules if modules is not None else TASK_MODULES).visit(tree)
    return tree


def parse_args(text, max_chars=MAX_INPUT_CHARS):
    """Parse an argument list as written inside f(...). Literals only."""
    if not isinstance(text, str) or len(text) > max_chars or not text.strip():
        raise ValueError("bad input size")
    call = ast.parse("f(" + text + ")", mode="eval").body
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "f"):
        raise ValueError("not an argument list")
    if call.keywords:
        raise ValueError("keyword arguments not supported")
    out = []
    for a in call.args:
        if isinstance(a, ast.Starred):
            raise ValueError("starred argument")
        out.append(ast.literal_eval(a))
    return tuple(out)


# ---------------------------------------------------------------- restricted env

def _make_proxy(name, real, names):
    proxy = types.ModuleType(name)
    pick = names if names is not None else [n for n in dir(real) if not n.startswith("_")]
    for attr in pick:
        setattr(proxy, attr, getattr(real, attr))
    return proxy


def _restricted_type(*args):
    if len(args) != 1:
        raise TypeError("type() takes one argument here")
    return type(args[0])


def _no_identity_hash_build_class(real):
    """User classes that do not define __hash__ get __hash__ = None. Identity hashes depend on memory
    addresses (ASLR), which PYTHONHASHSEED does not control, so sets/dicts of plain objects would iterate
    in a per-process order: an undetectable coin flip. Unhashable objects fail deterministically instead."""
    def build_class(func, name, *bases, **kw):
        cls = real(func, name, *bases, **kw)
        if "__hash__" not in cls.__dict__ or (cls.__dict__.get("__hash__") is object.__hash__):
            if "__hash__" not in cls.__dict__:
                cls.__hash__ = None
        return cls
    return build_class


def build_env(policy):
    import builtins as real_builtins
    import importlib

    table = EVAL_MODULES if policy == "eval" else TASK_MODULES
    proxies = {name: _make_proxy(name, importlib.import_module(name), names) for name, names in table.items()}

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in proxies:
            raise ImportError(f"module not allowed: {name}")
        return proxies[name]

    b = {n: getattr(real_builtins, n) for n in SAFE_BUILTIN_NAMES}
    b["type"] = _restricted_type
    b["print"] = lambda *a, **k: None
    b["__import__"] = guarded_import
    b["__build_class__"] = _no_identity_hash_build_class(real_builtins.__build_class__)
    return {"__builtins__": b, "__name__": "task"}


# ---------------------------------------------------------------- outputs

_LITERAL_TYPES = (bool, int, float, str, bytes, type(None), list, tuple, dict, set)


def check_value(v):
    """Exact builtin literal types only (no subclasses), finite floats, bounded size."""
    stack = [(v, 0)]
    seen = 0
    while stack:
        x, d = stack.pop()
        seen += 1
        if seen > MAX_ELEMENTS or d > MAX_DEPTH:
            raise ValueError("value too large")
        t = type(x)
        if t not in _LITERAL_TYPES:
            raise ValueError(f"type {t.__name__} not allowed")
        if t is float and (x != x or x in (float("inf"), float("-inf"))):
            raise ValueError("non-finite float")
        if t is int and x.bit_length() > MAX_INT_BITS:
            raise ValueError("int too large")
        if t in (list, tuple, set):
            stack.extend((y, d + 1) for y in x)
        elif t is dict:
            for k, y in x.items():
                stack.append((k, d + 1))
                stack.append((y, d + 1))
    r = repr(v)
    if len(r) > MAX_REPR_CHARS:
        raise ValueError("repr too long")
    return r


# ---------------------------------------------------------------- execution

class _CallTimeout(BaseException):
    """Raised on the first timer fire. Policy-compliant code cannot catch it: bare except,
    except BaseException and except* are banned, and finally blocks cannot return/break/continue."""


_FIRED = [0]


def _on_timer(signum, frame):
    # First fire: abort just this call. Second fire (code kept running, e.g. a loop in a finally
    # block): end the whole process with an exit code the parent records as a timeout.
    _FIRED[0] += 1
    if _FIRED[0] >= 2:
        os._exit(EXIT_TIMEOUT)
    signal.setitimer(signal.ITIMER_PROF, _GRACE[0])
    raise _CallTimeout()


_GRACE = [0.25]


def _cpu():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def _arm(seconds):
    _FIRED[0] = 0
    signal.setitimer(signal.ITIMER_PROF, seconds)


def handle(job):
    policy = job.get("policy", "task")
    per_call = float(job["per_call_cpu"])
    _GRACE[0] = per_call
    program = job["program"]
    out = {"nonce": job["nonce"], "results": [], "policy_error": None}

    if policy == "trusted":
        code = compile(program, "<trusted>", "exec")
        g = {"__name__": "task"}
    else:
        try:
            tree = check_program(program, allow_private=(policy == "eval"),
                                 modules=EVAL_MODULES if policy == "eval" else TASK_MODULES)
        except PolicyError as e:
            out["policy_error"] = str(e)
            return out
        code = compile(tree, "<task>", "exec")
        g = build_env(policy)

    # Large eval inputs (e.g. HumanEval+) are dataset-provided, never model-written.
    max_chars = int(job.get("max_input_chars", MAX_INPUT_CHARS)) if policy in ("eval", "trusted") else MAX_INPUT_CHARS
    parsed = []
    for text in job["inputs"]:
        try:
            parsed.append(parse_args(text, max_chars))
        except Exception:
            parsed.append(None)

    real_stdout = sys.stdout
    sys.stdout = io.StringIO()
    # Optional timing (optimize mode): CPU seconds for module execution PLUS every call, so work moved to
    # module scope ("precompute at import") is still counted. Measured here by trusted code; the program
    # under test cannot read a clock (no time module) or the result line (stdout is replaced).
    t_start = _cpu()
    try:
        _arm(per_call)
        try:
            exec(code, g)
        except _CallTimeout:
            _arm(0)
            out["results"] = [{"status": "timeout"} for _ in parsed]
            return out
        except BaseException as e:  # top-level failure is a program error for every input
            _arm(0)
            out["results"] = [{"status": "error", "error": type(e).__name__} for _ in parsed]
            return out
        _arm(0)
        f = g.get(job.get("entry", "f"))
        if not isinstance(f, types.FunctionType):
            out["policy_error"] = "no entry function f"
            return out
        for args in parsed:
            if args is None:
                out["results"].append({"status": "bad_input"})
                continue
            _arm(per_call)
            t_cpu = _cpu()
            try:
                value = f(*args)
            except _CallTimeout:
                _arm(0)
                out["results"].append({"status": "timeout"})
                continue
            except BaseException as e:
                _arm(0)
                out["results"].append({"status": "error", "error": type(e).__name__})
                continue
            _arm(0)
            if _cpu() - t_cpu > per_call:
                # A single C-level call can overrun: SIGPROF is coalesced while the GIL is held.
                # Report it as a timeout so the verdict does not depend on where the time was spent.
                out["results"].append({"status": "timeout"})
                continue
            try:
                out["results"].append({"status": "ok", "repr": check_value(value)})
            except Exception as e:
                out["results"].append({"status": "bad_output", "error": str(e)[:100]})
        if job.get("timing"):
            out["cpu_s"] = _cpu() - t_start
    finally:
        _arm(0)
        sys.stdout = real_stdout
    return out


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    raw = sys.stdin.buffer.read(MAX_JOB_BYTES + 1)
    if len(raw) > MAX_JOB_BYTES:
        os._exit(EXIT_BAD_JOB)
    try:
        job = json.loads(raw)
        cap = int(job["cpu_cap_s"])
    except Exception:
        os._exit(EXIT_BAD_JOB)
    resource.setrlimit(resource.RLIMIT_CPU, (cap, cap + 1))
    resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
    signal.signal(signal.SIGPROF, _on_timer)
    sys.setrecursionlimit(2000)
    result = handle(job)
    data = (MARK + json.dumps(result) + "\n").encode()
    os.write(1, data)
    os._exit(0)


if __name__ == "__main__":
    main()
