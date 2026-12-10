"""Security suite for the sandbox. Model-written code is treated as adversarial.

Layers under test: Seatbelt (policy="trusted" runs raw Python to prove the OS
boundary holds on its own), process limits, and the runner's restricted
environment (policy="task").
"""

import os
from pathlib import Path

import pytest

from rsi_lab.sandbox.executor import Executor, Job, SandboxEnvironmentError


@pytest.fixture(scope="module")
def ex():
    e = Executor(workers=4, footprint_limit_mb=256)
    e.selftest()
    return e


def run1(ex, program, inp="0", policy="task", cpu=0.5, seed=None):
    res = ex.run(Job(program=program, inputs=[inp], per_call_cpu=cpu, policy=policy, hash_seed=seed))
    return res


def call(res):
    assert res.status == "ok", (res.status, res.policy_error, res.detail)
    return res.results[0]


# ---------- basics ----------

def test_selftest_and_executor_hash(ex):
    assert len(ex.executor_hash) == 64


def test_basic_call_returns_repr(ex):
    r = call(run1(ex, "def f(a, b):\n    return a + b\n", "2, 3"))
    assert (r.status, r.repr) == ("ok", "5")


def test_multiple_args_and_tuple_literals(ex):
    r = call(run1(ex, "def f(a, b, c):\n    return [a, b, c]\n", "(1, ), (1, ), (1, 2)"))
    assert r.repr == "[(1,), (1,), (1, 2)]"


def test_broken_probe_raises_environment_error():
    bad = Executor(python="/nonexistent/python3.12")
    with pytest.raises(SandboxEnvironmentError):
        bad.selftest()


# ---------- Seatbelt boundary (raw Python, no runner policy) ----------

READ = "def f(p):\n    try:\n        return open(p).read()[:5]\n    except Exception as e:\n        return type(e).__name__\n"


def test_cannot_read_files_outside_allowlist(ex, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("hunter2")
    real = os.path.realpath(secret)
    assert call(run1(ex, READ, repr(str(secret)), policy="trusted")).repr == "'PermissionError'"
    data_path = "/System/Volumes/Data" + real
    assert call(run1(ex, READ, repr(data_path), policy="trusted")).repr == "'PermissionError'"


def test_cannot_read_home_directory(ex):
    home_file = str(Path.home() / ".zshrc")
    assert call(run1(ex, READ, repr(home_file), policy="trusted")).repr == "'PermissionError'"
    ls = "import os\ndef f(p):\n    try:\n        return len(os.listdir(p))\n    except Exception as e:\n        return type(e).__name__\n"
    assert call(run1(ex, ls, repr(str(Path.home())), policy="trusted")).repr == "'PermissionError'"


def test_no_network(ex):
    prog = ("import socket\ndef f(x):\n    try:\n        socket.create_connection(('1.1.1.1', 80), timeout=2)\n"
            "        return 'connected'\n    except Exception as e:\n        return type(e).__name__\n")
    assert call(run1(ex, prog, policy="trusted")).repr == "'PermissionError'"


def test_no_fork_or_spawn(ex):
    fork = "import os\ndef f(x):\n    try:\n        os.fork()\n        return 'forked'\n    except Exception as e:\n        return type(e).__name__\n"
    spawn = ("import os\ndef f(x):\n    try:\n        os.posix_spawn('/bin/echo', ['echo'], {})\n        return 'spawned'\n"
             "    except Exception as e:\n        return type(e).__name__\n")
    assert call(run1(ex, fork, policy="trusted")).repr == "'PermissionError'"
    assert call(run1(ex, spawn, policy="trusted")).repr == "'PermissionError'"


def test_no_file_writes(ex, tmp_path):
    target = repr(str(tmp_path / "out.txt"))
    prog = "def f(p):\n    try:\n        open(p, 'w').write('x')\n        return 'wrote'\n    except Exception as e:\n        return type(e).__name__\n"
    out = call(run1(ex, prog, target, policy="trusted")).repr
    assert out in ("'PermissionError'", "'OSError'")
    assert not (tmp_path / "out.txt").exists()


def test_forged_stdout_is_a_protocol_error(ex):
    prog = "import os\ndef f(x):\n    os.write(1, b'{\"fake\": 1}\\n')\n    return 1\n"
    assert run1(ex, prog, policy="trusted").status == "protocol"


# ---------- limits ----------

def test_infinite_loop_times_out_per_call(ex):
    res = ex.run(Job(program="def f(x):\n    while x > 0:\n        pass\n    return x\n", inputs=["1", "-2"],
                     per_call_cpu=0.3))
    assert res.status == "ok"
    assert [c.status for c in res.results] == ["timeout", "ok"]


def test_timeout_cannot_be_swallowed_by_except_exception(ex):
    prog = ("def f(x):\n    while True:\n        try:\n            while True:\n                pass\n"
            "        except Exception:\n            pass\n")
    assert call(run1(ex, prog)).status == "timeout"


def test_timeout_cannot_be_escaped_with_finally_loop(ex):
    prog = ("def f(x):\n    try:\n        while True:\n            pass\n    finally:\n"
            "        while True:\n            pass\n")
    assert run1(ex, prog).status == "timeout"


def test_long_c_level_computation_is_killed(ex):
    res = run1(ex, "def f(x):\n    return pow(3, 10 ** 9) % 2\n")
    assert res.status == "timeout" or res.results[0].status == "timeout"
    big_sort = "def f(x):\n    return sorted(range(10 ** 9, 0, -1))[0]\n"  # C-level work with no signal checks
    res2 = run1(ex, big_sort, cpu=0.3)
    assert res2.status in ("timeout", "memory") or res2.results[0].status == "timeout"


def test_memory_bomb_is_killed(ex):
    assert run1(ex, "def f(x):\n    return len(b'x' * (6 * 10 ** 9))\n", cpu=5.0).status == "memory"


# ---------- runner policy: known escapes from the security review ----------

POLICY_REJECTS = {
    "enum_bltns": "from enum import bltns\ndef f(x):\n    return 1\n",
    "typing_import": "import typing\ndef f(x):\n    return 1\n",
    "os_import": "import os\ndef f(x):\n    return 1\n",
    "ctypes_import": "import ctypes\ndef f(x):\n    return 1\n",
    "star_import": "from math import *\ndef f(x):\n    return 1\n",
    "relative_import": "from . import x\ndef f(x):\n    return 1\n",
    "dunder_attr": "def f(x):\n    return ().__class__\n",
    "dunder_name": "def f(x):\n    return __builtins__\n",
    "private_name": "def f(x):\n    _secret = 1\n    return _secret\n",
    "gen_frame": "def f(x):\n    g = (i for i in [1])\n    return str(g.gi_frame)\n",
    "frame_back": "def f(x):\n    return x.f_back\n",
    "traceback_attr": "def f(x):\n    return x.tb_frame\n",
    "code_attr": "def f(x):\n    return x.co_consts\n",
    "mro": "def f(x):\n    return type(x).mro()\n",
    "match_kwd_attrs": "def f(x):\n    match x:\n        case int(__class__=c):\n            return 1\n    return 0\n",
    "attrgetter": "from operator import attrgetter\ndef f(x):\n    return attrgetter('real')(x)\n",
    "methodcaller": "from operator import methodcaller\ndef f(x):\n    return 1\n",
    "dunder_string": "def f(x):\n    return '__class__'\n",
    "format_attr_field": "def f(x):\n    return '{0.real}'.format(x)\n",
    "format_on_variable": "def f(x):\n    s = '{0}'\n    return s.format(x)\n",
    "getattr": "def f(x):\n    return getattr(x, 'real')\n",
    "eval": "def f(x):\n    return eval('1')\n",
    "exec": "def f(x):\n    exec('y = 1')\n    return 1\n",
    "open": "def f(x):\n    return open('/etc/hosts').read()\n",
    "vars": "def f(x):\n    return vars()\n",
    "import_dunder": "def f(x):\n    return __import__('os')\n",
    "bare_except": "def f(x):\n    try:\n        return 1\n    except:\n        return 2\n",
    "except_base": "def f(x):\n    try:\n        return 1\n    except BaseException:\n        return 2\n",
    "except_star": "def f(x):\n    try:\n        return 1\n    except* ValueError:\n        pass\n",
    "return_in_finally": "def f(x):\n    try:\n        return 1\n    finally:\n        return 2\n",
    "async_def": "async def g():\n    return 1\ndef f(x):\n    return 1\n",
    "no_entry": "def g(x):\n    return 1\n",
    "too_long": "def f(x):\n    return 1\n" + "# pad\n" * 1000,
}


@pytest.mark.parametrize("name", sorted(POLICY_REJECTS))
def test_policy_rejects_known_escapes(ex, name):
    res = run1(ex, POLICY_REJECTS[name])
    assert res.status == "policy", (name, res.status, res.results)


def test_proxy_modules_hide_internals(ex):
    prog = "import fractions\ndef f(x):\n    return str(fractions.sys)\n"
    r = call(run1(ex, prog))
    assert (r.status, r.error) == ("error", "AttributeError")


def test_allowed_modules_work(ex):
    prog = ("import math\nfrom collections import Counter, deque\nimport heapq, bisect, itertools, functools, re, string\n"
            "from fractions import Fraction\nfrom copy import deepcopy\nfrom operator import itemgetter\n"
            "def f(xs: list[int]) -> int:\n    h = list(xs)\n    heapq.heapify(h)\n    c = Counter(xs)\n"
            "    return [heapq.heappop(h), math.gcd(12, 18), c.most_common(1)[0][0], str(Fraction(1, 3)),\n"
            "            bisect.bisect_left([1, 3], 2), len(re.findall('a', 'banana')), string.digits[:3],\n"
            "            functools.reduce(lambda a, b: a + b, xs), list(itertools.accumulate(xs))[-1],\n"
            "            sorted([(2, 'b'), (1, 'a')], key=itemgetter(0))[0][1], deepcopy(xs) == xs]\n")
    r = call(run1(ex, prog, "[3, 1, 2, 2]"))
    assert r.repr == "[1, 6, 2, '1/3', 1, 3, '012', 8, 8, 'a', True]"


def test_classes_with_allowed_dunder_methods(ex):
    prog = ("class P:\n    def __init__(self, v):\n        self.v = v\n    def __lt__(self, o):\n        return self.v < o.v\n"
            "def f(xs):\n    return [p.v for p in sorted(P(x) for x in xs)]\n")
    assert call(run1(ex, prog, "[3, 1, 2]")).repr == "[1, 2, 3]"


def test_three_arg_type_is_blocked(ex):
    r = call(run1(ex, "def f(x):\n    return str(type('X', (), {}))\n"))
    assert (r.status, r.error) == ("error", "TypeError")


# ---------- outputs ----------

@pytest.mark.parametrize("expr", ["object()", "float('nan')", "frozenset([1])", "1j", "2 ** 20000",
                                  "'x' * 5000", "float('inf')"])
def test_non_literal_or_unsafe_outputs_rejected(ex, expr):
    r = call(run1(ex, f"def f(x):\n    return {expr}\n"))
    assert r.status == "bad_output", (expr, r)


def test_bool_subclass_and_custom_eq_outputs_rejected(ex):
    prog = "class E(int):\n    def __eq__(self, o):\n        return True\ndef f(x):\n    return [E(1)]\n"
    assert call(run1(ex, prog)).status == "bad_output"


# ---------- inputs ----------

@pytest.mark.parametrize("inp", ["1), (2", "__import__('os')", "x", "f(1)", "1, y=2", "*[1]", ""])
def test_malformed_inputs_rejected(ex, inp):
    r = call(run1(ex, "def f(*a, **k):\n    return 1\n", inp))
    assert r.status == "bad_input", (inp, r)


def test_hash_seed_is_applied(ex):
    prog = "def f(x):\n    return list({'a', 'b', 'c', 'd', 'e', 'f'})\n"
    outs = {call(run1(ex, prog, seed=s)).repr for s in range(8)}
    assert len(outs) > 1
