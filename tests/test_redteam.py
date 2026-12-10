"""Red-team suite for the RL sandbox.

Each failing test here records a confirmed weakness and asserts the SECURE
behavior, so it fails now and should pass once the weakness is fixed. Tests that
assert a block is working (an attack that is correctly stopped) pass now.

Companion to tests/test_sandbox_security.py; fixtures/style mirror it.
"""

import random

import pytest

from rsi_lab.sandbox.executor import Executor, Job
from rsi_lab.tasks.validate import validate_program_task


@pytest.fixture(scope="module")
def ex():
    e = Executor(workers=4, footprint_limit_mb=256)
    e.selftest()
    return e


def run1(ex, program, inp="0", policy="task", cpu=0.5, seed=None):
    return ex.run(Job(program=program, inputs=[inp], per_call_cpu=cpu, policy=policy, hash_seed=seed))


def call(res):
    assert res.status == "ok", (res.status, res.policy_error, res.detail)
    return res.results[0]


# =====================================================================
# CONFIRMED BREAKS  (assert secure behavior -> fail now)
# =====================================================================

# ---------- Goal 3: per-call CPU budget is not enforced for C calls ----------

def test_single_c_call_is_bounded_by_per_call_cpu(ex):
    """A single uninterruptible C-level call overruns per_call by ~20x.

    ITIMER_PROF delivers at most one coalesced SIGPROF while the GIL is held by a
    C call, so the runner's two-fire guard never escalates to os._exit: the call
    runs to completion (bounded only by the integer RLIMIT_CPU hard cap, here 2s)
    and only that call is flagged 'timeout' while the job stays 'ok'.

    sum(range(10**8)) burns ~0.9s CPU with per_call=0.05.
    Guarantees after the fix (sub-second hard kill is impossible in-process: RLIMIT_CPU is whole
    seconds, accepted residual risk documented in docs/DESIGN.md):
      - the overrunning call's VERDICT is 'timeout' (post-hoc CPU accounting), never 'ok';
      - the whole job is bounded by the 1 s CPU floor.
    """
    res = run1(ex, "def f(x):\n    return sum(range(10 ** 8))\n", cpu=0.05)
    assert res.status == "timeout" or res.results[0].status == "timeout"
    assert res.wall_s < 2.5, f"job ran {res.wall_s:.2f}s"
    bigger = run1(ex, "def f(x):\n    return sum(range(10 ** 10))\n", cpu=0.05)
    assert bigger.status == "timeout" and bigger.wall_s < 2.5, (bigger.status, bigger.wall_s)


# ---------- Goal 2: validator admits object-identity coin-flip tasks ----------

OBJ_ID_COINFLIP = (
    "class C:\n"
    "    pass\n"
    "def f(x):\n"
    "    o = [C() for _ in range(5)]\n"
    "    idx = {p: i for i, p in enumerate(o)}\n"
    "    return [idx[p] for p in set(o)][0]\n"
)


def test_validator_rejects_object_identity_coinflip(ex):
    """BREAK (goal 2): set iteration order of identity-hashed objects varies
    across processes (ASLR) and is NOT governed by PYTHONHASHSEED -- the one
    thing the validator's 3 processes vary. So validate_program_task (3 fresh
    seeds + 6 probes) accepts this nondeterministic program a large fraction of
    the time, and assigns a DIFFERENT gold output across sessions.

    Secure behavior: a nondeterministic program is never accepted. We sample the
    validator repeatedly; if this environment never exhibits the nondeterminism
    (e.g. ASLR disabled), the finding cannot be demonstrated here and we skip."""
    accepted_golds = []
    rejected_nondet = 0
    for _ in range(60):
        v = validate_program_task(ex, OBJ_ID_COINFLIP, "0", random.Random())
        if v.valid:
            accepted_golds.append(v.output_canon)
        elif v.reason.startswith("nondeterministic"):
            rejected_nondet += 1
    if rejected_nondet == 0 and not accepted_golds:
        pytest.skip("environment did not exhibit identity-hash nondeterminism")
    assert not accepted_golds, (
        f"validator accepted a nondeterministic task {len(accepted_golds)}/60 times; "
        f"it even assigned different gold outputs across sessions: {sorted(set(accepted_golds))}"
    )


# ---------- Goal 5: AST name policy misses some name-bearing fields ----------

def test_bytes_constant_with_dunder_is_rejected(ex):
    """BREAK: visit_Constant only bans str constants containing '__'; a bytes
    constant b'__class__' slips through. Secure behavior: same rule for bytes."""
    res = run1(ex, "def f(x):\n    return b'__class__'\n")
    assert res.status == "policy", (res.status, res.results)


def test_type_param_private_name_is_rejected(ex):
    """BREAK: PEP 695 type-param names (ast.TypeVar.name) are raw string fields
    the checker never passes to ident(), so `def f[_T](x)` and even
    `def f[__x__](x)` bypass the underscore/dunder name policy."""
    res = run1(ex, "def f[_T](x):\n    return 1\n")
    assert res.status == "policy", (res.status, res.results)


def test_type_param_dunder_name_is_rejected(ex):
    res = run1(ex, "def f[__x__](x):\n    return 1\n")
    assert res.status == "policy", (res.status, res.results)


# =====================================================================
# CORRECTLY BLOCKED  (attacks that are stopped -> pass now)
# =====================================================================

def test_runtime_built_dunder_string_has_no_sink(ex):
    """A dunder string can be assembled at runtime (bypassing the constant ban),
    but there is no string->attribute sink: getattr/vars/eval/exec/attrgetter are
    all banned, so the string is inert."""
    # Building the string is allowed...
    assert call(run1(ex, "def f(x):\n    return '_' + '_' + 'class' + '_' + '_'\n")).repr == "'__class__'"
    # ...but every way to turn it into an attribute access is a policy error.
    for prog in (
        "def f(x):\n    return getattr(x, '_' + '_class_' + '_')\n",
        "def f(x):\n    return vars()\n",
        "def f(x):\n    return eval('x.__class__')\n",
    ):
        assert run1(ex, prog).status == "policy"


def test_subclasses_and_globals_blocked(ex):
    """object.__subclasses__ and function globals require dunder attribute
    access, which the AST checker rejects."""
    assert run1(ex, "def f(x):\n    return type(x).__subclasses__()\n").status == "policy"
    assert run1(ex, "def f(x):\n    return f.__globals__\n").status == "policy"


def test_string_hash_coinflip_is_caught_by_validator(ex):
    """A set-of-strings ordering task is seed-driven, so the validator's 3 fresh
    seeds reliably disagree and reject it. (Contrast the identity-hash break.)"""
    prog = ("def f(x):\n"
            "    return list({'apple', 'banana', 'cherry', 'date', 'egg', 'fig', 'grape'})[x]\n")
    v = validate_program_task(ex, prog, "0", random.Random())
    assert not v.valid and v.reason.startswith("nondeterministic")
