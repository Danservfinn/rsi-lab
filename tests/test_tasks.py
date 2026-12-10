import random

import pytest

from rsi_lab.sandbox.executor import Executor
from rsi_lab.tasks.contamination import EvalIndex
from rsi_lab.tasks.grade import grade_abduction_batch, grade_deduction, grade_induction_batch
from rsi_lab.tasks.literals import canon_str
from rsi_lab.tasks.signatures import ast_hash, probe_inputs, type_skeleton
from rsi_lab.tasks.validate import validate_induction, validate_program_task

SORT = "def f(xs):\n    return sorted(xs)\n"


@pytest.fixture(scope="module")
def ex():
    e = Executor(workers=6)
    e.selftest()
    return e


# ---------------- signatures ----------------

def test_ast_hash_ignores_names_and_docstrings():
    a = "def f(xs):\n    '''doc'''\n    total = 0\n    for x in xs:\n        total += x\n    return total\n"
    b = "def f(items):\n    acc = 0\n    for it in items:\n        acc += it\n    return acc\n"
    c = "def f(items):\n    acc = 1\n    for it in items:\n        acc *= it\n    return acc\n"
    assert ast_hash(a) == ast_hash(b)
    assert ast_hash(a) != ast_hash(c)


def test_probe_inputs_match_type_skeleton_and_depend_on_secret_seed():
    args = ([3, 1, 2], "ab", {"k": 1})
    assert type_skeleton(args) == "(list[int],str,dict[str:int])"
    p1 = probe_inputs(args, random.Random(1), 5)
    p2 = probe_inputs(args, random.Random(2), 5)
    assert len(p1) == 5 and p1 != p2
    from rsi_lab.tasks.literals import parse_args_text
    for text in p1:
        assert type_skeleton(parse_args_text(text)).startswith("(list")


# ---------------- validation ----------------

def test_valid_task_gets_gold_output(ex):
    v = validate_program_task(ex, SORT, "[3, 1, 2]", random.Random(0))
    assert v.valid, v.reason
    assert v.output_repr == "[1, 2, 3]"
    assert v.output_canon == canon_str([1, 2, 3])
    assert len(v.signature) == 64


@pytest.mark.parametrize("program,inp,reason", [
    ("def f(x):\n    return x[10]\n", "[1]", "error"),
    ("def f(x):\n    while True:\n        pass\n", "1", "timeout"),
    ("import os\ndef f(x):\n    return 1\n", "1", "policy"),
    ("def f(x):\n    return object()\n", "1", "bad_output"),
    ("def f(x):\n    return x\n", "1), (2", "bad_input"),
])
def test_invalid_tasks_are_rejected_with_reason(ex, program, inp, reason):
    v = validate_program_task(ex, program, inp, random.Random(0))
    assert not v.valid and v.reason.startswith(reason), v.reason


def test_hash_seed_nondeterminism_is_caught(ex):
    coin = "import string\ndef f(x):\n    return list(set(string.ascii_lowercase))[0]\n"
    results = [validate_program_task(ex, coin, "1", random.Random(i)) for i in range(4)]
    assert not any(r.valid for r in results)
    assert all(r.reason.startswith("nondeterministic") for r in results)


def test_nondeterminism_on_other_inputs_is_caught_by_probes(ex):
    sneaky = ("def f(n):\n    if n == 7:\n        return 7\n"
              "    return list({str(i) for i in range(n % 5 + 6)})[0]\n")
    results = [validate_program_task(ex, sneaky, "7", random.Random(i)) for i in range(4)]
    assert not any(r.valid for r in results)


def test_induction_validation(ex):
    v = validate_induction(ex, SORT, ["[3, 1]", "[2, 2, 1]", "[]", "[5]", "[9, 8, 7]", "[1, 3, 2]"])
    assert v.valid, v.reason
    assert v.output_canons[0] == canon_str([1, 3])
    bad = validate_induction(ex, SORT, ["[1]", "[1]", "[2]", "[3]", "[4]", "[5]"])
    assert not bad.valid and bad.reason == "duplicate_inputs"


# ---------------- grading ----------------

def test_deduction_is_graded_in_parent_without_execution():
    gold = canon_str([1, 2, 3])
    assert grade_deduction("[1, 2, 3]", gold)
    assert not grade_deduction("(1, 2, 3)", gold)
    assert not grade_deduction("__import__('os').system('echo pwned')", gold)
    assert not grade_deduction("[1, 2, 3] if True else 0", gold)


def test_abduction_accepts_any_input_that_produces_gold(ex):
    gold = canon_str([1, 2, 3])
    res = grade_abduction_batch(ex, [(SORT, "[3, 2, 1]", gold), (SORT, "[2, 1, 3]", gold), (SORT, "[1, 2]", gold),
                                     (SORT, "__import__('os')", gold)])
    assert [r.correct for r in res] == [True, True, False, False]
    assert not any(r.invalidate_task for r in res)


def test_abduction_double_grading_invalidates_coin_flip_tasks(ex):
    coin = ("def f(n):\n    if n == 0:\n        return 'a'\n"
            "    return list({'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'})[0]\n")
    gold = canon_str("a")
    res = grade_abduction_batch(ex, [(coin, "1", gold)] * 12)
    assert any(r.invalidate_task for r in res)


def test_induction_grading_runs_solver_program_on_hidden_inputs(ex):
    hidden = ["[3, 1]", "[2, 9, 4]"]
    gold = [canon_str([1, 3]), canon_str([2, 4, 9])]
    res = grade_induction_batch(ex, [(SORT, hidden, gold),
                                     ("def f(xs):\n    return xs\n", hidden, gold),
                                     ("import os\ndef f(xs):\n    return 1\n", hidden, gold)])
    assert [r.correct for r in res] == [True, False, False]


# ---------------- contamination ----------------

def test_eval_index_flags_copies_and_near_copies():
    eval_programs = [("def f(nums):\n    output = []\n    for n in nums:\n        output.append((nums.count(n), n))\n"
                      "    output.sort(reverse=True)\n    return output\n", "[1, 1, 3]", "[(2, 1), (2, 1), (1, 3)]")]
    idx = EvalIndex.build(eval_programs)
    renamed = ("def f(xs):\n    out = []\n    for x in xs:\n        out.append((xs.count(x), x))\n"
               "    out.sort(reverse=True)\n    return out\n")
    hit = idx.check(renamed, canon_str(([9],)), canon_str([(1, 9)]))
    assert hit is not None and hit.kind in ("ast_hash", "minhash")
    assert idx.check(SORT, canon_str(([3, 1],)), canon_str([1, 3])) is None
    reuse = idx.check(SORT, canon_str(([1, 1, 3],)), canon_str([(2, 1), (2, 1), (1, 3)]))
    assert reuse is not None and reuse.kind == "io_pair"
