import json

import pytest

from rsi_lab.evals.runner import evaluate_problems, memorization_similarity
from rsi_lab.evals.suites import cruxeval, humanevalplus, rgym
from rsi_lab.evals.suites.common import EvalProblem, approx_equal
from rsi_lab.rsi.backend_api import Rollout
from rsi_lab.sandbox.executor import Executor

CRUX_ROWS = [
    {"code": "def f(nums):\n    return sorted(nums)", "input": "[3, 1, 2]", "output": "[1, 2, 3]", "id": f"sample_{i}"}
    for i in range(10)
] + [{"code": "def f(text):\n    return text.upper()", "input": "'ab'", "output": "'AB'", "id": "sample_10"}]


@pytest.fixture(scope="module")
def ex():
    e = Executor(workers=4)
    e.selftest()
    return e


def test_cruxeval_partition_is_disjoint_deterministic_and_balanced():
    rows = [{"code": f"def f(x):\n    return x + {i}", "input": str(i), "output": str(2 * i), "id": f"sample_{i}"}
            for i in range(800)]
    p1 = cruxeval.partition(rows, seed=20261210)
    p2 = cruxeval.partition(rows, seed=20261210)
    assert p1 == p2
    sizes = {k: len(v) for k, v in p1.items()}
    assert sizes == {"milestone": 256, "routine": 128, "probe": 256, "spare": 160}
    ids = [pid for v in p1.values() for pid, _ in v]
    assert len(ids) == len(set(ids))
    modes = [m for _, m in p1["milestone"]]
    assert modes.count("O") == 128 and modes.count("I") == 128


class ScriptedBackend:
    """Returns fixed answers per prompt substring."""

    def __init__(self, answers):
        self.answers = answers

    def generate(self, prompts, group_size, max_tokens):
        out = []
        for i, p in enumerate(prompts):
            ans = next(a for key, a in self.answers if key in p)
            out.append([Rollout(i, ans, len(ans.split()), "stop") for _ in range(group_size)])
        return out


def test_cruxeval_output_and_input_problems_are_graded(ex):
    probs = cruxeval.problems_from_rows(CRUX_ROWS[:1], {"sample_0": "O"}) + \
        cruxeval.problems_from_rows([CRUX_ROWS[10]], {"sample_10": "I"})
    backend = ScriptedBackend([("Call: f([3, 1, 2])", "<think>x</think><answer>[1, 2, 3]</answer>"),
                               ("Output: 'AB'", "<answer>'ab'</answer>")])
    counts, _ = evaluate_problems(backend, ex, probs, n=2, max_new=64)
    assert counts == {"cruxeval-O/sample_0": (2, 2), "cruxeval-I/sample_10": (2, 2)}


def test_humanevalplus_extracts_literal_tests_and_grades_in_parent(ex):
    test_code = ("import numpy as np\n\ndef assertion(out, exp, atol):\n    pass\n\ndef check(candidate):\n"
                 "    inputs = [[[1.0, 2.0], 0.5], [[1.0, 1.2], 0.5]]\n    results = [False, True]\n"
                 "    for i, (inp, exp) in enumerate(zip(inputs, results)):\n        assertion(candidate(*inp), exp, 0)\n")
    row = {"task_id": "HumanEval/0", "prompt": "def has_close(xs, t):\n    \"\"\"doc\"\"\"\n",
           "canonical_solution": "", "entry_point": "has_close", "test": test_code}
    prob = humanevalplus.problem_from_row(row)
    assert prob is not None and len(prob.meta["inputs"]) == 2
    good = ("<answer>\n```python\ndef has_close(xs, t):\n    return any(abs(a - b) < t for i, a in enumerate(xs) "
            "for b in xs[i + 1:])\n```\n</answer>")
    bad = "<answer>\n```python\ndef has_close(xs, t):\n    return True\n```\n</answer>"
    counts, _ = evaluate_problems(ScriptedBackend([("has_close", good)]), ex, [prob], n=1, max_new=64)
    assert counts[prob.pid] == (1, 1)
    counts, _ = evaluate_problems(ScriptedBackend([("has_close", bad)]), ex, [prob], n=1, max_new=64)
    assert counts[prob.pid] == (0, 1)


def test_approx_equal_handles_float_tolerance_and_types():
    assert approx_equal([1.0, (2, 3.0000001)], [1.0, (2, 3.0)], atol=1e-6)
    assert not approx_equal([1.0], [1.1], atol=1e-6)
    assert not approx_equal(True, 1, atol=0)
    assert approx_equal({"a": 1}, {"a": 1}, atol=0)


def test_rgym_problems_are_seeded_and_exact_match():
    probs = rgym.build(["spell_backward"], per_dataset=3, seed=7)
    again = rgym.build(["spell_backward"], per_dataset=3, seed=7)
    assert [p.meta["answer"] for p in probs] == [p.meta["answer"] for p in again]
    p = probs[0]
    ok = ScriptedBackend([("", f"<answer>{p.meta['answer']}</answer>")])
    counts, _ = evaluate_problems(ok, None, [p], n=1, max_new=32)
    assert counts[p.pid] == (1, 1)


def test_memorization_similarity():
    assert memorization_similarity("abcdef", "abcdef") == 1.0
    assert memorization_similarity("abcdef", "uvwxyz") < 0.2


def test_eval_cli_can_override_the_sampling_seed(monkeypatch, tmp_path):
    """RSI-LAB-002 Phase 0f: the A/A base eval needs a sampling seed distinct from cfg.seed."""
    import rsi_lab.evals.runner as runner
    from rsi_lab import cli

    seen = {}

    def fake_backend(cfg, model_path=None, seed=None, lr=None):
        seen["seed"] = seed
        return object()

    monkeypatch.setattr(cli, "_backend", fake_backend)
    monkeypatch.setattr(cli, "_executor", lambda cfg=None: None)
    monkeypatch.setattr(runner, "evaluate_problems", lambda *a, **k: ({"cruxeval-O/0": (1, 2)}, {}))
    out = tmp_path / "c.json"
    assert cli.main(["eval", "--suite", "cruxeval_routine", "--problems", "1", "--n", "2",
                     "--seed", "4321", "--save-counts", str(out)]) == 0
    assert seen["seed"] == 4321
    cli.main(["eval", "--suite", "cruxeval_routine", "--problems", "1", "--n", "2"])
    assert seen["seed"] is None  # default: the config seed, as in 001
