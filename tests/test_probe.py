import pytest

from rsi_lab.config import Config
from rsi_lab.evals.suites.common import EvalProblem
from rsi_lab.rsi.fake_backend import FakeBackend
from rsi_lab.rsi.probe import generate_probe_tasks, teaching_probe
from rsi_lab.sandbox.executor import Executor
from rsi_lab.tasks.literals import canon_str


@pytest.fixture(scope="module")
def ex():
    e = Executor(workers=4)
    e.selftest()
    return e


def _eval_set():
    return [EvalProblem(pid=f"cruxeval-O/p{i}", kind="cruxeval-O", program=f"def f(n):\n    return (n * 3 + {i}) % 7\n",
                        input_text=str(i), output_repr=str((i * 3 + i) % 7), gold_canon=canon_str((i * 3 + i) % 7))
            for i in range(6)]


def test_generate_probe_tasks_until_enough_valid(ex):
    cfg = Config(probe_valid_tasks=5, proposer_group=2, n_program_prompts=2)
    tasks, stats = generate_probe_tasks(FakeBackend(seed=1), ex, cfg, cap_rounds=10)
    assert len(tasks) == 5
    assert stats["attempted"] >= 5 and stats["valid"] >= 5


def test_teaching_probe_reports_gain_per_seed_and_units(ex):
    cfg = Config(probe_valid_tasks=4, probe_steps=2, probe_seeds=(11, 22), probe_eval_n=2, proposer_group=2,
                 n_program_prompts=2, solver_attempts=2)
    baselines: dict = {}
    res = teaching_probe(FakeBackend(seed=2), ex, cfg, student_factory=lambda seed: FakeBackend(seed=seed, skill=0.2),
                         eval_problems=_eval_set(), baselines=baselines)
    assert set(res["gain_by_seed"]) == {11, 22}
    assert len(res["units"]) == 2 * 6  # problem x seed units for the H2 slope test
    assert set(baselines) == {11, 22}  # computed once, reused next round
    res2 = teaching_probe(FakeBackend(seed=3), ex, cfg, student_factory=lambda seed: FakeBackend(seed=seed, skill=0.2),
                          eval_problems=_eval_set(), baselines=baselines)
    assert res2["baseline_reused"] is True
