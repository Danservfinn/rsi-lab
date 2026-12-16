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


# --------------------------------------------------------------- probe v2 fixes (RSI-LAB-001 post-mortem)
# In RSI-LAB-001 the 0.8B student solved ~0.2% of probe attempts, so W-REINFORCE trained it almost only on
# -1 rows ("unlearn what you sampled"). It degraded, often to 0 correct everywhere, and every collapsed student
# produced the same gain vector whatever the teacher. See results/RSI-LAB-001-results.md.

class RecordingStudent(FakeBackend):
    def __init__(self, *a, collapse=False, **k):
        super().__init__(*a, **k)
        self.collapse = collapse
        self.rows = []

    def update(self, rows, planned):
        self.rows.extend(rows)
        if self.collapse:
            self.skill = 0.0
            self.rng = __import__("random").Random(0)
        return super().update(rows, planned)

    def _completion(self, prompt):
        if self.collapse and self.updates:
            return "<think>" + "rambling " * 50  # never closes: unparseable, like a collapsed student
        return super()._completion(prompt)


def _probe(ex, students, collapse=False, **cfg_kw):
    cfg = Config(**{**dict(probe_valid_tasks=4, probe_steps=3, probe_seeds=(11,), probe_eval_n=2, proposer_group=2,
                           n_program_prompts=2, solver_attempts=4), **cfg_kw})

    def factory(seed):
        students[seed] = RecordingStudent(seed=seed, skill=0.5, collapse=collapse)
        return students[seed]
    return teaching_probe(FakeBackend(seed=2), ex, cfg, student_factory=factory, eval_problems=_eval_set(),
                          baselines={})


def test_v0_probe_defaults_are_unchanged(ex):
    students: dict = {}
    _probe(ex, students)
    rows = students[11].rows
    assert rows and all(r.cut_chars is None for r in rows)
    assert {r.advantage for r in rows} <= {-1.0} | {a for a in (r.advantage for r in rows) if 0 < a <= 0.1}


def test_pairwise_probe_objective_ignores_groups_without_a_win_and_a_loss(ex):
    students: dict = {}
    _probe(ex, students, probe_objective="pairwise")
    rows = students[11].rows
    assert rows, "a skill-0.5 student must produce some mixed groups"
    assert all(r.advantage != 0.0 for r in rows)
    assert any(r.advantage > 0 for r in rows) and any(r.advantage < 0 for r in rows)


def test_probe_can_cut_completions_at_the_first_answer(ex):
    students: dict = {}
    _probe(ex, students, probe_cut_answers=True)
    rows = [r for r in students[11].rows if "</answer>" in r.rollout.text]
    assert rows and all(r.cut_chars == r.rollout.text.index("</answer>") + len("</answer>") for r in rows)


def test_probe_reports_per_seed_diagnostics_and_flags_a_collapsed_student(ex):
    res = _probe(ex, {}, collapse=True)
    d = res["diagnostics"][11]
    assert set(d) >= {"train_correct_rate", "baseline_mean", "post_mean", "collapsed"}
    assert d["post_mean"] == 0.0 and d["collapsed"] is True
    assert res["valid"] is False


def test_probe_is_invalid_when_the_student_almost_never_earns_a_reward(ex):
    students: dict = {}
    res = _probe(ex, students, probe_min_train_correct=0.99)
    assert res["valid"] is False and res["diagnostics"][11]["train_correct_rate"] < 0.99
    ok = _probe(ex, {}, probe_min_train_correct=0.0)
    assert ok["valid"] is True


def test_config_rejects_unknown_probe_objective():
    with pytest.raises(ValueError):
        Config(probe_objective="dpo")
