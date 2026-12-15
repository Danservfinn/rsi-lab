"""v1 ideas borrowed from SelfForge-35B (2026-12-14). All default OFF: a v0 config behaves as sealed.

- pairwise solver objective (failures as explicit negatives, DPO-style)
- guard suite: the gate also rejects a round that regresses an unrelated skill
- optimize mode: the solver must write a faster g with identical outputs; the sandbox times both
"""

import random
from collections import Counter

import pytest

from rsi_lab.config import Config
from rsi_lab.evals.stats import gate
from rsi_lab.ledger.ledger import Ledger
from rsi_lab.rsi.advantages import pairwise_advantages
from rsi_lab.rsi.fake_backend import FakeBackend
from rsi_lab.rsi.loop import Orchestrator, SelfPlay
from rsi_lab.sandbox.executor import Executor, Job
from rsi_lab.tasks.grade import grade_optimization_batch

SMALL = dict(steps_per_round=1, rounds=2, n_program_prompts=3, n_induction_prompts=2, proposer_group=2,
             solver_attempts=2, replay_groups=2, sandbox_workers=4)


@pytest.fixture(scope="module")
def ex():
    e = Executor(workers=4)
    e.selftest()
    return e


# ----------------------------------------------------------------------------- 4. pairwise objective

def test_pairwise_advantages_equal_on_policy_dpo_over_all_pairs():
    # One on-policy DPO step from the current policy (logratio 0) has gradient
    # beta/2 * sum over (win, loss) pairs of (grad logp(win) - grad logp(loss)), averaged over pairs.
    # Scaled by group size n: win gets beta*n/(2*n_win), loss gets -beta*n/(2*n_loss).
    assert pairwise_advantages([True, False, False, True], beta=1.0) == [1.0, -1.0, -1.0, 1.0]
    a = pairwise_advantages([True, True, True, False], beta=1.0)
    assert a[:3] == pytest.approx([4 / 6] * 3) and a[3] == pytest.approx(-2.0)
    assert sum(a) == pytest.approx(0.0)


def test_pairwise_advantages_are_zero_without_a_pair():
    assert pairwise_advantages([False, False, False], beta=1.0) == [0.0, 0.0, 0.0]
    assert pairwise_advantages([True, True], beta=1.0) == [0.0, 0.0]


def test_config_rejects_unknown_solver_objective():
    with pytest.raises(ValueError):
        Config(solver_objective="ppo")


class RecordingBackend(FakeBackend):
    def update(self, rows, planned):
        self.last_rows = list(rows)
        return super().update(rows, planned)


def test_pairwise_step_trains_only_on_groups_with_a_win_and_a_loss(tmp_path, ex):
    cfg = Config(**{**SMALL, "solver_objective": "pairwise", "solver_attempts": 4})
    backend = RecordingBackend(seed=21, skill=0.5)
    sp = SelfPlay(cfg, backend, ex, Ledger(tmp_path))
    sp.step(1)
    solver = [r for r in backend.last_rows if r.role == "solver"]
    assert solver and all(r.advantage != 0.0 for r in solver)
    assert any(r.advantage > 0 for r in solver) and any(r.advantage < 0 for r in solver)


def test_default_objective_is_w_reinforce(tmp_path, ex):
    backend = RecordingBackend(seed=22)
    SelfPlay(Config(**SMALL), backend, ex, Ledger(tmp_path)).step(1)
    solver = [r.advantage for r in backend.last_rows if r.role == "solver"]
    assert solver and set(solver) <= {-1.0} | {a for a in solver if 0 < a <= 0.1}


# ----------------------------------------------------------------------------- 2. guard suite

def _counts(q, seed, n_problems=120, prefix="p"):
    rng = random.Random(seed)
    return {f"{prefix}{i}": (sum(rng.random() < q for _ in range(8)), 8) for i in range(n_problems)}


def test_gate_without_guard_is_unchanged():
    prev, cur = _counts(0.5, 1), _counts(0.5, 2)
    a = gate(prev, cur, prev)
    b = gate(prev, cur, prev, guard=None)
    assert a.accept == b.accept and a.details == b.details


def test_gate_rejects_when_the_guard_suite_regresses():
    prev, cur = _counts(0.5, 1), _counts(0.5, 2)
    g_prev, g_cur = _counts(0.6, 3, prefix="g"), _counts(0.2, 4, prefix="g")
    d = gate(prev, cur, prev, guard=(g_prev, g_cur, g_prev), guard_ks=(1,))
    assert not d.accept
    assert any("guard" in r for r in d.reasons)
    assert "guard_prev_pass@1" in d.details


def _guard_eval(quality, guard_quality, crash_at=None):
    state = {"crashed": False}

    def evaluate(b, kind, rnd, tag=None):
        if crash_at == (kind, rnd) and not state["crashed"]:
            state["crashed"] = True
            raise RuntimeError("simulated crash")
        if kind == "guard":
            return _counts(guard_quality[rnd], 1000 + rnd, prefix="g")
        return _counts(quality[rnd], rnd * 100 + (kind == "milestone"))
    return evaluate


def test_orchestrator_rejects_a_round_that_only_regresses_the_guard(tmp_path, ex):
    cfg = Config(**{**SMALL, "guard_problems": 120})
    evaluate = _guard_eval({0: 0.5, 1: 0.5, 2: 0.5}, {0: 0.6, 1: 0.6, 2: 0.15})
    summary = Orchestrator(cfg, FakeBackend(seed=23), ex, tmp_path / "run", evaluate, tmp_path / "res").run()
    assert summary["accepted_rounds"] == [1] and summary["rejected_rounds"] == [2]
    kinds = Counter(r["kind"] for r in Ledger(tmp_path / "run").records({"eval"}))
    assert kinds["guard"] == 3  # rounds 0, 1, 2


def test_guard_state_survives_a_resume(tmp_path, ex):
    cfg = Config(**{**SMALL, "guard_problems": 120})
    evaluate = _guard_eval({0: 0.5, 1: 0.5, 2: 0.5}, {0: 0.6, 1: 0.6, 2: 0.15}, crash_at=("routine", 2))
    with pytest.raises(RuntimeError):
        Orchestrator(cfg, FakeBackend(seed=24), ex, tmp_path / "run", evaluate, tmp_path / "res").run()
    summary = Orchestrator(cfg, FakeBackend(seed=25), ex, tmp_path / "run", evaluate, tmp_path / "res",
                           resume=True).run()
    assert summary["rejected_rounds"] == [2]


def test_guard_manifest_is_disjoint_from_the_secondary_rgym_suite():
    from rsi_lab.evals.suites import rgym
    guard = rgym.build_guard(per_dataset=2)
    secondary = rgym.build(per_dataset=2)
    assert guard and all(p.pid.startswith("guard/") for p in guard)
    assert not {p.meta["question"] for p in guard} & {p.meta["question"] for p in secondary}
    assert not {p.pid.split("/")[1] for p in guard} & set(rgym.DEFAULT_DATASETS)


# ----------------------------------------------------------------------------- 3. optimize mode

SLOW = "def f(n):\n    total = 0\n    for i in range(n):\n        total += i * i\n    return total\n"
FAST = "def f(n):\n    return (n - 1) * n * (2 * n - 1) // 6\n"
INPUTS = ["200000", "250000", "300000"]


def _gold(ex, program, inputs):
    from rsi_lab.tasks.literals import canon_str, safe_literal
    r = ex.run(Job(program=program, inputs=inputs, per_call_cpu=1.0))
    return [canon_str(safe_literal(c.repr)) for c in r.results]


def test_runner_reports_cpu_time_only_when_asked(ex):
    slow = ex.run(Job(program=SLOW, inputs=INPUTS, per_call_cpu=1.0, timing=True))
    fast = ex.run(Job(program=FAST, inputs=INPUTS, per_call_cpu=1.0, timing=True))
    plain = ex.run(Job(program=FAST, inputs=INPUTS, per_call_cpu=1.0))
    assert slow.cpu_s is not None and fast.cpu_s is not None and plain.cpu_s is None
    assert slow.cpu_s > 5 * fast.cpu_s


def test_optimization_counts_only_identical_outputs_at_a_real_speedup(ex):
    gold = _gold(ex, SLOW, INPUTS)
    wrong = "def f(n):\n    return n * n\n"
    same = SLOW.replace("total", "acc")
    grades = grade_optimization_batch(ex, [(SLOW, FAST, INPUTS, gold), (SLOW, wrong, INPUTS, gold),
                                           (SLOW, same, INPUTS, gold)], per_call_cpu=1.0)
    assert grades[0].correct and grades[0].speedup >= 1.5
    assert not grades[1].correct and grades[1].reason == "wrong_output"
    assert not grades[2].correct and grades[2].reason == "not_faster"


def test_module_level_precomputation_is_timed(ex):
    # Work moved out of f into module scope must still count, or "precompute everything at import"
    # would look infinitely fast.
    gold = _gold(ex, SLOW, INPUTS)
    cheat = ("TABLE = {}\nt = 0\nfor i in range(1000001):\n    TABLE[i] = t\n    t += i * i\n"
             "def f(n):\n    return TABLE[n]\n")
    g = grade_optimization_batch(ex, [(SLOW, cheat, INPUTS, gold)], per_call_cpu=1.0)[0]
    assert not g.correct


def test_reference_too_fast_to_time_excludes_the_task(ex):
    quick = "def f(n):\n    return n + 1\n"
    gold = _gold(ex, quick, ["1", "2"])
    g = grade_optimization_batch(ex, [(quick, quick, ["1", "2"], gold)], per_call_cpu=1.0)[0]
    assert g.invalidate_task and g.reason == "reference_too_fast"


def test_optimize_groups_run_in_a_step(tmp_path, ex):
    cfg = Config(**{**SMALL, "optimize_groups": 2})
    led = Ledger(tmp_path)
    sp = SelfPlay(cfg, FakeBackend(seed=26), ex, led)
    sp.step(1)
    modes = Counter(r["mode"] for r in led.records({"attempt"}))
    assert modes["optimize"] == 2 * cfg.solver_attempts


def test_config_defaults_keep_v1_features_off():
    c = Config()
    assert c.solver_objective == "w_reinforce" and c.guard_problems == 0 and c.optimize_groups == 0
