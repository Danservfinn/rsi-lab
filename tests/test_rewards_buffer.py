import random

import pytest

from rsi_lab.rsi.advantages import EMABaseline, group_normalize
from rsi_lab.rsi.buffer import TaskBuffer
from rsi_lab.rsi.diversity import cluster_sizes, diversity_penalty
from rsi_lab.rsi.rewards import RewardConfig, permute_pool, proposer_reward, solver_rewards
from rsi_lab.tasks.model import ProgramTask

CFG = RewardConfig()


def test_solver_rewards_w_reinforce_with_length_penalty_among_correct():
    r = solver_rewards([True, True, False, True], [100, 300, 50, 200], CFG)
    assert r[2] == -1.0
    assert r[0] == pytest.approx(0.1)               # shortest correct
    assert r[1] == pytest.approx(0.1 * (1 - 0.2))   # longest correct
    assert r[3] == pytest.approx(0.1 * (1 - 0.2 * 0.5))


def test_single_correct_answer_gets_full_positive_reward():
    assert solver_rewards([False, True], [10, 400], CFG) == [-1.0, pytest.approx(0.1)]


def test_proposer_reward_learnability_and_diversity():
    assert proposer_reward(False, None, 1, 8, CFG) == -1.0
    assert proposer_reward(True, 1.0, 1, 8, CFG) == -0.5
    assert proposer_reward(True, 0.0, 1, 8, CFG) == -0.5
    assert proposer_reward(True, 0.25, 1, 8, CFG) == pytest.approx(0.75)
    # 3 near-identical proposals in a batch of 8: penalty 0.5 * 2/7
    assert proposer_reward(True, 0.25, 3, 8, CFG) == pytest.approx(0.75 - 0.5 * 2 / 7)


def test_cluster_sizes_and_penalty():
    assert cluster_sizes(["a", "b", "a", None, "a"]) == [3, 1, 3, 1, 3]
    assert diversity_penalty(1, 8) == 0.0
    assert diversity_penalty(3, 1) == 0.0


def test_permute_pool_preserves_multiset_and_is_seeded():
    vals = [True, False, False, True, False, True, True, False]
    a = permute_pool(vals, random.Random(7))
    b = permute_pool(vals, random.Random(7))
    assert a == b and sorted(a) == sorted(vals)
    assert any(permute_pool(vals, random.Random(s)) != vals for s in range(5))


def test_group_normalize_and_ema_baseline():
    adv = group_normalize([1.0, 0.0, 0.0, 1.0])
    assert adv[0] == pytest.approx(-adv[1]) and adv[0] > 0
    assert group_normalize([0.5, 0.5]) == [0.0, 0.0]
    ema = EMABaseline(decay=0.5)
    assert ema.advantage(("proposer", "ded"), 1.0) == 1.0   # baseline starts at 0
    assert ema.advantage(("proposer", "ded"), 1.0) == pytest.approx(0.5)


def _task(i, sig="s"):
    return ProgramTask(program=f"def f(x):\n    return x + {i}\n", input_text=str(i), output_repr=str(2 * i),
                       output_canon=f'["i","{2 * i}"]', input_canon=f'["t",[["i","{i}"]]]', signature=f"{sig}{i}" if sig == "s" else sig,
                       ast_hash=f"h{i}", step=0)


def test_buffer_admission_by_accuracy():
    buf = TaskBuffer()
    buf.add(_task(1), {"deduction": (2, 4), "abduction": (0, 4)})
    buf.add(_task(2), {"deduction": (4, 4), "abduction": (4, 4)})
    assert buf.status(_task(1).task_id, "deduction") == "active"
    assert buf.status(_task(1).task_id, "abduction") == "frontier"
    assert buf.status(_task(2).task_id, "deduction") == "archived"


def test_replay_prefers_learnable_tasks():
    buf = TaskBuffer()
    buf.add(_task(1), {"deduction": (5, 10)})   # p ~ 0.5 -> highest weight
    buf.add(_task(2), {"deduction": (1, 10)})   # p ~ 0.17
    rng = random.Random(0)
    picks = [buf.sample_replay(rng, 1, uniform_frac=0.0, frontier_eps=0.0)[0][0] for _ in range(400)]
    assert picks.count(_task(1).task_id) > picks.count(_task(2).task_id)


def test_buffer_rebuilds_from_ledger_records():
    buf = TaskBuffer()
    t = _task(3)
    buf.add(t, {"deduction": (1, 4)})
    buf.update(t.task_id, "deduction", 2, 4)
    rebuilt = TaskBuffer.from_records(buf.as_records())
    assert rebuilt.p(t.task_id, "deduction") == pytest.approx(buf.p(t.task_id, "deduction"))


def test_reference_sampling_prefers_distinct_signatures():
    buf = TaskBuffer()
    for i in range(6):
        buf.add(_task(i, sig="same" if i < 4 else "diff"), {"deduction": (1, 2)})
    refs = buf.sample_references(random.Random(1), 2)
    assert len({r.signature for r in refs}) == 2
