from collections import Counter

import pytest
import yaml

from rsi_lab.config import Config
from rsi_lab.ledger.ledger import Ledger
from rsi_lab.rsi.fake_backend import FakeBackend
from rsi_lab.rsi.loop import Orchestrator, SelfPlay
from rsi_lab.sandbox.executor import Executor

SMALL = dict(steps_per_round=2, rounds=2, n_program_prompts=3, n_induction_prompts=2, proposer_group=2,
             solver_attempts=2, replay_groups=2, sandbox_workers=4)


@pytest.fixture(scope="module")
def ex():
    e = Executor(workers=4)
    e.selftest()
    return e


def test_one_step_end_to_end(tmp_path, ex):
    cfg = Config(**SMALL)
    led = Ledger(tmp_path)
    sp = SelfPlay(cfg, FakeBackend(seed=1), ex, led)
    m = sp.step(1)
    assert m["proposals"] == 3 * 2 + 2 * 2
    assert m["valid_program_tasks"] >= 1
    assert sp.backend.updates and sp.backend.updates[0]["rows"] > 0
    types = Counter(r["type"] for r in led.records())
    assert types["proposal"] == m["proposals"] and types["attempt"] > 0 and types["update"] == 1
    assert types["buffer"] >= 1
    ok, _, err = led.verify()
    assert ok, err


def test_seed_tasks_enter_the_buffer(tmp_path, ex):
    sp = SelfPlay(Config(**SMALL), FakeBackend(seed=2), ex, Ledger(tmp_path))
    assert len([t for t in sp.buffer.program_tasks() if t.source == "seed"]) >= 8


def test_shuffled_control_preserves_outcome_multiset(tmp_path, ex):
    cfg = Config(**{**SMALL, "reward_mode": "shuffled", "arm": "control-shuffled"})
    led = Ledger(tmp_path)
    sp = SelfPlay(cfg, FakeBackend(seed=3, skill=0.5), ex, led)
    sp.step(1)
    attempts = [r for r in led.records({"attempt"}) if not r.get("excluded")]
    by_mode = {}
    for a in attempts:
        by_mode.setdefault(a["mode"], ([], []))
        by_mode[a["mode"]][0].append(a["correct_verified"])
        by_mode[a["mode"]][1].append(a["correct_used"])
    for mode, (verified, used) in by_mode.items():
        assert Counter(verified) == Counter(used), mode


def test_orchestrator_gate_rejects_and_rolls_back(tmp_path, ex):
    cfg = Config(**{**SMALL, "rounds": 2, "steps_per_round": 1})
    backend = FakeBackend(seed=4)
    quality = {0: 0.5, 1: 0.5, 2: 0.1}

    def evaluate(b, kind, rnd, tag=None):
        import random
        rng = random.Random(rnd * 100 + (kind == "milestone"))
        return {f"p{i}": (sum(rng.random() < quality[rnd] for _ in range(8)), 8) for i in range(120)}

    orch = Orchestrator(cfg, backend, ex, run_dir=tmp_path / "run", evaluate=evaluate,
                        results_dir=tmp_path / "results")
    summary = orch.run()
    assert summary["accepted_rounds"] == [1]
    assert summary["rejected_rounds"] == [2]
    led = Ledger(tmp_path / "run")
    assert any(r["type"] == "rollback" for r in led.records())
    assert led.verify()[0]
    files = sorted((tmp_path / "results" / "main").glob("round-*.yaml"))
    assert [f.name for f in files] == ["round-00.yaml", "round-01.yaml", "round-02.yaml"]
    rec2 = yaml.safe_load(files[2].read_text())
    assert rec2["gate"]["accept"] is False
    # buffer after rollback excludes tasks first added in the rejected round
    round2_ids = {r["op"]["task"]["task_id"] for r in led.records({"buffer"})
                  if r["round"] == 2 and r["op"]["op"] == "add"}
    assert not (round2_ids & set(orch.selfplay.buffer.entries))


def test_truncated_rows_are_kept_but_down_weighted(tmp_path, ex):
    cfg = Config(**{**SMALL, "max_new_solver": 3})  # every fake solver answer is longer than 3 tokens
    led = Ledger(tmp_path)
    sp = SelfPlay(cfg, FakeBackend(seed=5), ex, led)
    m = sp.step(1)
    upd = next(led.records({"update"}))
    assert upd["masked"]["solver"]["truncated_rows_scaled"] > 0
    assert m["rows"] > 0  # truncated rows still train (negative signal against rambling)


def test_config_rejects_gate_k_larger_than_routine_n():
    with pytest.raises(ValueError):
        Config(routine_n=2, gate_ks=(1, 8))
    Config(routine_n=8, gate_ks=(1, 8))


def test_step_reports_proposer_diagnostics(tmp_path, ex):
    sp = SelfPlay(Config(**SMALL), FakeBackend(seed=6), ex, Ledger(tmp_path))
    m = sp.step(1)
    for key in ("proposer_valid_rate", "distinct_signatures", "fresh_solve_rate", "parse_fail_rate"):
        assert key in m, key
    assert 0.0 <= m["proposer_valid_rate"] <= 1.0


# ----------------------------------------------------------------------------- resume after a crash

class Crash(Exception):
    pass


def _quality_eval(crash_at=None, tags=None):
    import random
    state = {"crashed": False}

    def evaluate(b, kind, rnd, tag=None):
        if tags is not None:
            tags.append((kind, rnd, tag))
        if crash_at == (kind, rnd) and not state["crashed"]:
            state["crashed"] = True
            raise Crash("simulated OOM")
        rng = random.Random(rnd * 100 + (kind == "milestone"))
        return {f"p{i}": (sum(rng.random() < 0.5 for _ in range(8)), 8) for i in range(120)}
    return evaluate


def test_resume_after_a_crash_mid_round_finishes_the_run(tmp_path, ex):
    cfg = Config(**{**SMALL, "rounds": 3, "steps_per_round": 1})
    evaluate = _quality_eval(crash_at=("routine", 2))
    with pytest.raises(Crash):
        Orchestrator(cfg, FakeBackend(seed=7), ex, tmp_path / "run", evaluate, tmp_path / "results").run()
    backend = FakeBackend(seed=8)
    orch = Orchestrator(cfg, backend, ex, tmp_path / "run", evaluate, tmp_path / "results", resume=True)
    summary = orch.run()
    assert sorted(summary["accepted_rounds"] + summary["rejected_rounds"]) == [1, 2, 3]
    led = Ledger(tmp_path / "run")
    assert led.verify()[0]
    types = Counter(r["type"] for r in led.records())
    assert types["run_start"] == 1 and types["resume"] == 1 and types["run_end"] == 1
    assert types["round_done"] == 4                       # rounds 0..3, round 2 once
    resume = next(led.records({"resume"}))
    assert resume["from_round"] == 2 and resume["abandoned_round"] == 2
    # buffer: no seed duplicates, and nothing added by the abandoned attempt at round 2
    seeds = [t for t in orch.selfplay.buffer.program_tasks() if t.source == "seed"]
    assert len(seeds) == len({t.task_id for t in seeds}) >= 8
    abandoned = {r["op"]["task"]["task_id"] for r in led.records({"buffer"})
                 if r["round"] == 2 and r["seq"] < resume["seq"] and r["op"]["op"] == "add"}
    redone = {r["op"]["task"]["task_id"] for r in led.records({"buffer"})
              if r["round"] == 2 and r["seq"] > resume["seq"] and r["op"]["op"] == "add"}
    assert abandoned and not ((abandoned - redone) & set(orch.selfplay.buffer.entries))
    files = sorted((tmp_path / "results" / "main").glob("round-*.yaml"))
    assert [f.name for f in files] == ["round-00.yaml", "round-01.yaml", "round-02.yaml", "round-03.yaml"]


def test_rollback_after_a_resume_that_abandoned_round_zero_keeps_the_seed_tasks(tmp_path, ex):
    # Real failure (main arm, 2026-12-12): a crash during round 0's evals made round 0 "abandoned"; the
    # rollback at round 2 then rebuilt the buffer without the seed tasks and crashed on their later updates.
    import random
    cfg = Config(**{**SMALL, "rounds": 2, "steps_per_round": 1})
    quality = {0: 0.5, 1: 0.5, 2: 0.1}
    state = {"crashed": False}

    def evaluate(b, kind, rnd, tag=None):
        if (kind, rnd) == ("routine", 0) and not state["crashed"]:
            state["crashed"] = True
            raise Crash("simulated Metal error in round 0")
        rng = random.Random(rnd * 100 + (kind == "milestone"))
        return {f"p{i}": (sum(rng.random() < quality[rnd] for _ in range(8)), 8) for i in range(120)}

    with pytest.raises(Crash):
        Orchestrator(cfg, FakeBackend(seed=14), ex, tmp_path / "run", evaluate, tmp_path / "results").run()
    orch = Orchestrator(cfg, FakeBackend(seed=15), ex, tmp_path / "run", evaluate, tmp_path / "results",
                        resume=True)
    live_seeds = {t.task_id for t in orch.selfplay.buffer.program_tasks() if t.source == "seed"}
    summary = orch.run()
    assert summary["rejected_rounds"] == [2]
    assert live_seeds and live_seeds <= set(orch.selfplay.buffer.entries)


def test_resumed_backend_starts_from_the_last_accepted_checkpoint(tmp_path, ex):
    cfg = Config(**{**SMALL, "rounds": 2, "steps_per_round": 1})
    first = FakeBackend(seed=9)
    with pytest.raises(Crash):
        Orchestrator(cfg, first, ex, tmp_path / "run", _quality_eval(crash_at=("routine", 2)),
                     tmp_path / "results").run()
    fresh = FakeBackend(seed=10, skill=0.0)
    Orchestrator(cfg, fresh, ex, tmp_path / "run", _quality_eval(), tmp_path / "results", resume=True)
    assert fresh.skill > 0.0  # loaded from the round-1 checkpoint before any new step


def test_existing_run_requires_resume(tmp_path, ex):
    cfg = Config(**{**SMALL, "rounds": 1, "steps_per_round": 1})
    Orchestrator(cfg, FakeBackend(seed=11), ex, tmp_path / "run", _quality_eval(), tmp_path / "results").run()
    with pytest.raises(RuntimeError, match="resume"):
        Orchestrator(cfg, FakeBackend(seed=11), ex, tmp_path / "run", _quality_eval(), tmp_path / "results")


def test_resuming_a_finished_run_does_nothing(tmp_path, ex):
    cfg = Config(**{**SMALL, "rounds": 1, "steps_per_round": 1})
    s1 = Orchestrator(cfg, FakeBackend(seed=12), ex, tmp_path / "run", _quality_eval(), tmp_path / "results").run()
    tags = []
    s2 = Orchestrator(cfg, FakeBackend(seed=12), ex, tmp_path / "run", _quality_eval(tags=tags),
                      tmp_path / "results", resume=True).run()
    assert s2 == s1 and tags == []
    assert Counter(r["type"] for r in Ledger(tmp_path / "run").records())["run_end"] == 1


def test_eval_tags_name_the_checkpoint_evaluated(tmp_path, ex):
    cfg = Config(**{**SMALL, "rounds": 1, "steps_per_round": 1})
    tags = []
    Orchestrator(cfg, FakeBackend(seed=13), ex, tmp_path / "run", _quality_eval(tags=tags),
                 tmp_path / "results").run()
    ckpts = {r["round"]: r["ckpt_hash"] for r in Ledger(tmp_path / "run").records({"checkpoint"})}
    for kind, rnd, tag in tags:
        assert tag.startswith(f"{kind}-r{rnd:02d}-") and tag.endswith(ckpts[rnd][:12])
