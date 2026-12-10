import math
import random

import pytest

from rsi_lab.evals.passk import pass_at_k, pass_at_k_vector
from rsi_lab.evals.stats import (GateDecision, gate, h1_test, h2_slope_test, holm, paired_bootstrap)


def test_pass_at_k_unbiased_estimator():
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_at_k(10, 10, 1) == 1.0
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(10, 3, 10) == 1.0
    assert pass_at_k(5, 1, 2) == pytest.approx(1 - math.comb(4, 2) / math.comb(5, 2))
    # numerically stable for large n
    assert 0.0 < pass_at_k(256, 1, 16) < 1.0
    with pytest.raises(ValueError):
        pass_at_k(4, 1, 8)


def test_holm_adjustment():
    adj = holm([0.01, 0.04, 0.03])
    assert adj == [pytest.approx(0.03), pytest.approx(0.06), pytest.approx(0.06)]


def test_paired_bootstrap_detects_real_difference_and_not_noise():
    rng = random.Random(0)
    base = [rng.random() for _ in range(200)]
    better = [min(1.0, b + 0.1) for b in base]
    lo, hi, p_le0 = paired_bootstrap(better, base, n_boot=2000, seed=1)
    assert lo > 0 and p_le0 < 0.01
    lo2, hi2, p2 = paired_bootstrap(base, base, n_boot=2000, seed=1)
    assert lo2 <= 0 <= hi2


def _counts(ps, n=8, seed=0):
    rng = random.Random(seed)
    return {f"p{i}": (sum(rng.random() < p for _ in range(n)), n) for i, p in enumerate(ps)}


def test_gate_accepts_stable_and_rejects_clear_decline():
    ps = [0.5] * 150
    prev = _counts(ps, seed=1)
    same = _counts(ps, seed=2)
    worse = _counts([0.2] * 150, seed=3)
    assert gate(prev, same, base=prev, ks=(1, 8)).accept
    d = gate(prev, worse, base=prev, ks=(1, 8))
    assert isinstance(d, GateDecision) and not d.accept and d.reasons


def test_h1_requires_both_contrasts():
    base = _counts([0.3] * 200, n=64, seed=1)
    main = _counts([0.5] * 200, n=64, seed=2)
    control = _counts([0.3] * 200, n=64, seed=3)
    res = h1_test(main, base, control, k=16, sesoi=0.02, n_boot=2000)
    assert res.outcome == "supported"
    res2 = h1_test(control, base, main, k=16, sesoi=0.02, n_boot=2000)
    assert res2.outcome in ("falsified", "inconclusive")


def test_h2_slope_test_detects_increasing_teaching_power():
    rounds = [0, 2, 4, 6]
    # per round: list over (problem, seed) of student gains
    rng = random.Random(0)
    rising = {r: [0.01 * r + rng.gauss(0, 0.02) for _ in range(300)] for r in rounds}
    flat = {r: [rng.gauss(0, 0.02) for _ in range(300)] for r in rounds}
    assert h2_slope_test(rising, n_boot=1000).p_value < 0.05
    assert h2_slope_test(flat, n_boot=1000).p_value > 0.05


def test_pass_at_k_vector_orders_problems():
    counts = {"a": (2, 8), "b": (0, 8)}
    assert pass_at_k_vector(counts, 1, ["a", "b"]) == [pytest.approx(0.25), 0.0]
