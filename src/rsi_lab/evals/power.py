"""Power simulation for H1 from round-0 per-problem counts (used to set sizes BEFORE sealing).

Each problem's solve probability p0 = (c + 0.5) / (n + 1) is shifted by `effect` on the
logit scale (scaled so the mean pass@1 shift is roughly `effect`), counts are re-sampled
for both arms, and the H1 main-vs-base lower bound is checked.
"""

from __future__ import annotations

import math

import numpy as np

from rsi_lab.evals.passk import pass_at_k
from rsi_lab.evals.stats import paired_bootstrap


def _logit(p):
    return math.log(p / (1 - p))


def simulate_power(base_counts: dict, n: int, k: int, effect: float, n_problems: int | None = None,
                   sims: int = 200, n_boot: int = 1000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    ps = np.array([(c + 0.5) / (m + 1) for c, m in base_counts.values()])
    if n_problems:
        ps = rng.choice(ps, size=n_problems, replace=True)
    # find a logit shift giving the requested mean change in p
    lo, hi = 0.0, 10.0
    for _ in range(40):
        mid = (lo + hi) / 2
        shifted = 1 / (1 + np.exp(-(np.log(ps / (1 - ps)) + mid)))
        lo, hi = (mid, hi) if shifted.mean() - ps.mean() < effect else (lo, mid)
    p1 = 1 / (1 + np.exp(-(np.log(ps / (1 - ps)) + lo)))
    wins = 0
    for s in range(sims):
        c0 = rng.binomial(n, ps)
        c1 = rng.binomial(n, p1)
        a = [pass_at_k(n, int(c), k) for c in c1]
        b = [pass_at_k(n, int(c), k) for c in c0]
        lo_b, _, _ = paired_bootstrap(a, b, n_boot=n_boot, seed=s)
        wins += lo_b > 0
    return wins / sims
