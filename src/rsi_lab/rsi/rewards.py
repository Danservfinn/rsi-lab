"""Rewards for both roles, plus the pre-registered controls.

Solver (W-REINFORCE, arXiv 2506.01347): correct = lam * (1 - alpha * len_norm),
wrong/malformed/crashed = -1. len_norm is the answer's length relative to the
other CORRECT answers in its group, so shorter correct answers earn more and the
loop gets cheaper every round.

Proposer (AZR-style learnability, reimplemented): invalid/crashed = -1;
solve rate 0 or 1 = -0.5; otherwise 1 - acc. Minus a diversity penalty for
behavior-signature clusters within the step (R-Zero idea, reimplemented).

Control arm `shuffled`: permute verified outcomes within each (role, mode) pool
across the step, then feed the permuted values to everything downstream. This
keeps the reward distribution (including the share of negatives) but breaks
the link between an answer and its reward.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from rsi_lab.rsi.diversity import diversity_penalty


@dataclass(frozen=True)
class RewardConfig:
    lam: float = 0.1
    alpha: float = 0.2
    wrong: float = -1.0
    extreme: float = -0.5
    invalid: float = -1.0
    diversity_beta: float = 0.5


def solver_rewards(correct: list[bool], lengths: list[int], cfg: RewardConfig) -> list[float]:
    """Rewards for one group of attempts at the same (task, mode)."""
    lens = [n for c, n in zip(correct, lengths) if c]
    lo, hi = (min(lens), max(lens)) if lens else (0, 0)
    out = []
    for c, n in zip(correct, lengths):
        if not c:
            out.append(cfg.wrong)
            continue
        norm = (n - lo) / (hi - lo) if hi > lo else 0.0
        out.append(cfg.lam * (1.0 - cfg.alpha * norm))
    return out


def proposer_reward(valid: bool, acc: float | None, cluster_size: int, batch_size: int, cfg: RewardConfig) -> float:
    if not valid or acc is None:
        return cfg.invalid
    base = cfg.extreme if acc <= 0.0 or acc >= 1.0 else 1.0 - acc
    return base - cfg.diversity_beta * diversity_penalty(cluster_size, batch_size)


def permute_pool(values: list, rng: random.Random) -> list:
    out = list(values)
    rng.shuffle(out)
    return out
