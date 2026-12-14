"""Advantages.

Solver rows use W-REINFORCE rewards directly (no normalization). Proposer rows
are normalized within the G proposals sampled from the same prompt. When a role
has only one sample per prompt, an EMA baseline per (role, mode) is the fallback
(SPIRAL's role-conditioned baseline idea).
"""

from __future__ import annotations

import math


def group_normalize(rewards: list[float], eps: float = 1e-4) -> list[float]:
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    std = math.sqrt(sum((r - mean) ** 2 for r in rewards) / n)
    if std < 1e-9:
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in rewards]


class EMABaseline:
    def __init__(self, decay: float = 0.95):
        self.decay = decay
        self.values: dict = {}

    def advantage(self, key, reward: float) -> float:
        b = self.values.get(key, 0.0)
        adv = reward - b
        self.values[key] = self.decay * b + (1 - self.decay) * reward
        return adv


def pairwise_advantages(correct: list[bool], beta: float = 1.0) -> list[float]:
    """DPO-style solver advantages (v1 option, idea from SelfForge-35B's DPO on failure traces).

    Our update is a single on-policy step, so every pair starts at log-ratio 0 against the policy that
    sampled it. The DPO gradient there is beta * sigmoid(0) = beta/2 times (grad logp(win) - grad logp(loss)),
    averaged over all (win, loss) pairs in the group. Collected per row and scaled by group size n:
    a win gets beta*n/(2*n_win), a loss gets -beta*n/(2*n_loss). The group sums to zero, and a group
    without both a win and a loss contributes nothing (unlike W-REINFORCE, which pushes all-wrong groups
    down). No reference model is needed.
    """
    n = len(correct)
    wins = sum(1 for c in correct if c)
    losses = n - wins
    if wins == 0 or losses == 0:
        return [0.0] * n
    return [beta * n / (2 * wins) if c else -beta * n / (2 * losses) for c in correct]
