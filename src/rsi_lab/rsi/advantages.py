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
