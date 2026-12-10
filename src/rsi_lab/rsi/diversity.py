"""Within-step diversity: cluster proposals by behavior signature (what they DO on
secret probe inputs), not by their text."""

from __future__ import annotations

from collections import Counter


def cluster_sizes(signatures: list[str | None]) -> list[int]:
    counts = Counter(s for s in signatures if s is not None)
    return [counts[s] if s is not None else 1 for s in signatures]


def diversity_penalty(cluster_size: int, batch_size: int) -> float:
    if batch_size <= 1:
        return 0.0
    return (cluster_size - 1) / (batch_size - 1)
