"""Unbiased pass@k (Chen et al. 2021), in the numerically stable product form."""

from __future__ import annotations


def pass_at_k(n: int, c: int, k: int) -> float:
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if c < 0 or c > n:
        raise ValueError("c out of range")
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def pass_at_k_vector(counts: dict[str, tuple[int, int]], k: int, ids: list[str]) -> list[float]:
    return [pass_at_k(counts[i][1], counts[i][0], k) for i in ids]


def mean_pass_at_k(counts: dict[str, tuple[int, int]], k: int) -> float:
    ids = sorted(counts)
    v = pass_at_k_vector(counts, k, ids)
    return sum(v) / len(v) if v else 0.0
