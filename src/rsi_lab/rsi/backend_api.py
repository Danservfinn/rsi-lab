"""The model-backend interface used by the loop (MLX in production, a fake in tests)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Rollout:
    prompt_index: int
    text: str
    n_tokens: int
    finish_reason: str  # "stop" | "length"
    tokens: Any = None  # backend-specific sampled token ids


@dataclass
class TrainRow:
    prompt: str
    rollout: Rollout
    advantage: float
    role: str          # "proposer" | "solver"
    cut_chars: int | None = None  # keep completion text[:cut_chars] (first </answer>)


def plan_chunks(n_prompts: int, group_size: int, concurrency: int) -> list[list[tuple[int, int, int]]]:
    """Split n_prompts x group_size samples into chunks of at most `concurrency` sequences.

    Each chunk is a list of (prompt_index, j_lo, j_hi). Small groups pack whole prompts per chunk; a group
    larger than `concurrency` is split across chunks (the 4B at n=64 ran out of GPU memory decoding one
    prompt's 64 samples at once, 2026-12-10).
    """
    concurrency = max(1, concurrency)
    if group_size <= concurrency:
        per = concurrency // max(1, group_size)
        return [[(i, 0, group_size) for i in range(s, min(s + per, n_prompts))] for s in range(0, n_prompts, per)]
    return [[(i, lo, min(lo + concurrency, group_size))]
            for i in range(n_prompts) for lo in range(0, group_size, concurrency)]


class Backend(Protocol):
    def generate(self, prompts: list[str], group_size: int, max_tokens: int) -> list[list[Rollout]]: ...

    def count_tokens(self, text: str) -> int: ...

    def update(self, rows: list[TrainRow], planned_rows: dict[str, int]) -> dict: ...

    def save(self, path: str) -> str: ...

    def load(self, path: str) -> None: ...
