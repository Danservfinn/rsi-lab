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


class Backend(Protocol):
    def generate(self, prompts: list[str], group_size: int, max_tokens: int) -> list[list[Rollout]]: ...

    def count_tokens(self, text: str) -> int: ...

    def update(self, rows: list[TrainRow], planned_rows: dict[str, int]) -> dict: ...

    def save(self, path: str) -> str: ...

    def load(self, path: str) -> None: ...
