"""Run configuration (flat, YAML-backed). Part of the sealed protocol."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    # identity
    arm: str = "main"                      # main | control-shuffled | control-format
    reward_mode: str = "verified"          # verified | shuffled | format
    seed: int = 1234
    model_path: str = "models/qwen3.5-4b-base-4bit"
    # schedule
    rounds: int = 6
    steps_per_round: int = 10
    # proposer
    n_program_prompts: int = 8
    n_induction_prompts: int = 4
    proposer_group: int = 4
    k_refs: int = 2
    # solver
    solver_attempts: int = 4
    replay_groups: int = 4
    # tokens
    max_new_proposer: int = 640
    max_new_solver: int = 384
    max_prompt_proposer: int = 450
    max_prompt_solver: int = 250
    # rewards
    lam: float = 0.1
    alpha: float = 0.2
    diversity_beta: float = 0.5
    # sandbox
    per_call_cpu_validate: float = 0.25
    per_call_cpu_grade: float = 1.0
    sandbox_workers: int = 6
    footprint_mb: int = 512
    # training
    lr: float = 2e-5
    lora_rank: int = 8
    lora_scale: float = 4.0
    grad_clip: float = 1.0
    microbatch_tokens: int = 6000
    loss_norm_tokens: int = 640
    w_proposer: float = 1.0
    w_solver: float = 1.0
    # generation
    concurrency: int = 48
    temperature: float = 1.0
    # evaluation and gate
    routine_problems: int = 128
    routine_n: int = 8
    milestone_problems: int = 256
    milestone_n: int = 64
    milestone_rounds: tuple = (0, 4, -1)
    gate_ks: tuple = (1, 8)
    gate_alpha: float = 0.05
    eval_max_new: int = 384
    secondary_cap: int = 0               # max problems per secondary suite at milestones (0 = all)
    # teaching probe
    probe_rounds: tuple = (0, 2, 4, -1)
    probe_model_path: str = "models/qwen3.5-0.8b-base-4bit"
    probe_valid_tasks: int = 128
    probe_steps: int = 30
    probe_seeds: tuple = (11, 22, 33)
    probe_eval_problems: int = 256
    probe_eval_n: int = 8

    def __post_init__(self):
        if max(self.gate_ks) > self.routine_n:
            raise ValueError(f"gate_ks {self.gate_ks} exceed routine_n={self.routine_n}")
        if self.reward_mode not in ("verified", "shuffled", "format"):
            raise ValueError(f"unknown reward_mode {self.reward_mode!r}")

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        data = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        for f in fields(cls):
            if f.name in data and isinstance(f.default, tuple):
                data[f.name] = tuple(data[f.name])
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, default=list).encode()).hexdigest()
