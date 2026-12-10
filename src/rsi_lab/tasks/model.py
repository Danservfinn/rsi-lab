"""Task records. IDs are content hashes so the same task always has the same id."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

MODES = ("deduction", "abduction", "induction")


@dataclass
class ProgramTask:
    """A validated (program, input, output) triple; used for deduction and abduction."""
    program: str
    input_text: str
    output_repr: str
    output_canon: str
    input_canon: str
    signature: str
    ast_hash: str
    step: int
    source: str = "proposed"  # proposed | seed
    task_id: str = field(default="")

    def __post_init__(self):
        if not self.task_id:
            self.task_id = hashlib.sha256((self.program + "\0" + self.input_canon).encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class InductionTask:
    """A program plus 6 validated I/O pairs; the solver sees the first n_visible and a message."""
    program: str
    inputs: list[str]
    output_reprs: list[str]
    output_canons: list[str]
    message: str
    step: int
    n_visible: int = 3
    task_id: str = field(default="")

    def __post_init__(self):
        if not self.task_id:
            key = self.program + "\0" + "\0".join(self.inputs)
            self.task_id = "ind-" + hashlib.sha256(key.encode()).hexdigest()[:12]

    @property
    def visible(self):
        return list(zip(self.inputs[: self.n_visible], self.output_reprs[: self.n_visible]))

    @property
    def hidden_inputs(self):
        return self.inputs[self.n_visible:]

    @property
    def hidden_canons(self):
        return self.output_canons[self.n_visible:]

    def to_dict(self) -> dict:
        return asdict(self)
