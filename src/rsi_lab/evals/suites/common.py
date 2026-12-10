"""Shared eval types."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data"
MANIFESTS = ROOT / "prereg" / "manifests"


@dataclass
class EvalProblem:
    pid: str
    kind: str  # cruxeval-O | cruxeval-I | cruxeval-P | humaneval | rgym
    program: str = ""
    input_text: str = ""
    output_repr: str = ""
    gold_canon: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"pid": self.pid, "kind": self.kind, "program": self.program, "input_text": self.input_text,
                "output_repr": self.output_repr, "gold_canon": self.gold_canon, "meta": self.meta}

    @classmethod
    def from_dict(cls, d: dict) -> "EvalProblem":
        return cls(**d)


def approx_equal(a, b, atol: float) -> bool:
    """Structural equality with float tolerance; bool and int are distinct (pre-registered)."""
    ta, tb = type(a), type(b)
    if ta is bool or tb is bool:
        return ta is tb and a == b
    if ta in (int, float) and tb in (int, float):
        return abs(a - b) <= atol if (ta is float or tb is float) else a == b
    if ta is not tb:
        return False
    if ta in (list, tuple):
        return len(a) == len(b) and all(approx_equal(x, y, atol) for x, y in zip(a, b))
    if ta is dict:
        return a.keys() == b.keys() and all(approx_equal(a[k], b[k], atol) for k in a)
    return a == b


def save_manifest(name: str, problems: list[EvalProblem]) -> str:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    data = json.dumps([p.to_dict() for p in problems], indent=1, sort_keys=True)
    (MANIFESTS / f"{name}.json").write_text(data)
    return hashlib.sha256(data.encode()).hexdigest()


def load_manifest(name: str) -> list[EvalProblem]:
    return [EvalProblem.from_dict(d) for d in json.loads((MANIFESTS / f"{name}.json").read_text())]


def download(repo_id: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset",
                                local_dir=str(DATA / repo_id.replace("/", "__"))))
