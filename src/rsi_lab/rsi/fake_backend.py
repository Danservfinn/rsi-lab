"""Deterministic stand-in for the MLX backend, for loop tests without a model.

It proposes simple one-int-argument programs, answers deduction correctly with
probability `skill` (which rises with each update), and otherwise guesses. Its
answers still go through the real parser, sandbox and graders.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from rsi_lab.rsi.backend_api import Rollout, TrainRow

_PROG = re.compile(r"Now:\n```python\n(.*?)```", re.S)


class FakeBackend:
    def __init__(self, seed: int = 0, skill: float = 0.4, learn_rate: float = 0.05):
        self.rng = random.Random(seed)
        self.skill = skill
        self.learn_rate = learn_rate
        self.updates: list[dict] = []

    # ------------------------------------------------------------- generation
    def _completion(self, prompt: str) -> str:
        r = self.rng
        if prompt.startswith("You design short Python puzzles"):
            if r.random() < 0.15:
                return "no code here\n</answer>"
            a, b, m = r.randint(2, 9), r.randint(0, 9), r.randint(5, 13)
            body = f"def f(n):\n    return (n * {a} + {b}) % {m}\n"
            if r.random() < 0.3:
                body = f"def f(n):\n    total = 0\n    for i in range(n % 7):\n        total += i * {a}\n    return total % {m}\n"
            return f"{body}```\n```input\n{r.randint(0, 30)}\n```\n</answer>"
        if prompt.startswith("Below is a Python function"):
            vals = r.sample(range(0, 40), 6)
            lines = "\n".join(str(v) for v in vals)
            return f"{lines}\n```\nMessage: arithmetic on n\n</answer>"
        if prompt.startswith("Predict the exact return value"):
            m = _PROG.search(prompt)
            call = re.search(r"Call: f\((.*)\)\n<think>\n$", prompt)
            if m and call and r.random() < self.skill:
                g: dict = {}
                try:
                    exec(m.group(1), {"__builtins__": {"range": range}}, g)  # fake's own trivial programs only
                    val = g["f"](int(call.group(1)))
                    return f"<think>compute</think>\n<answer>{val!r}</answer>"
                except Exception:
                    pass
            return f"<think>guess</think>\n<answer>{r.randint(0, 12)}</answer>"
        if prompt.startswith("Find an input"):
            return f"<think>guess</think>\n<answer>{r.randint(0, 30)}</answer>"
        if prompt.startswith("Rewrite the function below"):
            m = _PROG.search(prompt)  # the fake "optimizes" by returning the same code: correct, not faster
            return f"<answer>\n```python\n{m.group(1) if m else 'def f(n):\n    return n'}```\n</answer>"
        if prompt.startswith("Write a Python function f"):
            k = r.randint(1, 9)
            return f"<answer>\n```python\ndef f(n):\n    return (n * {k}) % 7\n```\n</answer>"
        return "<answer>0</answer>"

    def generate(self, prompts: list[str], group_size: int, max_tokens: int) -> list[list[Rollout]]:
        out = []
        for i, p in enumerate(prompts):
            group = []
            for _ in range(group_size):
                text = self._completion(p)
                n = self.count_tokens(text)
                finish = "stop"
                if n > max_tokens:
                    text, finish = " ".join(text.split()[:max_tokens]), "length"
                group.append(Rollout(prompt_index=i, text=text, n_tokens=min(n, max_tokens), finish_reason=finish))
            out.append(group)
        return out

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    # ------------------------------------------------------------- training
    def update(self, rows: list[TrainRow], planned_rows: dict[str, int]) -> dict:
        roles = {r.role for r in rows}
        self.updates.append({"rows": len(rows), "roles": sorted(roles)})
        self.skill = min(0.95, self.skill + self.learn_rate)
        return {"loss": -sum(r.advantage for r in rows) / max(1, len(rows)), "rows": len(rows),
                "grad_norm": 1.0, "skill": self.skill}

    def save(self, path: str) -> str:
        Path(path).mkdir(parents=True, exist_ok=True)
        blob = json.dumps({"skill": self.skill}).encode()
        (Path(path) / "state.json").write_bytes(blob)
        return hashlib.sha256(blob).hexdigest()

    def load(self, path: str) -> None:
        self.skill = json.loads((Path(path) / "state.json").read_text())["skill"]
