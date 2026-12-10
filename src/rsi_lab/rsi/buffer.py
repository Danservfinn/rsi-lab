"""Task buffer: a projection rebuilt from ledger records (so a gate rejection can roll it back).

Per (task, mode) it keeps a Beta posterior over the current policy's solve rate.
Admission: 0 < acc < 1 -> active; acc == 0 -> frontier (re-tested with small
probability); acc == 1 -> archived. Replay groups are sampled with weight
p(1-p) (LILO, arXiv 2502.12272) plus a small uniform share (STP-style replay),
and are always RE-ROLLED with the current policy (never reused off-policy).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from rsi_lab.tasks.model import InductionTask, ProgramTask


@dataclass
class ModeStats:
    successes: int = 0
    trials: int = 0

    @property
    def p(self) -> float:
        return (self.successes + 1) / (self.trials + 2)


@dataclass
class Entry:
    task: ProgramTask | InductionTask
    modes: dict[str, ModeStats] = field(default_factory=dict)
    status: dict[str, str] = field(default_factory=dict)


def _status(succ: int, trials: int) -> str:
    if trials == 0:
        return "frontier"
    if succ == 0:
        return "frontier"
    if succ == trials:
        return "archived"
    return "active"


class TaskBuffer:
    def __init__(self):
        self.entries: dict[str, Entry] = {}
        self._log: list[dict] = []

    # ---------------------------------------------------------------- mutation
    def add(self, task, acc_by_mode: dict[str, tuple[int, int]]) -> None:
        e = self.entries.get(task.task_id) or Entry(task=task)
        for mode, (s, n) in acc_by_mode.items():
            e.modes[mode] = ModeStats(s, n)
            e.status[mode] = _status(s, n)
        self.entries[task.task_id] = e
        self._log.append({"op": "add", "kind": type(task).__name__, "task": task.to_dict(),
                          "acc": {m: list(v) for m, v in acc_by_mode.items()}})

    def update(self, task_id: str, mode: str, successes: int, trials: int) -> None:
        e = self.entries[task_id]
        st = e.modes.setdefault(mode, ModeStats())
        st.successes += successes
        st.trials += trials
        e.status[mode] = _status(successes, trials)  # status follows the latest measurement
        self._log.append({"op": "update", "task_id": task_id, "mode": mode, "s": successes, "n": trials})

    # ---------------------------------------------------------------- queries
    def p(self, task_id: str, mode: str) -> float:
        return self.entries[task_id].modes[mode].p

    def status(self, task_id: str, mode: str) -> str:
        return self.entries[task_id].status.get(mode, "frontier")

    def program_tasks(self) -> list[ProgramTask]:
        return [e.task for e in self.entries.values() if isinstance(e.task, ProgramTask)]

    def __len__(self) -> int:
        return len(self.entries)

    def sample_replay(self, rng: random.Random, k: int, uniform_frac: float = 0.05,
                      frontier_eps: float = 0.05) -> list[tuple[str, str]]:
        active, frontier, everything = [], [], []
        for tid, e in self.entries.items():
            for mode, st in e.status.items():
                everything.append((tid, mode))
                if st == "active":
                    p = e.modes[mode].p
                    active.append(((tid, mode), p * (1 - p)))
                elif st == "frontier":
                    frontier.append((tid, mode))
        out = []
        for _ in range(k):
            u = rng.random()
            if everything and u < uniform_frac:
                out.append(rng.choice(everything))
            elif frontier and u < uniform_frac + frontier_eps:
                out.append(rng.choice(frontier))
            elif active:
                keys, weights = zip(*active)
                out.append(rng.choices(keys, weights=weights, k=1)[0])
            elif everything:
                out.append(rng.choice(everything))
        return out

    def sample_references(self, rng: random.Random, k: int, seeds_only: bool = False) -> list[ProgramTask]:
        pool = [t for t in self.program_tasks() if not seeds_only or t.source == "seed"]
        rng.shuffle(pool)
        picked, sigs = [], set()
        for t in pool:
            if t.signature not in sigs:
                picked.append(t)
                sigs.add(t.signature)
            if len(picked) == k:
                return picked
        for t in pool:  # not enough distinct signatures: fill
            if t not in picked:
                picked.append(t)
            if len(picked) == k:
                break
        return picked

    # ---------------------------------------------------------------- persistence
    def as_records(self) -> list[dict]:
        return list(self._log)

    @classmethod
    def from_records(cls, records: list[dict]) -> "TaskBuffer":
        buf = cls()
        for r in records:
            if r["op"] == "add":
                kind = InductionTask if r["kind"] == "InductionTask" else ProgramTask
                buf.add(kind(**r["task"]), {m: tuple(v) for m, v in r["acc"].items()})
            elif r["op"] == "update":
                buf.update(r["task_id"], r["mode"], r["s"], r["n"])
        return buf
