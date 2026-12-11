"""Append-only, hash-chained JSONL ledger (one file per round).

Every proposal, verdict, attempt, reward, update, eval, gate decision and
infrastructure error is a record. Each record carries the previous record's
hash, so edits or deletions anywhere break `verify()`. The task buffer and all
round results are projections rebuilt from this ledger.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

GENESIS = "0" * 64


def _digest(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


class Ledger:
    def __init__(self, run_dir: Path | str):
        self.dir = Path(run_dir) / "ledger"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.round = 0
        self.last_hash = GENESIS
        self.seq = 0
        files = self._files()
        if files:
            last = None
            with open(files[-1], "rb") as fh:
                for line in fh:
                    if line.strip():
                        last = line
            if last is None and len(files) > 1:
                for f in reversed(files[:-1]):
                    lines = [ln for ln in f.read_bytes().splitlines() if ln.strip()]
                    if lines:
                        last = lines[-1]
                        break
            if last is not None:
                rec = json.loads(last)
                self.last_hash, self.seq, self.round = rec["hash"], rec["seq"], rec.get("round", 0)

    def _files(self) -> list[Path]:
        return sorted(self.dir.glob("round-*.jsonl"))

    def set_round(self, r: int) -> None:
        self.round = int(r)

    RESERVED = frozenset({"seq", "ts", "round", "type", "prev_hash", "hash"})

    def append(self, type: str, **data) -> dict:
        clash = self.RESERVED & data.keys()
        if clash:  # a data field named "hash" was silently replaced by the record hash (found 2026-12-11)
            raise ValueError(f"reserved ledger keys: {sorted(clash)}")
        self.seq += 1
        rec = {"seq": self.seq, "ts": time.time(), "round": self.round, "type": type, "prev_hash": self.last_hash}
        rec.update(data)
        rec["hash"] = _digest(rec)
        line = json.dumps(rec, sort_keys=True, ensure_ascii=True) + "\n"
        path = self.dir / f"round-{self.round:04d}.jsonl"
        with open(path, "a", encoding="ascii") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        self.last_hash = rec["hash"]
        return rec

    def records(self, types: set[str] | None = None):
        for f in self._files():
            with open(f, encoding="ascii") as fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        if types is None or rec["type"] in types:
                            yield rec

    def verify(self) -> tuple[bool, int, str]:
        prev, seq, n = GENESIS, 0, 0
        try:
            for rec in self.records():
                n += 1
                if rec["prev_hash"] != prev:
                    return False, n, f"broken chain at seq {rec.get('seq')}: prev_hash mismatch"
                if _digest(rec) != rec["hash"]:
                    return False, n, f"hash mismatch at seq {rec.get('seq')}"
                if rec["seq"] != seq + 1:
                    return False, n, f"sequence gap at seq {rec.get('seq')}"
                prev, seq = rec["hash"], rec["seq"]
        except (ValueError, KeyError) as e:
            return False, n, f"unreadable record: {e}"
        return True, n, ""
