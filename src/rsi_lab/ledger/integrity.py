"""Protocol sealing: the pre-registration, config, prompts, eval manifests and
executor hash are hashed together. Runs and evals refuse to start if the
current protocol differs from the sealed one, unless a `deviation` record with a
reason (and the new hash) was appended first. Deviations are always reported.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from rsi_lab.ledger.ledger import Ledger


class ProtocolMismatch(RuntimeError):
    pass


def protocol_hash(paths: list[Path | str], extra: dict[str, str] | None = None) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(p.name.encode() + b"\0")
        h.update(p.read_bytes() + b"\0")
    for k in sorted(extra or {}):
        h.update(f"{k}={extra[k]}\0".encode())
    return h.hexdigest()


def seal(ledger: Ledger, protocol: str, **meta) -> dict:
    return ledger.append("seal", protocol_hash=protocol, **meta)


def current_sealed_hash(ledger: Ledger) -> str | None:
    current = None
    for rec in ledger.records({"seal", "deviation"}):
        if rec["type"] == "seal":
            current = rec["protocol_hash"]
        elif current is not None and rec.get("new_protocol_hash"):
            current = rec["new_protocol_hash"]
    return current


def check_sealed(ledger: Ledger, protocol: str) -> None:
    sealed = current_sealed_hash(ledger)
    if sealed is None:
        raise ProtocolMismatch("no sealed protocol in this run's ledger")
    if sealed != protocol:
        raise ProtocolMismatch(
            f"protocol changed since sealing ({sealed[:12]} -> {protocol[:12]}); "
            "append a deviation record with a reason and new_protocol_hash first")
