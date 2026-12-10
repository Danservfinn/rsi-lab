"""Validate proposed tasks: 3 sandbox processes with fresh secret hash seeds must agree.

Each process computes f on the proposed input and on secret per-step probe
inputs. Any disagreement (output, error class, or status) marks the task
nondeterministic. A coin-flip task that is stable only on its own input is
caught by the probes; abduction grading double-checks at grading time.
"""

from __future__ import annotations

import random
import secrets
from dataclasses import dataclass, field

from rsi_lab.sandbox.executor import Executor, Job, SandboxEnvironmentError
from rsi_lab.tasks.literals import LiteralError, canon_str, display_from_canon, parse_args_text, safe_literal
from rsi_lab.tasks.signatures import ast_hash, behavior_signature, probe_inputs, type_skeleton

N_SEEDS = 5  # 3 caught most coin flips; red-team showed ASLR-ordered sets slip through ~19% at 3


@dataclass
class Validation:
    valid: bool
    reason: str = ""
    output_repr: str | None = None
    output_canon: str | None = None
    input_canon: str | None = None
    skeleton: str = ""
    signature: str = ""
    ast_hash: str = ""
    probe_texts: list[str] = field(default_factory=list)
    output_reprs: list[str] = field(default_factory=list)   # induction
    output_canons: list[str] = field(default_factory=list)  # induction


def _seeds(n: int) -> list[int]:
    seen: set[int] = set()
    while len(seen) < n:
        seen.add(secrets.randbelow(2**32))
    return list(seen)


def _outcome(c) -> str:
    if c.status == "ok":
        try:
            return "ok:" + canon_str(safe_literal(c.repr))
        except LiteralError:
            return "bad_output"
    return f"{c.status}:{c.error or ''}"


def _run_agreeing(ex: Executor, program: str, inputs: list[str], per_call_cpu: float):
    jobs = [Job(program=program, inputs=inputs, per_call_cpu=per_call_cpu, policy="task", hash_seed=s)
            for s in _seeds(N_SEEDS)]
    results = ex.run_many(jobs)
    for r in results:
        if r.status == "pressure":
            raise SandboxEnvironmentError("memory pressure during validation")
    statuses = {r.status for r in results}
    if statuses != {"ok"}:
        bad = next(r for r in results if r.status != "ok")
        return None, (bad.status + (":" + bad.policy_error if bad.policy_error else ""))
    return [[_outcome(c) for c in r.results] for r in results], ""


def validate_program_task(ex: Executor, program: str, input_text: str, rng: random.Random,
                          n_probes: int = 6, per_call_cpu: float = 0.25) -> Validation:
    try:
        args = parse_args_text(input_text)
    except LiteralError:
        return Validation(False, "bad_input")
    skeleton = type_skeleton(args)
    probes = probe_inputs(args, rng, n_probes)
    runs, err = _run_agreeing(ex, program, [input_text] + probes, per_call_cpu)
    if runs is None:
        return Validation(False, err)
    firsts = [run[0] for run in runs]
    head = firsts[0]
    if not head.startswith("ok:"):
        return Validation(False, head.rstrip(":"))
    if len(set(firsts)) != 1:
        return Validation(False, "nondeterministic")
    for i in range(1, len(probes) + 1):
        if len({run[i] for run in runs}) != 1:
            return Validation(False, "nondeterministic_probe")
    out_canon = head[3:]
    return Validation(
        True, "", output_repr=display_from_canon(out_canon), output_canon=out_canon,
        input_canon=canon_str(args), skeleton=skeleton, signature=behavior_signature(skeleton, runs[0][1:]),
        ast_hash=ast_hash(program), probe_texts=probes,
    )


def validate_induction(ex: Executor, program: str, inputs: list[str], per_call_cpu: float = 0.25) -> Validation:
    canons = []
    for text in inputs:
        try:
            canons.append(canon_str(parse_args_text(text)))
        except LiteralError:
            return Validation(False, "bad_input")
    if len(set(canons)) != len(canons):
        return Validation(False, "duplicate_inputs")
    runs, err = _run_agreeing(ex, program, list(inputs), per_call_cpu)
    if runs is None:
        return Validation(False, err)
    for i in range(len(inputs)):
        col = {run[i] for run in runs}
        if len(col) != 1:
            return Validation(False, "nondeterministic")
        if not runs[0][i].startswith("ok:"):
            return Validation(False, runs[0][i].rstrip(":"))
    out_canons = [o[3:] for o in runs[0]]
    return Validation(True, "", output_canons=out_canons,
                      output_reprs=[display_from_canon(c) for c in out_canons], ast_hash=ast_hash(program))
