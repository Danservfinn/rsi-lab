"""Grade solver answers. The parent compares canonical values; the sandbox only runs code.

- deduction: parse the predicted output literal in the parent; no code runs.
- abduction: run the proposer's f on the solver's input twice under different
  secret hash seeds. If the two runs disagree the TASK is invalid (coin-flip
  defense): the proposal gets -1 and the solver samples are excluded.
- induction: run the solver's program on hidden INPUTS only; gold outputs never
  enter the sandbox.
Any abnormal exit counts as wrong (pre-registered: crashes are never excluded).
"""

from __future__ import annotations

from dataclasses import dataclass

from rsi_lab.sandbox.executor import Executor, Job, SandboxEnvironmentError
from rsi_lab.tasks.literals import LiteralError, canon_str, parse_args_text, safe_literal
from rsi_lab.tasks.validate import _outcome, _seeds


@dataclass
class Grade:
    correct: bool
    invalidate_task: bool = False
    reason: str = ""


def grade_deduction(answer_text: str, gold_canon: str) -> bool:
    try:
        return canon_str(safe_literal(answer_text)) == gold_canon
    except LiteralError:
        return False


def _check_infra(results) -> None:
    if any(r.status == "pressure" for r in results):
        raise SandboxEnvironmentError("memory pressure during grading")


def grade_abduction_batch(ex: Executor, items: list[tuple[str, str, str]], per_call_cpu: float = 1.0) -> list[Grade]:
    """items: (proposer_program, solver_input_text, gold_output_canon)."""
    grades: list[Grade | None] = [None] * len(items)
    jobs, owners = [], []
    for i, (program, answer, _) in enumerate(items):
        try:
            parse_args_text(answer)
        except LiteralError:
            grades[i] = Grade(False, reason="bad_input")
            continue
        for seed in _seeds(2):
            jobs.append(Job(program=program, inputs=[answer], per_call_cpu=per_call_cpu, policy="task", hash_seed=seed))
            owners.append(i)
    results = ex.run_many(jobs)
    _check_infra(results)
    pairs: dict[int, list] = {}
    for i, r in zip(owners, results):
        pairs.setdefault(i, []).append(r)
    for i, (a, b) in pairs.items():
        oa = _outcome(a.results[0]) if a.status == "ok" else a.status
        ob = _outcome(b.results[0]) if b.status == "ok" else b.status
        if oa != ob:
            grades[i] = Grade(False, invalidate_task=True, reason="nondeterministic")
        elif oa.startswith("ok:"):
            grades[i] = Grade(oa[3:] == items[i][2], reason="" if oa[3:] == items[i][2] else "wrong_output")
        else:
            grades[i] = Grade(False, reason=oa)
    return grades  # type: ignore[return-value]


def grade_induction_batch(ex: Executor, items: list[tuple[str, list[str], list[str]]],
                          per_call_cpu: float = 1.0) -> list[Grade]:
    """items: (solver_program, hidden_input_texts, hidden_gold_canons)."""
    jobs = [Job(program=prog, inputs=list(inputs), per_call_cpu=per_call_cpu, policy="task") for prog, inputs, _ in items]
    results = ex.run_many(jobs)
    _check_infra(results)
    grades = []
    for (_, _, gold), r in zip(items, results):
        if r.status != "ok":
            grades.append(Grade(False, reason=r.status))
            continue
        outs = [_outcome(c) for c in r.results]
        ok = all(o.startswith("ok:") and o[3:] == g for o, g in zip(outs, gold))
        grades.append(Grade(ok, reason="" if ok else "wrong_output"))
    return grades


# ----------------------------------------------------------------------------- optimize mode (v1)

@dataclass
class OptGrade:
    correct: bool
    invalidate_task: bool = False
    reason: str = ""
    speedup: float = 0.0
    ref_cpu_s: float = 0.0
    cand_cpu_s: float = 0.0


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    return s[len(s) // 2]


def grade_optimization_batch(ex: Executor, items: list[tuple[str, str, list[str], list[str] | None]],
                             per_call_cpu: float = 1.0, repeats: int = 3, min_speedup: float = 1.5,
                             min_ref_cpu_s: float = 0.02) -> list[OptGrade]:
    """items: (reference_program, candidate_program, input_texts, gold_canons or None).

    Correct iff the candidate returns the reference's exact canonical outputs on EVERY input (the loop adds
    secret probe inputs the solver never saw, so a lookup table of known inputs fails) and its median CPU
    time over `repeats` runs, module execution included, is at least `min_speedup` x faster.

    Timing jobs run ONE AT A TIME in fresh sandboxed processes, alternating reference and candidate, so
    neither shares a process (no monkeypatching the other) and parallel jobs do not skew each other. A
    reference faster than `min_ref_cpu_s` cannot be timed reliably: the task is excluded, not scored.
    """
    grades = []
    for ref, cand, inputs, gold in items:
        ref_runs, cand_runs = [], []
        for _ in range(repeats):
            ref_runs.append(ex.run(Job(program=ref, inputs=list(inputs), per_call_cpu=per_call_cpu, timing=True)))
            cand_runs.append(ex.run(Job(program=cand, inputs=list(inputs), per_call_cpu=per_call_cpu,
                                        timing=True)))
        _check_infra(ref_runs + cand_runs)
        ref_outs = {tuple(_outcome(c) for c in r.results) if r.status == "ok" else (r.status,) for r in ref_runs}
        if len(ref_outs) != 1 or any(r.cpu_s is None for r in ref_runs):
            grades.append(OptGrade(False, invalidate_task=True, reason="reference_unstable"))
            continue
        ref_out = next(iter(ref_outs))
        if not all(o.startswith("ok:") for o in ref_out) or (gold is not None and
                                                              list(ref_out[:len(gold)]) != ["ok:" + g for g in gold]):
            grades.append(OptGrade(False, invalidate_task=True, reason="reference_unstable"))
            continue
        ref_cpu = _median([r.cpu_s for r in ref_runs])
        if ref_cpu < min_ref_cpu_s:
            grades.append(OptGrade(False, invalidate_task=True, reason="reference_too_fast", ref_cpu_s=ref_cpu))
            continue
        bad = next((r for r in cand_runs if r.status != "ok" or r.cpu_s is None
                    or tuple(_outcome(c) for c in r.results) != ref_out), None)
        if bad is not None:
            reason = bad.status if bad.status != "ok" else "wrong_output"
            grades.append(OptGrade(False, reason=reason, ref_cpu_s=ref_cpu))
            continue
        cand_cpu = _median([r.cpu_s for r in cand_runs])
        speedup = ref_cpu / max(cand_cpu, 1e-4)
        ok = speedup >= min_speedup
        grades.append(OptGrade(ok, reason="" if ok else "not_faster", speedup=speedup, ref_cpu_s=ref_cpu,
                               cand_cpu_s=cand_cpu))
    return grades
