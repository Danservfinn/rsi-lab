"""Sample n completions per eval problem and grade them (sandbox runs code; parent compares)."""

from __future__ import annotations

import difflib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from rsi_lab.evals.suites.common import EvalProblem, approx_equal
from rsi_lab.rsi.parsing import ParseError, extract_answer, parse_literal_answer, parse_program_answer
from rsi_lab.rsi.prompts import abduction_prompt, deduction_prompt
from rsi_lab.sandbox.executor import Executor, Job
from rsi_lab.tasks.grade import grade_deduction
from rsi_lab.tasks.literals import LiteralError, canon_str, parse_args_text, safe_literal


def humaneval_prompt(p: EvalProblem) -> str:
    return ("Complete the Python function below. Think briefly inside <think></think>, then give the complete "
            "function, including the def line and any imports, inside <answer></answer> as a ```python block.\n\n"
            f"```python\n{p.program.rstrip()}\n```\n<think>\n")


def rgym_prompt(p: EvalProblem) -> str:
    return (f"{p.meta['question']}\n\nThink briefly inside <think></think>, then give only the final answer "
            "inside <answer></answer>.\n<think>\n")


def prompt_for(p: EvalProblem) -> str:
    if p.kind in ("cruxeval-O", "cruxeval-P"):
        return deduction_prompt(SimpleNamespace(program=p.program, input_text=p.input_text))
    if p.kind == "cruxeval-I":
        return abduction_prompt(SimpleNamespace(program=p.program, output_repr=p.output_repr))
    if p.kind == "humaneval":
        return humaneval_prompt(p)
    if p.kind == "rgym":
        return rgym_prompt(p)
    raise ValueError(p.kind)


def _answer(text: str) -> str | None:
    try:
        return extract_answer(text)[0]
    except ParseError:
        return None


def evaluate_problems(backend, ex: Executor | None, problems: list[EvalProblem], n: int, max_new: int,
                      block: int | None = None, progress_path: str | Path | None = None, log=None):
    """Returns ({pid: (correct, n)}, details) where details holds per-sample correctness.

    Problems are generated and graded `block` at a time. With `progress_path`, each finished problem is
    appended to a JSONL file and problems already there are skipped, so a crashed multi-hour eval resumes.
    """
    done: dict[str, list[bool]] = {}
    if progress_path is not None:
        progress_path = Path(progress_path)
        if progress_path.exists():
            for line in progress_path.read_text().splitlines():
                rec = json.loads(line)
                if rec["n"] != n:
                    raise ValueError(f"{progress_path} holds results for n={rec['n']}, not n={n}")
                done[rec["pid"]] = rec["correct"]
    todo = [p for p in problems if p.pid not in done]
    block = block or len(todo) or 1
    t0 = time.time()
    for s in range(0, len(todo), block):
        part = todo[s:s + block]
        _, got = _evaluate_block(backend, ex, part, n, max_new)
        if progress_path is not None:
            progress_path.parent.mkdir(parents=True, exist_ok=True)
            with progress_path.open("a") as f:
                for p in part:
                    f.write(json.dumps({"pid": p.pid, "n": n, "correct": got[p.pid]}) + "\n")
        done.update(got)
        if log:
            k = s + len(part)
            el = time.time() - t0
            log(f"[eval] {k}/{len(todo)} new problems ({len(problems) - len(todo)} resumed), "
                f"{el / 60:.1f} min elapsed, ~{el / k * (len(todo) - k) / 60:.0f} min left")
    correct = {p.pid: done[p.pid] for p in problems}
    return {pid: (sum(v), len(v)) for pid, v in correct.items()}, correct


def _evaluate_block(backend, ex: Executor | None, problems: list[EvalProblem], n: int, max_new: int):
    gens = backend.generate([prompt_for(p) for p in problems], n, max_new)
    correct: dict[str, list[bool]] = {p.pid: [False] * n for p in problems}
    jobs, owners = [], []
    for p, group in zip(problems, gens):
        for j, ro in enumerate(group):
            ans = _answer(ro.text)
            if ans is None:
                continue
            if p.kind in ("cruxeval-O", "cruxeval-P"):
                correct[p.pid][j] = grade_deduction(parse_literal_answer(ans), p.gold_canon)
            elif p.kind == "rgym":
                correct[p.pid][j] = ans.strip() == p.meta["answer"].strip()
            elif p.kind == "cruxeval-I":
                lit = parse_literal_answer(ans)
                try:
                    parse_args_text(lit)
                except LiteralError:
                    continue
                jobs.append(Job(program=p.program, inputs=[lit], per_call_cpu=1.0, policy="trusted", hash_seed=0))
                owners.append((p, j))
            elif p.kind == "humaneval":
                try:
                    prog = parse_program_answer(ans)
                except ParseError:
                    continue
                jobs.append(Job(program=prog, inputs=p.meta["inputs"], per_call_cpu=1.0, policy="eval",
                                entry=p.meta["entry"], max_input_chars=200_000))
                owners.append((p, j))
    results = ex.run_many(jobs) if jobs else []
    for (p, j), r in zip(owners, results):
        if r.status != "ok":
            continue
        if p.kind == "cruxeval-I":
            c = r.results[0]
            if c.status == "ok":
                try:
                    correct[p.pid][j] = canon_str(safe_literal(c.repr)) == p.gold_canon
                except LiteralError:
                    pass
        else:
            expected = json.loads(p.meta["expected"])
            ok = len(r.results) == len(expected)
            for c, exp in zip(r.results, expected):
                if not ok:
                    break
                if c.status != "ok":
                    ok = False
                    break
                try:
                    got = safe_literal(c.repr)
                except LiteralError:
                    ok = False
                    break
                ok = approx_equal(got, _tuplify_like(exp, got), p.meta["atol"])
            correct[p.pid][j] = ok
    counts = {pid: (sum(v), len(v)) for pid, v in correct.items()}
    return counts, correct


def _tuplify_like(expected, got):
    """JSON turned tuples into lists; restore tuple-ness where the model returned a tuple of matching shape."""
    if type(got) is tuple and isinstance(expected, list) and len(got) == len(expected):
        return tuple(_tuplify_like(e, g) for e, g in zip(expected, got))
    if type(got) is list and isinstance(expected, list) and len(got) == len(expected):
        return [_tuplify_like(e, g) for e, g in zip(expected, got)]
    return expected


def memorization_similarity(generated: str, truth: str) -> float:
    return difflib.SequenceMatcher(None, generated[: len(truth)], truth).ratio()


def memorization_probe(backend, problems: list[EvalProblem], max_new: int = 160) -> dict:
    """Round-0 contamination signal: give the first line of each eval program and measure how closely
    the model reproduces the rest. High similarity suggests the program was memorized in pretraining."""
    prompts, truths = [], []
    for p in problems:
        lines = p.program.splitlines()
        if len(lines) < 2:
            continue
        prompts.append("```python\n" + lines[0] + "\n")
        truths.append("\n".join(lines[1:]))
    gens = backend.generate(prompts, 1, max_new)
    sims = [memorization_similarity(g[0].text, t) for g, t in zip(gens, truths)]
    return {"n": len(sims), "mean_similarity": sum(sims) / max(1, len(sims)),
            "share_over_0.8": sum(s >= 0.8 for s in sims) / max(1, len(sims))}
