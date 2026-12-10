"""HumanEval+ (evalplus, Apache-2.0) without running its numpy test harness.

The dataset's check() holds literal `inputs` and `results` lists plus an atol.
We extract them in the parent (trusted dataset code, ast.literal_eval only), run
ONLY the model's function in the sandbox (policy "eval"), and compare outputs in
the parent with approx_equal (bool != int; float tolerance = atol, or 1e-6 when
the expected value has floats and atol is 0, as evalplus does).
"""

from __future__ import annotations

import ast
import json

from rsi_lab.evals.suites.common import EvalProblem, download


def _find(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return node.value
    return None


def _has_float(v) -> bool:
    if type(v) is float:
        return True
    if isinstance(v, (list, tuple)):
        return any(_has_float(x) for x in v)
    if isinstance(v, dict):
        return any(_has_float(x) for x in v.values())
    return False


def problem_from_row(row: dict) -> EvalProblem | None:
    try:
        tree = ast.parse(row["test"])
        inputs = ast.literal_eval(_find(tree, "inputs"))
        results = ast.literal_eval(_find(tree, "results"))
    except (ValueError, TypeError, SyntaxError, AttributeError):
        return None
    atol = 0.0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "assertion" \
                and len(node.args) == 3:
            try:
                atol = float(ast.literal_eval(node.args[2]))
            except (ValueError, TypeError):
                pass
    if len(inputs) != len(results) or not inputs:
        return None
    arg_texts = []
    for inp in inputs:
        try:
            text = ", ".join(repr(a) for a in inp)
            ast.literal_eval("(" + text + ",)")
        except (ValueError, SyntaxError, TypeError, MemoryError):
            return None
        arg_texts.append(text)
    tol = atol if atol else (1e-6 if any(_has_float(r) for r in results) else 0.0)
    return EvalProblem(pid=row["task_id"].replace("HumanEval", "humaneval"), kind="humaneval", program=row["prompt"],
                       meta={"entry": row["entry_point"], "inputs": arg_texts, "expected": json.dumps(results),
                             "atol": tol})


def build() -> tuple[list[EvalProblem], list[str]]:
    path = download("evalplus/humanevalplus", "test.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    probs, skipped = [], []
    for r in rows:
        p = problem_from_row(r)
        (probs.append(p) if p is not None else skipped.append(r["task_id"]))
    return probs, skipped
