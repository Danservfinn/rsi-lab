"""CRUXEval (MIT): output prediction (O, = deduction) and input prediction (I, = abduction).

The 800 programs are split ONCE, from a fixed seed, into disjoint sets:
milestone/H1 (256: 128 O + 128 I), routine/gate (128: 64 + 64), probe/H2 (256)
and spare (160). CRUXEval-P re-renames identifiers and draws new inputs for the
milestone programs, recomputing gold in the sandbox, as a contamination check.
"""

from __future__ import annotations

import ast
import json
import random

from rsi_lab.evals.suites.common import EvalProblem, download
from rsi_lab.sandbox.executor import Executor, Job
from rsi_lab.tasks.literals import LiteralError, canon_str, parse_args_text, safe_literal
from rsi_lab.tasks.signatures import _Bound, probe_inputs

SIZES = {"milestone": 256, "routine": 128, "probe": 256}
PARTITION_SEED = 20261210


def load_rows() -> list[dict]:
    path = download("cruxeval-org/cruxeval", "test.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def partition(rows: list[dict], seed: int = PARTITION_SEED) -> dict[str, list[tuple[str, str]]]:
    ids = sorted(r["id"] for r in rows)
    random.Random(seed).shuffle(ids)
    out, start = {}, 0
    for name, size in SIZES.items():
        chunk = ids[start:start + size]
        out[name] = [(pid, "O" if i % 2 == 0 else "I") for i, pid in enumerate(chunk)]
        start += size
    out["spare"] = [(pid, "O") for pid in ids[start:]]
    return out


def problems_from_rows(rows: list[dict], modes: dict[str, str]) -> list[EvalProblem]:
    out = []
    for r in rows:
        mode = modes.get(r["id"])
        if mode is None:
            continue
        try:
            gold = canon_str(safe_literal(r["output"]))
        except LiteralError:
            continue
        out.append(EvalProblem(pid=f"cruxeval-{mode}/{r['id']}", kind=f"cruxeval-{mode}",
                               program=r["code"].rstrip() + "\n", input_text=r["input"], output_repr=r["output"],
                               gold_canon=gold))
    return out


def build_sets(rows: list[dict] | None = None) -> dict[str, list[EvalProblem]]:
    rows = rows if rows is not None else load_rows()
    parts = partition(rows)
    by_id = {r["id"]: r for r in rows}
    return {name: problems_from_rows([by_id[pid] for pid, _ in items], dict(items)) for name, items in parts.items()}


def _rename(program: str) -> str:
    tree = ast.parse(program)
    b = _Bound()
    b.visit(tree)
    mapping = {n: f"v{i}" for i, n in enumerate(b.names)}

    class R(ast.NodeTransformer):
        def visit_Name(self, node):
            node.id = mapping.get(node.id, node.id)
            return node

        def visit_arg(self, node):
            node.arg = mapping.get(node.arg, node.arg)
            return node

        def visit_FunctionDef(self, node):
            node.name = mapping.get(node.name, node.name)
            self.generic_visit(node)
            return node

    return ast.unparse(R().visit(tree)) + "\n"


def perturb(problems: list[EvalProblem], ex: Executor, seed: int) -> list[EvalProblem]:
    """CRUXEval-P: renamed identifiers + a new input from a seeded RNG; gold recomputed (3 seeds must agree)."""
    rng = random.Random(seed)
    out = []
    for p in problems:
        try:
            program = _rename(p.program)
            new_input = probe_inputs(parse_args_text(p.input_text), rng, 1)
        except (SyntaxError, LiteralError, ValueError):
            continue
        if not new_input:
            continue
        results = ex.run_many([Job(program=program, inputs=[new_input[0]], per_call_cpu=1.0, policy="trusted",
                                   hash_seed=s) for s in (1, 2, 3)])
        outs = set()
        for r in results:
            if r.status != "ok" or r.results[0].status != "ok":
                outs.add(None)
                continue
            try:
                outs.add(canon_str(safe_literal(r.results[0].repr)))
            except LiteralError:
                outs.add(None)
        if len(outs) != 1 or None in outs:
            continue
        gold = outs.pop()
        out.append(EvalProblem(pid="cruxeval-P/" + p.pid.split("/", 1)[1], kind="cruxeval-P", program=program,
                               input_text=new_input[0], output_repr=results[0].results[0].repr, gold_canon=gold))
    return out
