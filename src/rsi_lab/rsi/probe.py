"""Teaching-power probe (pre-registered H2): is the IMPROVER itself improving?

At scheduled rounds the frozen proposer generates tasks (references drawn from the
fixed seed set only, with a fixed RNG, so prompts are identical across rounds)
until `probe_valid_tasks` are valid. A fresh small student (Qwen3.5-0.8B-Base + new
LoRA) trains solver-only on them for a fixed budget, once per fixed student seed,
and is evaluated on held-out CRUXEval problems disjoint from the H1 set.
Teaching power = student gain over its untrained baseline (computed once per seed).
If later proposers teach the same student more, the improvement process improved.
"""

from __future__ import annotations

import random

from rsi_lab.config import Config
from rsi_lab.evals.runner import evaluate_problems
from rsi_lab.rsi.backend_api import TrainRow
from rsi_lab.rsi.parsing import ParseError, extract_answer, parse_literal_answer, parse_prefilled_program_proposal
from rsi_lab.rsi.prompts import SEED_TASKS, abduction_prompt, deduction_prompt, program_proposal_prompt
from rsi_lab.rsi.rewards import RewardConfig, solver_rewards
from rsi_lab.sandbox.executor import Executor
from rsi_lab.tasks.grade import grade_abduction_batch, grade_deduction
from rsi_lab.tasks.model import ProgramTask
from rsi_lab.tasks.validate import validate_program_task

PROBE_RNG_SEED = 424242


def _seed_tasks(ex: Executor, cfg: Config) -> list[ProgramTask]:
    rng = random.Random(PROBE_RNG_SEED)
    out = []
    for program, inp in SEED_TASKS:
        v = validate_program_task(ex, program, inp, rng, per_call_cpu=cfg.per_call_cpu_validate)
        out.append(ProgramTask(program, inp, v.output_repr, v.output_canon, v.input_canon, v.signature, v.ast_hash,
                               step=0, source="seed"))
    return out


def generate_probe_tasks(backend, ex: Executor, cfg: Config, cap_rounds: int = 8):
    seeds = _seed_tasks(ex, cfg)
    rng = random.Random(PROBE_RNG_SEED)
    secret = random.Random()
    tasks: dict[str, ProgramTask] = {}
    attempted = 0
    for _ in range(cap_rounds):
        prompts = [program_proposal_prompt(rng.sample(seeds, min(cfg.k_refs, len(seeds))))
                   for _ in range(cfg.n_program_prompts)]
        for group in backend.generate(prompts, cfg.proposer_group, cfg.max_new_proposer):
            for ro in group:
                attempted += 1
                try:
                    (program, inp), _ = parse_prefilled_program_proposal(ro.text)
                except ParseError:
                    continue
                v = validate_program_task(ex, program, inp, secret, per_call_cpu=cfg.per_call_cpu_validate)
                if v.valid:
                    t = ProgramTask(program, inp, v.output_repr, v.output_canon, v.input_canon, v.signature,
                                    v.ast_hash, step=0)
                    tasks.setdefault(t.task_id, t)
                if len(tasks) >= cfg.probe_valid_tasks:
                    return list(tasks.values()), {"attempted": attempted, "valid": len(tasks)}
    return list(tasks.values()), {"attempted": attempted, "valid": len(tasks), "capped": True}


def _train_student(student, ex: Executor, cfg: Config, tasks: list[ProgramTask], seed: int) -> None:
    rng = random.Random(seed)
    rcfg = RewardConfig(lam=cfg.lam, alpha=cfg.alpha)
    for _ in range(cfg.probe_steps):
        batch = rng.sample(tasks, min(4, len(tasks)))
        groups = [(t, "deduction", deduction_prompt(t)) for t in batch] + \
                 [(t, "abduction", abduction_prompt(t)) for t in batch]
        gens = student.generate([g[2] for g in groups], cfg.solver_attempts, cfg.max_new_solver)
        verdicts, abd_items, abd_where = [], [], []
        for gi, ((t, mode, _), rollouts) in enumerate(zip(groups, gens)):
            row = []
            for j, ro in enumerate(rollouts):
                try:
                    ans = parse_literal_answer(extract_answer(ro.text)[0])
                except ParseError:
                    row.append(False)
                    continue
                if mode == "deduction":
                    row.append(grade_deduction(ans, t.output_canon))
                else:
                    row.append(False)
                    abd_items.append((t.program, ans, t.output_canon))
                    abd_where.append((gi, j))
            verdicts.append(row)
        for (gi, j), g in zip(abd_where, grade_abduction_batch(ex, abd_items, per_call_cpu=cfg.per_call_cpu_grade)):
            verdicts[gi][j] = g.correct and not g.invalidate_task
        rows = []
        for (t, mode, prompt), rollouts, row in zip(groups, gens, verdicts):
            for ro, r in zip(rollouts, solver_rewards(row, [x.n_tokens for x in rollouts], rcfg)):
                rows.append(TrainRow(prompt, ro, r, "solver", None))
        student.update(rows, {"solver": len(rows)})


def _per_problem(counts: dict) -> dict[str, float]:
    return {pid: c / n for pid, (c, n) in counts.items()}


def teaching_probe(proposer_backend, ex: Executor, cfg: Config, student_factory, eval_problems, baselines: dict) -> dict:
    tasks, stats = generate_probe_tasks(proposer_backend, ex, cfg)
    reused = all(s in baselines for s in cfg.probe_seeds)
    gain_by_seed, units = {}, []
    for seed in cfg.probe_seeds:
        student = student_factory(seed)
        if seed not in baselines:
            counts, _ = evaluate_problems(student, ex, eval_problems, n=cfg.probe_eval_n * 4, max_new=cfg.eval_max_new)
            baselines[seed] = _per_problem(counts)
        if tasks:
            _train_student(student, ex, cfg, tasks, seed)
        counts, _ = evaluate_problems(student, ex, eval_problems, n=cfg.probe_eval_n, max_new=cfg.eval_max_new)
        post = _per_problem(counts)
        gains = [post[p.pid] - baselines[seed][p.pid] for p in eval_problems]
        units.extend(gains)
        gain_by_seed[seed] = sum(gains) / max(1, len(gains))
        del student
    return {"tasks": len(tasks), "task_stats": stats, "gain_by_seed": gain_by_seed,
            "mean_gain": sum(gain_by_seed.values()) / max(1, len(gain_by_seed)), "units": units,
            "baseline_reused": reused}
