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
from rsi_lab.rsi.advantages import pairwise_advantages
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


def _train_student(student, ex: Executor, cfg: Config, tasks: list[ProgramTask], seed: int) -> dict:
    """Solver-only training of a fresh student. Returns how often it earned a reward (instrument check)."""
    rng = random.Random(seed)
    rcfg = RewardConfig(lam=cfg.lam, alpha=cfg.alpha)
    n_correct = n_rows = n_length = 0
    for _ in range(cfg.probe_steps):
        batch = rng.sample(tasks, min(4, len(tasks)))
        groups = [(t, "deduction", deduction_prompt(t)) for t in batch] + \
                 [(t, "abduction", abduction_prompt(t)) for t in batch]
        gens = student.generate([g[2] for g in groups], cfg.solver_attempts, cfg.max_new_solver)
        verdicts, cuts, abd_items, abd_where = [], [], [], []
        for gi, ((t, mode, _), rollouts) in enumerate(zip(groups, gens)):
            row, cut = [], []
            for j, ro in enumerate(rollouts):
                try:
                    text, end = extract_answer(ro.text)
                    cut.append(end)
                    ans = parse_literal_answer(text)
                except ParseError:
                    row.append(False)
                    if len(cut) == j:
                        cut.append(None)
                    continue
                if mode == "deduction":
                    row.append(grade_deduction(ans, t.output_canon))
                else:
                    row.append(False)
                    abd_items.append((t.program, ans, t.output_canon))
                    abd_where.append((gi, j))
            verdicts.append(row)
            cuts.append(cut)
        for (gi, j), g in zip(abd_where, grade_abduction_batch(ex, abd_items, per_call_cpu=cfg.per_call_cpu_grade)):
            verdicts[gi][j] = g.correct and not g.invalidate_task
        rows = []
        for (t, mode, prompt), rollouts, row, cut in zip(groups, gens, verdicts, cuts):
            n_correct += sum(row)
            n_rows += len(row)
            n_length += sum(ro.finish_reason == "length" for ro in rollouts)
            if cfg.probe_objective == "pairwise":
                advs = pairwise_advantages(row, cfg.pair_beta)
            else:
                advs = solver_rewards(row, [x.n_tokens for x in rollouts], rcfg)
            for ro, a, c in zip(rollouts, advs, cut):
                if cfg.probe_objective == "pairwise" and a == 0.0:
                    continue
                rows.append(TrainRow(prompt, ro, a, "solver", c if cfg.probe_cut_answers else None))
        if rows:
            student.update(rows, {"solver": len(rows)})
    return {"train_correct_rate": n_correct / max(1, n_rows), "train_length_rate": n_length / max(1, n_rows),
            "train_rows": n_rows}


def _per_problem(counts: dict) -> dict[str, float]:
    return {pid: c / n for pid, (c, n) in counts.items()}


def teaching_probe(proposer_backend, ex: Executor, cfg: Config, student_factory, eval_problems, baselines: dict) -> dict:
    tasks, stats = generate_probe_tasks(proposer_backend, ex, cfg)
    reused = all(s in baselines for s in cfg.probe_seeds)
    gain_by_seed, units, diagnostics = {}, [], {}
    for seed in cfg.probe_seeds:
        student = student_factory(seed)
        if seed not in baselines:
            counts, _ = evaluate_problems(student, ex, eval_problems, n=cfg.probe_eval_n * 4, max_new=cfg.eval_max_new)
            baselines[seed] = _per_problem(counts)
        train = _train_student(student, ex, cfg, tasks, seed) if tasks else {"train_correct_rate": 0.0,
                                                                              "train_length_rate": 0.0, "train_rows": 0}
        counts, _ = evaluate_problems(student, ex, eval_problems, n=cfg.probe_eval_n, max_new=cfg.eval_max_new)
        post = _per_problem(counts)
        gains = [post[p.pid] - baselines[seed][p.pid] for p in eval_problems]
        units.extend(gains)
        gain_by_seed[seed] = sum(gains) / max(1, len(gains))
        base_mean = sum(baselines[seed][p.pid] for p in eval_problems) / max(1, len(eval_problems))
        post_mean = sum(post[p.pid] for p in eval_problems) / max(1, len(eval_problems))
        # A student that solves nothing after training (while its baseline solved something) has collapsed:
        # its gain vector is just -baseline whatever the teacher, so it carries no teaching signal.
        diagnostics[seed] = {**train, "baseline_mean": base_mean, "post_mean": post_mean,
                             "collapsed": post_mean == 0.0 and base_mean > 0.0}
        del student
    valid = bool(tasks) and all(not d["collapsed"] and d["train_correct_rate"] >= cfg.probe_min_train_correct
                                for d in diagnostics.values())
    return {"tasks": len(tasks), "task_stats": stats, "gain_by_seed": gain_by_seed,
            "mean_gain": sum(gain_by_seed.values()) / max(1, len(gain_by_seed)), "units": units,
            "baseline_reused": reused, "diagnostics": diagnostics, "valid": valid}
