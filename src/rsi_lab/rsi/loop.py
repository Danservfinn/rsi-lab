"""Self-play loop (one model proposes and solves) and the round orchestrator.

One training step:
  propose (G per prompt) -> parse -> validate in the sandbox (3 secret seeds) ->
  contamination check (collisions DROPPED) -> solver attempts on fresh tasks
  (these scoring rollouts are also the solver's training data) + replay groups
  re-rolled now from the buffer -> grade -> [control: permute outcomes] ->
  rewards -> advantages -> ONE on-policy update -> ledger + buffer.

Round end: checkpoint -> routine eval -> gate -> accept or roll back weights,
optimizer and buffer -> milestone eval / probe on scheduled rounds -> results.
"""

from __future__ import annotations

import hashlib
import random
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import yaml

from rsi_lab.config import Config
from rsi_lab.evals.passk import mean_pass_at_k
from rsi_lab.evals.stats import gate
from rsi_lab.ledger.ledger import Ledger
from rsi_lab.rsi.advantages import group_normalize, pairwise_advantages
from rsi_lab.rsi.backend_api import Backend, Rollout, TrainRow
from rsi_lab.rsi.buffer import TaskBuffer
from rsi_lab.rsi.diversity import cluster_sizes
from rsi_lab.rsi.parsing import (ParseError, extract_answer, parse_literal_answer, parse_prefilled_induction_proposal,
                                 parse_prefilled_program_proposal, parse_program_answer)
from rsi_lab.rsi.prompts import (SEED_TASKS, abduction_prompt, deduction_prompt, induction_prompt,
                                 induction_proposal_prompt, optimize_prompt, program_proposal_prompt)
from rsi_lab.rsi.rewards import RewardConfig, permute_pool, proposer_reward, solver_rewards
from rsi_lab.sandbox.executor import Executor
from rsi_lab.tasks.contamination import EvalIndex
from rsi_lab.tasks.grade import grade_abduction_batch, grade_deduction, grade_induction_batch, grade_optimization_batch
from rsi_lab.tasks.literals import LiteralError, parse_args_text
from rsi_lab.tasks.model import InductionTask, ProgramTask
from rsi_lab.tasks.signatures import probe_inputs
from rsi_lab.tasks.validate import validate_induction, validate_program_task


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class Proposal:
    kind: str  # program | induction
    prompt_index: int
    rollout: Rollout
    reason: str = ""
    cut: int | None = None
    program: str = ""
    input_text: str = ""
    inputs: list[str] = field(default_factory=list)
    message: str = ""
    task: ProgramTask | InductionTask | None = None
    dropped: str = ""
    duplicate: bool = False
    reward: float | None = None
    advantage: float = 0.0


@dataclass
class Group:
    task: ProgramTask | InductionTask
    mode: str
    source: str  # fresh | replay
    prompt: str = ""
    rollouts: list[Rollout] = field(default_factory=list)
    parsed: list[bool] = field(default_factory=list)
    cuts: list[int | None] = field(default_factory=list)
    verified: list[bool] = field(default_factory=list)
    used: list[bool] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    advantages: list[float] = field(default_factory=list)
    excluded: bool = False


class SelfPlay:
    def __init__(self, cfg: Config, backend: Backend, executor: Executor, ledger: Ledger,
                 eval_index: EvalIndex | None = None, seed_buffer: bool = True):
        self.cfg = cfg
        self.backend = backend
        self.ex = executor
        self.ledger = ledger
        self.eval_index = eval_index
        self.rng = random.Random(cfg.seed)
        self.control_rng = random.Random(cfg.seed + 7919)
        self.secret = random.Random(secrets.randbits(64))  # probe inputs: never logged, never seeded
        self.rcfg = RewardConfig(lam=cfg.lam, alpha=cfg.alpha, diversity_beta=cfg.diversity_beta)
        self.buffer = TaskBuffer()
        if seed_buffer:
            self._seed_buffer()

    def reseed(self, round_idx: int) -> None:
        """Per-round RNG streams, so a round re-run after a crash draws what an uninterrupted run would."""
        self.rng = random.Random(self.cfg.seed * 1_000_003 + round_idx)
        self.control_rng = random.Random((self.cfg.seed + 7919) * 1_000_003 + round_idx)

    # ------------------------------------------------------------------ buffer
    def _buffer_add(self, task, acc) -> None:
        self.buffer.add(task, acc)
        self.ledger.append("buffer", op=self.buffer.as_records()[-1])

    def _buffer_update(self, task_id, mode, s, n) -> None:
        self.buffer.update(task_id, mode, s, n)
        self.ledger.append("buffer", op=self.buffer.as_records()[-1])

    def _seed_buffer(self) -> None:
        for program, inp in SEED_TASKS:
            v = validate_program_task(self.ex, program, inp, self.secret, per_call_cpu=self.cfg.per_call_cpu_validate)
            if not v.valid:
                raise RuntimeError(f"seed task failed validation ({v.reason}): {program!r}")
            task = ProgramTask(program, inp, v.output_repr, v.output_canon, v.input_canon, v.signature,
                               v.ast_hash, step=0, source="seed")
            self._buffer_add(task, {"deduction": (1, 2), "abduction": (1, 2)})

    # ------------------------------------------------------------------ step
    def step(self, step_idx: int) -> dict:
        cfg = self.cfg
        proposals, prog_prompts, ind_sources = self._propose()
        self._validate(proposals, step_idx)
        groups = self._solver_groups(proposals)
        self._solve_and_grade(groups)
        self._invalidate_coin_flips(proposals, groups)
        self._apply_reward_mode(groups)
        self._solver_rewards(groups)
        self._proposer_rewards(proposals, groups)
        rows, masked = self._rows(proposals, groups, prog_prompts, ind_sources)
        planned = {"proposer": (cfg.n_program_prompts + cfg.n_induction_prompts) * cfg.proposer_group,
                   "solver": max(1, len(groups) * cfg.solver_attempts)}
        metrics = self.backend.update(rows, planned) if rows else {"rows": 0, "skipped": "no rows"}
        self._update_buffer(proposals, groups)
        self._log(step_idx, proposals, groups, metrics, masked)
        valid_prog = sum(1 for p in proposals if p.kind == "program" and p.task is not None and not p.reason)
        valid = [p for p in proposals if p.task is not None and not p.reason and not p.dropped]
        fresh = [v for g in groups if g.source == "fresh" and not g.excluded for v in g.verified]
        diag = {  # stall early-warning (GRSP/MinRSI): validity, diversity, difficulty, format
            "proposer_valid_rate": round(len(valid) / max(1, len(proposals)), 3),
            "distinct_signatures": len({p.task.signature for p in valid if isinstance(p.task, ProgramTask)}),
            "fresh_solve_rate": round(sum(fresh) / len(fresh), 3) if fresh else None,
            "parse_fail_rate": round(sum(p.reason.startswith("parse") for p in proposals) / max(1, len(proposals)), 3),
            "dropped_contamination": sum(1 for p in proposals if p.dropped),
        }
        return {"step": step_idx, "proposals": len(proposals), "valid_program_tasks": valid_prog, **diag,
                "solver_groups": len(groups), "rows": len(rows), **{f"update_{k}": v for k, v in metrics.items()
                                                                    if isinstance(v, (int, float, str))}}

    def _propose(self):
        cfg = self.cfg
        prog_prompts = []
        for _ in range(cfg.n_program_prompts):
            k = cfg.k_refs
            while True:
                p = program_proposal_prompt(self.buffer.sample_references(self.rng, k))
                if self.backend.count_tokens(p) <= cfg.max_prompt_proposer or k <= 1:
                    break
                k -= 1
            prog_prompts.append(p)
        program_pool = self.buffer.program_tasks()
        ind_sources = [self.rng.choice(program_pool) for _ in range(cfg.n_induction_prompts)]
        ind_prompts = [induction_proposal_prompt(t) for t in ind_sources]
        gens = self.backend.generate(prog_prompts + ind_prompts, cfg.proposer_group, cfg.max_new_proposer)
        proposals = []
        for pi, group in enumerate(gens):
            kind = "program" if pi < len(prog_prompts) else "induction"
            for ro in group:
                prop = Proposal(kind, pi, ro)
                try:
                    if kind == "program":
                        (prop.program, prop.input_text), prop.cut = parse_prefilled_program_proposal(ro.text)
                    else:
                        (prop.inputs, prop.message), prop.cut = parse_prefilled_induction_proposal(ro.text)
                        prop.program = ind_sources[pi - len(prog_prompts)].program
                except ParseError as e:
                    prop.reason = f"parse:{e}"
                proposals.append(prop)
        return proposals, prog_prompts, ind_sources

    def _validate(self, proposals: list[Proposal], step_idx: int) -> None:
        cfg = self.cfg
        for prop in proposals:
            if prop.reason:
                continue
            if prop.kind == "program":
                v = validate_program_task(self.ex, prop.program, prop.input_text, self.secret,
                                          per_call_cpu=cfg.per_call_cpu_validate)
                if not v.valid:
                    prop.reason = v.reason
                    continue
                if self.eval_index is not None:
                    hit = self.eval_index.check(prop.program, v.input_canon, v.output_canon)
                    if hit is not None:
                        prop.dropped = f"{hit.kind}:{hit.eval_id}:{hit.similarity:.2f}"
                        continue
                task = ProgramTask(prop.program, prop.input_text, v.output_repr, v.output_canon, v.input_canon,
                                   v.signature, v.ast_hash, step=step_idx)
            else:
                v = validate_induction(self.ex, prop.program, prop.inputs, per_call_cpu=cfg.per_call_cpu_validate)
                if not v.valid:
                    prop.reason = v.reason
                    continue
                task = InductionTask(prop.program, prop.inputs, v.output_reprs, v.output_canons, prop.message,
                                     step=step_idx)
            prop.duplicate = task.task_id in self.buffer.entries
            prop.task = task

    def _solver_groups(self, proposals: list[Proposal]) -> list[Group]:
        groups = []
        for prop in proposals:
            if prop.task is None or prop.reason or prop.dropped or prop.duplicate:
                continue
            if isinstance(prop.task, ProgramTask):
                groups += [Group(prop.task, "deduction", "fresh"), Group(prop.task, "abduction", "fresh")]
            else:
                groups.append(Group(prop.task, "induction", "fresh"))
        for tid, mode in self.buffer.sample_replay(self.rng, self.cfg.replay_groups):
            groups.append(Group(self.buffer.entries[tid].task, mode, "replay"))
        if self.cfg.optimize_groups:  # v1: tracked in the buffer like replay, under mode "optimize"
            pool = [e.task for e in self.buffer.entries.values()]
            for _ in range(self.cfg.optimize_groups if pool else 0):
                groups.append(Group(self.rng.choice(pool), "optimize", "replay"))
        builders = {"deduction": deduction_prompt, "abduction": abduction_prompt, "induction": induction_prompt,
                    "optimize": optimize_prompt}
        kept = []
        for g in groups:
            g.prompt = builders[g.mode](g.task)
            if self.backend.count_tokens(g.prompt) > self.cfg.max_prompt_solver:
                if g.source == "fresh":
                    for prop in proposals:
                        if prop.task is g.task:
                            prop.reason = "too_long_for_solver"
                continue
            kept.append(g)
        fresh_bad = {id(p.task) for p in proposals if p.reason == "too_long_for_solver"}
        return [g for g in kept if id(g.task) not in fresh_bad]

    def _solve_and_grade(self, groups: list[Group]) -> None:
        if not groups:
            return
        gens = self.backend.generate([g.prompt for g in groups], self.cfg.solver_attempts, self.cfg.max_new_solver)
        abd_items, abd_where, ind_items, ind_where, opt_items, opt_where = [], [], [], [], [], []
        for gi, (g, rollouts) in enumerate(zip(groups, gens)):
            g.rollouts = rollouts
            g.verified = [False] * len(rollouts)
            g.parsed = [False] * len(rollouts)
            g.cuts = [None] * len(rollouts)
            for j, ro in enumerate(rollouts):
                try:
                    ans, g.cuts[j] = extract_answer(ro.text)
                    if g.mode == "deduction":
                        lit = parse_literal_answer(ans)
                        g.parsed[j] = True
                        g.verified[j] = grade_deduction(lit, g.task.output_canon)
                    elif g.mode == "abduction":
                        lit = parse_literal_answer(ans)
                        g.parsed[j] = True
                        abd_items.append((g.task.program, lit, g.task.output_canon))
                        abd_where.append((gi, j))
                    elif g.mode == "optimize":
                        prog = parse_program_answer(ans)
                        g.parsed[j] = True
                        opt_items.append((g.task.program, prog, self._optimize_inputs(g.task), None))
                        opt_where.append((gi, j))
                    else:
                        prog = parse_program_answer(ans)
                        g.parsed[j] = True
                        ind_items.append((prog, g.task.hidden_inputs, g.task.hidden_canons))
                        ind_where.append((gi, j))
                except ParseError:
                    pass
        cpu = self.cfg.per_call_cpu_grade
        for (gi, j), grade in zip(abd_where, grade_abduction_batch(self.ex, abd_items, per_call_cpu=cpu)):
            groups[gi].verified[j] = grade.correct
            if grade.invalidate_task:
                groups[gi].excluded = True  # coin-flip task: whole task invalid
        for (gi, j), grade in zip(ind_where, grade_induction_batch(self.ex, ind_items, per_call_cpu=cpu)):
            groups[gi].verified[j] = grade.correct
        if opt_items:
            c = self.cfg
            for (gi, j), grade in zip(opt_where, grade_optimization_batch(
                    self.ex, opt_items, per_call_cpu=cpu, min_speedup=c.optimize_min_speedup,
                    min_ref_cpu_s=c.optimize_min_ref_cpu)):
                groups[gi].verified[j] = grade.correct
                if grade.invalidate_task:
                    groups[gi].excluded = True  # reference too fast to time: not a solver failure

    def _optimize_inputs(self, task) -> list[str]:
        """The task's own inputs plus fresh secret probes of the same types: a candidate that hard-codes
        known outputs fails parity on inputs it has never seen."""
        inputs = [task.input_text] if isinstance(task, ProgramTask) else list(task.inputs)
        try:
            probes = probe_inputs(parse_args_text(inputs[0]), self.secret, self.cfg.optimize_probes)
        except LiteralError:
            probes = []
        return inputs + probes

    def _invalidate_coin_flips(self, proposals: list[Proposal], groups: list[Group]) -> None:
        bad = {g.task.task_id for g in groups if g.excluded and g.mode != "optimize"}
        for g in groups:
            if g.task.task_id in bad:
                g.excluded = True
        for prop in proposals:
            if prop.task is not None and prop.task.task_id in bad and not prop.reason:
                prop.reason = "nondeterministic_abduction"

    def _apply_reward_mode(self, groups: list[Group]) -> None:
        live = [g for g in groups if not g.excluded]
        for g in live:
            g.used = list(g.verified) if self.cfg.reward_mode != "format" else list(g.parsed)
        if self.cfg.reward_mode == "shuffled":
            for mode in ("deduction", "abduction", "induction", "optimize"):
                pool = [(g, j) for g in live if g.mode == mode for j in range(len(g.used))]
                vals = permute_pool([g.used[j] for g, j in pool], self.control_rng)
                for (g, j), v in zip(pool, vals):
                    g.used[j] = v

    def _solver_rewards(self, groups: list[Group]) -> None:
        for g in groups:
            if not g.excluded:
                g.rewards = solver_rewards(g.used, [r.n_tokens for r in g.rollouts], self.rcfg)
                g.advantages = (pairwise_advantages(g.used, self.cfg.pair_beta)
                                if self.cfg.solver_objective == "pairwise" else list(g.rewards))

    def _proposer_rewards(self, proposals: list[Proposal], groups: list[Group]) -> None:
        acc: dict[str, list[bool]] = {}
        for g in groups:
            if g.source == "fresh" and not g.excluded:
                acc.setdefault(g.task.task_id, []).extend(g.used)
        program_valid = [p for p in proposals if p.kind == "program" and p.task is not None and not p.reason
                         and not p.dropped]
        sizes = dict(zip(map(id, program_valid), cluster_sizes([p.task.signature for p in program_valid])))
        n_prog = sum(1 for p in proposals if p.kind == "program")
        for p in proposals:
            if p.dropped:
                p.reward = None
                continue
            if self.cfg.reward_mode == "format":
                p.reward = 0.5 if not p.reason.startswith("parse") else -1.0
                continue
            if p.reason or p.task is None:
                p.reward = self.rcfg.invalid
            elif p.duplicate:
                p.reward = self.rcfg.extreme
            else:
                outcomes = acc.get(p.task.task_id, [])
                a = sum(outcomes) / len(outcomes) if outcomes else None
                size = sizes.get(id(p), 1) if p.kind == "program" else 1
                p.reward = proposer_reward(True, a, size, n_prog if p.kind == "program" else 1, self.rcfg)
        if self.cfg.reward_mode == "shuffled":
            for kind in ("program", "induction"):
                pool = [p for p in proposals if p.kind == kind and p.reward is not None]
                for p, r in zip(pool, permute_pool([p.reward for p in pool], self.control_rng)):
                    p.reward = r

    def _rows(self, proposals, groups, prog_prompts, ind_sources):
        prompts = prog_prompts + [induction_proposal_prompt(t) for t in ind_sources]
        rows: list[TrainRow] = []
        by_prompt: dict[int, list[Proposal]] = {}
        for p in proposals:
            if p.reward is not None:
                by_prompt.setdefault(p.prompt_index, []).append(p)
        for pi, props in by_prompt.items():
            for p, a in zip(props, group_normalize([p.reward for p in props])):
                p.advantage = a
                if a != 0.0:
                    rows.append(TrainRow(prompts[pi], p.rollout, a, "proposer", p.cut))
        for g in groups:
            if g.excluded:
                continue
            for ro, a, cut in zip(g.rollouts, g.advantages, g.cuts):
                if a != 0.0 or self.cfg.solver_objective == "w_reinforce":
                    rows.append(TrainRow(g.prompt, ro, a, "solver", cut))
        # Truncated rows (hit max_tokens without an answer) keep their negative reward, so the model
        # learns to finish, but their weight is scaled down to a typical row's length so a few long
        # rambles cannot dominate the token-summed loss. (Masking them instead, as first planned, would
        # remove the only signal against rambling while most early answers truncate.)
        masked = {}
        for role in ("proposer", "solver"):
            mine = [r for r in rows if r.role == role]
            done = sorted(r.rollout.n_tokens for r in mine if r.rollout.finish_reason != "length")
            ref = done[len(done) // 2] if done else max(1, self.cfg.loss_norm_tokens // 4)
            scaled = 0
            for r in mine:
                if r.rollout.finish_reason == "length" and r.rollout.n_tokens > ref:
                    r.advantage *= ref / r.rollout.n_tokens
                    scaled += 1
            if scaled:
                masked[role] = {"truncated_rows_scaled": scaled, "reference_tokens": ref}
        return rows, masked

    def _update_buffer(self, proposals, groups) -> None:
        counts: dict[str, dict[str, tuple[int, int]]] = {}
        tasks = {}
        for g in groups:
            if g.excluded:
                continue
            s, n = sum(g.used), len(g.used)
            if g.source == "replay":
                self._buffer_update(g.task.task_id, g.mode, s, n)
            else:
                counts.setdefault(g.task.task_id, {})[g.mode] = (s, n)
                tasks[g.task.task_id] = g.task
        for tid, acc in counts.items():
            if tid not in self.buffer.entries:
                self._buffer_add(tasks[tid], acc)

    def _log(self, step_idx, proposals, groups, metrics, masked) -> None:
        for p in proposals:
            self.ledger.append("proposal", step=step_idx, kind=p.kind, prompt_index=p.prompt_index, text=p.rollout.text,
                               n_tokens=p.rollout.n_tokens, finish=p.rollout.finish_reason, reason=p.reason,
                               dropped=p.dropped, duplicate=p.duplicate,
                               task_id=p.task.task_id if p.task is not None else None,
                               reward=p.reward, advantage=p.advantage)
        for g in groups:
            for j, ro in enumerate(g.rollouts):
                self.ledger.append("attempt", step=step_idx, task_id=g.task.task_id, mode=g.mode, source=g.source,
                                   prompt_sha=_sha(g.prompt), text=ro.text, n_tokens=ro.n_tokens,
                                   finish=ro.finish_reason, parsed=g.parsed[j] if g.parsed else False,
                                   correct_verified=g.verified[j] if g.verified else False,
                                   correct_used=g.used[j] if g.used else None,
                                   reward=g.rewards[j] if g.rewards else None, excluded=g.excluded)
        self.ledger.append("update", step=step_idx, metrics=metrics, masked=masked)


def _accepted_buffer(ledger: Ledger, accepted: set[int]) -> TaskBuffer:
    """Buffer ops from accepted rounds, skipping any attempt at a round that a crash abandoned.

    Round 0 is exempt: it runs no self-play steps, so its only buffer ops are the seed tasks, written once
    at run start and never rewritten on resume (seed_buffer=False). Dropping them breaks later updates."""
    cutoff: dict[int, int] = {}
    for r in ledger.records({"resume"}):
        if r.get("abandoned_round"):  # None or 0: nothing to cut
            cutoff[r["abandoned_round"]] = r["seq"]
    return TaskBuffer.from_records([r["op"] for r in ledger.records({"buffer"})
                                    if r["round"] in accepted and r["seq"] > cutoff.get(r["round"], 0)])


class Orchestrator:
    """Rounds, checkpoints, evals, the gate and rollbacks for one arm."""

    def __init__(self, cfg: Config, backend: Backend, executor: Executor, run_dir: Path | str,
                 evaluate: Callable[[Backend, str, int], dict], results_dir: Path | str,
                 eval_index: EvalIndex | None = None, probe: Callable | None = None, resume: bool = False):
        self.cfg = cfg
        self.backend = backend
        self.run_dir = Path(run_dir)
        self.results_dir = Path(results_dir) / cfg.arm
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.evaluate = evaluate
        self.probe = probe
        self.ledger = Ledger(self.run_dir)
        started = next(self.ledger.records({"run_start"}), None) is not None
        if started and not resume:
            raise RuntimeError(f"{self.run_dir} already holds a run; resume it (--resume) or use a new run dir")
        self.state: dict | None = None
        if not started:
            self.ledger.set_round(0)
            self.ledger.append("run_start", arm=cfg.arm, config=cfg.to_dict(), config_hash=cfg.hash(),
                               executor_hash=executor.executor_hash)
            self.selfplay = SelfPlay(cfg, backend, executor, self.ledger, eval_index)
        else:
            self.selfplay = SelfPlay(cfg, backend, executor, self.ledger, eval_index, seed_buffer=False)
            self.state = self._recover()

    def _recover(self) -> dict:
        """Rebuild loop state from the ledger after a crash: last completed round, weights, buffer."""
        led = self.ledger
        end = next(led.records({"run_end"}), None)
        if end is not None:
            return {"finished": {k: end[k] for k in ("accepted_rounds", "rejected_rounds", "active_checkpoint_round")}}
        done = list(led.records({"round_done"}))
        if not done:
            st = {"next_round": 0, "accepted": [0]}
        else:
            last = done[-1]
            st = {"next_round": last["round"] + 1, "accepted": last["accepted"], "rejected": last["rejected"],
                  "last_ok": last["last_ok"], "streak": last["streak"], "step": last["step"],
                  "prev": last["prev_counts"], "base": done[0]["prev_counts"], "active_hash": last["active_hash"],
                  "stopped": last["stopped"], "guard_prev": last.get("guard_prev"),
                  "guard_base": done[0].get("guard_prev")}
            self.backend.load(self._ckpt(st["last_ok"]))
        self.selfplay.buffer = _accepted_buffer(led, set(st["accepted"]))
        abandoned = led.round if led.round >= st["next_round"] else None
        led.append("resume", from_round=st["next_round"], abandoned_round=abandoned,
                   active_checkpoint_round=st.get("last_ok"))
        return st

    def _ckpt(self, r: int) -> str:
        return str(self.run_dir / "checkpoints" / f"round-{r:02d}")

    def _scheduled(self, r: int, which: tuple) -> bool:
        return r in which or (-1 in which and r == self.cfg.rounds)

    def _write(self, r: int, record: dict) -> None:
        (self.results_dir / f"round-{r:02d}.yaml").write_text(yaml.safe_dump(record, sort_keys=False))

    def _summary(self, counts: dict) -> dict:
        return {f"pass@{k}": round(mean_pass_at_k(counts, k), 4) for k in self.cfg.gate_ks}

    def _round_done(self, accepted, rejected, last_ok, streak, step, prev, active_hash, stopped,
                    guard_prev=None) -> None:
        extra = {"guard_prev": guard_prev} if guard_prev is not None else {}
        self.ledger.append("round_done", accepted=accepted, rejected=rejected, last_ok=last_ok, streak=streak,
                           step=step, prev_counts=prev, active_hash=active_hash, stopped=stopped, **extra)

    def _guard_eval(self, r: int, h: str) -> dict | None:
        """v1 no-regression guard: a disjoint suite of an unrelated skill, gated like the routine suite."""
        if not self.cfg.guard_problems:
            return None
        counts = self.evaluate(self.backend, "guard", r, f"guard-r{r:02d}-{h[:12]}")
        self.ledger.append("eval", kind="guard", counts=counts)
        return counts

    def _finish(self, accepted, rejected, last_ok) -> dict:
        summary = {"accepted_rounds": accepted[1:], "rejected_rounds": rejected, "active_checkpoint_round": last_ok}
        self.ledger.append("run_end", **summary)
        return summary

    def run(self) -> dict:
        cfg = self.cfg
        led = self.ledger
        st = self.state or {"next_round": 0}
        if "finished" in st:
            return st["finished"]
        if st["next_round"] == 0:
            led.set_round(0)
            h0 = self.backend.save(self._ckpt(0))
            led.append("checkpoint", path=self._ckpt(0), ckpt_hash=h0)
            base = self.evaluate(self.backend, "routine", 0, f"routine-r00-{h0[:12]}")
            led.append("eval", kind="routine", counts=base)
            g0 = self._guard_eval(0, h0)
            if self._scheduled(0, cfg.milestone_rounds):
                m0 = self.evaluate(self.backend, "milestone", 0, f"milestone-r00-{h0[:12]}")
                led.append("eval", kind="milestone", counts=m0)
            if self.probe is not None and self._scheduled(0, cfg.probe_rounds):
                led.append("probe", result=self.probe(self.backend, 0))
            self._write(0, {"round": 0, "arm": cfg.arm, "accepted": True, "checkpoint": h0,
                            "routine": self._summary(base)})
            self._round_done([0], [], 0, 0, 0, base, h0, False, guard_prev=g0)
            st = {"next_round": 1, "accepted": [0], "rejected": [], "last_ok": 0, "streak": 0, "step": 0,
                  "prev": base, "base": base, "active_hash": h0, "stopped": False, "guard_prev": g0,
                  "guard_base": g0}
        accepted, rejected = list(st["accepted"]), list(st["rejected"])
        base, prev, last_ok, streak, step = st["base"], st["prev"], st["last_ok"], st["streak"], st["step"]
        active_hash = st["active_hash"]
        guard_prev, guard_base = st.get("guard_prev"), st.get("guard_base")
        if st["stopped"]:
            return self._finish(accepted, rejected, last_ok)
        for r in range(st["next_round"], cfg.rounds + 1):
            led.set_round(r)
            self.selfplay.reseed(r)
            step_metrics = []
            for _ in range(cfg.steps_per_round):
                step += 1
                step_metrics.append(self.selfplay.step(step))
            h = self.backend.save(self._ckpt(r))
            led.append("checkpoint", path=self._ckpt(r), ckpt_hash=h)
            cur = self.evaluate(self.backend, "routine", r, f"routine-r{r:02d}-{h[:12]}")
            led.append("eval", kind="routine", counts=cur)
            gcur = self._guard_eval(r, h)
            guard = (guard_prev, gcur, guard_base) if gcur is not None and guard_prev is not None else None
            decision = gate(prev, cur, base, ks=cfg.gate_ks, alpha=cfg.gate_alpha, guard=guard,
                            guard_ks=cfg.guard_ks)
            led.append("gate", accept=decision.accept, reasons=decision.reasons, details=decision.details)
            if decision.accept:
                accepted.append(r)
                prev, last_ok, streak, active_hash = cur, r, 0, h
                if gcur is not None:
                    guard_prev = gcur
            else:
                rejected.append(r)
                streak += 1
                self.backend.load(self._ckpt(last_ok))
                self.selfplay.buffer = _accepted_buffer(led, set(accepted))
                led.append("rollback", to_round=last_ok, checkpoint=self._ckpt(last_ok))
            record = {"round": r, "arm": cfg.arm, "accepted": decision.accept, "checkpoint": h,
                      "active_checkpoint_round": last_ok, "routine": self._summary(cur),
                      "gate": {"accept": decision.accept, "reasons": decision.reasons, "details": decision.details},
                      "steps": step_metrics}
            if self._scheduled(r, cfg.milestone_rounds):
                m = self.evaluate(self.backend, "milestone", r, f"milestone-r{r:02d}-{active_hash[:12]}")
                led.append("eval", kind="milestone", counts=m)
                record["milestone_evaluated_on_round"] = last_ok
            if self.probe is not None and self._scheduled(r, cfg.probe_rounds):
                record["probe"] = self.probe(self.backend, r)
                led.append("probe", result=record["probe"])
            self._write(r, record)
            stopped = streak >= 2
            if stopped:
                led.append("arm_stopped", reason="two consecutive gate rejections", carry_forward_round=last_ok)
            self._round_done(accepted, rejected, last_ok, streak, step, prev, active_hash, stopped,
                             guard_prev=guard_prev)
            if stopped:
                break
        return self._finish(accepted, rejected, last_ok)
