"""rsi-lab command line."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _executor(cfg=None):
    from rsi_lab.sandbox.executor import Executor
    ex = Executor(workers=cfg.sandbox_workers if cfg else 6, footprint_limit_mb=cfg.footprint_mb if cfg else 512)
    ex.selftest()
    return ex


def _backend(cfg, model_path=None, seed=None, lr=None):
    from rsi_lab.rsi.backend import MLXBackend
    return MLXBackend(str(ROOT / (model_path or cfg.model_path)), lora_rank=cfg.lora_rank, lora_scale=cfg.lora_scale,
                      lr=lr or cfg.lr, grad_clip=cfg.grad_clip, microbatch_tokens=cfg.microbatch_tokens,
                      norm_tokens=cfg.loss_norm_tokens, concurrency=cfg.concurrency, temperature=cfg.temperature,
                      seed=cfg.seed if seed is None else seed, w_proposer=cfg.w_proposer, w_solver=cfg.w_solver)


def cmd_doctor(args) -> int:
    import mlx.core as mx
    from rsi_lab.sandbox.executor import Executor, Job
    ok = True
    ex = Executor()
    try:
        ex.selftest()
        print(f"[ok] sandbox probe   executor_hash={ex.executor_hash[:16]}")
    except Exception as e:
        print(f"[FAIL] sandbox probe: {e}")
        ok = False
    secret = str(Path.home() / ".zshrc")
    r = ex.run(Job(program="def f(p):\n    try:\n        return open(p).read()[:3]\n    except Exception as e:\n"
                           "        return type(e).__name__\n", inputs=[repr(secret)], policy="trusted"))
    denied = r.status == "ok" and r.results[0].repr == "'PermissionError'"
    print(f"[{'ok' if denied else 'FAIL'}] seatbelt denies reading ~/.zshrc")
    ok &= denied
    has_fast = hasattr(mx.fast, "gated_delta_update")
    print(f"[{'ok' if has_fast else 'FAIL'}] mx.fast.gated_delta_update present (mlx {mx.__version__})")
    ok &= has_fast
    for m in ("qwen3.5-0.8b-base-4bit", "qwen3.5-4b-base-4bit"):
        present = (ROOT / "models" / m / "config.json").exists()
        print(f"[{'ok' if present else 'missing'}] models/{m}")
    return 0 if ok else 1


def cmd_ledger_verify(args) -> int:
    from rsi_lab.ledger.ledger import Ledger
    ok, n, err = Ledger(args.run_dir).verify()
    print(f"{'OK' if ok else 'BROKEN'}: {n} records{'' if ok else ' - ' + err}")
    return 0 if ok else 1


def cmd_smoke(args) -> int:
    from rsi_lab.config import Config
    from rsi_lab.ledger.ledger import Ledger
    from rsi_lab.rsi.loop import SelfPlay
    cfg = Config.load(ROOT / "configs" / "smoke.yaml")
    run_dir = ROOT / "runs" / f"smoke-{time.strftime('%Y%m%d-%H%M%S')}"
    ex = _executor(cfg)
    t0 = time.time()
    backend = _backend(cfg)
    led = Ledger(run_dir)
    led.append("run_start", arm=cfg.arm, config=cfg.to_dict(), executor_hash=ex.executor_hash)
    sp = SelfPlay(cfg, backend, ex, led)
    from mlx.utils import tree_flatten
    import mlx.core as mx
    before = {k: mx.array(v) for k, v in tree_flatten(backend.model.trainable_parameters())}
    led.set_round(1)
    metrics = sp.step(1)
    after = dict(tree_flatten(backend.model.trainable_parameters()))
    changed = any(not mx.array_equal(before[k], after[k]).item() for k in before)
    ok, n, err = led.verify()
    print(json.dumps(metrics, indent=2, default=str))
    print(f"lora weights changed: {changed}   ledger: {'OK' if ok else 'BROKEN ' + err} ({n} records)")
    print(f"run dir: {run_dir}   wall: {time.time() - t0:.1f}s")
    loss = metrics.get("update_loss")
    finite = loss is None or loss == loss
    return 0 if (changed and ok and finite) else 1


def cmd_evals_build(args) -> int:
    """Download eval data and write the problem manifests that the pre-registration seals."""
    from rsi_lab.evals.suites import cruxeval, humanevalplus, rgym
    from rsi_lab.evals.suites.common import save_manifest
    ex = _executor()
    sets = cruxeval.build_sets()
    hashes = {}
    for name, probs in sets.items():
        hashes[f"cruxeval_{name}"] = (save_manifest(f"cruxeval_{name}", probs), len(probs))
    pert = cruxeval.perturb(sets["milestone"], ex, seed=cruxeval.PARTITION_SEED + 1)
    hashes["cruxeval_p"] = (save_manifest("cruxeval_p", pert), len(pert))
    he, skipped = humanevalplus.build()
    hashes["humanevalplus"] = (save_manifest("humanevalplus", he), len(he))
    rg = rgym.build()
    hashes["rgym"] = (save_manifest("rgym", rg), len(rg))
    guard = rgym.build_guard()
    hashes["rgym_guard"] = (save_manifest("rgym_guard", guard), len(guard))
    for k, (h, n) in hashes.items():
        print(f"{k:22s} {n:4d} problems  sha256={h[:16]}")
    if skipped:
        print(f"humanevalplus skipped (non-literal tests): {len(skipped)}: {', '.join(skipped)}")
    return 0


# ----------------------------------------------------------------------------- run / eval / probe

PROTOCOL_FILES = ["prereg/prereg.yaml", "src/rsi_lab/rsi/prompts.py"]


def protocol_files(config_path: Path) -> list[Path]:
    files = [ROOT / f for f in PROTOCOL_FILES] + [Path(config_path)]
    files += sorted((ROOT / "prereg" / "manifests").glob("*.json"))
    return files


def _protocol_hash(config_path, ex) -> str:
    from rsi_lab.ledger.integrity import protocol_hash
    return protocol_hash(protocol_files(config_path), extra={"executor": ex.executor_hash})


def make_evaluate(cfg, ex, progress_dir: Path | None = None):
    from rsi_lab.evals.runner import evaluate_problems
    from rsi_lab.evals.suites.common import load_manifest
    routine = load_manifest("cruxeval_routine")[: cfg.routine_problems]
    milestone = load_manifest("cruxeval_milestone")[: cfg.milestone_problems]
    cap = cfg.secondary_cap or None
    secondary = [p for name in ("cruxeval_p", "humanevalplus", "rgym") for p in load_manifest(name)[:cap]]

    def run_eval(backend, problems, n, block, tag):
        # Progress files are keyed by the checkpoint hash in `tag`, so a crashed eval resumes on the same
        # weights and never reuses samples from different ones.
        path = progress_dir / f"{tag}.jsonl" if progress_dir is not None and tag else None
        log = (lambda m: print(f"{tag} {m}", file=sys.stderr, flush=True)) if tag else None
        return evaluate_problems(backend, ex, problems, n, cfg.eval_max_new, block=block,
                                 progress_path=path, log=log)[0]

    def evaluate(backend, kind, rnd, tag=None):
        if kind == "routine":
            return run_eval(backend, routine, cfg.routine_n, 32, tag)
        if kind == "guard":  # v1 no-regression guard (disjoint reasoning-gym generators and seed)
            return run_eval(backend, load_manifest("rgym_guard")[: cfg.guard_problems], cfg.guard_n, 32, tag)
        counts = run_eval(backend, milestone, cfg.milestone_n, 16, tag and f"{tag}-milestone")
        counts.update(run_eval(backend, secondary, cfg.routine_n, 32, tag and f"{tag}-secondary"))
        return counts
    return evaluate


def make_eval_index():
    from rsi_lab.evals.suites.common import load_manifest
    from rsi_lab.tasks.contamination import EvalIndex
    probs = [p for name in ("cruxeval_milestone", "cruxeval_routine", "cruxeval_probe", "cruxeval_spare", "cruxeval_p")
             for p in load_manifest(name)]
    return EvalIndex.build([(p.program, p.input_text, p.output_repr) for p in probs], ids=[p.pid for p in probs])


def make_probe(cfg, ex, run_dir: Path):
    from rsi_lab.evals.suites.common import load_manifest
    from rsi_lab.rsi.probe import teaching_probe
    eval_set = load_manifest("cruxeval_probe")[: cfg.probe_eval_problems]
    path = run_dir / "probe_baselines.json"

    def probe(backend, rnd):
        baselines = {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else {}
        res = teaching_probe(backend, ex, cfg, lambda seed: _backend(cfg, cfg.probe_model_path, seed, cfg.probe_lr or None), eval_set,
                             baselines)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(baselines))
        return res
    return probe


def cmd_run(args) -> int:
    from rsi_lab.config import Config
    from rsi_lab.ledger.integrity import ProtocolMismatch, check_sealed
    from rsi_lab.ledger.ledger import Ledger
    from rsi_lab.rsi.loop import Orchestrator
    cfg = Config.load(args.config)
    run_dir = Path(args.run_dir)
    ex = _executor(cfg)
    if not args.dev:
        try:
            check_sealed(Ledger(run_dir), _protocol_hash(args.config, ex))
        except ProtocolMismatch as e:
            print(f"refusing to run: {e}\n(seal with `rsi-lab prereg seal`, or pass --dev for an unsealed dev run)")
            return 2
    backend = _backend(cfg)
    try:
        orch = Orchestrator(cfg, backend, ex, run_dir, make_evaluate(cfg, ex, run_dir / "eval-progress"),
                            ROOT / "results" / run_dir.name, eval_index=make_eval_index(),
                            probe=None if args.no_probe else make_probe(cfg, ex, run_dir), resume=args.resume)
    except RuntimeError as e:
        print(f"refusing to run: {e}")
        return 2
    print(json.dumps(orch.run(), indent=2))
    return 0


def cmd_eval(args) -> int:
    from rsi_lab.config import Config
    from rsi_lab.evals.passk import mean_pass_at_k
    from rsi_lab.evals.runner import evaluate_problems
    from rsi_lab.evals.suites.common import load_manifest
    cfg = Config.load(args.config)
    ex = _executor(cfg)
    backend = _backend(cfg, args.model, seed=args.seed)
    if args.checkpoint:
        backend.load(args.checkpoint)
    probs = load_manifest(args.suite)[: args.problems]
    t0 = time.time()
    progress = args.progress or (args.save_counts + ".progress.jsonl" if args.save_counts else None)
    counts, _ = evaluate_problems(backend, ex, probs, args.n, cfg.eval_max_new, block=args.block,
                                  progress_path=progress, log=lambda m: print(m, file=sys.stderr, flush=True))
    if args.save_counts:
        Path(args.save_counts).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_counts).write_text(json.dumps({k: list(v) for k, v in counts.items()}, indent=1))
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= args.n]
    print(json.dumps({"suite": args.suite, "problems": len(probs), "n": args.n,
                      **{f"pass@{k}": round(mean_pass_at_k(counts, k), 4) for k in ks},
                      "seconds": round(time.time() - t0, 1)}, indent=2))
    return 0


def cmd_prereg_seal(args) -> int:
    import yaml
    from rsi_lab.ledger.integrity import seal
    from rsi_lab.ledger.ledger import Ledger
    text = (ROOT / "prereg" / "prereg.yaml").read_text()
    data = yaml.safe_load(text)
    if data.get("status") != "sealed" or "TBD" in text:
        print("prereg.yaml must have status: sealed and no TBD fields before sealing")
        return 2
    ex = _executor()
    h = _protocol_hash(args.config, ex)
    rec = seal(Ledger(args.run_dir), h, config=str(args.config))
    print(f"sealed protocol {h} in {args.run_dir} (ledger seq {rec['seq']})")
    return 0


def cmd_power(args) -> int:
    from rsi_lab.evals.power import simulate_power
    counts = {k: tuple(v) for k, v in json.loads(Path(args.counts).read_text()).items()}
    for problems in args.problems:
        for effect in args.effects:
            pw = simulate_power(counts, args.n, args.k, effect, n_problems=problems, sims=args.sims)
            print(f"problems={problems:4d} n={args.n} k={args.k} effect={effect:+.3f}  power={pw:.2f}")
    return 0


def cmd_bench(args) -> int:
    """Measure generation, update and sandbox throughput on a real model; project round and eval times."""
    import random as _random
    import mlx.core as mx
    from rsi_lab.config import Config
    from rsi_lab.evals.suites.common import load_manifest
    from rsi_lab.rsi.backend_api import TrainRow
    from rsi_lab.rsi.parsing import ParseError, parse_prefilled_program_proposal
    from rsi_lab.rsi.probe import _seed_tasks
    from rsi_lab.rsi.prompts import deduction_prompt, program_proposal_prompt
    from rsi_lab.tasks.validate import validate_program_task
    from types import SimpleNamespace
    cfg = Config.load(args.config)
    model = args.model or cfg.model_path
    ex = _executor(cfg)
    backend = _backend(cfg, model)
    rng = _random.Random(0)
    report = {"model": model, "mlx": mx.__version__}
    crux = load_manifest("cruxeval_spare")
    solver_prompts = [deduction_prompt(SimpleNamespace(program=p.program, input_text=p.input_text))
                      for p in crux if p.kind == "cruxeval-O"]
    seeds = _seed_tasks(ex, cfg)
    report["prompt_tokens"] = {
        "solver_mean": sum(map(backend.count_tokens, solver_prompts[:32])) / 32,
        "proposer_mean": sum(backend.count_tokens(program_proposal_prompt(rng.sample(seeds, cfg.k_refs)))
                             for _ in range(8)) / 8}
    # ---- decode throughput at several concurrencies (solver-shaped work, group of 4)
    decode, solver_rollouts = {}, []
    for conc in args.concurrency:
        backend.concurrency = conc
        prompts = solver_prompts[: max(1, conc // 4)]
        mx.reset_peak_memory()
        t0 = time.time()
        gens = backend.generate(prompts, 4, cfg.max_new_solver)
        dt = time.time() - t0
        toks = sum(r.n_tokens for g in gens for r in g)
        decode[conc] = {"tokens": toks, "seconds": round(dt, 1), "tok_per_s": round(toks / dt, 1),
                        "peak_gb": round(mx.get_peak_memory() / 2**30, 2)}
        solver_rollouts = [(p, r) for p, g in zip(prompts, gens) for r in g]
        print("decode", conc, decode[conc], flush=True)
    report["decode"] = decode
    best = max(decode, key=lambda c: decode[c]["tok_per_s"])
    backend.concurrency = best
    rollouts = [r for _, r in solver_rollouts]
    parsed = sum(1 for r in rollouts if _parses(r.text))
    report["solver_format"] = {"parse_rate": round(parsed / len(rollouts), 3),
                               "truncation_rate": round(sum(r.finish_reason == "length" for r in rollouts) / len(rollouts), 3),
                               "mean_tokens": round(sum(r.n_tokens for r in rollouts) / len(rollouts), 1)}
    # ---- proposer: generation + validity
    prop_prompts = [program_proposal_prompt(rng.sample(seeds, cfg.k_refs)) for _ in range(cfg.n_program_prompts)]
    t0 = time.time()
    pg = backend.generate(prop_prompts, cfg.proposer_group, cfg.max_new_proposer)
    prop_dt = time.time() - t0
    props = [r for g in pg for r in g]
    valid, t_val = 0, time.time()
    for r in props:
        try:
            (prog, inp), _ = parse_prefilled_program_proposal(r.text)
        except ParseError:
            continue
        valid += validate_program_task(ex, prog, inp, rng, per_call_cpu=cfg.per_call_cpu_validate).valid
    report["proposer"] = {"n": len(props), "valid_rate": round(valid / len(props), 3),
                          "truncation_rate": round(sum(r.finish_reason == "length" for r in props) / len(props), 3),
                          "mean_tokens": round(sum(r.n_tokens for r in props) / len(props), 1),
                          "gen_seconds": round(prop_dt, 1), "validate_seconds": round(time.time() - t_val, 1)}
    print("proposer", report["proposer"], flush=True)
    # ---- update throughput at several microbatch budgets
    upd = {}
    rows = [TrainRow(p, r, rng.choice([0.1, -1.0]), "solver", None) for p, r in solver_rollouts]
    for budget in args.microbatch:
        backend.microbatch_tokens = budget
        mx.reset_peak_memory()
        t0 = time.time()
        m = backend.update(rows, {"solver": len(rows)})
        dt = time.time() - t0
        processed = sum(backend.count_tokens(r.prompt) + r.rollout.n_tokens for r in rows)
        upd[budget] = {"rows": len(rows), "tokens_processed": processed, "seconds": round(dt, 1),
                       "tok_per_s": round(processed / dt, 1), "peak_gb": round(mx.get_peak_memory() / 2**30, 2)}
        print("update", budget, upd[budget], flush=True)
    report["update"] = upd
    best_mb = max(upd, key=lambda b: upd[b]["tok_per_s"])
    # ---- projections (v0 sizes)
    dec = decode[best]["tok_per_s"]
    up = upd[best_mb]["tok_per_s"]
    s_tok = report["solver_format"]["mean_tokens"]
    p_tok = report["proposer"]["mean_tokens"]
    n_prop = (cfg.n_program_prompts + cfg.n_induction_prompts) * cfg.proposer_group
    n_solver = 120
    gen_s = (n_prop * p_tok + n_solver * s_tok) / dec
    upd_s = (n_prop * (report["prompt_tokens"]["proposer_mean"] + p_tok)
             + n_solver * (report["prompt_tokens"]["solver_mean"] + s_tok)) / up
    sandbox_s = report["proposer"]["validate_seconds"] * n_prop / max(1, len(props)) * 1.5
    step_s = gen_s + upd_s + sandbox_s
    routine_s = cfg.routine_problems * cfg.routine_n * s_tok / dec
    milestone_s = cfg.milestone_problems * cfg.milestone_n * s_tok / dec
    report["projection"] = {"best_concurrency": best, "best_microbatch": best_mb, "step_minutes": round(step_s / 60, 1),
                            "round_hours_training": round(step_s * cfg.steps_per_round / 3600, 2),
                            "routine_eval_minutes": round(routine_s / 60, 1),
                            "milestone_eval_hours": round(milestone_s / 3600, 2)}
    out = ROOT / "runs" / f"bench-{Path(model).name}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["projection"], indent=2))
    print(f"report: {out}")
    return 0


def _parses(text: str) -> bool:
    from rsi_lab.rsi.parsing import ParseError, extract_answer
    try:
        extract_answer(text)
        return True
    except ParseError:
        return False


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="rsi-lab")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    sub.add_parser("smoke").set_defaults(fn=cmd_smoke)
    r = sub.add_parser("run")
    r.add_argument("--config", default=str(ROOT / "configs" / "v0.yaml"))
    r.add_argument("--run-dir", required=True)
    r.add_argument("--dev", action="store_true", help="allow an unsealed development run")
    r.add_argument("--no-probe", action="store_true")
    r.add_argument("--resume", action="store_true",
                   help="continue a crashed run from its last completed round (state rebuilt from the ledger)")
    r.set_defaults(fn=cmd_run)
    e = sub.add_parser("eval")
    e.add_argument("--config", default=str(ROOT / "configs" / "v0.yaml"))
    e.add_argument("--model", default=None)
    e.add_argument("--checkpoint", default=None)
    e.add_argument("--suite", default="cruxeval_routine")
    e.add_argument("--problems", type=int, default=16)
    e.add_argument("--n", type=int, default=4)
    e.add_argument("--save-counts", default=None, help="write {problem: [correct, n]} JSON (input to `power`)")
    e.add_argument("--seed", type=int, default=None,
                   help="sampling seed (default: the config seed); a distinct seed gives a real A/A noise check")
    e.add_argument("--block", type=int, default=16, help="problems generated and graded per block")
    e.add_argument("--progress", default=None,
                   help="resumable JSONL of finished problems (default: <save-counts>.progress.jsonl)")
    e.set_defaults(fn=cmd_eval)
    ps = sub.add_parser("prereg")
    ps.add_argument("action", choices=["seal"])
    ps.add_argument("--config", default=str(ROOT / "configs" / "v0.yaml"))
    ps.add_argument("--run-dir", required=True)
    ps.set_defaults(fn=cmd_prereg_seal)
    pw = sub.add_parser("power")
    pw.add_argument("--counts", required=True, help="JSON {problem: [correct, n]} from a round-0 eval")
    pw.add_argument("--n", type=int, default=64)
    pw.add_argument("--k", type=int, default=16)
    pw.add_argument("--problems", type=int, nargs="+", default=[128, 256])
    pw.add_argument("--effects", type=float, nargs="+", default=[0.03, 0.05])
    pw.add_argument("--sims", type=int, default=100)
    pw.set_defaults(fn=cmd_power)
    b = sub.add_parser("bench")
    b.add_argument("--config", default=str(ROOT / "configs" / "v0.yaml"))
    b.add_argument("--model", default=None)
    b.add_argument("--concurrency", type=int, nargs="+", default=[16, 32, 64])
    b.add_argument("--microbatch", type=int, nargs="+", default=[3000, 6000, 9000])
    b.set_defaults(fn=cmd_bench)
    ev = sub.add_parser("evals")
    ev.add_argument("action", choices=["build"])
    ev.set_defaults(fn=cmd_evals_build)
    lv = sub.add_parser("ledger")
    lv.add_argument("action", choices=["verify"])
    lv.add_argument("run_dir")
    lv.set_defaults(fn=cmd_ledger_verify)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
