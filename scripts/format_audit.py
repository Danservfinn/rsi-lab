"""RSI-LAB-002 Phase 0a: how much of RSI-LAB-001's gain is answer format?

Re-evaluates checkpoints on the routine CRUXEval set (128 problems) and records, per sample:
- whether generation hit the token limit,
- whether an <answer> block was produced,
- whether it was correct (graded by the unchanged eval code).
Reports pass@1 overall and among samples that produced an answer.

    uv run python scripts/format_audit.py --checkpoints base runs/main/checkpoints/round-04 \
        runs/main/checkpoints/round-05 --out results/final/format_audit.json

Read-only for runs/: adapters are loaded, nothing is written to the ledger.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rsi_lab.config import Config  # noqa: E402
from rsi_lab.evals.runner import _answer, evaluate_problems  # noqa: E402
from rsi_lab.evals.suites.common import load_manifest  # noqa: E402
from rsi_lab.sandbox.executor import Executor  # noqa: E402


class Recording:
    """Wraps a backend and keeps every rollout, in the order the eval generated them."""

    def __init__(self, backend):
        self.backend = backend
        self.groups = []

    def generate(self, prompts, group_size, max_tokens):
        out = self.backend.generate(prompts, group_size, max_tokens)
        self.groups.extend(out)
        return out


def audit(backend, ex, problems, n, max_new) -> dict:
    rec = Recording(backend)
    counts, details = evaluate_problems(rec, ex, problems, n=n, max_new=max_new)
    rows = {"cruxeval-O": [], "cruxeval-I": []}
    for p, group in zip(problems, rec.groups):
        corr = details[p.pid] if isinstance(details, dict) and p.pid in details else None
        for j, ro in enumerate(group):
            rows[p.kind].append({"length": ro.finish_reason == "length", "answered": _answer(ro.text) is not None,
                                 "correct": bool(corr[j]) if corr is not None else None})
    out = {}
    for kind, rs in rows.items():
        answered = [r for r in rs if r["answered"]]
        out[kind] = {
            "samples": len(rs),
            "hit_token_limit": round(sum(r["length"] for r in rs) / len(rs), 4),
            "answered": round(len(answered) / len(rs), 4),
            "pass@1": round(sum(bool(r["correct"]) for r in rs) / len(rs), 4),
            "pass@1_given_answered": round(sum(bool(r["correct"]) for r in answered) / max(1, len(answered)), 4),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True, help="'base' or checkpoint directories")
    ap.add_argument("--config", default=str(ROOT / "configs/v0.yaml"))
    ap.add_argument("--problems", type=int, default=128)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from rsi_lab.rsi.backend import MLXBackend
    cfg = Config.load(args.config)
    ex = Executor()
    ex.selftest()
    problems = load_manifest("cruxeval_routine")[: args.problems]
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for ck in args.checkpoints:
        if ck in results:
            continue
        b = MLXBackend(str(ROOT / cfg.model_path), lora_rank=cfg.lora_rank, lora_scale=cfg.lora_scale,
                       concurrency=cfg.concurrency, temperature=cfg.temperature, seed=cfg.seed)
        if ck != "base":
            b.load(ck)
        results[ck] = audit(b, ex, problems, args.n, cfg.eval_max_new)
        print(ck, json.dumps(results[ck]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1))
        del b
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
