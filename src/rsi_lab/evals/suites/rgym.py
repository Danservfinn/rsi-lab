"""reasoning-gym (Apache-2.0) procedural tasks, fixed seeds, EXACT string match only.

Its default partial-credit scorer is not used. CodeIO is excluded (fixed program
file, possibly in pretraining data, and too close to our training format).
"""

from __future__ import annotations

import reasoning_gym

from rsi_lab.evals.suites.common import EvalProblem

DEFAULT_DATASETS = ["count_primes", "gcd", "lcm", "base_conversion", "spell_backward", "letter_counting",
                    "word_sorting", "count_bits"]


def build(names: list[str] | None = None, per_dataset: int = 16, seed: int = 20261210) -> list[EvalProblem]:
    out = []
    for name in names or DEFAULT_DATASETS:
        ds = reasoning_gym.create_dataset(name, seed=seed, size=per_dataset)
        for i, entry in enumerate(ds):
            out.append(EvalProblem(pid=f"rgym/{name}/{i}", kind="rgym",
                                   meta={"question": entry["question"], "answer": str(entry["answer"])}))
    return out


# Guard suite for the v1 no-regression gate: different generators AND seed from the secondary suite,
# so gating on it never selects on a reported metric.
# Only generators whose answers are unambiguous strings (exact match, no list or rounding formats).
GUARD_DATASETS = ["basic_arithmetic", "chain_sum", "caesar_cipher", "string_insertion"]


def build_guard(per_dataset: int = 32, seed: int = 20261214) -> list[EvalProblem]:
    return [EvalProblem(pid="guard/" + p.pid.split("/", 1)[1], kind="rgym", meta=p.meta)
            for p in build(GUARD_DATASETS, per_dataset=per_dataset, seed=seed)]
