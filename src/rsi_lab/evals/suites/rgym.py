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
