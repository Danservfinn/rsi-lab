# Research notes (2026-12-10)

## Model choice (M2 Max, 32 GB)
- **Qwen3.5-4B-Base**: Apache-2.0, the strongest sub-10B model per parameter in March 2026, with a base
  checkpoint and a 3:1 linear-attention layout (cheap KV memory). mlx-lm and mlx-lm-lora support it.
- **Runner-up: K2 Horizon 3.7B/7B (MBZUAI).** Fully open data and checkpoints, which allows
  contamination audits, but MLX support for its custom architecture is community-only.
- **Ruled out:** Qwen4-35B-A3B (too large to train in 32 GB), Gemma 4 E4B, Granite 4.2 8B.

## Domain choice
Python execution self-play, as in Absolute Zero. The interpreter gives exact grading, tasks with answers
known by construction, no difficulty ceiling, and transfer to math (+10.9 / +15.2 in AZR). The interpreter
also injects information that is not in the weights. Alternatives considered:
- **Lean:** ideal grading, but too heavy for this Mac.
- **Zero-sum games (SPIRAL):** transfer is good, but simple games saturate.
- **Majority-vote math (R-Zero):** pseudo-label accuracy drifted from 79% to 63%.

## What was borrowed and from where
| Item | Source | License | How |
|---|---|---|---|
| 3 task modes, validity checks, learnability reward | AZR (LeapLabTHU) | MIT | design, reimplemented; their exec/eval templates are unsafe |
| Diversity penalty (cluster share) | R-Zero | none | idea; clustered by behavior signature instead of BLEU |
| "Barely solvable" selection, 5% replay | STP | MIT | idea |
| p(1−p) curriculum sampling | LILO (arXiv 2502.12272) | paper | idea |
| Role-conditioned baselines | SPIRAL | MIT | idea (EMA fallback) |
| Single-switch reward controls | Spurious Rewards | none | idea; replaced Bernoulli with an outcome permutation |
| W-REINFORCE (λ = 0.1) | arXiv 2506.01347 | paper | objective |
| LoRA for RL (low rank, ~10× LR) | Thinking Machines "LoRA Without Regret" | blog | defaults |
| Seatbelt verifier sandbox | Octopus-SI-OS | MIT | approach, narrower profile |
| Generation loop, logp selection | mlx-lm-lora | Apache-2.0 | adapted |
| killpg / new session | ShinkaEvolve | Apache-2.0 | pattern |
| Infra-vs-candidate error split, protocol hash sealing, train/eval disjointness | RSI-Anything | Apache-2.0 | patterns |
| Pre-registration record style | DeepNeuron/open-recursion | Apache-2.0 | format |
| Exact-match procedural eval | reasoning-gym | Apache-2.0 | dependency |

## Known risks found in the literature
- **Self-play stays bounded by the base model at large k** (arXiv 2510.27072; limit-of-AZR: the base
  model matches AZR at k = 32–64 on HumanEval). This is why the success bar is pass@k at large k.
- **Loops plateau** when no new learnable information arrives (ICML 2026, arXiv 2603.02218). The v1 plan
  adds execution feedback, new task types and stdlib grounding.
- **Spurious-reward gains on Qwen models**, hence the shuffled control.
- **Misevolution:** safety drift was reported on AZR checkpoints. Not measured in v0, because the base
  model has no safety tuning to drift from.

## X and web research (Temujin, brain: projects/rsi-lab-x-research-2026-12-10.md)
Full-archive X search was blocked (the token lacks billing scope), so these items come from web, GitHub
and arXiv. All are claims, not reproductions.
- **mlx-lm-lora #55:** GRPO with an unset `importance_sampling_level` produced zero gradient (fixed July
  2026). Not applicable: we use our own loss, and a test plus `smoke` assert that the LoRA weights change.
- **GRSP (arXiv 2612.09570):** difficulty-only proposer rewards collapse into narrow templates. This is
  why each step now reports `distinct_signatures`, `proposer_valid_rate`, `fresh_solve_rate` and
  `parse_fail_rate` as stall early warnings.
- **MinRSI (arXiv 2612.07676):** a 17-round, 3-seed, small-model RSI study. Tool use rose while accuracy
  fell. Our headline metric stays pass@k, never task-type usage.
- **Qwen3.5-4B GRPO runs:** reward hacking switches on suddenly and depends on the seed. Entropy drifts
  when sampling and training disagree. We sample with T=1 and no truncation, so rollouts are on-policy.
- **AZR README:** new Qwen base models may have untrained `<think>` embeddings. This is checked on the 4B
  before round 1.
- **Alternatives to benchmark later:** mlxrl (QLoRA GRPO for MLX, Qwen3.5-aware) and mlx-train-perf
  (memory planner).

## Reviews of the plan
Two independent reviewers (MLX training; sandbox and statistics) and one red-team pass changed:
- the loss (sliced logits, role normalization);
- generation (multi-token stop sequences, finish_reason);
- the sandbox (proxy modules, CPU timers, the footprint watchdog);
- the statistics (intersection-union H1 test, Holm-corrected gate, shuffled control, power simulation).
