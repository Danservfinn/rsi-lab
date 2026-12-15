# RSI-LAB-001: final results

Pre-registration `prereg/prereg.yaml`, sealed 2026-12-11 (commit 9c1428a). Both arms finished:
main on 2026-12-14 23:32 ET, control on 2026-12-15 11:14 ET. Every number here is recomputed from the two
hash-chained ledgers by `scripts/analyze_final.py`. Both ledgers verify: main has 23,030 records, control 2,533.
The full output is in `results/final/analysis.json`; per-round records are in `results/{main,control}/`.

## Verdict

| Hypothesis | Pre-registered outcome |
|---|---|
| **H1:** self-play beats base and the shuffled-reward control on held-out CRUXEval pass@16 at round 4 | **Supported** (+21.8 pp, one-sided 95% lower bound +18.3 pp on both contrasts) |
| **H2:** teaching power rises across rounds | **Falsified by the pre-registered rule.** The probe looks uninformative, see below |
| Secondary (CRUXEval-P, HumanEval+, reasoning-gym), Holm-corrected | All three improved vs base (Holm p ≤ 0.0011) |

## What ran

**Model and method:** Qwen3.5-4B-Base, 4-bit, with a rank-8 LoRA on all linear layers. Absolute-Zero-style
self-play: the model proposes Python programs and solves deduction, abduction and induction tasks on them,
with a Seatbelt-sandboxed interpreter as the only grader. Training is W-REINFORCE (λ = 0.1), 10 steps per
round, for up to 6 rounds. At the end of each round a gate compares the new checkpoint with the last
accepted one (Holm paired bootstrap) and rolls back on a decline.

**Control:** the same configuration, except verified outcomes are permuted within each (role, mode) pool
every step.

**Main arm** (routine eval: 128 held-out CRUXEval problems, n = 8):

| round | pass@1 | pass@8 | gate |
|---|---|---|---|
| 0 (base) | 0.209 | 0.531 | (none) |
| 1 | 0.259 | 0.539 | accepted |
| 2 | 0.454 | 0.703 | accepted |
| 3 | 0.466 | 0.695 | accepted |
| 4 | 0.519 | 0.773 | accepted |
| 5 | 0.530 | 0.750 | accepted |
| 6, attempt 1 | 0.485 | 0.664 | rejected (pass@1 and pass@8 declined, Holm p = 0.017) |
| 6, redo | 0.478 | 0.719 | rejected (pass@1 declined, Holm p = 0.012) |

Round 6 was redone under deviation record seq 19516. The first attempt's rollback hit a resume bug, which
was fixed in b42227a. The first checkpoint is kept as `checkpoints/round-06-attempt1`. Both attempts were
rejected, so the final checkpoint is round 5.

**Control arm:** round 1 collapsed (pass@1 0.120, pass@8 0.320; rejected, p < 0.001). Round 2 partly
recovered (pass@1 0.177) but was still rejected (p = 0.044). Two consecutive rejections stop an arm, so the
control stopped after round 2 (`arm_stopped`, seq 2531) and carries round 0 forward. Under the prereg, its
H1 checkpoint is therefore the untrained base.

## H1 (primary)

Milestone eval: 256 held-out CRUXEval problems (128 output-prediction and 128 input-prediction), n = 64,
disjoint from the routine set.

| | pass@1 | pass@4 | pass@16 | pass@64 |
|---|---|---|---|---|
| base (round 0) | 0.253 | 0.457 | 0.609 | 0.734 |
| control (carried round 0) | 0.253 | 0.457 | 0.609 | 0.734 |
| **main, round 4** | **0.528** | **0.715** | **0.827** | **0.895** |
| main, final (round 5) | 0.537 | 0.707 | 0.808 | 0.863 |

| contrast (pass@16, paired bootstrap over 256 problems, 10k resamples) | one-sided 95% lower bound | upper bound | p(≤ 0) |
|---|---|---|---|
| main − base | +0.183 | +0.254 | < 0.0001 |
| main − control | +0.183 | +0.254 | < 0.0001 |

By task type at pass@16:
- input prediction (`cruxeval-I`): 0.424 → 0.799
- output prediction (`cruxeval-O`): 0.795 → 0.855

Most of the gain is in input prediction (abduction).

## Secondary (main round 4 vs base, pass@8, Holm across the three)

| suite | base | main r4 | Δ | 95% lower bound | Holm p |
|---|---|---|---|---|---|
| CRUXEval-P (perturbed, contamination-robust; 225 problems) | 0.884 | 0.942 | +0.058 | +0.027 | 0.0011 |
| HumanEval+ (158 problems) | 0.038 | 0.354 | +0.316 | +0.253 | < 0.0001 |
| reasoning-gym algorithmic (128 problems) | 0.359 | 0.547 | +0.188 | +0.125 | < 0.0001 |

The final checkpoint (round 5) scores lower than round 4 on HumanEval+ (0.222) and CRUXEval-P (0.911).

## H2 (teaching power)

The probe works in four steps:
1. The frozen proposer generates up to 128 valid tasks.
2. A fresh Qwen3.5-0.8B-Base student trains on them for 30 solver-only steps.
3. This is repeated for 3 student seeds.
4. The student is evaluated on 256 CRUXEval problems disjoint from the H1 set.

| probe round | valid tasks | mean student gain |
|---|---|---|
| 0 | 64 (capped) | +0.004 |
| 2 | 128 | −0.018 |
| 4 | 56 (capped) | +0.006 |
| 6 (final, active round 5) | 128 | −0.017 |

The slope is −0.0019 per round (90% interval −0.0033 to −0.0004). Under the pre-registered rule (the one-sided
upper bound is ≤ 0), **H2 is falsified.**

**However, the probe instrument looks uninformative, and the result should be read that way.** Teachers
with different task sets leave the student's per-problem results mostly unchanged:
- 75–92% of the 768 (seed × problem) gain values are identical between any two probe runs, across rounds
  and across arms.
- For some seeds all 256 values are identical. Examples: main round 2 vs main round 6 vs control round 2, all
  at seed 11.

Evaluation sampling is seeded, so a student whose weights barely moved reproduces the same samples. Thirty
steps at LR 2e-5 on a rank-8 LoRA is too small a training budget to move the 0.8B student measurably. All
gains are within ±0.05 of zero, and the control's are no different (round 0: +0.046, round 2: −0.022). The
pre-registered verdict stands. Substantively, though, this run did not measure teaching power; it did not
find that teaching power declined.

## Checks and caveats

- **The control stopped early, so "main − control" equals "main − base".** The control still answers the
  "is the training process alone enough?" question in one direction: the same pipeline with shuffled
  rewards made the model worse, not better. But it never produced an accepted checkpoint to compare at
  round 4. The pre-registered format-only control (`control-format`) was optional and was not run.
- **Possible format learning.** HumanEval+ pass@1 goes from 0.005 to 0.081 and CRUXEval input prediction
  roughly doubles. Part of the gain may come from learning the answer format the evals parse, which the
  untrained base model often gets wrong. The shuffled control rules out "any RL update helps", but not "a
  verified signal about format helps". CRUXEval-P (new identifiers and inputs) also improves (+5.8 pp), so
  at least that part of the gain is not memorization.
- **One training seed per arm.** Intervals reflect eval noise (problems and samples) only, not
  training-seed variance, as the prereg states.
- **The A/A check is degenerate.** All three milestone evals of the untrained base (main twice, control
  once) gave identical per-problem counts, because eval sampling is seeded. This confirms determinism; it
  does not estimate noise.
- **Gains peaked at round 4.** Round 5 was accepted on the routine set but is lower on several milestone
  suites, and round 6 was rejected twice. Improvement had plateaued, or started to regress, by about round 5.
- **Deviations:** one, main seq 19516 (code fix plus round-6 redo, approved by Danny on 2026-12-14). None
  in the control.

## Artifacts

- Adapters for main rounds 1–5, each hash-checked against its ledger `checkpoint` record:
  https://huggingface.co/omoplatapus/kurultai-rsi
- Ledgers: `runs/main/`, `runs/control/` (not in git; verify with `rsi-lab ledger verify`).
- Analysis: `results/final/analysis.json`, reproduced with `uv run python scripts/analyze_final.py`.
