# RSI-LAB-002: plan (sealed 2026-12-17; prereg/prereg.yaml)

RSI-LAB-001 found a large gain: held-out CRUXEval pass@16 rose from 0.609 to 0.827, and H1 was supported.
It left three questions open (`results/RSI-LAB-001-results.md`):

1. **How much of the gain is format, not reasoning?** The untrained 4B base runs out of its 384 tokens before
   answering on **74% of abduction attempts** (calibration, 2026-12-15). Abduction is where 001 gained most:
   input prediction went from 0.42 to 0.80. The shuffled control collapsed and was stopped, so it could not
   answer this question.
2. **Does the result replicate?** 001 had one training seed per arm.
3. **Does the improver improve (H2)?** 001's teaching probe was broken. The 0.8B student collapsed under
   all-negative updates, so it measured nothing.

RSI-LAB-002 is a **confirmatory replication with a format control and a working probe**. It uses the same
domain, model, prompts and v0 training loop. The v1 options (guard gate, pairwise solver objective,
optimize mode) stay off. They are an exploratory RSI-LAB-003, so they don't muddy the confirmation.

## Phase 0: no training, before sealing (about 1 day of compute)

| Step | What | Why | Status |
|---|---|---|---|
| 0a | **Format audit of 001.** Re-evaluate base, main r4 and main final on the routine set, logging per sample: parsed or not, hit the token limit or not, correct or not. Report pass@k among parsed answers and parse rates. | Sizes the format effect, and so the smallest effect of interest (SESOI) for H1b. | **done** (`results/final/format_audit.json`, routine set, 128 problems × n=8). See "0a result" below. |
| 0b | **Probe fix.** Pairwise objective (groups without a win and a loss train nothing), answers cut at the first `</answer>`, per-seed diagnostics, and an instrument validity flag (`collapsed`, `train_correct_rate`). | 001's probe measured collapse. | **done**, tested, behind config (v0 defaults unchanged) |
| 0c | **Probe student choice.** Untrained solve rates on probe-style tasks: 0.8B 4.7% deduction / 1.6% abduction; 2B 16.1% / 5.2%; 4B 47.9% / 9.4%. | The student needs mixed groups to learn at all: 0.8B 15% / 2%, 2B 35% / 17%. | **done: 2B** |
| 0d | **Probe positive control.** Train the 2B on correct-by-construction spare tasks; it must show a gain with a lower bound > 0. This picks the learning rate and step count. | An instrument is only usable if it detects a known-good teacher. | **done: passes at lr 2e-5, 60 steps** (pairwise, cut, seed 11): probe pass@1 0.070 → 0.296, lower bound +0.188; pass@4 0.204 → 0.495, lower bound +0.244; train_correct_rate 0.245. At lr 1e-4 the 2B still collapses (pass@1 → 0.002, train_correct_rate 0.046), and the validity flag catches that case. |
| 0e | **Power** from 001's per-problem counts, for the main vs format-control contrast at the SESOI from 0a. | Sets n and the problem counts. | **done** (`results/phase0/power.json`). At n=64, H1 power is ≥0.98 for a gap of 3 pp or more. H1b at a 5 pp SESOI has power 0.54 / 0.90 / 1.00 at true gaps of 7 / 8 / 10 pp. n=64 is kept. |
| 0f | **A/A check that measures noise:** evaluate the base twice with *different* sampling seeds. In 001 both evals used the same seed and were identical, so the check could not measure noise. | Gives a real noise floor. | **pinned in the prereg:** each arm's round-0 base eval uses a new sampling seed (2001, 2002) and is compared with 001's base eval (seed 1234). A separate eval was unnecessary; `rsi-lab eval --seed` is available for spot checks. |

### 0a result: about 60% of 001's pass@1 gain is the model learning to finish an answer

| Checkpoint | O: answered | O: pass@1 | O: pass@1 if answered | I: answered | I: hit token limit | I: pass@1 | I: pass@1 if answered |
|---|---|---|---|---|---|---|---|
| base | 0.680 | 0.365 | 0.537 | 0.268 | 0.740 | 0.109 | 0.409 |
| main r4 | 0.832 | 0.570 | 0.685 | 0.707 | 0.293 | 0.467 | 0.660 |
| main r5 | 0.775 | 0.596 | 0.768 | 0.639 | 0.357 | 0.465 | 0.728 |

pass@1 = answer rate × accuracy when answered. Here is a symmetric (Shapley) split of base → r4:

| Kind | Total gain | From answer rate | From accuracy when answered |
|---|---|---|---|
| Output prediction (O) | +0.205 | +0.093 | +0.112 |
| Input prediction (I) | +0.358 | +0.235 | +0.123 |
| Mean | +0.281 | **+0.164 (58%)** | **+0.118 (42%)** |

**Caveat:** "accuracy when answered" is selection-biased. The base answers mostly the short, easy problems, so part of the
+0.118 could also be format. A format control (H1b) is the only clean test. Even so, accuracy among answered
attempts rises on both kinds and keeps rising at r5 while the answer rate falls. That is the first evidence of a gain beyond format.

**Proposed SESOI for H1b:** main − control-format ≥ **5 pp milestone pass@16**. That is well under the ~12 pp pass@1
non-format share, and above 001's eval-noise scale.

## Arms (one at a time on the M2 Max; about 25–30 h per full arm)

| Arm | Reward | Seeds | Purpose |
|---|---|---|---|
| main-s1 | verified (v0) | training seed 1 | replication |
| main-s2 | verified (v0) | training seed 2 | training-seed variance |
| **control-format** | 1 for a well-formed answer or proposal, regardless of correctness (`reward_mode: format`, already implemented) | 1 | separates format learning from correctness learning |

The shuffled control was dropped (Danny, 2026-12-15). 001 already showed it collapses and stays at base.

**Rounds:** 10 (Danny, 2026-12-17). H1 is again tested at round 4, for comparability with 001. Milestone evals
run at rounds 0, 4, 7 and final; probe rounds are 0, 2, 4, 7 and final, on the main arms only. 001 peaked at
round 4–5, and its round 6 was rejected twice. Two consecutive rejections still stop an arm, so an arm may end
well before round 10.

**Total, if no arm stops early:** about 60 h per main arm and about 50 h for control-format, so about 7 days.
That counts 3.5 h per round (001's measured rate), about 3.5 h per milestone eval and about 2.3 h per probe
round. Configs: `configs/v2-main-s1.yaml`, `configs/v2-main-s2.yaml` and `configs/v2-control-format.yaml`.
The draft prereg is `prereg/prereg.yaml`, and 001's sealed record is at `prereg/archive/RSI-LAB-001.yaml`.

## Hypotheses (to pre-register)

- **H1 (replication).** For *each* main seed, pass@16 at round 4 exceeds base and exceeds control-format
  (an intersection-union test over all four contrasts; one-sided 95% lower bounds > 0).
- **H1b (beyond format).** Main − control-format ≥ SESOI, with the SESOI set from Phase 0a. This is the
  claim 001 could not make. It is also reported among parsed answers.
- **H2 (teaching power).** Tested only if H1 holds *and* the probe is valid (validity flag true at every
  probe round, and the 0d positive control passed). Same slope test as 001.
- **Secondary:** CRUXEval-P, HumanEval+ and reasoning-gym, Holm-corrected, as in 001.

## Protocol changes vs 001 (all config or new code; prompts, sandbox, graders and gate unchanged)

- Probe:
  - student `models/qwen3.5-2b-base-4bit`;
  - `probe_objective: pairwise`;
  - `probe_cut_answers: true`;
  - `probe_lr: 2e-5` (the v0 lr) and `probe_steps: 60` from 0d (001 used 30);
  - `probe_min_train_correct: 0.10` (the passing control had 0.245; the collapsed run had 0.046);
  - a fixed task count (pad the cap so every round reaches the same N, or report the probe as capped).
- Eval: the A/A noise floor comes from Phase 0f, base at seed 4321 vs 001's seed 1234. Inside a run, the
  repeated round-0 eval is a replay on the same seed. Answer rates and token-limit rates come from
  `scripts/format_audit.py` on the saved checkpoints, not from the ledger.
- Same CRUXEval partitions and manifests, so 001 and 002 are directly comparable.

## Decisions

1. **Arms:** main-s1, main-s2 and control-format; control-shuffled dropped (Danny, 2026-12-15).
2. **Probe student:** the 2B (Danny, 2026-12-15).
3. **Rounds:** 10 (Danny, 2026-12-17).
4. **Sealed 2026-12-17.** Arms run in sequence via `scripts/run_002.sh`.
