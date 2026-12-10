# RSI Lab design

## Goal
Test whether self-play on self-proposed, sandbox-verified Python tasks makes a small base model better in
a way that goes beyond "sharpening". Sharpening means better first-try accuracy with no gain in what the
model can solve at all. The success bar, pre-registered in prereg/prereg.yaml, is large-k pass@k above the
base model and above a shuffled-reward control. A second hypothesis, H2, asks whether the improver itself
improves; it is measured with a teaching-power probe.

## One training step
1. **Propose.** 8 program prompts and 4 induction prompts, with G=4 samples each. Program prompts show
   K=2 reference tasks from the buffer, chosen for diverse behavior signatures.
2. **Validate** (`tasks/validate.py`).
   - 5 sandbox processes with secret random hash seeds must agree on f(input) and on f(probe inputs).
   - Probe inputs come from a secret per-step RNG that is never logged.
   - Outputs must be exact builtin literal types.
3. **Contamination check** (`tasks/contamination.py`). A collision is an AST-hash match, MinHash
   similarity ≥ 0.7, or a reused eval input/output pair. Collisions are dropped from the update and logged.
4. **Solve.** For each fresh task, n=4 deduction and n=4 abduction attempts; induction tasks get n=4
   attempts. These scoring rollouts are also the solver's training data, so nothing is generated twice.
   4 replay groups are sampled from the buffer ∝ p(1−p) (LILO), plus 5% uniform, and re-rolled with the
   current policy.
5. **Grade** (`tasks/grade.py`).
   - Deduction is compared in the parent.
   - Abduction runs in the sandbox twice under different seeds; disagreement invalidates the task.
   - Induction runs the solver's program on hidden inputs only.
6. **Rewards** (`rsi/rewards.py`).
   - Solver: W-REINFORCE (correct = 0.1·(1 − 0.2·length rank among correct answers), wrong = −1).
   - Proposer: AZR learnability (1 − acc; −0.5 at acc 0 or 1; −1 invalid) minus a diversity penalty.
   - The control arm permutes outcomes within each (role, mode) pool before computing anything.
7. **Advantages.** Solver rewards are used directly. Proposer rewards are group-normalized per prompt,
   and zero-advantage rows are dropped.
8. **Update** (`rsi/backend.py`): one on-policy REINFORCE step on 4-bit Qwen3.5 with LoRA (rank 8,
   scale 4) on every linear layer, including the Gated-DeltaNet projections.
9. **Log.** Everything goes to the hash-chained ledger; the buffer is a projection of it.

At the end of each round: checkpoint, routine eval, then the gate (Holm, against the last accepted
checkpoint and against round 0). The gate accepts the round or rolls back the adapters, optimizer state
and buffer. Scheduled rounds also run the milestone eval and the teaching probe. A results YAML is written
for every round.

## Security model (sandbox/)
Model code is treated as adversarial: RL finds every exploit that exists. The defenses are layered.
1. **Seatbelt** (`profile.py`).
   - The profile is deny-default plus Apple's dyld bootstrap rules, exec/read of the interpreter and
     reads of its stdlib. Nothing else: no writes, network, fork/spawn, IPC or home-directory reads.
   - It was found empirically on macOS 26.5. Every rule is pinned by `tests/test_sandbox_security.py`.
2. **One process per job** (`executor.py`).
   - A new session, killed with killpg.
   - A `ri_phys_footprint` watchdog (psutil's RSS misses compressed pages), plus a check of global
     memory pressure.
   - Output caps, and a nonce-tagged result line.
3. **Runner restrictions** (`runner.py`).
   - The AST policy checks every name-bearing field, bans dunders, frame/traceback/code attributes,
     string constants containing `__`, `getattr` and its relatives, and constructs that could catch
     the timer.
   - Builtins are restricted, and imports go through proxy modules (only allowlisted public names).
   - User classes lose identity hashing.
   - Per-call CPU timers: the first fire raises an uncatchable BaseException; a second fire
     `os._exit`s; post-hoc CPU accounting covers C calls.
4. **The parent never trusts a verdict.** It receives reprs and compares canonical values itself.
   Hidden gold outputs never enter the sandbox.
5. **Nondeterminism defenses.** 5 seeds, secret probes, and double-graded abduction.

An independent red-team pass (`tests/test_redteam.py`) found 5 issues, all fixed:
- C-call CPU overrun;
- ASLR-ordered sets slipping through the seed check;
- three AST-policy gaps (bytes constants, PEP 695 type parameters).

**Accepted residual risk.** A single C-level call cannot be interrupted in-process below RLIMIT_CPU's
1-second granularity. The call's verdict is still `timeout` (post-hoc accounting), so this costs at most
about 1 s of CPU per job and never changes a grade.

## Decisions that differ from the first plan (and why)
- **Clip-higher dropped.** mlx-lm-lora's GRPO objective is on-policy (ratio ≡ 1), so clipping never
  fires. The pass@k lever is W-REINFORCE (arXiv 2506.01347, λ = 0.1).
- **Truncated rows are down-weighted, not masked.** Early on most answers truncate, and masking would
  remove the only signal against rambling. They keep −1, scaled to a typical row's length.
- **Per-call timeouts are catchable once.** Killing the whole process on the first timeout lost every
  other input's result, and rejected valid tasks whose probes hang. Policy-compliant code cannot catch the
  BaseException, and a second timer fire still exits.
- **5 validation seeds instead of 3**, after the red-team showed ASLR-dependent ordering slipping through
  about 19% of the time at 3.
- **MATH-500 moved to v1.** sympy's parser `eval`s, so grading would have to run in the sandbox.

## Known limitations
- **MLX's backward pass is not bit-deterministic** on this model: gradient norms vary about 0.3% on
  identical inputs, probably in the DeltaNet recurrence kernel. Checkpoints restore weights, optimizer
  state and the sampling stream exactly, but a replayed update differs slightly.
- **One training seed per arm**, so confidence intervals cover evaluation noise only.
- **Qwen-family models can improve from spurious rewards.** That is why the shuffled control is
  mandatory for H1.
- **The base model is chatty.** It reasons at length before answering. The length penalty and the −1 for
  truncation are what push it toward finishing.
