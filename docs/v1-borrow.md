# v1 additions borrowed from SelfForge-35B (2026-12-14)

[SelfForge-35B](https://huggingface.co/joshuaswarren/SelfForge-35B) trains Qwen on its own verified
GPU-kernel patches (compile, check parity, time on hardware), then SFT + DPO. Its evidence is weak (no
control arm, no statistics), but four of its ideas are worth having. **All are off by default**: a v0
config behaves exactly as sealed in RSI-LAB-001. Enabling any of them is a new protocol and needs its own
pre-registration.

| Idea | Where | Config |
|---|---|---|
| 1. Publish every accepted round's adapter, hash-checked against the ledger | `scripts/publish_adapters.py` | — |
| 2. No-regression guard: the gate also rejects a round that regresses an unrelated skill | `evals/stats.py::gate(guard=...)`, `Orchestrator._guard_eval`, `rgym.build_guard` | `guard_problems`, `guard_n`, `guard_ks` |
| 3. Optimize mode: write a faster `f` with identical outputs; reward needs a measured speedup | `tasks/grade.py::grade_optimization_batch`, runner `timing`, `prompts.optimize_prompt` | `optimize_groups`, `optimize_probes`, `optimize_min_speedup`, `optimize_min_ref_cpu` |
| 4. Failures as paired negatives (DPO-style) | `rsi/advantages.py::pairwise_advantages` | `solver_objective: pairwise`, `pair_beta` |

## Notes

**2. Guard.** 128 reasoning-gym problems from generators *and* a seed disjoint from the secondary suite
(`prereg/manifests/rgym_guard.json`), so gating never selects on a reported metric. Its tests join the
gate's Holm family (vs the last accepted round and vs round 0).

**3. Optimize mode.**
- **Grading:**
  - The sandbox runner reports CPU seconds for module execution plus all calls, so a precomputed table at import time still counts.
  - Reference and candidate run alternately, one at a time, in separate fresh sandboxed processes, 3 times each, and the medians are compared.
  - The candidate must match the reference's canonical outputs on the task's inputs *plus fresh secret probe inputs*, so a lookup table of known inputs fails.
- **Failure handling:** a reference under 20 ms CPU cannot be timed reliably, so the task is excluded, not scored.
- **Known limit:** today's self-play tasks are toy-sized, so almost every reference is too fast to time. Optimize mode becomes useful only with a proposer that writes heavier reference programs, which is the v2 step.
- **Timing caveat:** on an M2 Max, performance and efficiency cores differ, so expect timing noise. The 1.5× threshold is the margin.

**4. Pairwise objective.** Our update is one on-policy step, so a DPO loss starts at log-ratio 0 against the sampling policy.
- **Gradient:** β/2 · Σ over (win, loss) pairs of (∇log π(win) − ∇log π(loss)).
- **Per row:**
  - a win gets +βn/(2·n_win);
  - a loss gets −βn/(2·n_loss).
- **Consequences:** no reference model is needed. A group with no win (or no loss) gives no signal, whereas W-REINFORCE pushes an all-wrong group down. That difference is what the ablation measures.
