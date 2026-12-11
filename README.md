# RSI Lab

A pre-registered recursive-self-improvement experiment on a MacBook (Apple MLX). The model is
Qwen3.5-4B-Base with 4-bit QLoRA. It proposes Python puzzles and solves them by:
- **deduction:** predicting the output;
- **abduction:** finding an input;
- **induction:** writing the program from examples.

A hardened sandbox is the only grader. Training is on-policy REINFORCE with W-REINFORCE weighting.

**Status:** v0 is built and tested end to end on Qwen3.5-0.8B-Base. The pre-registration is **sealed** (2026-12-11);
sizes come from the 4B benchmark and a round-0 power simulation. The main arm started 2026-12-11.

## How it works

One model plays two roles. As the **proposer** it writes small Python puzzles; as the **solver** it tries
to solve them. Python itself is the only judge: it runs the code and the answer is right or wrong.
Nothing is graded by the model or by a person.

```mermaid
flowchart TB
    subgraph STEP["One training step (~12 min on the 4B)"]
        direction TB
        P["Proposer<br/>writes a program f + an input<br/>(or 6 test inputs for an existing f)"]
        V{"Sandbox validates<br/>5 isolated runs must agree<br/>+ secret probe inputs"}
        C{"Contamination check<br/>too close to an eval problem?"}
        S["Solver attempts each new task 4×<br/>deduction: predict f(input)<br/>abduction: find an input that gives the output<br/>induction: write f from examples"]
        G["Grade<br/>run code in the sandbox,<br/>compare values in the parent"]
        R["Rewards<br/>solver: +0.1 right (shorter is better), −1 wrong<br/>proposer: best when the solver succeeds sometimes"]
        U["One LoRA update<br/>(both roles, same model)"]
        P --> V
        V -- "invalid → proposer gets −1" --> R
        V -- valid --> C
        C -- "collision → dropped" --> X(("not used"))
        C -- clean --> S
        B[("Task buffer<br/>replays tasks the model solves<br/>about half the time")] --> S
        S --> G --> R --> U
        U --> B
    end

    U --> L[("Hash-chained ledger<br/>every task, answer, reward")]

    subgraph ROUND["After every round (10 steps)"]
        direction TB
        CK["Checkpoint"] --> E["Routine eval<br/>held-out CRUXEval"]
        E --> GT{"Gate: did pass@1 or pass@8<br/>get significantly worse?"}
        GT -- no --> A["Accept round"]
        GT -- yes --> RB["Roll back weights,<br/>optimizer and buffer"]
        A --> M["On rounds 0, 4, final:<br/>milestone eval (pass@16)<br/>+ teaching probe"]
        RB --> M
    end

    STEP --> ROUND
    ROUND -->|next round| STEP
```

### The pieces, in plain terms
- **Sandbox** (`src/rsi_lab/sandbox/`). Model-written code runs in a macOS sandbox with no files, network
  or child processes, under CPU and memory limits. RL eventually finds any loophole in the grader, so the
  sandbox treats model code as hostile, and an independent red-team pass tried to break it.
- **Validation** (`src/rsi_lab/tasks/`). A puzzle counts only if five separate runs give the same answer,
  so the model can't earn reward with puzzles that randomly change their answer.
- **Rewards** (`src/rsi_lab/rsi/rewards.py`).
  - The solver is penalized hard for wrong answers and rewarded lightly for right ones (W-REINFORCE).
    This keeps its answers diverse rather than collapsing onto one.
  - The proposer is rewarded for puzzles that are neither trivial nor impossible.
- **Ledger** (`src/rsi_lab/ledger/`). Everything is appended to a tamper-evident log. Results are
  rebuilt from it, and rollbacks use it.
- **The test** (`prereg/prereg.yaml`), written down before any training run. Training counts as
  self-improvement only if both of these hold by round 4:
  - the model solves more held-out problems at 16 tries than the untrained model does;
  - it beats an identical run whose rewards are shuffled at random.
- **Teaching probe** (`src/rsi_lab/rsi/probe.py`). Is the *improver* improving? A fresh small model is
  trained on each round's puzzles. If later rounds' puzzles teach it more, the process itself is getting
  better.

## Quickstart
```sh
uv sync                                   # Python 3.12, pinned mlx 0.32.5 / mlx-lm 0.32.2 / mlx-lm-lora 5.10.2
scripts/convert_models.sh all             # downloads Qwen3.5 0.8B + 4B Base, converts to 4-bit MLX
uv run rsi-lab doctor                     # sandbox probe, Seatbelt self-test, MLX kernels, models
uv run pytest -q                          # full suite (sandbox security + red-team included)
RSI_LAB_MLX=1 uv run pytest -q tests/test_mlx_backend.py
uv run rsi-lab smoke                      # one real self-play step on the 0.8B
uv run rsi-lab evals build                # download eval data, write prereg/manifests/*.json
uv run rsi-lab bench --model models/qwen3.5-4b-base-4bit
```

## Running the experiment (after review)
1. Fill the TBD sizes in `prereg/prereg.yaml` from `rsi-lab bench` and `rsi-lab power`, then set
   `status: sealed`.
2. Seal both arms:
   ```sh
   uv run rsi-lab prereg seal --config configs/v0.yaml      --run-dir runs/main
   uv run rsi-lab prereg seal --config configs/control.yaml --run-dir runs/control
   ```
3. Run both arms:
   ```sh
   uv run rsi-lab run --config configs/v0.yaml      --run-dir runs/main
   uv run rsi-lab run --config configs/control.yaml --run-dir runs/control
   ```
   For the real multi-day run, use `scripts/run_arm.sh configs/v0.yaml runs/main`. It keeps the Mac
   awake for exactly as long as the run (`caffeinate -ims`; stay on AC power with the lid open) and
   resumes automatically after a crash, up to 5 times.
   If a run crashes (out of memory, reboot), rerun the same command with `--resume`. It continues from
   the last completed round: weights come from that round's checkpoint and the task buffer is rebuilt
   from the ledger. The interrupted round is redone from scratch and logged as abandoned. An interrupted
   eval picks up from its progress file in `<run-dir>/eval-progress/`.
4. Results go to `results/<run>/<arm>/round-NN.yaml`. Raw data is in the hash-chained ledger
   (`uv run rsi-lab ledger verify runs/main`).

## Layout
- `src/rsi_lab/sandbox/`: Seatbelt profile, trusted runner, executor and memory watchdog.
- `src/rsi_lab/tasks/`: canonical literals, validation, grading, signatures and the contamination guard.
- `src/rsi_lab/rsi/`: prompts, parsing, rewards, advantages, buffer, the MLX backend, the loop and the
  teaching probe.
- `src/rsi_lab/ledger/`: hash-chained ledger and protocol sealing.
- `src/rsi_lab/evals/`: pass@k, stats (gate, H1, H2), power simulation and the suites (CRUXEval,
  CRUXEval-P, HumanEval+, reasoning-gym).
- `prereg/`: the pre-registration and sealed eval manifests.
- `docs/DESIGN.md` (how and why) and `docs/research-notes.md` (sources and borrow list).

See `NOTICE` for attributions and `CLAUDE.md` for the rules agents follow in this repo.
