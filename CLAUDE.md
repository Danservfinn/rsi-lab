# RSI Lab: rules for agents working in this repo

A pre-registered recursive-self-improvement experiment (Qwen3.5 Base + MLX, self-play on Python execution).
Read README.md, docs/DESIGN.md and prereg/prereg.yaml before changing anything.

## Hard rules
- Never weaken the sandbox, graders, evals, gate or prompts to make a test or a run pass. RL optimizes
  against the grader; any loosening will be exploited.
- After a run is sealed (`rsi-lab prereg seal`), changes to prereg/, configs/, src/rsi_lab/rsi/prompts.py,
  prereg/manifests/ or src/rsi_lab/sandbox/ need a `deviation` ledger record with a reason first.
  `rsi-lab run` refuses to start otherwise.
- Never evaluate or interpolate model text as code in the parent process. Model code runs only in the
  sandbox; the parent compares canonical values (src/rsi_lab/tasks/literals.py).
- The ledger is append-only. Never edit or delete runs/*/ledger files. Results are reported for every
  round, including failed ones.
- Do not start a real 4B training run without Danny's go-ahead.

## Workflow
- Tests first. `uv run pytest -q` must pass (sandbox security + red-team suites included).
- MLX model tests: `RSI_LAB_MLX=1 uv run pytest -q tests/test_mlx_backend.py` (needs models/).
- Before claiming something works, run it: `uv run rsi-lab doctor`, `uv run rsi-lab smoke`.
- Commit only when Danny asks.
