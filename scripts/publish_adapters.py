"""Stage (and optionally upload) one arm's accepted LoRA adapters to the Hugging Face Hub.

Idea from SelfForge-35B, which publishes each generation's adapter: anyone can re-run our evals on the
exact weights each round produced, and check them against the hash-chained ledger.

    uv run python scripts/publish_adapters.py --run-dir ../rsi-lab/runs/main --out /tmp/stage
    uv run python scripts/publish_adapters.py --run-dir ../rsi-lab/runs/main --out /tmp/stage \
        --repo <hf-user>/rsi-lab-qwen3.5-4b-selfplay --upload [--public]

Safety:
- Every checkpoint is re-hashed and must match its `checkpoint` ledger record; the ledger must verify.
- Only adapters.safetensors is published, plus a clean mlx-lm adapter_config.json. The optimizer state,
  RNG seed and the local lora_config.json (it holds a local filesystem path) are never uploaded.
- Uploads are private unless --public is passed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rsi_lab.evals.passk import mean_pass_at_k  # noqa: E402
from rsi_lab.ledger.ledger import Ledger  # noqa: E402

REPO_URL = "https://github.com/Danservfinn/rsi-lab"
BASE = "Qwen/Qwen3.5-4B-Base"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ckpt_hash(d: Path) -> str:
    h = hashlib.sha256()
    for name in ("adapters.safetensors", "optimizer.safetensors", "lora_config.json"):
        h.update((d / name).read_bytes())
    return h.hexdigest()


def collect(run_dir: Path) -> dict:
    led = Ledger(run_dir)
    ok, n, err = led.verify()
    if not ok:
        raise SystemExit(f"ledger does not verify: {err}")
    recs = list(led.records())
    done = [r for r in recs if r["type"] == "round_done"]
    if not done:
        raise SystemExit("no completed rounds in this ledger")
    accepted = [r for r in done[-1]["accepted"] if r > 0]
    # The LAST checkpoint record per round is the one a round_done refers to (earlier ones belong to
    # attempts abandoned by a crash, or were redone).
    ckpts = {r["round"]: r for r in recs if r["type"] == "checkpoint"}
    routine: dict[int, dict] = {}
    for r in recs:
        if r["type"] == "eval" and r["kind"] == "routine":
            c = {p: tuple(v) for p, v in r["counts"].items()}
            routine[r["round"]] = {f"pass@{k}": round(mean_pass_at_k(c, k), 4) for k in (1, 8)}
    gates = {r["round"]: r for r in recs if r["type"] == "gate"}
    arm = next(r for r in recs if r["type"] == "run_start")["arm"]
    return {"ledger_records": n, "ledger_head": recs[-1]["hash"], "accepted": accepted, "ckpts": ckpts,
            "routine": routine, "gates": gates, "arm": arm, "finished": any(r["type"] == "run_end" for r in recs),
            "deviations": [r for r in recs if r["type"] == "deviation"]}


def stage(run_dir: Path, out: Path, info: dict) -> list[dict]:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = []
    for rnd in info["accepted"]:
        rec = info["ckpts"][rnd]
        src = run_dir / "checkpoints" / f"round-{rnd:02d}"
        got = ckpt_hash(src)
        if got != rec["ckpt_hash"]:
            raise SystemExit(f"round {rnd}: checkpoint files hash {got[:12]} != ledger {rec['ckpt_hash'][:12]}")
        cfg = json.loads((src / "lora_config.json").read_text())
        dst = out / f"round-{rnd:02d}"
        dst.mkdir()
        shutil.copy2(src / "adapters.safetensors", dst / "adapters.safetensors")
        (dst / "adapter_config.json").write_text(json.dumps({
            "fine_tune_type": "lora", "num_layers": -1,
            "lora_parameters": {"rank": cfg["rank"], "scale": cfg["scale"], "dropout": cfg["dropout"]}}, indent=1))
        rows.append({"round": rnd, "ckpt_hash": rec["ckpt_hash"], "adapters_sha256": sha256(dst / "adapters.safetensors"),
                     **info["routine"].get(rnd, {})})
    return rows


def verdict_text(a: dict) -> str:
    """Summary of results/final/analysis.json (scripts/analyze_final.py) for the model card."""
    h1, h2 = a["h1"], a["h2"]
    c = h1["contrasts"]
    d = a["descriptive_milestone"]
    base = d["base"]["primary"]["pass@16"]
    main = d[f"main_r{h1['main_round']}"]["primary"]["pass@16"]
    return f"""

## Result (pre-registered {a['prereg']})

- **H1 {h1['outcome'].upper()}.** Held-out CRUXEval pass@16 (256 problems, n=64) at round {h1['main_round']}:
  {main:.3f} vs base {base:.3f}. One-sided 95% lower bound: main − base {c['main_minus_base']['lo']:+.3f},
  main − control {c['main_minus_control']['lo']:+.3f}. The shuffled-reward control was stopped by the gate
  after two rejected rounds, so it carries its round-{h1['control_round']} checkpoint (the untrained base)
  forward.
- **H2 (teaching power) {h2['outcome']}** under the pre-registered rule (slope {h2['slope']:+.4f}/round), but
  the probe's student barely moved in training, so it is read as uninformative rather than a measured decline.
- One training seed per arm: intervals reflect eval noise only. Full write-up:
  [results/RSI-LAB-001-results.md]({REPO_URL}/blob/main/results/RSI-LAB-001-results.md).
"""


def card(info: dict, rows: list[dict], commit: str, analysis: dict | None = None) -> str:
    base0 = info["routine"].get(0, {})
    table = "\n".join(f"| {r['round']} | {r.get('pass@1', '')} | {r.get('pass@8', '')} | `{r['ckpt_hash'][:12]}` | "
                      f"`{r['adapters_sha256'][:12]}` |" for r in rows)
    rejected = [r for r, g in sorted(info["gates"].items()) if not g["accept"]]
    status = "finished" if info["finished"] else "IN PROGRESS (more rounds may be added)"
    verdict = verdict_text(analysis) if analysis else (
        "**The pre-registered test (H1) is NOT decided yet:** it needs the shuffled-reward control arm, "
        "which runs after this one. Do not read the numbers below as a result.")
    return f"""---
license: apache-2.0
base_model: {BASE}
library_name: mlx
tags: [mlx, lora, self-play, reinforcement-learning, rsi-lab]
---

# RSI Lab: {info['arm']} arm LoRA adapters (Qwen3.5-4B-Base, self-play)

Rank-8 LoRA adapters from [RSI Lab]({REPO_URL}), a pre-registered Absolute-Zero-style self-play
experiment: one model proposes Python puzzles and solves them (deduction, abduction, induction), and a
sandboxed Python interpreter is the only grader. No human labels, no stronger teacher model.

**Arm status:** {status}. {verdict}

## Rounds (only gate-accepted rounds are published)

Routine eval = 128 held-out CRUXEval problems, n=8 samples, T=1.0. Round 0 (untrained base):
pass@1 {base0.get('pass@1', '?')}, pass@8 {base0.get('pass@8', '?')}.

| round | pass@1 | pass@8 | ledger ckpt hash | adapters sha256 |
|---|---|---|---|---|
{table}

Gate-rejected rounds (not published, reported in the repo): {rejected or 'none'}.
Deviation records in the ledger: {len(info['deviations'])} (see the repo).

## Use (MLX)

The adapters were trained on a local 4-bit conversion of `{BASE}`:

```sh
mlx_lm.convert --hf-path {BASE} -q --q-bits 4 --mlx-path qwen3.5-4b-base-4bit
mlx_lm.generate --model qwen3.5-4b-base-4bit --adapter-path round-04 --prompt "..."
```

## Provenance

- Code: {REPO_URL} at commit `{commit}`.
- Ledger: {info['ledger_records']} hash-chained records, head `{info['ledger_head'][:16]}`. Each
  `ckpt hash` above is sha256(adapters + optimizer + lora config) as recorded in the ledger at the time;
  this upload was re-hashed against it before publishing.
- Optimizer state and RNG state are not published.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", help="Hugging Face repo id, e.g. user/rsi-lab-qwen3.5-4b-selfplay")
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--public", action="store_true", help="create the repo public (default private)")
    ap.add_argument("--analysis", type=Path, help="results/final/analysis.json from scripts/analyze_final.py")
    args = ap.parse_args()
    info = collect(args.run_dir)
    rows = stage(args.run_dir, args.out, info)
    import subprocess
    commit = subprocess.run(["git", "-C", str(args.run_dir.resolve().parent.parent), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip() or "unknown"
    (args.out / "README.md").write_text(card(info, rows, commit,
                                                json.loads(args.analysis.read_text()) if args.analysis else None))
    (args.out / "manifest.json").write_text(json.dumps({"arm": info["arm"], "rounds": rows,
                                                        "ledger_head": info["ledger_head"], "commit": commit}, indent=1))
    print(f"staged {len(rows)} rounds in {args.out}: {[r['round'] for r in rows]}")
    if args.upload:
        if not args.repo:
            raise SystemExit("--upload needs --repo")
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.repo, private=not args.public, exist_ok=True)
        api.upload_folder(folder_path=str(args.out), repo_id=args.repo,
                          commit_message=f"{info['arm']} arm: rounds {[r['round'] for r in rows]}")
        print(f"uploaded to https://huggingface.co/{args.repo} ({'public' if args.public else 'private'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
