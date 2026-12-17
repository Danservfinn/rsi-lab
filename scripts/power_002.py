"""RSI-LAB-002 Phase 0e: power for H1 and H1b, simulated from RSI-LAB-001's milestone counts.

Truth for a main arm = 001's main round-4 per-problem solve rates (cruxeval-I + cruxeval-O, 256 problems).
Truth for control-format = the same rates shifted down on the logit scale until mean pass@16 drops by `gap`.
Each simulation re-samples counts at n per problem for base, control and two main seeds, then applies:
  H1  : lower bound of (main_s - base) > 0 and (main_s - control) > 0 for both seeds (IUT, 4 contrasts)
  H1b : lower bound of (main_s - control) > SESOI for both seeds
All intervals are one-sided 95% paired bootstraps over problems, as in 001. Both seeds share one truth, so
this is eval noise only: training-seed variance is NOT modelled and will lower real power.

    uv run python scripts/power_002.py --out results/phase0/power.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_final import PRIMARY, load, suite  # noqa: E402
from rsi_lab.evals.passk import pass_at_k  # noqa: E402
from rsi_lab.evals.stats import paired_bootstrap  # noqa: E402

K = 16


def rates(counts: dict) -> np.ndarray:
    return np.array([(c + 0.5) / (m + 1) for c, m in counts.values()])


def exp_pass_k(p: np.ndarray, k: int = K) -> float:
    return float(np.mean(1 - (1 - p) ** k))


def shift_down(p: np.ndarray, gap: float) -> np.ndarray:
    """Logit shift so that mean expected pass@16 falls by `gap`."""
    target = exp_pass_k(p) - gap
    lo, hi = 0.0, 15.0
    for _ in range(50):
        mid = (lo + hi) / 2
        q = 1 / (1 + np.exp(-(np.log(p / (1 - p)) - mid)))
        lo, hi = (mid, hi) if exp_pass_k(q) > target else (lo, mid)
    return 1 / (1 + np.exp(-(np.log(p / (1 - p)) - lo)))


def pk_vec(c: np.ndarray, n: int) -> list[float]:
    return [pass_at_k(n, int(x), K) for x in c]


def simulate(p_base, p_main, p_ctrl, n, sesoi, sims, n_boot, rng) -> dict:
    h1 = h1b = 0
    for s in range(sims):
        b = pk_vec(rng.binomial(n, p_base), n)
        c = pk_vec(rng.binomial(n, p_ctrl), n)
        ok1 = ok1b = True
        for seed in range(2):
            m = pk_vec(rng.binomial(n, p_main), n)
            lo_b, _, _ = paired_bootstrap(m, b, n_boot=n_boot, seed=4 * s + 2 * seed)
            lo_c, _, _ = paired_bootstrap(m, c, n_boot=n_boot, seed=4 * s + 2 * seed + 1)
            ok1 &= lo_b > 0 and lo_c > 0
            ok1b &= lo_c > sesoi
        h1 += ok1
        h1b += ok1b
    return {"H1": round(h1 / sims, 3), "H1b": round(h1b / sims, 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaps", type=float, nargs="+", default=[0.05, 0.08, 0.10, 0.12, 0.15])
    ap.add_argument("--ns", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--sesoi", type=float, default=0.05)
    ap.add_argument("--sims", type=int, default=300)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    M = load(ROOT / "runs" / "main")
    p_base = rates(suite(M["milestone"][0], PRIMARY))
    main_counts = suite(M["milestone"][4], PRIMARY)
    assert list(main_counts) == list(suite(M["milestone"][0], PRIMARY)), "problem order must match"
    p_main = rates(main_counts)
    rng = np.random.default_rng(2002)
    out = {"sesoi": args.sesoi, "k": K, "problems": len(p_main),
           "truth_pass@16": {"base": round(exp_pass_k(p_base), 4), "main_r4": round(exp_pass_k(p_main), 4)},
           "note": "eval noise only; training-seed variance not modelled", "grid": []}
    for n in args.ns:
        for gap in args.gaps:
            row = {"n": n, "gap": gap, **simulate(p_base, p_main, shift_down(p_main, gap), n, args.sesoi,
                                                   args.sims, args.n_boot, rng)}
            out["grid"].append(row)
            print(json.dumps(row), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
