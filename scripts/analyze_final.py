"""Final pre-registered analysis for RSI-LAB-001, computed only from the two hash-chained ledgers.

    uv run python scripts/analyze_final.py [--out results/final/analysis.json]

H1: intersection-union test on milestone pass@16 (cruxeval-I + cruxeval-O, 256 problems, n=64) at the
last accepted checkpoint by round 4; a stopped arm carries its last accepted checkpoint forward.
H2: one-sided slope of teaching power over the probe rounds (only interpreted if H1 is supported).
Secondary: CRUXEval-P, HumanEval+, reasoning-gym pass@8, main round 4 vs base, Holm-corrected.
Also writes the probe diagnostic that shows whether the student moved at all.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rsi_lab.evals.passk import mean_pass_at_k, pass_at_k_vector  # noqa: E402
from rsi_lab.evals.stats import h1_test, h2_slope_test, holm, paired_bootstrap  # noqa: E402
from rsi_lab.ledger.ledger import Ledger  # noqa: E402

PRIMARY = ("cruxeval-I", "cruxeval-O")
SECONDARY = ("cruxeval-P", "humaneval", "rgym")
H1_ROUND = 4


def suite(counts: dict, names) -> dict:
    return {p: tuple(v) for p, v in counts.items() if p.split("/")[0] in names}


def load(run_dir: Path) -> dict:
    led = Ledger(run_dir)
    ok, n, err = led.verify()
    if not ok:
        raise SystemExit(f"{run_dir}: ledger does not verify: {err}")
    recs = list(led.records())
    done = [r for r in recs if r["type"] == "round_done"]
    return {
        "records": n, "head": recs[-1]["hash"], "finished": any(r["type"] == "run_end" for r in recs),
        "arm": next(r for r in recs if r["type"] == "run_start")["arm"],
        "milestone": {r["round"]: r["counts"] for r in recs if r["type"] == "eval" and r["kind"] == "milestone"},
        "milestone_all": [(r["seq"], r["round"], r["counts"]) for r in recs
                          if r["type"] == "eval" and r["kind"] == "milestone"],
        "routine": {r["round"]: r["counts"] for r in recs if r["type"] == "eval" and r["kind"] == "routine"},
        "gates": {r["round"]: {"accept": r["accept"], "reasons": r["reasons"]} for r in recs if r["type"] == "gate"},
        "accepted": done[-1]["accepted"] if done else [0],
        "stopped": [r for r in recs if r["type"] == "arm_stopped"],
        "probe": {r["round"]: r["result"] for r in recs if r["type"] == "probe"},
        "deviations": sum(r["type"] == "deviation" for r in recs),
    }


def last_accepted_by(arm: dict, rnd: int) -> int:
    return max(r for r in arm["accepted"] if r <= rnd)


def pk(counts: dict, ks) -> dict:
    return {f"pass@{k}": round(mean_pass_at_k(counts, k), 4) for k in ks}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, default=ROOT / "runs/main")
    ap.add_argument("--control", type=Path, default=ROOT / "runs/control")
    ap.add_argument("--out", type=Path, default=ROOT / "results/final/analysis.json")
    args = ap.parse_args()
    M, C = load(args.main), load(args.control)
    if not (M["finished"] and C["finished"]):
        raise SystemExit("both arms must have a run_end record")

    m_round, c_round = last_accepted_by(M, H1_ROUND), last_accepted_by(C, H1_ROUND)
    if m_round not in M["milestone"]:
        raise SystemExit(f"main has no milestone eval for round {m_round}")
    # The control's carried-forward checkpoint was milestone-evaluated only if it is a scheduled round.
    if c_round not in C["milestone"]:
        raise SystemExit(f"control has no milestone eval for its carried-forward round {c_round}")
    base = suite(M["milestone"][0], PRIMARY)
    main4 = suite(M["milestone"][m_round], PRIMARY)
    ctrl = suite(C["milestone"][c_round], PRIMARY)
    h1 = h1_test(main4, base, ctrl, k=16)

    final_round = max(M["milestone"])
    descriptive = {}
    for name, counts in (("base", M["milestone"][0]), (f"control_r{c_round}", C["milestone"][c_round]),
                         (f"main_r{m_round}", M["milestone"][m_round]),
                         (f"main_final(active r{last_accepted_by(M, final_round)})", M["milestone"][final_round])):
        row = {"primary": pk(suite(counts, PRIMARY), (1, 4, 16, 64))}
        for s in PRIMARY:
            row[s] = pk(suite(counts, (s,)), (1, 16, 64))
        for s in SECONDARY:
            row[s] = pk(suite(counts, (s,)), (1, 8))
        descriptive[name] = row

    # Secondary: main (H1 round) vs base, pass@8, one-sided, Holm across the three suites.
    sec, pvals = {}, []
    for s in SECONDARY:
        a, b = suite(M["milestone"][m_round], (s,)), suite(M["milestone"][0], (s,))
        ids = sorted(set(a) & set(b))
        lo, hi, p = paired_bootstrap(pass_at_k_vector(a, 8, ids), pass_at_k_vector(b, 8, ids))
        sec[s] = {"delta": round(mean_pass_at_k({i: a[i] for i in ids}, 8) - mean_pass_at_k({i: b[i] for i in ids}, 8), 4),
                  "lo": round(lo, 4), "hi": round(hi, 4), "p_le0": p, "n_problems": len(ids)}
        pvals.append(p)
    for s, p in zip(SECONDARY, holm(pvals)):
        sec[s]["p_holm"] = p

    # A/A: every milestone eval of the untrained base (main round 0 twice, control round 0).
    aa = [(f"{arm}:seq{seq}", suite(c, PRIMARY)) for arm, L in (("main", M), ("control", C))
          for seq, r, c in L["milestone_all"] if r == 0]
    aa_out = {name: pk(c, (1, 16)) for name, c in aa}
    aa_identical = all(c == aa[0][1] for _, c in aa)

    # H2 (fixed sequence: interpreted only if H1 is supported).
    probe = M["probe"]
    by_round = {r: probe[r]["units"] for r in sorted(probe)}
    h2 = h2_slope_test(by_round)
    # Diagnostic: did the student move? Share of (seed, problem) units identical between probe rounds.
    keys = [("main", r) for r in sorted(M["probe"])] + [("control", r) for r in sorted(C["probe"])]
    arrs = {k: np.asarray((M if k[0] == "main" else C)["probe"][k[1]]["units"]) for k in keys}
    pairs = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            n_seeds = len(arrs[a]) // 256 if len(arrs[a]) % 256 == 0 else 1
            same_seed_rows = [bool((x == y).all()) for x, y in zip(arrs[a].reshape(n_seeds, -1),
                                                                   arrs[b].reshape(n_seeds, -1))]
            pairs.append({"a": f"{a[0]} r{a[1]}", "b": f"{b[0]} r{b[1]}",
                          "share_units_equal": round(float((arrs[a] == arrs[b]).mean()), 3),
                          "seeds_fully_identical": sum(same_seed_rows)})

    out = {
        "prereg": "RSI-LAB-001",
        "ledgers": {k: {"records": L["records"], "head": L["head"], "accepted": L["accepted"],
                        "gates": L["gates"], "stopped": L["stopped"], "deviations": L["deviations"]}
                    for k, L in (("main", M), ("control", C))},
        "routine": {k: {r: pk({p: tuple(v) for p, v in c.items()}, (1, 8)) for r, c in sorted(L["routine"].items())}
                    for k, L in (("main", M), ("control", C))},
        "h1": {"main_round": m_round, "control_round": c_round, "k": 16, "outcome": h1.outcome,
               "contrasts": {k: {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()}
                             for k, v in h1.contrasts.items()}},
        "descriptive_milestone": descriptive,
        "secondary_vs_base_pass@8": sec,
        "aa_check": {"evals": aa_out, "identical": aa_identical},
        "h2": {"tested": h1.outcome == "supported", "rounds": sorted(by_round),
               "mean_gain_by_round": {r: round(probe[r]["mean_gain"], 4) for r in sorted(probe)},
               "valid_tasks_by_round": {r: probe[r]["tasks"] for r in sorted(probe)},
               "slope": round(h2.slope, 5), "lo": round(h2.lo, 5), "hi": round(h2.hi, 5), "p_le0": h2.p_value,
               "outcome": "supported" if h2.lo > 0 else ("falsified" if h2.hi <= 0 else "not supported"),
               "control_mean_gain_by_round": {r: round(v["mean_gain"], 4) for r, v in sorted(C["probe"].items())},
               "student_movement_diagnostic": pairs},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"h1": out["h1"], "h2": {k: v for k, v in out["h2"].items() if k != "student_movement_diagnostic"},
                      "secondary": sec, "aa": out["aa_check"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
