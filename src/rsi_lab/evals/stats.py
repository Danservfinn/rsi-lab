"""Pre-registered statistics: paired bootstrap over problems, Holm correction,
the per-round gate, the H1 intersection-union test and the H2 slope test.

With one training seed per arm, every interval here reflects EVAL noise only
(sampling of problems and completions), not training-seed variance. The
pre-registration says so.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rsi_lab.evals.passk import pass_at_k_vector


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def paired_bootstrap(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 0):
    """Mean of (a - b) over paired units. Returns (lo, hi, p_le0): one-sided 95% bounds
    (5th / 95th percentiles) and the bootstrap share of resampled means <= 0."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.size == 0:
        return 0.0, 0.0, 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95)), float((means <= 0).mean())


@dataclass
class GateDecision:
    accept: bool
    reasons: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


def gate(prev: dict, cur: dict, base: dict, ks=(1, 8), alpha: float = 0.05, n_boot: int = 5000,
         seed: int = 0, guard: tuple[dict, dict, dict] | None = None, guard_ks=(1,)) -> GateDecision:
    """Reject the new checkpoint if pass@k declined vs the last accepted checkpoint
    or vs round 0 (one-sided, Holm-adjusted across all tests).

    `guard` = (guard_prev, guard_cur, guard_base): counts on a disjoint suite of an unrelated skill (v1,
    from SelfForge-35B's no-regression check). Its tests join the same Holm family, so a round that
    regresses the guard is rejected even if the routine suite improved."""
    tests, names = [], []
    families = [("prev", prev, cur, ks), ("round0", base, cur, ks)]
    if guard is not None:
        g_prev, g_cur, g_base = guard
        families += [("guard_prev", g_prev, g_cur, guard_ks), ("guard_round0", g_base, g_cur, guard_ks)]
    for ref_name, ref, cur, fam_ks in families:
        ids = sorted(set(ref) & set(cur))
        for k in fam_ks:
            c = pass_at_k_vector(cur, k, ids)
            r = pass_at_k_vector(ref, k, ids)
            lo, hi, p_le0 = paired_bootstrap(r, c, n_boot=n_boot, seed=seed)  # ref - cur > 0 means decline
            tests.append(p_le0)
            names.append((ref_name, k, float(np.mean(c) - np.mean(r))))
    adj = holm(tests)
    reasons = [f"pass@{k} declined vs {ref} (delta={delta:+.3f}, holm p={p:.3g})"
               for (ref, k, delta), p in zip(names, adj) if p < alpha]
    details = {f"{ref}_pass@{k}": {"delta": delta, "p_holm": p} for (ref, k, delta), p in zip(names, adj)}
    return GateDecision(accept=not reasons, reasons=reasons, details=details)


@dataclass
class H1Result:
    outcome: str  # supported | falsified | inconclusive
    contrasts: dict


def h1_test(main: dict, base: dict, control: dict, k: int = 16, sesoi: float = 0.02, n_boot: int = 10000,
            seed: int = 0) -> H1Result:
    """Intersection-union test: supported only if BOTH one-sided lower bounds > 0
    (main - base, main - control); falsified if either upper bound < SESOI."""
    contrasts = {}
    for name, ref in (("main_minus_base", base), ("main_minus_control", control)):
        ids = sorted(set(main) & set(ref))
        lo, hi, p = paired_bootstrap(pass_at_k_vector(main, k, ids), pass_at_k_vector(ref, k, ids),
                                     n_boot=n_boot, seed=seed)
        contrasts[name] = {"lo": lo, "hi": hi, "p_le0": p, "n_problems": len(ids)}
    if all(c["lo"] > 0 for c in contrasts.values()):
        outcome = "supported"
    elif any(c["hi"] < sesoi for c in contrasts.values()):
        outcome = "falsified"
    else:
        outcome = "inconclusive"
    return H1Result(outcome, contrasts)


@dataclass
class SlopeResult:
    slope: float
    p_value: float
    lo: float
    hi: float


def h2_slope_test(by_round: dict[int, list[float]], n_boot: int = 10000, seed: int = 0) -> SlopeResult:
    """One-sided test that teaching power increases with round. Units (problem x student seed)
    are paired across rounds and resampled together."""
    rounds = sorted(by_round)
    mat = np.asarray([by_round[r] for r in rounds], dtype=float)  # rounds x units
    x = np.asarray(rounds, dtype=float)
    xc = x - x.mean()

    def slope(means):
        return float((xc * (means - means.mean())).sum() / (xc ** 2).sum())

    point = slope(mat.mean(axis=1))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, mat.shape[1], size=(n_boot, mat.shape[1]))
    boots = np.array([slope(mat[:, ix].mean(axis=1)) for ix in idx])
    return SlopeResult(point, float((boots <= 0).mean()), float(np.percentile(boots, 5)), float(np.percentile(boots, 95)))
