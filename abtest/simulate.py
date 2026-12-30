"""Simulated experiments: what the statistics promise, checked by brute force.

1. A/A tests: with no real difference, a fixed-horizon test should be wrong about 5% of the time.
2. Peeking: checking the p-value after every batch and stopping at the first p < 0.05 inflates that.
3. Power: does the sample-size formula deliver ~80% power at the planned effect?
4. CUPED: using a pre-experiment covariate shrinks the variance of the estimated effect.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from . import stats as st


def _z_p(xc, xt, n):
    """Vectorized pooled two-proportion test, equal group sizes n (arrays broadcast)."""
    pc, pt = xc / n, xt / n
    pooled = (xc + xt) / (2 * n)
    se = np.sqrt(pooled * (1 - pooled) * 2 / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, (pt - pc) / se, 0.0)
    return 2 * stats.norm.sf(np.abs(z))


def aa_and_peeking(p: float = 0.19, n_per_group: int = 20_000, looks: int = 20, sims: int = 4000,
                   alpha: float = 0.05, seed: int = 0) -> dict:
    """False-positive rate of A/A tests at a fixed end vs. stopping at the first significant look."""
    rng = np.random.default_rng(seed)
    step = n_per_group // looks
    # conversions per batch, then running totals at each look
    xc = rng.binomial(step, p, (sims, looks)).cumsum(axis=1)
    xt = rng.binomial(step, p, (sims, looks)).cumsum(axis=1)
    n = step * np.arange(1, looks + 1)
    pv = _z_p(xc, xt, n[None, :])
    fixed = float((pv[:, -1] < alpha).mean())
    peek = float((pv < alpha).any(axis=1).mean())
    # k evenly spaced checks that always include the final one (k = 1 is the fixed-horizon test)
    idx = lambda k: np.linspace(looks / k - 1, looks - 1, k).round().astype(int)
    by_looks = {k: float((pv[:, idx(k)] < alpha).any(axis=1).mean()) for k in (1, 2, 5, 10, looks)}
    return {"sims": sims, "n_per_group": n_per_group, "looks": looks, "base_rate": p,
            "false_positive_fixed": fixed, "false_positive_peeking": peek, "false_positive_by_looks": by_looks}


def power_check(p: float, mde: float, alpha: float = 0.05, power: float = 0.8, sims: int = 4000,
                seed: int = 1) -> dict:
    """Simulate experiments sized by the formula and count how often they detect the effect."""
    rng = np.random.default_rng(seed)
    n = st.sample_size(p, mde, alpha, power)
    xc = rng.binomial(n, p, sims)
    xt = rng.binomial(n, p + mde, sims)
    hit = float((_z_p(xc, xt, n) < alpha).mean())
    return {"base_rate": p, "mde": mde, "n_per_group": n, "planned_power": power, "simulated_power": hit}


def cuped(n_per_group: int = 20_000, rho: float = 0.6, effect: float = 0.02, sims: int = 1000,
          seed: int = 2) -> dict:
    """Continuous metric with a pre-period covariate correlated rho with the outcome.

    CUPED: y_adj = y - theta * (x - mean(x)), theta = cov(x, y) / var(x), pooled across groups.
    Returns the variance of the effect estimate with and without the adjustment.
    """
    rng = np.random.default_rng(seed)
    raw, adj, cover_raw, cover_adj = [], [], 0, 0
    for _ in range(sims):
        x = rng.normal(0, 1, 2 * n_per_group)
        y = rho * x + np.sqrt(1 - rho ** 2) * rng.normal(0, 1, 2 * n_per_group)
        t = np.zeros(2 * n_per_group, bool)
        t[n_per_group:] = True
        y = y + effect * t
        theta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
        ya = y - theta * (x - x.mean())
        for arr, out in ((y, raw), (ya, adj)):
            out.append(arr[t].mean() - arr[~t].mean())
    raw, adj = np.array(raw), np.array(adj)
    return {"rho": rho, "true_effect": effect, "n_per_group": n_per_group, "sims": sims,
            "sd_raw": float(raw.std()), "sd_cuped": float(adj.std()),
            "variance_reduction": float(1 - adj.var() / raw.var()), "theory_reduction": rho ** 2,
            "power_raw": float((np.abs(raw / raw.std()) > 1.96).mean()),
            "power_cuped": float((np.abs(adj / adj.std()) > 1.96).mean())}
