"""Tests, intervals and power for conversion-style (yes/no) metrics and a skewed count metric."""
from __future__ import annotations

import numpy as np
from scipy import stats

Z = stats.norm.ppf


def two_proportion(x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05) -> dict:
    """Treatment minus control. Pooled z-test for the p-value, unpooled Wald interval for the gap."""
    p_c, p_t = x_c / n_c, x_t / n_t
    pooled = (x_c + x_t) / (n_c + n_t)
    se_pooled = np.sqrt(pooled * (1 - pooled) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se_pooled
    se = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    half = Z(1 - alpha / 2) * se
    diff = p_t - p_c
    return {"control_rate": p_c, "treatment_rate": p_t, "diff": diff, "relative_lift": diff / p_c,
            "ci_low": diff - half, "ci_high": diff + half, "z": float(z),
            "p_value": float(2 * stats.norm.sf(abs(z)))}


def bootstrap_diff(c: np.ndarray, t: np.ndarray, stat=np.mean, n_boot: int = 2000, seed: int = 0) -> dict:
    """Percentile bootstrap interval for stat(treatment) - stat(control)."""
    rng = np.random.default_rng(seed)
    c, t = np.asarray(c), np.asarray(t)
    draws = np.array([stat(t[rng.integers(0, len(t), len(t))]) - stat(c[rng.integers(0, len(c), len(c))])
                      for _ in range(n_boot)])
    return {"diff": float(stat(t) - stat(c)), "ci_low": float(np.percentile(draws, 2.5)),
            "ci_high": float(np.percentile(draws, 97.5)), "share_below_zero": float((draws < 0).mean()),
            "_draws": draws}


def skewed_metric(c: np.ndarray, t: np.ndarray) -> dict:
    """Rounds played: heavy-tailed, so compare medians and use a rank test, not a t-test on means."""
    u = stats.mannwhitneyu(t, c, alternative="two-sided")
    return {"control_mean": float(np.mean(c)), "treatment_mean": float(np.mean(t)),
            "control_median": float(np.median(c)), "treatment_median": float(np.median(t)),
            "mann_whitney_p": float(u.pvalue)}


def sample_size(p: float, mde: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per group to detect an absolute change `mde` from base rate p (two-sided)."""
    p2 = p + mde
    pbar = (p + p2) / 2
    num = (Z(1 - alpha / 2) * np.sqrt(2 * pbar * (1 - pbar)) + Z(power) * np.sqrt(p * (1 - p) + p2 * (1 - p2))) ** 2
    return int(np.ceil(num / mde ** 2))


def power_at(n: int, p: float, mde: float, alpha: float = 0.05) -> float:
    """Approximate power with n users per group."""
    se = np.sqrt(p * (1 - p) / n + (p + mde) * (1 - p - mde) / n)
    return float(stats.norm.sf(Z(1 - alpha / 2) - abs(mde) / se))


def mde_at(n: int, p: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest absolute change detectable with n users per group (normal approximation)."""
    return float((Z(1 - alpha / 2) + Z(power)) * np.sqrt(2 * p * (1 - p) / n))
