"""Trust checks before reading any result."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def srm(counts: list[int], expected: list[float] | None = None) -> dict:
    """Sample ratio mismatch: chi-square test of observed group sizes vs. the intended split."""
    counts = np.asarray(counts, float)
    expected = np.asarray(expected or [1 / len(counts)] * len(counts))
    chi2, p = stats.chisquare(counts, counts.sum() * expected)
    return {"counts": counts.astype(int).tolist(), "share": (counts / counts.sum()).round(4).tolist(),
            "chi2": float(chi2), "p_value": float(p), "mismatch": bool(p < 0.001)}


def data_quality(df: pd.DataFrame) -> dict:
    rounds = df["sum_gamerounds"]
    p999 = float(rounds.quantile(0.999))
    return {"rows": int(len(df)), "duplicate_users": int(df["userid"].duplicated().sum()),
            "missing_values": int(df.isna().sum().sum()),
            "zero_round_players": int((rounds == 0).sum()),
            "rounds_p99_9": p999, "rounds_max": int(rounds.max()),
            "extreme_outliers": int((rounds > 10 * p999).sum()),
            "retained_7_but_not_1": int(((df.retention_7 == 1) & (df.retention_1 == 0)).sum())}
