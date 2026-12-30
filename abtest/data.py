"""Load the Cookie Cats A/B test (Kaggle) or build a synthetic stand-in for offline tests.

Columns: userid, version (gate_30 = control, gate_40 = treatment), sum_gamerounds (rounds played
in the first 14 days), retention_1 / retention_7 (came back 1 / 7 days after install).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

KAGGLE_ID = "yufengsui/mobile-games-ab-testing"
CONTROL, TREATMENT = "gate_30", "gate_40"


def load(path: str | None = None) -> pd.DataFrame:
    if path is None or not os.path.exists(path):
        import kagglehub
        root = kagglehub.dataset_download(KAGGLE_ID)
        path = glob.glob(os.path.join(root, "**", "cookie_cats.csv"), recursive=True)[0]
    df = pd.read_csv(path)
    for c in ("retention_1", "retention_7"):
        df[c] = df[c].astype(str).str.lower().map({"true": 1, "false": 0}).astype(int)
    return df


def synthetic(n: int = 90_000, seed: int = 0, lift7: float = -0.008) -> pd.DataFrame:
    """Same shape as the real data, with a known effect, for tests only."""
    rng = np.random.default_rng(seed)
    version = np.where(rng.random(n) < 0.5, CONTROL, TREATMENT)
    t = version == TREATMENT
    r1 = rng.random(n) < np.where(t, 0.442, 0.448)
    r7 = rng.random(n) < np.where(t, 0.190 + lift7, 0.190)
    rounds = np.where(rng.random(n) < 0.04, 0, rng.lognormal(3.0, 1.3, n).round()).astype(int)
    rounds[0] = 49_854                                   # one extreme outlier, like the real data
    return pd.DataFrame({"userid": np.arange(n) + 116, "version": version, "sum_gamerounds": rounds,
                         "retention_1": r1.astype(int), "retention_7": r7.astype(int)})
