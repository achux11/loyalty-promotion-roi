import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from abtest import checks, data, simulate, stats as st


def test_two_proportion_matches_hand_calculation():
    r = st.two_proportion(100, 1000, 130, 1000)
    pooled = 230 / 2000
    z = 0.03 / np.sqrt(pooled * (1 - pooled) * 2 / 1000)
    assert abs(r["z"] - z) < 1e-9 and abs(r["diff"] - 0.03) < 1e-12
    assert r["ci_low"] < 0.03 < r["ci_high"] and 0.03 < r["p_value"] < 0.05


def test_sample_size_textbook_value_and_power_round_trip():
    n = st.sample_size(0.10, 0.02)            # textbook answer is about 3,841 per group
    assert 3800 <= n <= 3900
    assert abs(st.power_at(n, 0.10, 0.02) - 0.80) < 0.02


def test_srm_flags_a_broken_split_only():
    assert not checks.srm([50_100, 49_900])["mismatch"]
    assert checks.srm([51_500, 48_500])["mismatch"]


def test_data_quality_finds_planted_outlier():
    q = checks.data_quality(data.synthetic(n=20_000))
    assert q["rounds_max"] == 49_854 and q["extreme_outliers"] >= 1 and q["duplicate_users"] == 0


def test_bootstrap_interval_covers_known_effect():
    df = data.synthetic(n=200_000, lift7=-0.02, seed=3)
    c = df[df.version == data.CONTROL].retention_7.to_numpy()
    t = df[df.version == data.TREATMENT].retention_7.to_numpy()
    b = st.bootstrap_diff(c, t, n_boot=500)
    assert b["ci_low"] < -0.02 < b["ci_high"] and b["ci_high"] < 0


def test_aa_false_positives_near_alpha_and_peeking_inflates():
    s = simulate.aa_and_peeking(sims=3000)
    assert 0.035 < s["false_positive_fixed"] < 0.065
    assert s["false_positive_peeking"] > 2 * s["false_positive_fixed"]


def test_formula_power_is_confirmed_by_simulation():
    s = simulate.power_check(0.19, -0.01, sims=3000)
    assert 0.76 < s["simulated_power"] < 0.84


def test_cuped_reduction_matches_rho_squared():
    s = simulate.cuped(n_per_group=5000, rho=0.6, sims=300)
    assert abs(s["variance_reduction"] - 0.36) < 0.08 and s["power_cuped"] > s["power_raw"]
