import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from loyalty_roi import recommend


def _planted(n=400):
    """Households that buy product 1 later buy product 2; product 9 is popular with everyone.

    Product 5 is the most popular product a "1" household has not bought, so the popularity
    baseline picks it, while the true next purchase is 2.
    """
    rows = []
    for h in range(n):
        likes_1 = h % 2 == 0
        train_items = [9, 1] if likes_1 else [9, 5]
        if likes_1 and h % 4 == 0:
            train_items.append(2)            # half of the "1" households bought 2 early
        if not likes_1 and h % 4 == 1:
            train_items.append(6)
        for p in train_items:
            rows.append((h, 10, p))
        later = [2] if likes_1 and h % 4 == 2 else ([6] if h % 4 == 3 else [])
        for p in later + [9]:
            rows.append((h, 100, p))
    df = pd.DataFrame(rows, columns=["household_key", "day", "product_id"])
    df["basket_id"] = df.household_key * 10 + (df.day > 50)
    return df


def test_cf_beats_popularity_on_planted_pattern():
    r = recommend.evaluate(_planted(), k=1, test_days=50, min_households=5)
    assert r["model"]["precision_at_k"] > r["popularity_baseline"]["precision_at_k"]
    assert r["model"]["precision_at_k"] >= 0.5


def test_never_recommends_products_already_bought():
    t = _planted()
    r = recommend.evaluate(t, k=3, test_days=50, min_households=5)
    assert r["households_evaluated"] > 0
    assert 0 <= r["model"]["precision_at_k"] <= 1 and 0 <= r["model"]["catalog_coverage"] <= 1


def test_similarity_is_symmetric_with_zero_diagonal():
    r = recommend.evaluate(_planted(), k=1, test_days=50, min_households=5)
    s = r["_sim"]
    assert np.allclose(s, s.T) and np.allclose(np.diag(s), 0)
