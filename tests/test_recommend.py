import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from loyalty_roi import recommend as R


def _planted(n=400):
    """'1' households later buy product 2; 5 is the most popular product they have not bought."""
    rows = []
    for h in range(n):
        likes_1 = h % 2 == 0
        items = [9, 1] if likes_1 else [9, 5]
        if likes_1 and h % 4 == 0:
            items.append(2)
        if not likes_1 and h % 4 == 1:
            items.append(6)
        rows += [(h, 10, p) for p in items]
        later = [2] if likes_1 and h % 4 == 2 else ([6] if h % 4 == 3 else [])
        rows += [(h, 100, p) for p in later + [9]]
    df = pd.DataFrame(rows, columns=["household_key", "day", "product_id"])
    df["basket_id"] = df.household_key * 10 + (df.day > 50)
    return df


def _fold(t, split=50):
    return R.make_fold(t[t.day <= split], t[t.day > split], min_households=5)


def test_item_cf_beats_popularity_on_planted_pattern():
    f = _fold(_planted())
    cf, pop = R.run(f, "new", "item_cf", {"gamma": 0.0}, k=1), R.run(f, "new", "popularity", {}, k=1)
    assert cf["precision_at_k"] >= 0.5 > pop["precision_at_k"]


def test_als_learns_planted_pattern():
    f = _fold(_planted())
    als = R.run(f, "new", "als", {"factors": 4, "alpha": 20.0}, k=1)
    pop = R.run(f, "new", "popularity", {}, k=1)
    assert als["precision_at_k"] > pop["precision_at_k"]


def test_recency_beats_frequency_when_tastes_change():
    rows = []
    for h in range(60):
        rows += [(h, d, 1) for d in (1, 3, 5, 7, 9)]          # bought often, long ago
        rows += [(h, 90, 2)]                                   # bought once, recently
        rows += [(h, 120, 2)]                                  # buys the recent one again
    t = pd.DataFrame(rows, columns=["household_key", "day", "product_id"])
    t["basket_id"] = t.household_key * 1000 + t.day
    f = R.make_fold(t[t.day <= 100], t[t.day > 100], min_households=5)
    rec = R.run(f, "again", "recency", {"half_life": 14}, k=1)
    freq = R.run(f, "again", "frequency", {}, k=1)
    assert rec["precision_at_k"] == 1.0 and freq["precision_at_k"] == 0.0


def test_tasks_split_targets_by_ownership():
    f = _fold(_planted())
    rows_new, T_new = R.task_truth(f, "new")
    owned = f.counts[rows_new].toarray() > 0
    assert not (T_new.toarray().astype(bool) & owned).any()
    rows_again, T_again = R.task_truth(f, "again")
    assert (T_again.toarray().astype(bool) <= (f.counts[rows_again].toarray() > 0)).all()


def test_benchmark_picks_winner_on_validation_and_serves():
    t = _planted()
    t2 = t.copy(); t2["day"] = t2.day + 100; t2["basket_id"] += 5     # second period for the validation fold
    t = pd.concat([t, t2], ignore_index=True)
    grid = {"new": {"popularity": [{}], "item_cf": [{"gamma": 0.0}]}, "again": {"frequency": [{}], "recency": [{"half_life": 28}]}}
    r = R.benchmark(t, k=1, test_days=50, val_days=100, min_households=5, grid=grid)
    assert r["tasks"]["new"]["winner"] == "item_cf"
    recs = R.recommend_all(t, None, {"new": ("item_cf", {"gamma": 0.0})}, k=2, min_households=5)
    assert recs.groupby("household_key").size().max() <= 2 and np.isfinite(recs.score).all()


def test_similarity_is_symmetric_with_zero_diagonal():
    f = _fold(_planted())
    R.score(f, "item_cf", {})
    s = f.cache["sim"]
    assert np.allclose(s, s.T) and np.allclose(np.diag(s), 0)


def test_api_serves_recommendations(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    p = tmp_path / "recs.csv"
    pd.DataFrame({"household_key": [1, 1, 1], "task": ["new", "new", "again"], "model": ["als", "als", "recency"],
                  "rank": [1, 2, 1], "product_id": [10, 11, 12], "score": [0.9, 0.5, 0.7]}).to_csv(p, index=False)
    monkeypatch.setenv("RECS_PATH", str(p))
    import api
    api._recs.cache_clear()
    c = TestClient(api.app)
    assert c.get("/health").json()["households"] == 1
    body = c.get("/recommend/1?task=new&k=1").json()
    assert body["items"][0]["product_id"] == 10 and body["model"] == "als"
    assert c.get("/recommend/999").status_code == 404
    assert c.get("/recommend/1?task=bad").status_code == 422
