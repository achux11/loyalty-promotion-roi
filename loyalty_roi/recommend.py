"""Product recommendations for loyalty members: "households like you also bought".

Task: for each household, rank products it has NEVER bought before and check, on a later time
window it never saw, whether it went on to buy them (new-product discovery, the cross-sell case).

Model: item-to-item collaborative filtering. Two products are similar when the same households
buy both (cosine similarity on a household x product matrix). A household's score for a new
product is the sum of its similarity to everything that household already buys.

Baseline: the most popular products the household has not bought yet (same for everyone).
Both are scored on the same households, the same candidates and the same held-out weeks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def _matrix(train: pd.DataFrame, items: np.ndarray, households: np.ndarray) -> sparse.csr_matrix:
    pos = pd.Series(np.arange(len(items)), index=items)
    hpos = pd.Series(np.arange(len(households)), index=households)
    pairs = train[["household_key", "product_id"]].drop_duplicates()
    pairs = pairs[pairs.product_id.isin(pos.index) & pairs.household_key.isin(hpos.index)]
    return sparse.csr_matrix((np.ones(len(pairs), dtype=np.float32),
                              (hpos[pairs.household_key].to_numpy(), pos[pairs.product_id].to_numpy())),
                             shape=(len(households), len(items)))


def item_similarity(X: sparse.csr_matrix) -> np.ndarray:
    """Cosine similarity between product columns, with self-similarity removed."""
    co = (X.T @ X).toarray().astype(np.float32)
    n = np.sqrt(np.diag(co)).clip(min=1e-9)
    sim = co / n[:, None] / n[None, :]
    np.fill_diagonal(sim, 0.0)
    return sim


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    order = np.take_along_axis(scores, idx, axis=1).argsort(axis=1)[:, ::-1]
    return np.take_along_axis(idx, order, axis=1)


def _metrics(recs: np.ndarray, truth: sparse.csr_matrix, k: int) -> dict:
    hits = np.asarray(truth[np.arange(recs.shape[0])[:, None], recs].todense())
    n_hit = hits.sum(axis=1)
    n_true = np.asarray(truth.sum(axis=1)).ravel()
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * disc).sum(axis=1)
    idcg = np.array([disc[:int(min(m, k))].sum() for m in n_true])
    return {"_hits": n_hit,
            "precision_at_k": float((n_hit / k).mean()),
            "recall_at_k": float((n_hit / n_true).mean()),
            "hit_rate_at_k": float((n_hit > 0).mean()),
            "ndcg_at_k": float((dcg / idcg).mean()),
            "catalog_coverage": float(len(np.unique(recs)) / truth.shape[1])}


def paired_test(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Per-household precision, model (a) vs. baseline (b): paired t-test and bootstrap 95% CI of the gap."""
    from scipy import stats
    d = a - b
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    p = float(stats.ttest_rel(a, b).pvalue) if d.std() > 0 else float("nan")
    return {"mean_gap": float(d.mean()), "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)), "p_value": p,
            "households_model_better": int((d > 0).sum()), "households_baseline_better": int((d < 0).sum()),
            "households_tied": int((d == 0).sum())}


def evaluate(t: pd.DataFrame, k: int = 10, test_days: int = 56, min_households: int = 50,
             max_items: int = 3000) -> dict:
    """Time-based holdout: train on everything before the last `test_days`, test on those days."""
    split = int(t["day"].max()) - test_days
    train, test = t[t.day <= split], t[t.day > split]

    reach = train.groupby("product_id").household_key.nunique()
    reach = reach[reach >= min_households].sort_values(ascending=False).head(max_items)
    items = reach.index.to_numpy()
    all_train = train.household_key.unique()
    sim = item_similarity(_matrix(train, items, all_train))     # learned from every training household

    households = np.intersect1d(all_train, test.household_key.unique())
    X = _matrix(train, items, households)
    Y = _matrix(test, items, households)
    truth = (Y - Y.multiply(X)).tocsr()                     # bought in test, never bought in train
    truth.eliminate_zeros()
    keep = np.asarray(truth.sum(axis=1)).ravel() > 0
    X, truth, households = X[keep], truth[keep], households[keep]
    owned = X.toarray() > 0

    cf = np.asarray(X @ sim)
    cf[owned] = -np.inf
    pop = np.tile(reach.to_numpy(dtype=np.float32), (X.shape[0], 1))
    pop[owned] = -np.inf

    model = _metrics(_top_k(cf, k), truth, k)
    base = _metrics(_top_k(pop, k), truth, k)
    paired = paired_test(model.pop("_hits") / k, base.pop("_hits") / k)
    return {
        "k": k, "split_day": split, "test_days": test_days,
        "households_evaluated": int(X.shape[0]), "products_ranked": int(len(items)),
        "train_line_items": int(len(train)), "test_line_items": int(len(test)),
        "avg_new_products_bought_in_test": float(np.asarray(truth.sum(axis=1)).mean()),
        "model": model, "popularity_baseline": base,
        "precision_lift_vs_baseline": float(model["precision_at_k"] / base["precision_at_k"])
        if base["precision_at_k"] else float("nan"),
        "paired_test": paired,
        "_sim": sim, "_items": items,
    }


def similar_products(result: dict, products: pd.DataFrame, product_id: int, n: int = 5) -> pd.DataFrame:
    """The n products most often bought by the same households as `product_id` (for a sanity check)."""
    items, sim = result["_items"], result["_sim"]
    i = int(np.where(items == product_id)[0][0])
    top = np.argsort(-sim[i])[:n]
    cols = [c for c in ["product_id", "commodity_desc", "sub_commodity_desc"] if c in products.columns]
    out = products[products.product_id.isin(items[top])][cols].copy()
    out["similarity"] = out.product_id.map(dict(zip(items[top], sim[i, top])))
    return out.sort_values("similarity", ascending=False)
