"""Product recommendations for loyalty members, evaluated the way a website team would.

Two tasks, both scored on weeks the models never saw:
  * new   - rank products the household has NEVER bought (discovery / cross-sell)
  * again - rank products the household HAS bought (the "buy it again" row)

Models
  new:   popularity baseline | item-to-item collaborative filtering (cosine, with an optional
         popularity penalty) | implicit-feedback matrix factorization (ALS, Hu, Koren & Volinsky 2008)
  again: purchase-frequency baseline | recency-weighted frequency (exponential decay)

Protocol (no tuning on the test set)
  1. Validation fold: train on everything before the last (val_days + test_days), score on the
     val_days window. Every hyperparameter setting is compared here on NDCG@k.
  2. Test fold: retrain the chosen settings on everything before the last test_days and report
     all models on that untouched window, with a paired significance test vs. the baseline.
  3. Serve: retrain the chosen models on all data and write top-k per household for the API.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

BASELINE = {"new": "popularity", "again": "frequency"}
GRID = {
    "new": {
        "popularity": [{}],
        "item_cf": [{"gamma": g} for g in (0.0, 0.25, 0.5)],
        "als": [{"factors": f, "alpha": a} for f in (32, 64) for a in (5.0, 20.0)],
    },
    "again": {
        "frequency": [{}],
        "recency": [{"half_life": h} for h in (14, 28, 56, 112)],
    },
}


# --------------------------------------------------------------------------- data
@dataclass
class Fold:
    items: np.ndarray             # product ids (columns), most-reached first
    reach: np.ndarray             # training households that bought each product
    households: np.ndarray        # household keys (rows)
    counts: sparse.csr_matrix     # baskets containing the product, per household
    pairs: pd.DataFrame           # one row per (household row, product col, basket day)
    end_day: int
    eval_rows: np.ndarray         # rows of households active in the target window
    truth: sparse.csr_matrix      # products bought in the target window (rows = eval_rows)
    cache: dict = field(default_factory=dict)


def make_fold(train: pd.DataFrame, target: pd.DataFrame | None, min_households: int = 50,
              max_items: int = 3000) -> Fold:
    reach = train.groupby("product_id").household_key.nunique()
    reach = reach[reach >= min_households].sort_values(ascending=False, kind="stable").head(max_items)
    items = reach.index.to_numpy()
    hh = np.sort(train.household_key.unique())
    ipos = pd.Series(np.arange(len(items)), index=items)
    hpos = pd.Series(np.arange(len(hh)), index=hh)

    tr = train[train.product_id.isin(ipos.index)]
    tr = tr.drop_duplicates(["household_key", "basket_id", "product_id"])
    r, c = hpos[tr.household_key].to_numpy(), ipos[tr.product_id].to_numpy()
    counts = sparse.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(hh), len(items)))
    pairs = pd.DataFrame({"r": r, "c": c, "day": tr.day.to_numpy()})

    if target is None or target.empty:
        eval_rows, truth = np.arange(len(hh)), sparse.csr_matrix((len(hh), len(items)), dtype=np.float32)
    else:
        tg = target[target.product_id.isin(ipos.index) & target.household_key.isin(hpos.index)]
        tg = tg[["household_key", "product_id"]].drop_duplicates()
        eval_rows = np.sort(hpos[tg.household_key.unique()].to_numpy())
        rowmap = pd.Series(np.arange(len(eval_rows)), index=eval_rows)
        truth = sparse.csr_matrix(
            (np.ones(len(tg), np.float32),
             (rowmap[hpos[tg.household_key].to_numpy()].to_numpy(), ipos[tg.product_id].to_numpy())),
            shape=(len(eval_rows), len(items)))
    return Fold(items, reach.to_numpy(np.float32), hh, counts, pairs, int(train.day.max()), eval_rows, truth)


def task_truth(f: Fold, task: str):
    """Rows and targets for a task: new = never bought in training, again = bought in training."""
    owned = (f.counts[f.eval_rows] > 0).astype(np.float32)
    T = f.truth - f.truth.multiply(owned) if task == "new" else f.truth.multiply(owned)
    T = sparse.csr_matrix(T)
    T.eliminate_zeros()
    keep = np.asarray(T.sum(axis=1)).ravel() > 0
    return f.eval_rows[keep], T[keep]


# --------------------------------------------------------------------------- models
def item_similarity(X: sparse.csr_matrix) -> np.ndarray:
    """Cosine similarity between product columns of a binary matrix, self-similarity removed."""
    co = (X.T @ X).toarray().astype(np.float32)
    n = np.sqrt(np.diag(co)).clip(min=1e-9)
    sim = co / n[:, None] / n[None, :]
    np.fill_diagonal(sim, 0.0)
    return sim


def _als_half_step(conf: sparse.csr_matrix, Y: np.ndarray, reg: float) -> np.ndarray:
    """Solve every row's factors with the other side fixed (exact least squares, Hu et al. 2008)."""
    f = Y.shape[1]
    YtY = Y.T @ Y + reg * np.eye(f)
    out = np.zeros((conf.shape[0], f))
    for u in range(conf.shape[0]):
        s, e = conf.indptr[u], conf.indptr[u + 1]
        if s == e:
            continue
        Yu, cu = Y[conf.indices[s:e]], conf.data[s:e]
        out[u] = np.linalg.solve(YtY + (Yu.T * (cu - 1.0)) @ Yu, Yu.T @ cu)
    return out


def als_scores(counts: sparse.csr_matrix, factors: int = 32, alpha: float = 10.0, reg: float = 1.0,
               iters: int = 10, seed: int = 0) -> np.ndarray:
    conf = counts.copy().astype(np.float64)
    conf.data = 1.0 + alpha * np.log1p(conf.data)          # confidence grows with repeat purchases
    conf_t = conf.T.tocsr()
    rng = np.random.default_rng(seed)
    V = rng.normal(0, 0.01, (counts.shape[1], factors))
    U = np.zeros((counts.shape[0], factors))
    for _ in range(iters):
        U = _als_half_step(conf, V, reg)
        V = _als_half_step(conf_t, U, reg)
    return (U @ V.T).astype(np.float32)


def score(f: Fold, model: str, params: dict) -> np.ndarray:
    """Scores for every household x product (higher = recommend first)."""
    n = len(f.households)
    if model == "popularity":
        return np.tile(f.reach, (n, 1))
    if model == "item_cf":
        if "sim" not in f.cache:
            X = (f.counts > 0).astype(np.float32)
            f.cache["sim"] = item_similarity(X)
            f.cache["cf"] = np.asarray(X @ f.cache["sim"])
        return f.cache["cf"] / f.reach[None, :] ** params.get("gamma", 0.0)
    if model == "als":
        key = ("als", params["factors"], params["alpha"])
        if key not in f.cache:
            f.cache[key] = als_scores(f.counts, params["factors"], params["alpha"])
        return f.cache[key]
    if model == "frequency":
        return f.counts.toarray()
    if model == "recency":
        w = np.power(0.5, (f.end_day - f.pairs.day.to_numpy()) / params["half_life"]).astype(np.float32)
        return sparse.csr_matrix((w, (f.pairs.r, f.pairs.c)), shape=f.counts.shape).toarray()
    raise ValueError(model)


# --------------------------------------------------------------------------- ranking + metrics
def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, scores.shape[1])
    idx = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    order = np.take_along_axis(scores, idx, axis=1).argsort(axis=1, kind="stable")[:, ::-1]
    return np.take_along_axis(idx, order, axis=1)


def _masked(f: Fold, rows: np.ndarray, task: str, s: np.ndarray) -> np.ndarray:
    s = s[rows].astype(np.float32, copy=True)
    owned = f.counts[rows].toarray() > 0
    s[owned if task == "new" else ~owned] = -np.inf
    return s


def _metrics(recs: np.ndarray, truth: sparse.csr_matrix, k: int) -> dict:
    hits = np.asarray(truth[np.arange(recs.shape[0])[:, None], recs].todense())
    n_hit = hits.sum(axis=1)
    n_true = np.asarray(truth.sum(axis=1)).ravel()
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    idcg = np.array([disc[:int(min(m, k))].sum() for m in n_true])
    return {"_hits": n_hit,
            "precision_at_k": float((n_hit / k).mean()),
            "recall_at_k": float((n_hit / n_true).mean()),
            "hit_rate_at_k": float((n_hit > 0).mean()),
            "ndcg_at_k": float(((hits * disc).sum(axis=1) / idcg).mean()),
            "catalog_coverage": float(len(np.unique(recs)) / truth.shape[1])}


def run(f: Fold, task: str, model: str, params: dict, k: int = 10) -> dict:
    rows, T = task_truth(f, task)
    return _metrics(_top_k(_masked(f, rows, task, score(f, model, params)), k), T, k)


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


# --------------------------------------------------------------------------- protocol
def benchmark(t: pd.DataFrame, k: int = 10, test_days: int = 56, val_days: int = 56,
              min_households: int = 50, max_items: int = 3000, grid: dict | None = None,
              log=lambda *_: None) -> dict:
    grid = grid or GRID
    end = int(t.day.max())
    test_start, val_start = end - test_days, end - test_days - val_days
    val = make_fold(t[t.day <= val_start], t[(t.day > val_start) & (t.day <= test_start)], min_households, max_items)
    test = make_fold(t[t.day <= test_start], t[t.day > test_start], min_households, max_items)

    out = {"k": k, "val_window": [val_start + 1, test_start], "test_window": [test_start + 1, end],
           "products_ranked": int(len(test.items)), "tasks": {}}
    for task, models in grid.items():
        rows, T = task_truth(test, task)
        res = {"households_evaluated": int(len(rows)),
               "avg_targets_per_household": float(np.asarray(T.sum(axis=1)).mean()),
               "validation": {}, "test": {}, "chosen": {}}
        for model, configs in models.items():
            best = None
            for p in configs:
                v = run(val, task, model, p, k)
                v.pop("_hits")
                res["validation"][f"{model} {p}"] = v
                log(f"  val {task:5s} {model:10s} {p}  NDCG@{k} {v['ndcg_at_k']:.4f}")
                if best is None or v["ndcg_at_k"] > best[1]:
                    best = (p, v["ndcg_at_k"])
            res["chosen"][model] = best[0]
            res["test"][model] = run(test, task, model, best[0], k)
        # the winner is picked on validation NDCG, not on the test window
        base = BASELINE[task]
        val_ndcg = lambda m: res["validation"][f"{m} {res['chosen'][m]}"]["ndcg_at_k"]
        challenger = max([m for m in models if m != base], key=val_ndcg)   # best non-baseline model
        res["challenger"] = challenger
        res["winner"] = max(models, key=val_ndcg)                           # served; may be the baseline
        res["paired_test"] = paired_test(res["test"][challenger]["_hits"] / k, res["test"][base]["_hits"] / k)
        for m in res["test"].values():
            m.pop("_hits")
        res["lift_vs_baseline"] = res["test"][challenger]["precision_at_k"] / max(res["test"][base]["precision_at_k"], 1e-12)
        out["tasks"][task] = res
    out["_test_fold"] = test
    return out


def recommend_all(t: pd.DataFrame, products: pd.DataFrame | None, choices: dict, k: int = 10,
                  min_households: int = 50, max_items: int = 3000) -> pd.DataFrame:
    """Retrain the chosen model for each task on all data and return top-k per household."""
    f = make_fold(t, None, min_households, max_items)
    rows = np.arange(len(f.households))
    frames = []
    for task, (model, params) in choices.items():
        s = _masked(f, rows, task, score(f, model, params))
        recs = _top_k(s, k)
        sc = np.take_along_axis(s, recs, axis=1)
        df = pd.DataFrame({"household_key": np.repeat(f.households, recs.shape[1]), "task": task, "model": model,
                           "rank": np.tile(np.arange(1, recs.shape[1] + 1), len(rows)),
                           "product_id": f.items[recs.ravel()], "score": sc.ravel()})
        frames.append(df[np.isfinite(df.score)])
    out = pd.concat(frames, ignore_index=True)
    if products is not None:
        cols = [c for c in ["product_id", "department", "commodity_desc", "sub_commodity_desc"] if c in products.columns]
        out = out.merge(products[cols].drop_duplicates("product_id"), on="product_id", how="left")
    return out


def similar_products(f: Fold, products: pd.DataFrame, product_id: int, n: int = 5) -> pd.DataFrame:
    """The n products most often bought by the same households as `product_id` (sanity check)."""
    if "sim" not in f.cache:
        score(f, "item_cf", {"gamma": 0.0})
    sim = f.cache["sim"]
    i = int(np.where(f.items == product_id)[0][0])
    top = np.argsort(-sim[i])[:n]
    cols = [c for c in ["product_id", "commodity_desc", "sub_commodity_desc"] if c in products.columns]
    out = products[products.product_id.isin(f.items[top])][cols].copy()
    out["similarity"] = out.product_id.map(dict(zip(f.items[top], sim[i, top])))
    return out.sort_values("similarity", ascending=False)
