"""Benchmark the product recommenders, then write the served recommendations.

    python recommend.py                 # real dunnhumby data (kagglehub download / cache)
    python recommend.py --data-dir DIR  # folder with the Kaggle CSVs
    python recommend.py --synthetic     # small offline demo

Outputs: outputs/recommender_results.json, outputs/recommendations.csv (top-10 per household,
both tasks), which `uvicorn api:app` serves at /recommend/{household_key}.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from loyalty_roi import data, recommend, validate

NAMES = {"popularity": "Popularity (baseline)", "item_cf": "Item-to-item CF", "als": "Matrix factorization (ALS)",
         "frequency": "Purchase frequency (baseline)", "recency": "Recency-weighted frequency"}
TASKS = {"new": "NEW PRODUCTS the household never bought", "again": "BUY AGAIN (products already bought)"}


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--test-days", type=int, default=56)
    ap.add_argument("--val-days", type=int, default=56)
    a = ap.parse_args()
    t0 = time.time()

    d = data.synthetic() if a.synthetic else data.load(a.data_dir)
    t = validate.clean(d["transactions"])
    mh = 5 if a.synthetic else 50
    print("Comparing models on the validation window (this takes a few minutes)...")
    r = recommend.benchmark(t, k=a.k, test_days=a.test_days, val_days=a.val_days, min_households=mh, log=print)
    fold = r.pop("_test_fold")

    choices = {task: (res["winner"], res["chosen"][res["winner"]]) for task, res in r["tasks"].items()}
    recs = recommend.recommend_all(t, d["products"], choices, k=a.k, min_households=mh)
    Path("outputs").mkdir(exist_ok=True)
    recs.to_csv("outputs/recommendations.csv", index=False)
    Path("outputs/recommender_results.json").write_text(json.dumps(r, indent=2, default=str))

    k = a.k
    print("\n===== RECOMMENDER RESULTS (paste this block back) =====")
    print(f"Products ranked: {r['products_ranked']:,} | validation days {r['val_window']} | test days {r['test_window']}")
    for task, res in r["tasks"].items():
        print(f"\n--- {TASKS[task]} | households: {res['households_evaluated']:,} | "
              f"avg targets per household: {res['avg_targets_per_household']:.2f}")
        for m, v in res["test"].items():
            tag = ("  <- best on validation, served" if m == res["winner"] else "") + \
                  ("  (challenger)" if m == res["challenger"] and m != res["winner"] else "")
            print(f"{NAMES[m]:32s} P@{k} {v['precision_at_k']:.4f} | R@{k} {v['recall_at_k']:.4f} | "
                  f"hit {v['hit_rate_at_k']:.4f} | NDCG {v['ndcg_at_k']:.4f} | cover {v['catalog_coverage']:.4f}"
                  f"  {res['chosen'][m] or ''}{tag}")
        p = res["paired_test"]
        print(f"{NAMES[res['challenger']]} vs. baseline: {res['lift_vs_baseline']:.2f}x precision | gap {p['mean_gap']*100:+.2f} pts "
              f"(95% CI {p['ci95_low']*100:+.2f} to {p['ci95_high']*100:+.2f}), paired t-test p = {p['p_value']:.3g}")
        print(f"Households: challenger better {p['households_model_better']:,} | baseline better "
              f"{p['households_baseline_better']:,} | tied {p['households_tied']:,}")
    print(f"\nServed: outputs/recommendations.csv, {len(recs):,} rows for {recs.household_key.nunique():,} households")
    if "commodity_desc" in d["products"].columns:
        top = int(fold.items[0])
        print("Sanity check, products most bought alongside the #1 product:")
        print(recommend.similar_products(fold, d["products"], top).to_string(index=False))
    print(f"Runtime: {time.time() - t0:.0f}s")
    return r


if __name__ == "__main__":
    main()
