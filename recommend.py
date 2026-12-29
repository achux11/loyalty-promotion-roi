"""Evaluate the product recommender on a held-out time window.

    python recommend.py                 # real dunnhumby data (kagglehub download / cache)
    python recommend.py --data-dir DIR  # folder with the Kaggle CSVs
    python recommend.py --synthetic     # small offline demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from loyalty_roi import data, recommend, validate


def main() -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--test-days", type=int, default=56)
    ap.add_argument("--min-households", type=int, default=50)
    a = ap.parse_args()

    d = data.synthetic() if a.synthetic else data.load(a.data_dir)
    t = validate.clean(d["transactions"])
    r = recommend.evaluate(t, k=a.k, test_days=a.test_days,
                           min_households=5 if a.synthetic else a.min_households)
    out = {k: v for k, v in r.items() if not k.startswith("_")}
    Path("outputs").mkdir(exist_ok=True)
    Path("outputs/recommender_results.json").write_text(json.dumps(out, indent=2))

    print("\n===== RECOMMENDER RESULTS (paste this block back) =====")
    print(f"Households evaluated: {out['households_evaluated']:,} | products ranked: {out['products_ranked']:,}")
    print(f"Train line items: {out['train_line_items']:,} | held-out line items (last {a.test_days} days): {out['test_line_items']:,}")
    print(f"Avg new products each household bought in held-out window: {out['avg_new_products_bought_in_test']:.2f}")
    for name in ("model", "popularity_baseline"):
        m = out[name]
        print(f"{name:20s} precision@{a.k} {m['precision_at_k']:.4f} | recall@{a.k} {m['recall_at_k']:.4f} | "
              f"hit rate@{a.k} {m['hit_rate_at_k']:.4f} | NDCG@{a.k} {m['ndcg_at_k']:.4f} | coverage {m['catalog_coverage']:.4f}")
    print(f"Precision lift vs. popularity: {out['precision_lift_vs_baseline']:.2f}x")
    p = out["paired_test"]
    print(f"Paired test, precision gap per household: {p['mean_gap']*100:+.2f} pts "
          f"(95% CI {p['ci95_low']*100:+.2f} to {p['ci95_high']*100:+.2f}), paired t-test p = {p['p_value']:.4g}")
    print(f"Households: model better {p['households_model_better']:,} | baseline better "
          f"{p['households_baseline_better']:,} | tied {p['households_tied']:,}")
    if "commodity_desc" in d["products"].columns:
        top = t[t.product_id.isin(r["_items"])].product_id.value_counts().index[0]
        print("\nSanity check, products most bought alongside the #1 product:")
        print(recommend.similar_products(r, d["products"], int(top)).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
