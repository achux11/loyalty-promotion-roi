# Loyalty & Promotion ROI Analysis

[![Tableau](https://img.shields.io/badge/Tableau-Dashboard-E97627?logo=tableau&logoColor=white)](https://public.tableau.com/app/profile/achintya.vamshi.nudurupati1091/viz/LoyaltyCampaignROI/LoyaltyCampaignROI)
[![CI](https://github.com/achux11/loyalty-promotion-roi/actions/workflows/ci.yml/badge.svg)](https://github.com/achux11/loyalty-promotion-roi/actions/workflows/ci.yml)

**Did our promotions pay for themselves, and what do loyalty members spend?** This project answers both on
**dunnhumby's *The Complete Journey***: two years of point-of-sale transactions from ~2,500 loyalty-card
households at a food retailer, with the marketing campaigns and coupons they received.

It is built the way a marketing-finance team works: validate the data first, measure each promotion against a
control group with pre/post analysis, compute payback on coupon cost, and publish a monthly-style reporting
package in Excel plus a promotion post-mortem.

## What it measures
| Area | Output |
|---|---|
| **Promotion ROI** | For every campaign: pre/post difference-in-differences vs. untargeted members, incremental sales, coupon cost, incremental gross profit, **payback ratio and ROI**, p-value, redemption rate |
| **Loyalty members** | Active members, baskets and **sales per member (per-cap spend)** for each 4-week period; period-to-period **retention**; spend tiers (share of sales from the top 25% of members) |
| **Basket attach rate** | Share of snack baskets that also contain a soft drink, coupon baskets vs. non-coupon baskets (the grocery version of a combo promotion) |
| **Product recommendations** | Item-to-item collaborative filtering vs. a popularity baseline on 8 held-out weeks: precision@10, recall@10, hit rate, NDCG, coverage, paired significance test |
| **Data validation** | Duplicates, missing keys, zero/negative sales, unknown products, redemptions outside campaign windows, targeted members with no purchases |

## How ROI is calculated
1. **Pre window** = the same number of days just before the campaign starts.
2. **Lift** = (targeted members' change in daily spend) − (untargeted members' change), so seasonality that hits everyone cancels out.
3. **Incremental sales** = lift × campaign days × targeted members.
4. **Cost** = coupon discounts targeted members received on that campaign's coupon products.
5. **Payback** = incremental gross profit ÷ cost, with gross margin as an explicit assumption (`--margin`, default 30%).

## Results
Full dataset: **2,500 loyalty households, 275,542 baskets, 2,576,882 point-of-sale line items, $8.06M in sales.**

| Finding | Result |
|---|---|
| Campaigns with a statistically significant lift (p < 0.05) | **2 of 30** |
| Portfolio incremental sales vs. control | **−$30K** (not distinguishable from zero) |
| Spend per member, per 4-week period (median) | **$173.64** |
| Member retention, period to next period (median) | **89.7%** |
| Share of sales from the top 25% of members | **60.4%** |
| Soft-drink attach rate in snack baskets: coupon vs. no coupon | **58.1% vs. 47.8%** (41,975 baskets) |
| Rows flagged by data validation | **33,316** (18,850 zero/negative-sales lines excluded; 14,466 zero-quantity lines flagged) |

**What this means**
- **Most campaigns did not move spend.** Against untargeted members over the same period, only 2 of 30 campaigns showed a lift that was unlikely to be noise. Judged on redemptions alone, many would have looked successful.
- **Spend is concentrated.** A quarter of members drive 60% of sales, so retention of that tier matters more than broad discounts.
- **Coupon baskets attach more.** Snack baskets that used a coupon included a soft drink 10.3 points more often. This is a correlation, not proof the coupon caused it.
- **Per-campaign ROI percentages are unstable** when coupon cost is small (some campaigns cost under $100), so lift and its p-value are the first test; ROI only matters once the lift is real.

## Product recommender: "households like you also bought"

`python recommend.py` ranks products each household has **never bought before** and checks, on the **last 8 weeks it never saw**, whether the household went on to buy them (new-product discovery, the cross-sell case).

- **Model:** item-to-item collaborative filtering. Two products are similar when the same households buy both (cosine similarity on a household x product matrix, learned from all 2,500 households' training history). A household's score for a new product is the sum of its similarity to what it already buys.
- **Baseline:** the most popular products the household has not bought yet.
- **Same test for both:** 2,095 households active in both windows, 3,000 products bought by 50+ households, 2,344,880 training line items, 232,002 held-out line items.

| Metric (top 10 recommendations) | Recommender | Popularity baseline |
|---|---|---|
| Precision@10 | **5.03%** | 4.57% |
| Recall@10 | **3.18%** | 2.92% |
| Hit rate@10 (at least one correct pick) | **35.8%** | 33.1% |
| NDCG@10 | **0.059** | 0.055 |
| Catalog coverage | **3.6%** | 2.9% |

**Is the gap real?** Per-household precision gap **+0.45 points (95% bootstrap CI +0.28 to +0.62), paired t-test p = 3.4e-7**. The recommender was better for 180 households, the baseline for 98, and 1,817 tied.

**Sanity check:** the products most often bought by the same households as the #1 product are extra-large eggs, strawberries, large eggs, white milk and head lettuce.

**Limits:** a 10% relative lift over popularity is modest; popularity is a strong baseline in grocery, and most households tie at zero or one hit. Next steps would be popularity-adjusted similarity, repeat-purchase ("buy again") recommendations, and an online A/B test, since an offline holdout cannot show whether recommendations change what people buy.

## Tableau dashboard

> 📊 **[View the interactive Tableau dashboard →](https://public.tableau.com/app/profile/achintya.vamshi.nudurupati1091/viz/LoyaltyCampaignROI/LoyaltyCampaignROI)**

[![Loyalty Campaign ROI dashboard in Tableau](https://public.tableau.com/static/images/Lo/LoyaltyCampaignROI/LoyaltyCampaignROI/1.png)](https://public.tableau.com/app/profile/achintya.vamshi.nudurupati1091/viz/LoyaltyCampaignROI/LoyaltyCampaignROI)

Three views: sales lift of each campaign against its control group, share of sales by member spend tier, and period-to-period member retention (the last period is left out because the data ends before it can be measured).

## Outputs (`outputs/`)
- `loyalty_promotion_report.xlsx`: 8 tabs (Summary, Campaign ROI, ROI by Campaign Type, Member KPIs, Retention, Loyalty Tiers, Attach Rate, Data Validation)
- `post_mortem.md`: results, payback, best and worst campaign, lessons learned
- `dashboard.png`: one-page summary
- `tableau/`: flat CSVs for the Tableau dashboard (`campaign_results.csv`, `member_retention.csv`, `spend_tiers.csv`, `attach_rate.csv`, `summary_kpis.csv`)

## Run
**Google Colab (full data, ~5 minutes):**
```python
!git clone https://github.com/achux11/loyalty-promotion-roi.git
%cd loyalty-promotion-roi
!pip install -q kagglehub openpyxl
!python run.py
```
**Offline demo and tests (synthetic data with a planted campaign lift):**
```bash
pip install -r requirements.txt
python run.py --synthetic
pytest -q        # 7 tests
```

## Project structure
```
loyalty_roi/data.py       load the Kaggle tables, or build a synthetic copy for tests
loyalty_roi/validate.py   point-of-sale data checks and cleaning
loyalty_roi/metrics.py    per-cap spend, retention, spend tiers, attach rate
loyalty_roi/campaigns.py  pre/post difference-in-differences, payback, ROI, post-mortem
loyalty_roi/report.py     Excel reporting package and dashboard
run.py                    end-to-end run
tests/                    7 tests
```

## Limitations
- Campaign windows overlap, so a household can be in several campaigns at once; per-campaign lifts are estimates.
- Gross margin is assumed, not observed.
- Coupon cost counts only the discounts recorded on each campaign's coupon products, so ROI on low-cost campaigns can look extreme.
- Targeting was not random, so the control group is "similar members who were not targeted", not a true A/B test.

---
**Author:** Achintya Vamshi Nudurupati · [GitHub @achux11](https://github.com/achux11) · [LinkedIn](https://linkedin.com/in/achintya11)
Data: dunnhumby, *The Complete Journey* (via Kaggle).
