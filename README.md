# Loyalty Analytics: Product Recommender, A/B Testing & Promotion ROI

[![Tableau](https://img.shields.io/badge/Tableau-Dashboard-E97627?logo=tableau&logoColor=white)](https://public.tableau.com/app/profile/achintya.vamshi.nudurupati1091/viz/LoyaltyCampaignROI/LoyaltyCampaignROI)
[![CI](https://github.com/achux11/loyalty-promotion-roi/actions/workflows/ci.yml/badge.svg)](https://github.com/achux11/loyalty-promotion-roi/actions/workflows/ci.yml)

**Which products should each household see next, did our promotions pay for themselves, and what do loyalty members spend?** This project answers all three on
**dunnhumby's *The Complete Journey***: two years of point-of-sale transactions from ~2,500 loyalty-card
households at a food retailer, with the marketing campaigns and coupons they received.

It is built the way a marketing-finance team works: validate the data first, measure each promotion against a
control group with pre/post analysis, compute payback on coupon cost, and publish a monthly-style reporting
package in Excel plus a promotion post-mortem.

## Product recommender: what should each household see next?

**In plain English:** for every loyalty household, the recommender picks 10 products to show. On 8 weeks of purchases it never saw, its picks for **new products** were right **16% more often** than showing everyone the best-sellers, across **3x more of the catalog**, and its **buy-again** list was right **46.4%** of the time vs. 43.7% for "most often bought". Both gains are statistically significant (p < 0.001).

```
python recommend.py          # benchmark all models, write outputs/recommendations.csv (about 30 seconds)
uvicorn api:app              # serve it:  GET /recommend/{household_key}?task=new|again
```

**Two tasks**, both scored on days 656-711, which no model saw:
- **New products:** rank products the household has never bought (discovery and cross-sell).
- **Buy again:** rank products it has bought before (the "buy it again" row).

**Models:**
- **New:** popularity baseline; item-to-item collaborative filtering (cosine similarity, with a popularity penalty γ); implicit-feedback matrix factorization (ALS, Hu, Koren & Volinsky 2008, written in NumPy).
- **Buy again:** purchase-frequency baseline; recency-weighted frequency (exponential decay with half-life h).

**No tuning on the test window:**
1. Every setting (γ, ALS factors and confidence α, half-life) is compared on a separate validation window (days 600-655) by NDCG@10.
2. The chosen settings are retrained on all earlier data and reported once on days 656-711.
3. The model that won validation is the one served. If a baseline had won, the baseline would be served.

### New products (2,095 households, 3,000 products, avg 17.3 new products bought per household)
| Model (setting chosen on validation) | Precision@10 | Recall@10 | Hit rate@10 | NDCG@10 | Catalog coverage |
|---|---|---|---|---|---|
| Popularity (baseline) | 4.57% | 2.92% | 33.1% | 0.055 | 2.9% |
| **Item-to-item CF (γ = 0.25), served** | **5.29%** | 3.04% | 37.3% | 0.058 | 9.4% |
| Matrix factorization (ALS, 32 factors, α = 5) | 5.10% | **3.66%** | **37.6%** | **0.059** | **42.8%** |

**Item CF vs. popularity:** +0.72 points of precision per household (95% bootstrap CI +0.41 to +1.01), paired t-test p = 4.0e-6. Item CF was better for 369 households, popularity for 268, and 1,458 tied.

### Buy again (2,050 households, avg 25.6 repeat products bought per household)
| Model | Precision@10 | Recall@10 | Hit rate@10 | NDCG@10 | Catalog coverage |
|---|---|---|---|---|---|
| Purchase frequency (baseline) | 43.7% | 26.1% | 92.2% | 0.530 | 76.8% |
| **Recency-weighted (half-life 112 days), served** | **46.4%** | **28.1%** | **92.9%** | **0.564** | **82.5%** |

**Recency vs. frequency:** +2.78 points per household (95% CI +2.30 to +3.25), p = 1.8e-27. Recency was better for 756 households, frequency for 432, and 862 tied.

**Sanity check:** the products most often bought by the same households as the #1 product are extra-large eggs, strawberries, large eggs, white milk and head lettuce.

### What this does and does not show
- **ALS scored slightly higher than item CF on test NDCG** and covers 42.8% of the catalog, but item CF won on validation, so item CF is served. The test window is reported, not used to pick.
- **Most households tie on new-product discovery** (1,458 of 2,095), because discovery is hard in grocery and most get 0 or 1 hit either way. The gain comes from the households where the models disagree.
- **These are offline results.** A holdout shows the model predicts purchases better. It cannot show that showing the recommendations changes what people buy. That needs an online A/B test with a holdout group.
- **Scale:** the item-to-item similarity is a dense 3,000 x 3,000 matrix. A full e-commerce catalog would need sparse top-N neighbors or approximate nearest-neighbor search over ALS factors.

## A/B test: should a mobile game move its first gate from level 30 to level 40?

A separate, real randomized experiment ([Cookie Cats on Kaggle](https://www.kaggle.com/datasets/yufengsui/mobile-games-ab-testing), 90,189 players) used to practice the full experiment workflow: design, trust checks, analysis, simulation and a decision. `python ab_test.py` runs all of it.

**Decision: keep the gate at level 30.** Moving it to level 40 lowered 7-day retention by **0.82 points (19.02% to 18.20%, a 4.3% relative drop)**, 95% CI -1.33 to -0.31 points, p = 0.0016.

<p align="center"><img src="docs/ab_test/retention_effect.png" width="85%"></p>

**1. Design.** 7-day retention is the primary metric and 1-day retention the guardrail, both fixed before looking at results.
- With about 44,700 players per group, the smallest 7-day change the test can reliably detect (80% power, 5% significance) is **0.74 points**.
- The observed 0.82-point drop had **88% power**, so a real effect of that size was unlikely to be missed.
- Detecting a 0.5-point change would need **95,737 players per group**; a 1-point change needs 23,688.

**2. Trust checks before reading results.**
- **Sample ratio:** 44,700 vs. 45,489 players (49.6% / 50.4%), chi-square **p = 0.009**. That is significant at 5% but above the p < 0.001 alarm level many experimentation teams use. The imbalance is small and does not explain a 0.8-point drop, but in a live test the next step would be to check the assignment and logging code before trusting the result.
- No duplicate players and no missing values. 3,994 players never played a round. One player logged 49,854 rounds (the 99.9th percentile is 1,074), so means of rounds played are not trustworthy.

**3. Results.**

| Metric | Control (level 30) | Treatment (level 40) | Difference | 95% CI | p-value |
|---|---|---|---|---|---|
| **7-day retention (primary)** | 19.02% | 18.20% | **-0.82 pts (-4.3%)** | -1.33 to -0.31 | **0.0016** |
| 1-day retention (guardrail) | 44.82% | 44.23% | -0.59 pts (-1.3%) | -1.24 to +0.06 | 0.074 |
| Rounds played (median) | 17 | 16 | -1 | Mann-Whitney test | 0.050 |

- A bootstrap with 2,000 resamples agrees: **99.9%** of resampled 7-day differences are below zero.
- Rounds played is heavy-tailed, so it is compared with medians and a rank test (Mann-Whitney), not a t-test on means.

**4. Simulated experiments** (`abtest/simulate.py`): checking the statistics against brute force.
- **A/A tests:** across 4,000 simulated tests with no real difference, about **5%** were called significant at a fixed end, as promised. **Checking the p-value 20 times during the test and stopping at the first p < 0.05 raised that to about 24%.**
- **Power:** experiments sized by the sample-size formula for 80% power detected the effect about **81%** of the time.
- **CUPED:** using a pre-experiment covariate (correlation 0.6) cut the variance of the effect estimate by **37.9%** (theory: 36%) and raised power from 49% to 69%. The Cookie Cats data has no pre-experiment data, so this is shown on simulated users.

<p align="center"><img src="docs/ab_test/peeking_false_positives.png" width="85%"></p>

*Simulation percentages move by about one point between NumPy versions because the random draws differ.*

**Limits:** players were randomized once and measured once, so there is no pre-period data for CUPED and no way to check novelty effects. Rounds played is measured after treatment, so it cannot be used to split players into segments without bias.

## What it measures
| Area | Output |
|---|---|
| **Promotion ROI** | For every campaign: pre/post difference-in-differences vs. untargeted members, incremental sales, coupon cost, incremental gross profit, **payback ratio and ROI**, p-value, redemption rate |
| **Loyalty members** | Active members, baskets and **sales per member (per-cap spend)** for each 4-week period; period-to-period **retention**; spend tiers (share of sales from the top 25% of members) |
| **Basket attach rate** | Share of snack baskets that also contain a soft drink, coupon baskets vs. non-coupon baskets (the grocery version of a combo promotion) |
| **Product recommendations** | 3 recommenders for new products, 2 for buy-again, tuned on a validation window, reported on 8 held-out weeks, served by an API (see above) |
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

## Tableau dashboard

> 📊 **[View the interactive Tableau dashboard →](https://public.tableau.com/app/profile/achintya.vamshi.nudurupati1091/viz/LoyaltyCampaignROI/LoyaltyCampaignROI)**

[![Loyalty Campaign ROI dashboard in Tableau](https://public.tableau.com/static/images/Lo/LoyaltyCampaignROI/LoyaltyCampaignROI/1.png)](https://public.tableau.com/app/profile/achintya.vamshi.nudurupati1091/viz/LoyaltyCampaignROI/LoyaltyCampaignROI)

Three views: sales lift of each campaign against its control group, share of sales by member spend tier, and period-to-period member retention (the last period is left out because the data ends before it can be measured).

## Outputs (`outputs/`)
- `loyalty_promotion_report.xlsx`: 8 tabs (Summary, Campaign ROI, ROI by Campaign Type, Member KPIs, Retention, Loyalty Tiers, Attach Rate, Data Validation)
- `post_mortem.md`: results, payback, best and worst campaign, lessons learned
- `dashboard.png`: one-page summary
- `tableau/`: flat CSVs for the Tableau dashboard (`campaign_results.csv`, `member_retention.csv`, `spend_tiers.csv`, `attach_rate.csv`, `summary_kpis.csv`)
- `recommendations.csv`: top-10 new-product and buy-again recommendations for every household (served by `api.py`)
- `recommender_results.json`: every model and setting on validation and test, with the paired tests

## Run
**Google Colab (full data, ~5 minutes):**
```python
!git clone https://github.com/achux11/loyalty-promotion-roi.git
%cd loyalty-promotion-roi
!pip install -q kagglehub openpyxl
!python run.py
!python recommend.py
!python ab_test.py
```
**Offline demo and tests (synthetic data with a planted campaign lift):**
```bash
pip install -r requirements.txt
python run.py --synthetic
python recommend.py --synthetic
pytest -q        # 23 tests
```

## Project structure
```
loyalty_roi/data.py       load the Kaggle tables, or build a synthetic copy for tests
loyalty_roi/validate.py   point-of-sale data checks and cleaning
loyalty_roi/metrics.py    per-cap spend, retention, spend tiers, attach rate
loyalty_roi/campaigns.py  pre/post difference-in-differences, payback, ROI, post-mortem
loyalty_roi/report.py     Excel reporting package and dashboard
loyalty_roi/recommend.py  recommenders (popularity, item CF, ALS, frequency, recency), validation protocol, metrics
run.py                    end-to-end ROI run
recommend.py              recommender benchmark + served recommendations
api.py                    FastAPI service: /health, /recommend/{household_key}
ab_test.py                Cookie Cats A/B test: trust checks, analysis, power, simulations, decision
abtest/                   A/B testing package: checks.py, stats.py, simulate.py, data.py
tests/                    23 tests
```

## Limitations
- Campaign windows overlap, so a household can be in several campaigns at once; per-campaign lifts are estimates.
- Gross margin is assumed, not observed.
- Coupon cost counts only the discounts recorded on each campaign's coupon products, so ROI on low-cost campaigns can look extreme.
- Targeting was not random, so the control group is "similar members who were not targeted", not a true A/B test.

---
**Author:** Achintya Vamshi Nudurupati · [GitHub @achux11](https://github.com/achux11) · [LinkedIn](https://linkedin.com/in/achintya11)
Data: dunnhumby, *The Complete Journey* (via Kaggle).
