# E-Commerce Customer Intelligence

One year of US e-commerce data (286,392 transactions, 30,556 customers) turned into a full customer intelligence system — cohort retention, RFM segmentation, K-Means clustering, CLV calculation, and churn risk scoring. Two scripts, zero manual steps, 14 charts, 8 CSV exports.

![Executive KPI Dashboard](outputs_clv/executive_dashboard.png)

---

## What the data actually showed

Running this analysis on a clean dataset usually confirms what people already know. This one had a few things that genuinely stood out:

- **7.8% first-month retention.** Industry benchmark for e-commerce is 20–30%. For every 100 new customers acquired, 92 are gone after their first order and never return.

- **December 2020 = 48.8% of annual revenue.** One promotional month. The rest of the year averaged 2.4M/month. This business does not have a revenue stream — it has a revenue event.

- **19% of customers drive 76% of all revenue.** The Champions cluster (K-Means Cluster 2) averages 5.9 orders and $16,934 per customer. Cluster 0 (Dormant, 50% of all customers) averages $1,137.

- **53.9% of the customer base last purchased 271+ days ago.** That's $109.2M of historical revenue sitting in high-risk or critical churn condition. Only 1,824 customers are below High Risk.

- **Median CLV: $600. Mean CLV: $4,226.** A 7× gap. The "average customer" is a statistical illusion — the top 10% by CLV (3,008 people) generate 65% of all revenue.

- **December acquisition is the worst acquisition.** The 13,184 new customers from December 2020 had the lowest M+1 retention of any cohort at 6%. Peak-sale traffic produces the least loyal buyers.

---

## Screenshots

| Chart | Path |
|-------|------|
| Executive KPI Dashboard | `outputs_clv/executive_dashboard.png` |
| Cohort Retention Heatmap | `outputs/cohort_retention.png` |
| Revenue Trend (4-panel) | `outputs_clv/revenue_trend.png` |
| RFM Distributions + Segments | `outputs/rfm_analysis.png` |
| Churn Risk Distribution | `outputs_clv/churn_risk.png` |
| K-Means Snake Plot | `outputs/snake_plot.png` |
| CLV Distribution + Decile Share | `outputs_clv/clv_analysis.png` |
| Demographic Analysis | `outputs_clv/demographic_analysis.png` |

---

## Quick start

```bash
pip install -r requirements.txt

# Pipeline 1: Cohort retention + RFM + K-Means
python cohort_analysis.py

# Pipeline 2: CLV + Churn risk + Demographics + Revenue trend
python clv_churn_analysis.py
```

Both scripts read `sales.csv` from the same directory and write all outputs to their respective folders.

---

## What gets generated

**`outputs/`**
```
cohort_retention.png          monthly cohort heatmap (count + %)
rfm_analysis.png              R/F/M distributions + Gold/Silver/Bronze pie
snake_plot.png                normalized RFM profile by K-Means cluster
relative_importance.png       cluster deviation from dataset mean
elbow_method.png              SSE curve for k selection
preprocessing_distributions.png  raw vs log-transformed RFM features
category_revenue.png          top 10 categories by revenue
monthly_revenue.png           month-by-month revenue trend

rfm_results.csv               30,556 rows — R/F/M scores + segments
cluster_summary.csv           K-Means cluster statistics (k=3)
segment_summary.csv           Gold/Silver/Bronze summary
```

**`outputs_clv/`**
```
executive_dashboard.png       6-KPI scorecard (dark background)
clv_analysis.png              CLV distribution + revenue by decile
churn_risk.png                churn score histogram + risk tier pie
demographic_analysis.png      CLV by age group, gender, region
purchase_behavior.png         inter-purchase intervals + repeat rate
revenue_trend.png             monthly revenue + rolling avg + MoM growth

customer_profiles.csv         30,556 rows — CLV, churn score, demographics
churn_risk_summary.csv        risk tier counts + revenue at risk
clv_deciles.csv               CLV decile revenue concentration (D01–D10)
demographic_revenue.csv       CLV breakdown by age group
revenue_trend.csv             monthly revenue metrics
```

---

## File structure

```
sales.csv                     raw transaction data (286,392 rows)
cohort_analysis.py            pipeline 1
clv_churn_analysis.py         pipeline 2
requirements.txt
outputs/                      charts + CSVs from pipeline 1
outputs_clv/                  charts + CSVs from pipeline 2
```

---

## Stack

Python 3.11 · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn

---

*Dataset: US E-Commerce Sales · Oct 2020 – Sep 2021 · 286,392 transactions · 30,556 customers*
