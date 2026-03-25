"""
Cohort Analysis & Customer Segmentation
========================================
Professional pipeline using sales.csv
Covers: Cohort Retention | RFM Segmentation | K-Means Clustering
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from pathlib import Path

# ── Config ───────────────────────────────────────────────────────────────────
DATA_PATH  = Path(__file__).parent / 'sales.csv'
OUTPUT_DIR = Path(__file__).parent / 'outputs'
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams['figure.dpi'] = 120
sns.set_theme(style='whitegrid')

print('=' * 65)
print('  Cohort Analysis & Customer Segmentation')
print('=' * 65)


# ═════════════════════════════════════════════════════════════════════════════
# 1. LOAD & CLEAN DATA
# ═════════════════════════════════════════════════════════════════════════════
print('\n[1] Loading & cleaning data...')

df_raw = pd.read_csv(DATA_PATH)
df_raw['order_date'] = pd.to_datetime(df_raw['order_date'], dayfirst=True)
df_raw['revenue']    = df_raw['qty_ordered'] * df_raw['price'] - df_raw['discount_amount']

# Keep only completed orders, drop duplicate line items
df = (df_raw[df_raw['status'] == 'complete']
      .drop_duplicates(subset=['order_id', 'item_id'])
      .copy())

print(f'  Raw rows       : {len(df_raw):>8,}')
print(f'  Completed rows : {len(df):>8,}')
print(f'  Unique orders  : {df["order_id"].nunique():>8,}')
print(f'  Unique customers: {df["cust_id"].nunique():>7,}')
print(f'  Date range     : {df["order_date"].min().date()} -> {df["order_date"].max().date()}')


# ═════════════════════════════════════════════════════════════════════════════
# 2. COHORT ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
print('\n[2] Building cohort retention matrix...')

# One row per customer × order_date (collapse line items)
orders = df[['cust_id', 'order_date']].drop_duplicates()
orders['InvoiceMonth'] = orders['order_date'].dt.to_period('M')
orders['CohortMonth']  = orders.groupby('cust_id')['InvoiceMonth'].transform('min')
orders['CohortIndex']  = (orders['InvoiceMonth'] - orders['CohortMonth']).apply(lambda x: x.n)

cohort_counts = (
    orders.groupby(['CohortMonth', 'CohortIndex'])['cust_id']
          .nunique()
          .reset_index()
          .pivot(index='CohortMonth', columns='CohortIndex', values='cust_id')
)

cohort_sizes = cohort_counts.iloc[:, 0]
retention    = (cohort_counts.divide(cohort_sizes, axis=0) * 100).round(1)

# Show first 7 months only for readability
n_months  = min(7, cohort_counts.shape[1])
cnt_view  = cohort_counts.iloc[:, :n_months]
ret_view  = retention.iloc[:, :n_months]

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

sns.heatmap(cnt_view, annot=True, fmt='.0f', cmap='Blues',
            linewidths=0.3, ax=axes[0], cbar_kws={'label': 'Customers'})
axes[0].set_title('Cohort — Active Customer Count per Period',
                  fontsize=13, fontweight='bold')
axes[0].set_xlabel('Cohort Index (Month)')
axes[0].set_ylabel('Cohort Month')

sns.heatmap(ret_view / 100, annot=True, fmt='.0%',
            cmap='YlOrRd_r', vmin=0, vmax=1, linewidths=0.3, ax=axes[1])
axes[1].set_title('Cohort Retention Rate (%)',
                  fontsize=13, fontweight='bold')
axes[1].set_xlabel('Cohort Index (Month)')
axes[1].set_ylabel('Cohort Month')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'cohort_retention.png', bbox_inches='tight')
plt.close()
print('  Saved: cohort_retention.png')

avg_ret = retention.mean().round(1)
print(f'  Avg retention by month (first 5): {avg_ret.head(5).to_dict()}')


# ═════════════════════════════════════════════════════════════════════════════
# 3. RFM ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
print('\n[3] Building RFM datamart...')

# Aggregate to one row per order first, then per customer
order_level = (
    df.groupby(['cust_id', 'order_id'])
      .agg(order_date=('order_date', 'max'),
           revenue=('revenue', 'sum'))
      .reset_index()
)

snapshot = order_level['order_date'].max() + pd.Timedelta(days=1)

rfm = (
    order_level.groupby('cust_id')
               .agg(
                   Recency=('order_date',  lambda x: (snapshot - x.max()).days),
                   Frequency=('order_id',  'nunique'),
                   MonetaryValue=('revenue', 'sum')
               )
               .reset_index()
)

print(f'  Customers: {len(rfm):,}')
print('\n  RFM Summary:')
print(rfm[['Recency', 'Frequency', 'MonetaryValue']].describe().round(1).to_string())

# ── RFM Scoring (quartile-based, 1–4) ────────────────────────────────────────
rfm['R'] = pd.qcut(rfm['Recency'],                         q=4, labels=range(4, 0, -1))
rfm['F'] = pd.qcut(rfm['Frequency'].rank(method='first'),  q=4, labels=range(1, 5))
rfm['M'] = pd.qcut(rfm['MonetaryValue'],                   q=4, labels=range(1, 5),
                   duplicates='drop')

rfm[['R', 'F', 'M']] = rfm[['R', 'F', 'M']].astype(int)
rfm['RFM_Score']   = rfm[['R', 'F', 'M']].sum(axis=1)
rfm['RFM_Segment'] = rfm['R'].astype(str) + rfm['F'].astype(str) + rfm['M'].astype(str)

def assign_segment(score):
    if score >= 9:   return 'Gold'
    elif score >= 5: return 'Silver'
    else:            return 'Bronze'

rfm['Segment'] = rfm['RFM_Score'].apply(assign_segment)

seg_summary = (
    rfm.groupby('Segment')
       .agg(
           Customers=('cust_id', 'count'),
           Avg_Recency=('Recency', 'mean'),
           Avg_Frequency=('Frequency', 'mean'),
           Avg_Monetary=('MonetaryValue', 'mean')
       )
       .round(1)
       .sort_values('Avg_Monetary', ascending=False)
)
print('\n  Segment Summary:')
print(seg_summary.to_string())

# ── RFM Plots ────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

for ax, col in zip(axes.flatten()[:3], ['Recency', 'Frequency', 'MonetaryValue']):
    sns.histplot(rfm[col], kde=True, ax=ax, color='steelblue', bins=30)
    ax.set_title(f'{col} Distribution')

colors = {'Gold': '#FFD700', 'Silver': '#A8A8A8', 'Bronze': '#CD7F32'}
seg_counts = rfm['Segment'].value_counts()
axes[1, 1].pie(seg_counts,
               labels=seg_counts.index,
               autopct='%1.1f%%',
               colors=[colors[s] for s in seg_counts.index],
               startangle=90)
axes[1, 1].set_title('Customer Segment Distribution')

plt.suptitle('RFM Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'rfm_analysis.png', bbox_inches='tight')
plt.close()
print('  Saved: rfm_analysis.png')


# ═════════════════════════════════════════════════════════════════════════════
# 4. DATA PREPROCESSING
# ═════════════════════════════════════════════════════════════════════════════
print('\n[4] Preprocessing for K-Means...')

rfm_features = rfm[['Recency', 'Frequency', 'MonetaryValue']].copy()

# Step 1: Log transform (unskew)
rfm_log = np.log1p(rfm_features)

# Step 2: StandardScaler (mean=0, std=1)
scaler     = StandardScaler()
rfm_scaled = pd.DataFrame(
    scaler.fit_transform(rfm_log),
    index=rfm_features.index,
    columns=rfm_features.columns
)

print(f'  Skewness before log: {rfm_features.skew().round(2).to_dict()}')
print(f'  Skewness after log : {rfm_log.skew().round(2).to_dict()}')
print(f'  Mean after scaling : {rfm_scaled.mean().round(3).to_dict()}')
print(f'  Std  after scaling : {rfm_scaled.std().round(3).to_dict()}')

# Distribution comparison plot
fig, axes = plt.subplots(2, 3, figsize=(14, 7))

for ax, col in zip(axes[0], rfm_features.columns):
    sns.histplot(rfm_features[col], kde=True, ax=ax, color='coral', bins=30)
    ax.set_title(f'{col} (Raw)')

for ax, col in zip(axes[1], rfm_log.columns):
    sns.histplot(rfm_log[col], kde=True, ax=ax, color='mediumseagreen', bins=30)
    ax.set_title(f'{col} (log1p)')

plt.suptitle('Before vs After Log Transform', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'preprocessing_distributions.png', bbox_inches='tight')
plt.close()
print('  Saved: preprocessing_distributions.png')


# ═════════════════════════════════════════════════════════════════════════════
# 5. K-MEANS CLUSTERING
# ═════════════════════════════════════════════════════════════════════════════
print('\n[5] K-Means clustering...')

# ── Elbow Method ─────────────────────────────────────────────────────────────
sse = [
    KMeans(n_clusters=k, random_state=42, n_init=10).fit(rfm_scaled).inertia_
    for k in range(1, 11)
]

plt.figure(figsize=(8, 4))
plt.plot(range(1, 11), sse, marker='o', color='steelblue', linewidth=2)
plt.title('Elbow Method — Choose Optimal k', fontweight='bold')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('SSE (Inertia)')
plt.xticks(range(1, 11))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'elbow_method.png', bbox_inches='tight')
plt.close()
print('  Saved: elbow_method.png')

# ── Fit Optimal Model ────────────────────────────────────────────────────────
OPTIMAL_K = 3
kmeans = KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(rfm_scaled)

rfm_clustered = rfm_features.copy()
rfm_clustered['Cluster'] = cluster_labels

cluster_summary = (
    rfm_clustered.groupby('Cluster')
                 .agg(
                     Count=('Recency', 'count'),
                     Avg_Recency=('Recency', 'mean'),
                     Avg_Frequency=('Frequency', 'mean'),
                     Avg_Monetary=('MonetaryValue', 'mean')
                 )
                 .round(1)
)
print(f'\n  Cluster Summary (k={OPTIMAL_K}):')
print(cluster_summary.to_string())

# ── Snake Plot ───────────────────────────────────────────────────────────────
rfm_melt = (
    rfm_scaled.copy()
              .assign(Cluster=cluster_labels)
              .melt(id_vars='Cluster', var_name='Metric', value_name='Value')
)

plt.figure(figsize=(8, 5))
sns.lineplot(data=rfm_melt, x='Metric', y='Value',
             hue='Cluster', marker='o', palette='tab10')
plt.title('Snake Plot — Normalized RFM by Cluster', fontweight='bold')
plt.axhline(0, linestyle='--', color='gray', alpha=0.5)
plt.ylabel('Normalized Value')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'snake_plot.png', bbox_inches='tight')
plt.close()
print('  Saved: snake_plot.png')

# ── Relative Importance Heatmap ──────────────────────────────────────────────
cluster_means = rfm_clustered.groupby('Cluster')[rfm_features.columns].mean()
overall_mean  = rfm_features.mean()
relative_imp  = (cluster_means / overall_mean - 1).round(2)

fig, ax = plt.subplots(figsize=(8, 3))
sns.heatmap(relative_imp, annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, linewidths=0.5, ax=ax)
ax.set_title('Relative Importance of RFM Attributes per Cluster', fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'relative_importance.png', bbox_inches='tight')
plt.close()
print('  Saved: relative_importance.png')
print('\n  Interpretation:')
print('  Positive = cluster lebih tinggi dari rata-rata keseluruhan')
print('  Negative = cluster lebih rendah dari rata-rata keseluruhan')
print(relative_imp.to_string())


# ═════════════════════════════════════════════════════════════════════════════
# 6. BUSINESS INSIGHTS
# ═════════════════════════════════════════════════════════════════════════════
print('\n[6] Business insights...')

# Revenue by category
cat_revenue = (
    df.groupby('category')['revenue']
      .sum()
      .sort_values(ascending=True)
      .tail(10)
)

fig, ax = plt.subplots(figsize=(10, 5))
cat_revenue.plot(kind='barh', ax=ax, color='steelblue')
ax.set_title('Top 10 Categories by Revenue', fontweight='bold')
ax.set_xlabel('Total Revenue')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'category_revenue.png', bbox_inches='tight')
plt.close()
print('  Saved: category_revenue.png')

# Monthly revenue trend
monthly_rev = (
    df.groupby(df['order_date'].dt.to_period('M'))['revenue'].sum()
)
monthly_rev.index = monthly_rev.index.astype(str)

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(monthly_rev.index, monthly_rev.values,
        marker='o', color='steelblue', linewidth=2)
ax.fill_between(range(len(monthly_rev)), monthly_rev.values,
                alpha=0.1, color='steelblue')
ax.set_title('Monthly Revenue Trend', fontweight='bold')
ax.set_ylabel('Revenue')
ax.set_xticks(range(len(monthly_rev)))
ax.set_xticklabels(monthly_rev.index, rotation=45, ha='right')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'monthly_revenue.png', bbox_inches='tight')
plt.close()
print('  Saved: monthly_revenue.png')

# Payment method
payment_rev = df.groupby('payment_method')['revenue'].sum().sort_values(ascending=False)
print(f'\n  Revenue by Payment Method:')
print(payment_rev.round(0).to_string())

# Region
if 'Region' in df.columns:
    region_rev = df.groupby('Region')['revenue'].sum().sort_values(ascending=False)
    print(f'\n  Revenue by Region:')
    print(region_rev.round(0).to_string())


# ═════════════════════════════════════════════════════════════════════════════
# 7. EXPORT RESULTS
# ═════════════════════════════════════════════════════════════════════════════
print('\n[7] Exporting results...')

rfm.to_csv(OUTPUT_DIR / 'rfm_results.csv', index=False)
cluster_summary.to_csv(OUTPUT_DIR / 'cluster_summary.csv')
seg_summary.to_csv(OUTPUT_DIR / 'segment_summary.csv')

print('  rfm_results.csv')
print('  cluster_summary.csv')
print('  segment_summary.csv')

print('\n' + '=' * 65)
print('  Analysis complete!')
print(f'  All outputs -> {OUTPUT_DIR}')
print('=' * 65)
