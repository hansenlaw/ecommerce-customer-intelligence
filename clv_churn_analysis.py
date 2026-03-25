"""
Customer Lifetime Value & Churn Risk Analysis
=============================================
Advanced analytics pipeline using sales.csv
Covers: CLV Segmentation | Churn Risk Scoring | Demographics | Purchase Behavior | Revenue Forecasting
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH  = Path(__file__).parent / 'sales.csv'
OUTPUT_DIR = Path(__file__).parent / 'outputs_clv'
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.size']  = 11
sns.set_theme(style='whitegrid')

print('=' * 65)
print('  Customer Lifetime Value & Churn Risk Analysis')
print('=' * 65)


# ═════════════════════════════════════════════════════════════════════════════
# 1. LOAD & VALIDATE DATA
# ═════════════════════════════════════════════════════════════════════════════
print('\n[1] Loading & validating data...')

df_raw = pd.read_csv(DATA_PATH)
df_raw['order_date'] = pd.to_datetime(df_raw['order_date'], dayfirst=True)
df_raw['revenue']    = df_raw['qty_ordered'] * df_raw['price'] - df_raw['discount_amount']

# Data quality report
null_counts = df_raw[['cust_id', 'order_date', 'revenue', 'status']].isnull().sum()
dup_rows    = df_raw.duplicated(subset=['order_id', 'item_id']).sum()
neg_revenue = (df_raw['revenue'] < 0).sum()

print(f'  Total rows      : {len(df_raw):>8,}')
print(f'  Null in key cols: {null_counts.sum():>8,}')
print(f'  Duplicate rows  : {dup_rows:>8,}')
print(f'  Negative revenue: {neg_revenue:>8,}')

# Keep completed orders, drop duplicate line items
df = (df_raw[df_raw['status'] == 'complete']
      .drop_duplicates(subset=['order_id', 'item_id'])
      .copy())

# Aggregate to order level (one row per order)
order_level = (
    df.groupby(['cust_id', 'order_id', 'order_date'])
      .agg(
          revenue        = ('revenue',        'sum'),
          payment_method = ('payment_method', 'first'),
          Region         = ('Region',         'first'),
          age            = ('age',            'first'),
          Gender         = ('Gender',         'first'),
      )
      .reset_index()
)

SNAPSHOT_DATE = order_level['order_date'].max() + pd.Timedelta(days=1)
print(f'\n  Completed orders : {len(order_level):,}')
print(f'  Unique customers : {order_level["cust_id"].nunique():,}')
print(f'  Snapshot date    : {SNAPSHOT_DATE.date()}')


# ═════════════════════════════════════════════════════════════════════════════
# 2. CUSTOMER LIFETIME VALUE (CLV)
# ═════════════════════════════════════════════════════════════════════════════
print('\n[2] Calculating Customer Lifetime Value...')

# Aggregate to customer level
customer = (
    order_level.groupby('cust_id')
               .agg(
                   first_purchase  = ('order_date', 'min'),
                   last_purchase   = ('order_date', 'max'),
                   total_orders    = ('order_id',   'nunique'),
                   total_revenue   = ('revenue',    'sum'),
                   avg_order_value = ('revenue',    'mean'),
                   Region          = ('Region',     'first'),
                   age             = ('age',        'first'),
                   Gender          = ('Gender',     'first'),
               )
               .reset_index()
)

customer['lifespan_days']  = (customer['last_purchase'] - customer['first_purchase']).dt.days
customer['recency_days']   = (SNAPSHOT_DATE - customer['last_purchase']).dt.days
customer['historical_clv'] = customer['total_revenue'].round(2)

# Predicted CLV (2-year horizon)
obs_years = (order_level['order_date'].max() - order_level['order_date'].min()).days / 365
customer['freq_per_year']     = customer['total_orders'] / max(obs_years, 1)
customer['predicted_clv_2yr'] = (customer['avg_order_value'] * customer['freq_per_year'] * 2).round(2)

# CLV decile segmentation (D01 = lowest, D10 = highest value)
customer['clv_decile'] = pd.qcut(
    customer['historical_clv'], q=10, labels=[f'D{i:02d}' for i in range(1, 11)]
)

decile_rev = (
    customer.groupby('clv_decile')['historical_clv']
            .agg(Customers='count', Total_CLV='sum', Avg_CLV='mean')
)
decile_rev['Revenue_Share_pct'] = (
    decile_rev['Total_CLV'] / decile_rev['Total_CLV'].sum() * 100
).round(1)

top10_share = decile_rev.loc['D10', 'Revenue_Share_pct']
print(f'  Total customers   : {len(customer):,}')
print(f'  Median CLV        : {customer["historical_clv"].median():,.0f}')
print(f'  Mean CLV          : {customer["historical_clv"].mean():,.0f}')
print(f'  Top 10% CLV cutoff: {customer["historical_clv"].quantile(0.9):,.0f}')
print(f'  Top 10% rev share : {top10_share:.1f}%')
print('\n  CLV by Decile (D01=lowest -> D10=highest):')
print(decile_rev.round(0).to_string())

# ── Plot: CLV Distribution + Decile Revenue Share ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(np.log1p(customer['historical_clv']), bins=40, kde=True,
             ax=axes[0], color='steelblue')
axes[0].set_title('CLV Distribution (log₁₊ scale)', fontweight='bold')
axes[0].set_xlabel('log(1 + CLV)')
axes[0].set_ylabel('Customers')

bar_colors = ['#d62728' if i == 'D10' else 'steelblue' for i in decile_rev.index]
bars = axes[1].bar(range(len(decile_rev)), decile_rev['Revenue_Share_pct'],
                   color=bar_colors, edgecolor='white')
axes[1].set_title('Revenue Share by CLV Decile\n(red = Top 10% customers)', fontweight='bold')
axes[1].set_xlabel('CLV Decile (D01 -> D10)')
axes[1].set_ylabel('Revenue Share (%)')
axes[1].set_xticks(range(len(decile_rev)))
axes[1].set_xticklabels(decile_rev.index, rotation=45)
for bar, val in zip(bars, decile_rev['Revenue_Share_pct']):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=8)

plt.suptitle('Customer Lifetime Value Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'clv_analysis.png', bbox_inches='tight')
plt.close()
print('  Saved: clv_analysis.png')


# ═════════════════════════════════════════════════════════════════════════════
# 3. CHURN RISK SCORING
# ═════════════════════════════════════════════════════════════════════════════
print('\n[3] Building churn risk scores...')

# Weighted churn risk: Recency 60% | Frequency 25% | Monetary 15%
# All normalized to [0, 1]; higher score = higher risk of churn
max_rec = customer['recency_days'].max()
max_frq = customer['total_orders'].max()
max_mon = customer['historical_clv'].max()

customer['recency_norm']  = customer['recency_days']   / max_rec         # high = at risk
customer['freq_norm']     = 1 - customer['total_orders']   / max_frq    # low freq = at risk
customer['monetary_norm'] = 1 - customer['historical_clv'] / max_mon    # low monetary = at risk

customer['churn_risk_score'] = (
    0.60 * customer['recency_norm'] +
    0.25 * customer['freq_norm']    +
    0.15 * customer['monetary_norm']
) * 100

customer['churn_risk_tier'] = pd.cut(
    customer['churn_risk_score'],
    bins=[0, 30, 60, 80, 100],
    labels=['Low Risk', 'Medium Risk', 'High Risk', 'Critical'],
    include_lowest=True
)

risk_summary = (
    customer.groupby('churn_risk_tier', observed=True)
            .agg(
                Customers         = ('cust_id',        'count'),
                Avg_CLV           = ('historical_clv', 'mean'),
                Avg_Recency_Days  = ('recency_days',   'mean'),
                Avg_Orders        = ('total_orders',   'mean'),
                Revenue_at_Risk   = ('historical_clv', 'sum'),
            )
            .round(1)
)
print('\n  Churn Risk Summary:')
print(risk_summary.to_string())

# ── Plot: Churn Risk Distribution + Category Breakdown ────────────────────────
RISK_COLORS = {
    'Low Risk': '#2ca02c', 'Medium Risk': '#ff7f0e',
    'High Risk': '#d62728', 'Critical': '#7f0000'
}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for tier, color in RISK_COLORS.items():
    subset = customer[customer['churn_risk_tier'] == tier]['churn_risk_score']
    axes[0].hist(subset, bins=25, alpha=0.75, color=color, label=tier)
axes[0].set_title('Churn Risk Score Distribution', fontweight='bold')
axes[0].set_xlabel('Churn Risk Score  (0 = Safe  ->  100 = Gone)')
axes[0].set_ylabel('Customers')
axes[0].legend()

risk_counts = customer['churn_risk_tier'].value_counts()
wedge_cols  = [RISK_COLORS[c] for c in risk_counts.index]
axes[1].pie(
    risk_counts.values,
    labels=[f'{c}\n({n:,})' for c, n in zip(risk_counts.index, risk_counts.values)],
    colors=wedge_cols, autopct='%1.1f%%', startangle=90,
    wedgeprops={'linewidth': 1.2, 'edgecolor': 'white'}
)
axes[1].set_title('Customer Base by Risk Tier', fontweight='bold')

plt.suptitle('Churn Risk Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'churn_risk.png', bbox_inches='tight')
plt.close()
print('  Saved: churn_risk.png')


# ═════════════════════════════════════════════════════════════════════════════
# 4. DEMOGRAPHIC ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
print('\n[4] Demographic analysis...')

# Age group segmentation
customer['age_group'] = pd.cut(
    customer['age'],
    bins=[17, 25, 35, 45, 55, 65, 100],
    labels=['18-25', '26-35', '36-45', '46-55', '56-65', '65+']
)

age_rev = (
    customer.groupby('age_group', observed=True)
            .agg(
                Customers     = ('cust_id',        'count'),
                Total_Revenue = ('historical_clv', 'sum'),
                Avg_CLV       = ('historical_clv', 'mean'),
                Avg_Orders    = ('total_orders',   'mean'),
            )
            .round(1)
)
age_rev['Revenue_Share_pct'] = (
    age_rev['Total_Revenue'] / age_rev['Total_Revenue'].sum() * 100
).round(1)

gender_rev = (
    customer.groupby('Gender')
            .agg(
                Customers  = ('cust_id',        'count'),
                Avg_CLV    = ('historical_clv', 'mean'),
                Avg_Orders = ('total_orders',   'mean'),
                Avg_Rec    = ('recency_days',   'mean'),
            )
            .round(1)
)

region_perf = (
    customer.groupby('Region')
            .agg(
                Customers     = ('cust_id',        'count'),
                Total_Revenue = ('historical_clv', 'sum'),
                Avg_CLV       = ('historical_clv', 'mean'),
                Avg_Orders    = ('total_orders',   'mean'),
            )
            .round(1)
            .sort_values('Total_Revenue', ascending=False)
)

print('\n  Revenue by Age Group:')
print(age_rev.to_string())
print('\n  Revenue by Gender:')
print(gender_rev.to_string())
print('\n  Revenue by Region:')
print(region_perf.to_string())

# ── Plot: Demographic Dashboard ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# Age group CLV
age_rev['Avg_CLV'].plot(kind='bar', ax=axes[0], color='steelblue', edgecolor='white')
axes[0].set_title('Avg CLV by Age Group', fontweight='bold')
axes[0].set_xlabel('Age Group')
axes[0].set_ylabel('Avg CLV')
axes[0].set_xticklabels(age_rev.index, rotation=30, ha='right')

# Gender: dual-axis CLV + Orders
x = np.arange(len(gender_rev))
w = 0.35
ax_r = axes[1].twinx()
axes[1].bar(x - w/2, gender_rev['Avg_CLV'], w, color='steelblue', label='Avg CLV')
ax_r.bar(x + w/2, gender_rev['Avg_Orders'], w, color='coral', alpha=0.8, label='Avg Orders')
axes[1].set_title('CLV & Orders by Gender', fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(gender_rev.index)
axes[1].set_ylabel('Avg CLV', color='steelblue')
ax_r.set_ylabel('Avg Orders', color='coral')
axes[1].legend(loc='upper left', fontsize=9)
ax_r.legend(loc='upper right', fontsize=9)

# Region Avg CLV
region_perf['Avg_CLV'].plot(kind='barh', ax=axes[2],
                             color='mediumseagreen', edgecolor='white')
axes[2].set_title('Avg CLV by Region', fontweight='bold')
axes[2].set_xlabel('Avg CLV')

plt.suptitle('Demographic Performance Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'demographic_analysis.png', bbox_inches='tight')
plt.close()
print('  Saved: demographic_analysis.png')


# ═════════════════════════════════════════════════════════════════════════════
# 5. PURCHASE BEHAVIOR ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
print('\n[5] Purchase behavior analysis...')

repeat_count  = (customer['total_orders'] > 1).sum()
one_time_count = len(customer) - repeat_count
repeat_rate   = repeat_count / len(customer) * 100
print(f'  One-time buyers : {one_time_count:,}  ({100 - repeat_rate:.1f}%)')
print(f'  Repeat buyers   : {repeat_count:,}  ({repeat_rate:.1f}%)')

# Inter-purchase intervals (days between consecutive orders per customer)
order_sorted = (
    order_level[['cust_id', 'order_date']]
    .sort_values(['cust_id', 'order_date'])
    .copy()
)
order_sorted['prev_date']    = order_sorted.groupby('cust_id')['order_date'].shift(1)
order_sorted['days_between'] = (order_sorted['order_date'] - order_sorted['prev_date']).dt.days
intervals = order_sorted['days_between'].dropna()

print(f'\n  Inter-purchase interval stats:')
print(f'    Mean   : {intervals.mean():.1f} days')
print(f'    Median : {intervals.median():.1f} days')
print(f'    P25    : {intervals.quantile(0.25):.0f} days')
print(f'    P75    : {intervals.quantile(0.75):.0f} days')

# Frequency distribution
freq_dist = customer['total_orders'].value_counts().sort_index()
print(f'\n  Purchase frequency distribution:')
for n_orders, count in freq_dist.head(12).items():
    pct = count / len(customer) * 100
    bar = '#' * max(int(pct / 1.5), 1)
    print(f'    {n_orders:>3} order(s): {count:>5,} customers ({pct:.1f}%)  {bar}')

# ── Plot: Purchase Behavior Dashboard ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# Inter-purchase interval histogram (cap at 120 for readability)
cap = intervals[intervals <= 120]
axes[0].hist(cap, bins=30, color='steelblue', edgecolor='white', alpha=0.85)
axes[0].axvline(intervals.median(), color='red',    linestyle='--', linewidth=2,
                label=f'Median: {intervals.median():.0f}d')
axes[0].axvline(intervals.mean(),   color='orange', linestyle='--', linewidth=2,
                label=f'Mean: {intervals.mean():.0f}d')
axes[0].set_title('Days Between Purchases\n(capped ≤120 days)', fontweight='bold')
axes[0].set_xlabel('Days')
axes[0].set_ylabel('Count')
axes[0].legend(fontsize=9)

# Frequency bar chart (top 10)
freq_dist.head(10).plot(kind='bar', ax=axes[1], color='mediumseagreen', edgecolor='white')
axes[1].set_title('Customers by Order Count\n(top 10 values)', fontweight='bold')
axes[1].set_xlabel('Number of Orders')
axes[1].set_ylabel('Customers')
axes[1].set_xticklabels(freq_dist.head(10).index, rotation=0)

# One-time vs repeat donut
axes[2].pie(
    [one_time_count, repeat_count],
    labels=[f'One-time\n({one_time_count:,})', f'Repeat Buyer\n({repeat_count:,})'],
    colors=['#d62728', '#2ca02c'],
    autopct='%1.1f%%', startangle=90,
    wedgeprops={'linewidth': 1.5, 'edgecolor': 'white'}
)
axes[2].set_title('One-time vs Repeat Buyers', fontweight='bold')

plt.suptitle('Purchase Behavior Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'purchase_behavior.png', bbox_inches='tight')
plt.close()
print('  Saved: purchase_behavior.png')


# ═════════════════════════════════════════════════════════════════════════════
# 6. REVENUE TREND & FORECASTING
# ═════════════════════════════════════════════════════════════════════════════
print('\n[6] Revenue trend analysis...')

# Monthly aggregation
monthly = (
    order_level
    .groupby(order_level['order_date'].dt.to_period('M'))
    .agg(Revenue=('revenue', 'sum'), Orders=('order_id', 'nunique'))
    .reset_index()
)
monthly['Month_str'] = monthly['order_date'].astype(str)

# Drop tail months where data collapsed (< 100k revenue)
monthly_clean = monthly[monthly['Revenue'] > 100_000].copy()
monthly_clean['Rolling_3M']       = monthly_clean['Revenue'].rolling(3, min_periods=1).mean()
monthly_clean['MoM_Growth_pct']   = monthly_clean['Revenue'].pct_change() * 100
monthly_clean['Avg_Order_Value']  = (monthly_clean['Revenue'] / monthly_clean['Orders']).round(1)
monthly_clean['Cum_Revenue']      = monthly_clean['Revenue'].cumsum()

# New customer acquisition by month
first_orders = (
    order_level.groupby('cust_id')['order_date'].min()
               .reset_index().rename(columns={'order_date': 'first_date'})
)
new_cust_mo = (
    first_orders.groupby(first_orders['first_date'].dt.to_period('M'))
                .size().reset_index()
                .rename(columns={'first_date': 'Month', 0: 'New_Customers'})
)
new_cust_mo['Month_str'] = new_cust_mo['Month'].astype(str)
new_cust_mo = new_cust_mo[new_cust_mo['New_Customers'] > 100]

print('\n  Monthly Revenue Summary:')
print(
    monthly_clean[['Month_str', 'Revenue', 'Orders', 'MoM_Growth_pct', 'Avg_Order_Value']]
    .round(1).to_string(index=False)
)

# ── Plot: Revenue Trend Dashboard ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# Revenue bar + rolling avg
idx = range(len(monthly_clean))
axes[0, 0].bar(idx, monthly_clean['Revenue'] / 1e6, color='steelblue', alpha=0.6, label='Monthly')
axes[0, 0].plot(idx, monthly_clean['Rolling_3M'] / 1e6,
                color='red', linewidth=2.5, marker='o', label='3-Month Avg')
axes[0, 0].set_title('Monthly Revenue + 3-Month Rolling Average', fontweight='bold')
axes[0, 0].set_ylabel('Revenue (Millions)')
axes[0, 0].set_xticks(idx)
axes[0, 0].set_xticklabels(monthly_clean['Month_str'], rotation=45, ha='right')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# MoM growth rate
growth       = monthly_clean['MoM_Growth_pct'].dropna()
growth_idx   = range(len(growth))
bar_colors   = ['#2ca02c' if g > 0 else '#d62728' for g in growth]
axes[0, 1].bar(growth_idx, growth, color=bar_colors, edgecolor='white', alpha=0.85)
axes[0, 1].axhline(0, color='black', linewidth=0.8)
axes[0, 1].set_title('Month-over-Month Revenue Growth (%)', fontweight='bold')
axes[0, 1].set_ylabel('Growth (%)')
axes[0, 1].set_xticks(growth_idx)
axes[0, 1].set_xticklabels(monthly_clean['Month_str'].iloc[1:], rotation=45, ha='right')
axes[0, 1].grid(True, alpha=0.3)

# Avg Order Value trend
axes[1, 0].plot(idx, monthly_clean['Avg_Order_Value'],
                marker='s', color='darkorange', linewidth=2.5)
axes[1, 0].fill_between(idx, monthly_clean['Avg_Order_Value'], alpha=0.15, color='darkorange')
axes[1, 0].set_title('Average Order Value Over Time', fontweight='bold')
axes[1, 0].set_ylabel('Avg Order Value')
axes[1, 0].set_xticks(idx)
axes[1, 0].set_xticklabels(monthly_clean['Month_str'], rotation=45, ha='right')
axes[1, 0].grid(True, alpha=0.3)

# New customer acquisition
nc_idx = range(len(new_cust_mo))
axes[1, 1].bar(nc_idx, new_cust_mo['New_Customers'], color='mediumpurple',
               edgecolor='white', alpha=0.85)
axes[1, 1].set_title('New Customer Acquisition by Month', fontweight='bold')
axes[1, 1].set_ylabel('New Customers')
axes[1, 1].set_xticks(nc_idx)
axes[1, 1].set_xticklabels(new_cust_mo['Month_str'], rotation=45, ha='right')
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle('Revenue Trend & Forecasting Analysis', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'revenue_trend.png', bbox_inches='tight')
plt.close()
print('  Saved: revenue_trend.png')


# ═════════════════════════════════════════════════════════════════════════════
# 7. EXECUTIVE KPI DASHBOARD
# ═════════════════════════════════════════════════════════════════════════════
print('\n[7] Generating executive KPI dashboard...')

total_revenue     = customer['historical_clv'].sum()
total_customers   = len(customer)
median_clv        = customer['historical_clv'].median()
critical_pct      = (customer['churn_risk_tier'] == 'Critical').sum() / total_customers * 100
top10_rev_share   = decile_rev.loc['D10', 'Revenue_Share_pct']
avg_interval_days = intervals.mean()

print('\n  --- EXECUTIVE KPI SUMMARY -------------------------------------------')
print(f'  Total Revenue         : {total_revenue:>15,.0f}')
print(f'  Total Customers       : {total_customers:>15,}')
print(f'  Avg CLV per Customer  : {total_revenue / total_customers:>15,.1f}')
print(f'  Median CLV            : {median_clv:>15,.1f}')
print(f'  Repeat Purchase Rate  : {repeat_rate:>14.1f}%')
print(f'  Top 10% Revenue Share : {top10_rev_share:>14.1f}%')
print(f'  Critical Churn Risk   : {critical_pct:>14.1f}%  of base')
print(f'  Avg Days Btw Purchases: {avg_interval_days:>15.1f}')
print('  ---------------------------------------------------------------------')

# KPI scorecard visual
kpis = [
    ('Total Revenue',        f'{total_revenue / 1e6:.1f}M',                    '#1f77b4'),
    ('Total Customers',      f'{total_customers:,}',                            '#2ca02c'),
    ('Repeat Purchase Rate', f'{repeat_rate:.1f}%',                             '#ff7f0e'),
    ('Avg CLV / Customer',   f'{total_revenue / total_customers:,.0f}',         '#9467bd'),
    ('Top 10% Rev Share',    f'{top10_rev_share:.1f}%',                         '#d62728'),
    ('Critical Churn Risk',  f'{critical_pct:.1f}%',                            '#7f0000'),
]

fig = plt.figure(figsize=(16, 5))
gs  = gridspec.GridSpec(1, 6, figure=fig, wspace=0.08)
for i, (label, value, color) in enumerate(kpis):
    ax = fig.add_subplot(gs[i])
    ax.set_facecolor(color)
    ax.text(0.5, 0.58, value, ha='center', va='center',
            fontsize=26, fontweight='bold', color='white',
            transform=ax.transAxes)
    ax.text(0.5, 0.20, label, ha='center', va='center',
            fontsize=9.5, color='white', alpha=0.92,
            transform=ax.transAxes, wrap=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

fig.patch.set_facecolor('#1e1e2e')
plt.suptitle('Executive KPI Dashboard  ·  E-Commerce Customer Intelligence',
             fontsize=13, fontweight='bold', color='white', y=1.02)
plt.savefig(OUTPUT_DIR / 'executive_dashboard.png', bbox_inches='tight',
            facecolor=fig.get_facecolor())
plt.close()
print('  Saved: executive_dashboard.png')


# ═════════════════════════════════════════════════════════════════════════════
# 8. EXPORT RESULTS
# ═════════════════════════════════════════════════════════════════════════════
print('\n[8] Exporting results...')

customer.to_csv(OUTPUT_DIR / 'customer_profiles.csv', index=False)
risk_summary.to_csv(OUTPUT_DIR / 'churn_risk_summary.csv')
age_rev.to_csv(OUTPUT_DIR / 'demographic_revenue.csv')
decile_rev.to_csv(OUTPUT_DIR / 'clv_deciles.csv')
monthly_clean[['Month_str', 'Revenue', 'Orders', 'Rolling_3M',
               'MoM_Growth_pct', 'Avg_Order_Value']].to_csv(
    OUTPUT_DIR / 'revenue_trend.csv', index=False
)

print(f'  customer_profiles.csv    ({len(customer):,} rows) full customer-level data')
print(f'  churn_risk_summary.csv   risk tier breakdown + revenue at risk')
print(f'  demographic_revenue.csv  CLV by age group')
print(f'  clv_deciles.csv          revenue concentration by CLV decile')
print(f'  revenue_trend.csv        monthly trend + rolling avg')

print('\n' + '=' * 65)
print('  CLV & Churn Analysis complete!')
print(f'  Charts     -> {OUTPUT_DIR}/')
print(f'  CSV files  -> {OUTPUT_DIR}/')
print('=' * 65)
