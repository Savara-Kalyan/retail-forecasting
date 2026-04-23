import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')

VIZ_DIR = os.path.join(os.path.dirname(__file__), '..', 'visualizations')
os.makedirs(VIZ_DIR, exist_ok=True)
plt.rcParams.update({'figure.dpi': 120, 'font.size': 11})


def _save(name):
    path = os.path.join(VIZ_DIR, f'{name}.png')
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"  Saved -> visualizations/{name}.png")


def plot_sales_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df['sales'], bins=60, color='steelblue', edgecolor='white')
    axes[0].set_title('Sales Distribution')
    axes[0].set_xlabel('Sales')
    axes[0].set_ylabel('Frequency')
    stats.probplot(df['sales'], plot=axes[1])
    axes[1].set_title('Q-Q Plot of Sales')
    plt.suptitle('Univariate Analysis - Sales', fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save('01_sales_distribution')


def plot_orders_distribution(df):
    if 'num_orders' not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df['num_orders'], bins=50, color='coral', edgecolor='white')
    ax.set_title('Distribution of Number of Orders')
    ax.set_xlabel('Number of Orders')
    plt.tight_layout()
    _save('02_orders_distribution')


def plot_time_series(df):
    daily   = df.groupby('date')['sales'].sum()
    weekly  = daily.resample('W').sum()
    monthly = daily.resample('M').sum()

    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    axes[0].plot(daily.index, daily.values, lw=0.8, color='steelblue')
    axes[0].set_title('Daily Total Sales')
    axes[1].plot(weekly.index, weekly.values, color='darkorange', lw=1.2)
    axes[1].set_title('Weekly Total Sales')
    axes[2].bar(monthly.index, monthly.values, color='teal', width=20)
    axes[2].set_title('Monthly Total Sales')

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.tick_params(axis='x', rotation=30)

    plt.suptitle('Time Series Analysis', fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save('03_time_series')


def plot_seasonality(df):
    month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    month_avg = df.groupby('month')['sales'].mean()
    axes[0].bar([month_names[m-1] for m in month_avg.index], month_avg.values, color='steelblue')
    axes[0].set_title('Avg Sales by Month')
    axes[0].tick_params(axis='x', rotation=45)

    dow_avg = df.groupby('day_of_week')['sales'].mean()
    axes[1].bar(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], dow_avg.values, color='coral')
    axes[1].set_title('Avg Sales by Day of Week')

    q_avg = df.groupby('quarter')['sales'].mean()
    axes[2].bar([f'Q{q}' for q in q_avg.index], q_avg.values, color='teal')
    axes[2].set_title('Avg Sales by Quarter')

    plt.suptitle('Seasonality Analysis', fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save('04_seasonality')


def plot_categorical_analysis(df):
    cat_cols = [c for c in ['store_type', 'location_type', 'region_code'] if c in df.columns]
    fig, axes = plt.subplots(1, len(cat_cols), figsize=(7 * len(cat_cols), 6))
    if len(cat_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cat_cols):
        order = df.groupby(col)['sales'].median().sort_values(ascending=False).index
        sns.boxplot(data=df, x=col, y='sales', order=order, palette='viridis', ax=ax)
        ax.set_title(f'Sales by {col.replace("_", " ").title()}')
    plt.suptitle('Sales by Category', fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save('05_categorical_analysis')


def plot_correlation_heatmap(df):
    num_df = df.select_dtypes(include=[np.number]).drop(columns=['store_id'], errors='ignore')
    corr = num_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, linewidths=0.5, ax=ax, annot_kws={'size': 9})
    ax.set_title('Correlation Heatmap', fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save('06_correlation_heatmap')


def plot_discount_impact(df):
    df = df.copy()
    df['disc_label'] = df['discount'].map({0: 'No Discount', 1: 'Discount'})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    sns.boxplot(data=df, x='disc_label', y='sales', palette=['tomato', 'seagreen'], ax=axes[0])
    axes[0].set_title('Sales: Discount vs No Discount')
    avg = df.groupby('disc_label')['sales'].mean()
    axes[1].bar(avg.index, avg.values, color=['tomato', 'seagreen'])
    axes[1].set_title('Mean Sales: Discount vs No Discount')
    for i, val in enumerate(avg.values):
        axes[1].text(i, val * 1.01, f'{val:,.0f}', ha='center', fontsize=10)
    plt.suptitle('Discount Impact on Sales', fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save('07_discount_impact')


def plot_holiday_impact(df):
    df = df.copy()
    df['hol_label'] = df['holiday'].map({0: 'Regular Day', 1: 'Holiday'})
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    sns.boxplot(data=df, x='hol_label', y='sales', palette=['steelblue', 'gold'], ax=axes[0])
    axes[0].set_title('Sales: Holiday vs Regular')
    avg = df.groupby('hol_label')['sales'].mean()
    axes[1].bar(avg.index, avg.values, color=['steelblue', 'gold'])
    axes[1].set_title('Mean Sales: Holiday vs Regular')
    for i, val in enumerate(avg.values):
        axes[1].text(i, val * 1.01, f'{val:,.0f}', ha='center', fontsize=10)
    plt.suptitle('Holiday Impact on Sales', fontsize=13, fontweight='bold')
    plt.tight_layout()
    _save('08_holiday_impact')


def plot_orders_vs_sales(df):
    if 'num_orders' not in df.columns:
        return
    sample = df.sample(min(5000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(sample['num_orders'], sample['sales'],
                    c=sample['discount'], cmap='RdYlGn', alpha=0.45, s=12)
    plt.colorbar(sc, ax=ax, label='Discount (1=Yes)')
    ax.set_xlabel('Number of Orders')
    ax.set_ylabel('Sales')
    ax.set_title('Orders vs Sales')
    plt.tight_layout()
    _save('09_orders_vs_sales')


def hypothesis_tests(df):
    print("\n" + "=" * 55)
    print("HYPOTHESIS TESTING")
    print("=" * 55)

    d1, d0 = df[df['discount'] == 1]['sales'], df[df['discount'] == 0]['sales']
    t, p = stats.ttest_ind(d1, d0, equal_var=False)
    print(f"\n1. Discount (Welch t-test)")
    print(f"   Mean w/ Discount  : {d1.mean():,.2f}")
    print(f"   Mean w/o Discount : {d0.mean():,.2f}")
    print(f"   t={t:.4f}, p={p:.4e} -> {'Significant' if p < 0.05 else 'Not significant'}")

    h1, h0 = df[df['holiday'] == 1]['sales'], df[df['holiday'] == 0]['sales']
    t, p = stats.ttest_ind(h1, h0, equal_var=False)
    print(f"\n2. Holiday (Welch t-test)")
    print(f"   Mean on Holidays : {h1.mean():,.2f}")
    print(f"   Mean on Regular  : {h0.mean():,.2f}")
    print(f"   t={t:.4f}, p={p:.4e} -> {'Significant' if p < 0.05 else 'Not significant'}")

    groups = [g['sales'].values for _, g in df.groupby('store_type')]
    f, p = stats.f_oneway(*groups)
    print(f"\n3. Store Types (ANOVA): F={f:.4f}, p={p:.4e} -> {'Significant' if p < 0.05 else 'Not significant'}")

    groups = [g['sales'].values for _, g in df.groupby('region_code')]
    h, p = stats.kruskal(*groups)
    print(f"\n4. Regions (Kruskal-Wallis): H={h:.4f}, p={p:.4e} -> {'Significant' if p < 0.05 else 'Not significant'}")

    if 'num_orders' in df.columns:
        rp, pp = stats.pearsonr(df['num_orders'], df['sales'])
        rs, ps = stats.spearmanr(df['num_orders'], df['sales'])
        print(f"\n5. Orders vs Sales: Pearson r={rp:.4f} (p={pp:.4e}), Spearman r={rs:.4f}")

    print("=" * 55)


def run_full_eda(df):
    print(f"\nRunning EDA on {df.shape[0]:,} rows...")
    plot_sales_distribution(df)
    plot_orders_distribution(df)
    plot_time_series(df)
    plot_seasonality(df)
    plot_categorical_analysis(df)
    plot_correlation_heatmap(df)
    plot_discount_impact(df)
    plot_holiday_impact(df)
    plot_orders_vs_sales(df)
    hypothesis_tests(df)
    print("\nEDA complete.")
