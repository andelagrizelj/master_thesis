"""
analysis_model_comparisons.py
---------------------------------------------------------------------------------
Analysis and comparison of any chosen model results in this thesis

Loads saved results (y_true.npy, y_pred.npy, residuals.npy, test_metadata.parquet)
and produces:
  1. Overall metrics comparison table (MAE, RMSE, R²)
  2. Error breakdown by duration bucket (short vs long injuries)
  3. Predicted vs actual with regression slope
  4. Residual analysis
  5. Fairness breakdown by protected group
  6. Best / worst cases
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy.stats import linregress
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json

# CONFIG — All models for comparison
MODELS = {
    'Six Regressors':  'results/six_regressors_v5',
    'MoE':   '../results/moe_v5',
    'Multi-Modal NN':      'results/nn',
    'Two-Stage (realistic)': 'results/nn_two_stage',
}

FIGURES_DIR = 'figures/tabpfn'
os.makedirs(FIGURES_DIR, exist_ok=True)

# Duration buckets (weeks) for error breakdown
BUCKETS = [0, 2, 4, 6, 8, 12, 20, 40]
BUCKET_LABELS = ['0-2', '2-4', '4-6', '6-8', '8-12', '12-20', '20+']

# Load all available results
def load_results(models_dict):
    """
    Load y_true, y_pred, test_metadata for each model
    """
    loaded = {}
    for name, path in models_dict.items():
        # check if the model results exist
        if not os.path.isdir(path):
            print(f"Skipping '{name}' — directory not found: {path}")
            continue

        y_true_path = os.path.join(path, 'y_true.npy')
        y_pred_path = os.path.join(path, 'y_pred.npy')
        meta_path   = os.path.join(path, 'test_metadata.parquet')

        # handle cases where y_pred has a different name (can happen)
        if not os.path.exists(y_pred_path):
            # alternative names
            for alt in ['y_pred_soft.npy', 'y_pred_two_stage_realistic.npy']:
                alt_path = os.path.join(path, alt)
                if os.path.exists(alt_path):
                    y_pred_path = alt_path
                    break

        if not (os.path.exists(y_true_path) and os.path.exists(y_pred_path)):
            print(f"Skipping '{name}' — missing y_true.npy or y_pred.npy in {path}")
            continue

        y_true = np.load(y_true_path)
        y_pred = np.load(y_pred_path)

        meta = None
        if os.path.exists(meta_path):
            try:
                meta = pd.read_parquet(meta_path)
            except Exception as e:
                print(f"   (metadata unreadable: {e})")

        loaded[name] = {'y_true': y_true, 'y_pred': y_pred, 'meta': meta, 'path': path}
        print(f"Loaded '{name}': {len(y_true):,} test samples")

    return loaded


# OVERALL METRICS
def compute_metrics(y_true, y_pred):
    """
    calculates MAE (Mean Absolute Error), RMSE (Root Mean Squeared Error), R² and Bias
    for given true and predicted values
    """
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    bias = float((y_pred - y_true).mean())
    return mae, rmse, r2, bias

def print_overall_table(results):
    """
    prints the overall metrics results as a table and returns the dictionary with results
    """
    print("\nOVERALL METRICS:")
    print(f"{'Model':<28} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'Bias':>10}")
    print("-" * 85)

    metrics_table = {}
    for name, r in results.items():
        mae, rmse, r2, bias = compute_metrics(r['y_true'], r['y_pred'])
        metrics_table[name] = {'mae': mae, 'rmse': rmse, 'r2': r2, 'bias': bias}
        print(f"{name:<28} {mae:>10.3f} {rmse:>10.3f} {r2:>10.3f} {bias:>+10.3f}")
    
    return metrics_table

# PLOT: Bar Plot of metrics
def plot_metrics_bar(metrics_table):
    """
    Plots the MAE, RMSE and R² from the metrics table, each in a separate bar plot
    """
    names = list(metrics_table.keys())
    mae_vals  = [metrics_table[n]['mae']  for n in names]
    rmse_vals = [metrics_table[n]['rmse'] for n in names]
    r2_vals   = [metrics_table[n]['r2']   for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].barh(names, mae_vals, color='lightblue')
    axes[0].set_xlabel('MAE (weeks)')
    axes[0].set_title('Mean Absolute Error')
    axes[0].invert_yaxis()
    axes[0].grid(axis='x', alpha=0.3)
    for i, v in enumerate(mae_vals):
        axes[0].text(v + 0.02, i, f'{v:.3f}', va='center', fontsize=9)

    axes[1].barh(names, rmse_vals, color='coral')
    axes[1].set_xlabel('RMSE (weeks)')
    axes[1].set_title('Root Mean Squared Error')
    axes[1].invert_yaxis()
    axes[1].grid(axis='x', alpha=0.3)
    for i, v in enumerate(rmse_vals):
        axes[1].text(v + 0.02, i, f'{v:.3f}', va='center', fontsize=9)

    axes[2].barh(names, r2_vals, color='seagreen')
    axes[2].set_xlabel('R²')
    axes[2].set_title('R² Score')
    axes[2].invert_yaxis()
    axes[2].grid(axis='x', alpha=0.3)
    for i, v in enumerate(r2_vals):
        axes[2].text(v + 0.005, i, f'{v:.3f}', va='center', fontsize=9)

    plt.suptitle('Model Comparison — Overall Metrics', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'metrics_comparison.png'), dpi=300)
    plt.show()


# ERROR BY DURATION BUCKET
def compute_bucket_errors(results):
    """
    For each model, computes MAE per duration bucket
    Prints the MAE, Bias and Standard Deviation per bucket
    """
    print("\nERROR BY DURATION BUCKET:")

    all_bucket_stats = {}

    for name, r in results.items():
        y_true = r['y_true']
        y_pred = r['y_pred']
        residual = y_pred - y_true

        print(f"\n{name}:")
        print(f"{'Bucket':<10} {'n':>8} {'MAE':>10} {'Bias':>10} {'Std':>10}")
        print("-" * 55)

        rows = []
        for lo, hi, label in zip(BUCKETS[:-1], BUCKETS[1:], BUCKET_LABELS):
            mask = (y_true >= lo) & (y_true < hi)
            if mask.sum() == 0:
                continue
            mae  = np.abs(residual[mask]).mean()
            bias = residual[mask].mean()
            std  = residual[mask].std()
            rows.append({'bucket': label, 'n': int(mask.sum()), 'mae': mae, 'bias': bias, 'std': std})
            print(f"{label:<10} {mask.sum():>8,} {mae:>10.3f} {bias:>+10.3f} {std:>10.3f}")

        all_bucket_stats[name] = pd.DataFrame(rows)
    return all_bucket_stats

def plot_bucket_errors(all_bucket_stats):
    """
    Plots the MAE per duration bucket as a bar plot
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(BUCKET_LABELS))
    width = 0.8 / len(all_bucket_stats)

    for i, (name, df) in enumerate(all_bucket_stats.items()):
        # align to full bucket grid
        vals = [df.loc[df['bucket'] == b, 'mae'].values[0] if (df['bucket'] == b).any() else 0 for b in BUCKET_LABELS]
        offset = (i - len(all_bucket_stats) / 2 + 0.5) * width
        
        bars = ax.bar(x + offset, vals, width, label=name)
        
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f'{v:.2f}', ha='center', fontsize=8, rotation=90)
    
    ax.set_xticks(x)
    ax.set_xticklabels(BUCKET_LABELS)
    ax.set_xlabel('Actual Sick Leave Bucket (weeks)')
    ax.set_ylabel('MAE (weeks)')
    ax.set_title('Error by Duration Bucket')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'error_by_bucket.png'), dpi=300)
    plt.show()


# PREDICTED VS ACTUAL (with regression line)
def plot_pred_vs_actual(results):
    """
    Plots all samples as predicted vs actual (Scatter Plot) and the fitted regression line
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    if n == 1:
        axes = [axes]

    for ax, (name, r) in zip(axes, results.items()):
        y_true = r['y_true']
        y_pred = r['y_pred']
        slope, intercept, corr, _, _ = linregress(y_true, y_pred)

        ax.scatter(y_true, y_pred, alpha=0.1, s=3, color='steelblue')
        ax.plot([0, 40], [0, 40], 'r--', linewidth=2, label='Perfect')
        x_line = np.linspace(0, 40, 100)
        ax.plot(x_line, slope * x_line + intercept, 'g-', linewidth=2, label=f'Fit (slope={slope:.3f}, r={corr:.3f})')
        ax.set_xlabel('Actual (weeks)')
        ax.set_ylabel('Predicted (weeks)')
        ax.set_title(name, fontsize=11)
        ax.set_xlim(0, 40)
        ax.set_ylim(0, 40)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle('Predicted vs Actual', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'pred_vs_actual.png'), dpi=300)
    plt.show()


# RESIDUAL PLOTS
def plot_residuals(results):
    """
    Plots a Histogram of residual vs predicted and a scatter plot of the residual distribution
    """
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(6 * n, 10))
    if n == 1:
        axes = axes.reshape(2, 1)

    for col, (name, r) in enumerate(results.items()):
        y_true = r['y_true']
        y_pred = r['y_pred']
        residual = y_pred - y_true

        # Top: Scatter Plot - Residual vs Predicted
        axes[0, col].scatter(y_pred, residual, alpha=0.1, s=3, color='lightblue')
        axes[0, col].axhline(0, color='red', linestyle='--', linewidth=2)
        axes[0, col].set_xlabel('Predicted (weeks)')
        axes[0, col].set_ylabel('Residual (pred − actual)')
        axes[0, col].set_title(f'{name}\nResidual vs Predicted')
        axes[0, col].grid(alpha=0.3)

        # Bottom: Histogram - Residual distribution
        axes[1, col].hist(residual, bins=80, color='lightblue', alpha=0.7)
        axes[1, col].axvline(0, color='red', linestyle='--', linewidth=2)
        axes[1, col].axvline(residual.mean(), color='orange', linestyle='--', linewidth=2, label=f'Mean = {residual.mean():+.3f}')
        axes[1, col].set_xlabel('Residual (weeks)')
        axes[1, col].set_ylabel('Count')
        axes[1, col].set_title('Residual Distribution')
        axes[1, col].legend()
        axes[1, col].grid(alpha=0.3)

    plt.suptitle('Residual Analysis', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, 'residuals.png'), dpi=300)
    plt.show()


# FAIRNESS BY PROTECTED GROUP
def analyze_by_protected_group(results, group_col='sex_age_group'):
    """
    Prints errors in given protected groups
    """
    print(f"\nERROR BY {group_col.upper()}:")

    for name, r in results.items():
        if r['meta'] is None or group_col not in r['meta'].columns:
            print(f"\n--- {name}: {group_col} not available ---")
            continue

        meta = r['meta'].copy()
        meta['y_true'] = r['y_true']
        meta['y_pred'] = r['y_pred']
        meta['residual'] = meta['y_pred'] - meta['y_true']
        meta['abs_error'] = np.abs(meta['residual'])

        stats = meta.groupby(group_col).agg(
            n=('residual', 'count'),
            mae=('abs_error', 'mean'),
            bias=('residual', 'mean'),
        ).round(3).sort_values('mae', ascending=False)

        print(f"\n{name}:")
        print(stats.to_string())


# BEST / WORST CASES PER MODEL
def analyze_best_worst_cases(results, n=5):
    """
    Prints real cases from the data based on their error (largest=worst and smallest=best cases)
    """
    print(f"\nBEST / WORST CASES PER MODEL (top {n}):")

    for name, r in results.items():
        y_true = r['y_true']
        y_pred = r['y_pred']
        residual = y_pred - y_true
        abs_err = np.abs(residual)

        print(f"\n--- {name} ---")

        # Worst cases (largest absolute errors)
        worst_idx = np.argsort(abs_err)[-n:][::-1]
        print(f"Largest errors:")
        for i in worst_idx:
            print(f"  actual={y_true[i]:.2f}  pred={y_pred[i]:.2f}  "
                  f"error={residual[i]:+.2f}")

        # Best cases (smallest absolute errors, non-zero actual)
        best_idx = np.argsort(abs_err)[:n]
        print(f"Smallest errors:")
        for i in best_idx:
            print(f"  actual={y_true[i]:.2f}  pred={y_pred[i]:.2f}  "
                  f"error={residual[i]:+.2f}")


# SAVE SUMMARY
def save_summary(metrics_table, all_bucket_stats, results_dir='results/analysis'):
    """
    Saves the whole analysis in three .csv files in the results directory:
        - overall_metrics.csv (metrics table with MAE, RMSE, R², Bias of all models in this comparison)
        - bucket_errors_modelName.csv (duration bucket errors per model)
        - predictions_modelName.csv (true values and predictions used in this analysis per model)
    """
    os.makedirs(results_dir, exist_ok=True)

    # Overall metrics
    summary_df = pd.DataFrame(metrics_table).T
    summary_df.index.name = 'model'
    summary_df.to_csv(os.path.join(results_dir, 'overall_metrics.csv'))

    # Bucket errors
    for name, df in all_bucket_stats.items():
        safe_name = name.replace(' ', '_').replace('/', '_')
        df.to_csv(os.path.join(results_dir, f'bucket_errors_{safe_name}.csv'), index=False)

    # Full table with predictions
    for name, r in results.items():
        if r['meta'] is None:
            continue
        meta = r['meta'].copy()
        meta['y_true'] = r['y_true']
        meta['y_pred'] = r['y_pred']
        meta['residual'] = meta['y_pred'] - meta['y_true']
        safe_name = name.replace(' ', '_').replace('/', '_')
        meta.to_csv(os.path.join(results_dir, f'predictions_{safe_name}.csv'), index=False)

    print(f"\nSummary saved to {results_dir}/")


if __name__ == "__main__":
    print("Loading results...")
    results = load_results(MODELS)

    if not results:
        print("\nNo results found. Check MODELS dict paths.")
        raise SystemExit(1)

    # 1. Overall metrics
    metrics_table = print_overall_table(results)
    plot_metrics_bar(metrics_table)

    # 2. Error by bucket
    all_bucket_stats = compute_bucket_errors(results)
    plot_bucket_errors(all_bucket_stats)

    # 3. Predicted vs actual
    plot_pred_vs_actual(results)

    # 4. Residuals
    plot_residuals(results)

    # 5. Fairness
    analyze_by_protected_group(results, group_col='sex_age_group')

    # 6. Best / worst cases
    analyze_best_worst_cases(results, n=5)

    # 7. Save
    save_summary(metrics_table, all_bucket_stats)

    print("\nAnalysis complete. Check 'figures/analysis/' and 'results/analysis/'.")