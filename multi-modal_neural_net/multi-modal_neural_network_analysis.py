"""
multi-modal_neural_network_analysis.py
----------------------------------------------------------------------------
Prediction accuracy visualizations for the Multi-Modal Neural Network. This script can
also be used for other neural models, only files needed are y_true.npy, y_pred.npy,
residuals.npy, test_metadata.parquet

Loads saved predictions + metadata and produces four plots:
  1. Predicted vs Actual scatter plot
  2. Residual plots (vs predicted + distribution)
  3. Error by sick-leave duration bucket
  4. Calibration plot

Requires: ./results/nn/y_true.npy, y_pred.npy, residuals.npy, test_metadata.parquet
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy.stats import linregress
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# CONFIG
RESULTS_DIR = '../../results/nn'
FIGURES_DIR = '../../figures/nn'
os.makedirs(FIGURES_DIR, exist_ok=True)

# LOAD SAVED RESULTS
print("Loading saved predictions...")
y_true = np.load(os.path.join(RESULTS_DIR, 'y_true.npy'))
y_pred = np.load(os.path.join(RESULTS_DIR, 'y_pred.npy'))
residuals = np.load(os.path.join(RESULTS_DIR, 'residuals.npy'))
meta = pd.read_parquet(os.path.join(RESULTS_DIR, 'test_metadata.parquet'))

# Sanity checks
assert len(y_true) == len(y_pred) == len(residuals) == len(meta), \
    "Length mismatch between predictions and metadata"
print(f"Loaded {len(y_true):,} predictions")


# Scatter Plot: predicted vs actual
fig, ax = plt.subplots(figsize=(8, 8))

ax.scatter(y_true, y_pred, alpha=0.1, s=3, color='steelblue')
ax.plot([0, 40], [0, 40], 'r--', linewidth=2, label='Perfect prediction')

slope, intercept, r_value, _, _ = linregress(y_true, y_pred)
x_line = np.linspace(0, 40, 100)
ax.plot(x_line, slope * x_line + intercept, 'g-', linewidth=2, label=f'Regression (slope={slope:.3f}, r={r_value:.3f})')

ax.set_xlabel('Actual Sick Leave (weeks)')
ax.set_ylabel('Predicted Sick Leave (weeks)')
ax.set_title('Predicted vs Actual — Multi-Modal NN')
ax.set_xlim(0, 40); ax.set_ylim(0, 40)
ax.legend(loc='upper left')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'pred_vs_actual.png'), dpi=300)
plt.show()

# Scatter Plot: Residuals
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].scatter(y_pred, residuals, alpha=0.1, s=3, color='steelblue')
axes[0].axhline(0, color='red', linestyle='--', linewidth=2)
axes[0].set_xlabel('Predicted Sick Leave (weeks)')
axes[0].set_ylabel('Residual (Predicted − Actual)')
axes[0].set_title('Residual vs Predicted')
axes[0].grid(alpha=0.3)

axes[1].hist(residuals, bins=80, color='steelblue', alpha=0.7, edgecolor='black')
axes[1].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero bias')
axes[1].axvline(residuals.mean(), color='orange', linestyle='--', linewidth=2, label=f'Mean = {residuals.mean():+.3f}')
axes[1].set_xlabel('Residual (weeks)')
axes[1].set_ylabel('Count')
axes[1].set_title('Residual Distribution')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'residuals.png'), dpi=300)
plt.show()

print(f"\nMean residual:   {residuals.mean():+.3f} weeks")
print(f"Median residual: {np.median(residuals):+.3f} weeks")
print(f"Std residual:    {residuals.std():.3f} weeks")


# Bar Plot: Errors by duration bucket
bins = [0, 2, 4, 6, 8, 12, 20, 40]
labels = ['0-2', '2-4', '4-6', '6-8', '8-12', '12-20', '20+']
buckets = pd.cut(y_true, bins=bins, labels=labels)

bucket_df = pd.DataFrame({'bucket': buckets, 'abs_error': np.abs(residuals)})
bucket_stats = bucket_df.groupby('bucket', observed=True).agg(
    mae=('abs_error', 'mean'),
    count=('abs_error', 'count'),
).round(3)

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(bucket_stats.index.astype(str), bucket_stats['mae'], color='steelblue', edgecolor='black', alpha=0.8)

for bar, mae_, count in zip(bars, bucket_stats['mae'], bucket_stats['count']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f'{mae_:.2f}\n(n={count})', ha='center', fontsize=9)

ax.set_xlabel('Actual Sick Leave Bucket (weeks)')
ax.set_ylabel('Mean Absolute Error (weeks)')
ax.set_title('Model Error by Sick Leave Duration')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'error_by_duration.png'), dpi=300)
plt.show()

print("\nError by duration bucket:")
print(bucket_stats.to_string())

# Calibration Plot
pred_bins = pd.qcut(y_pred, q=10, duplicates='drop')
calib = pd.DataFrame({
    'pred_bin': pred_bins, 'y_true': y_true, 'y_pred': y_pred
}).groupby('pred_bin', observed=True).agg(
    mean_pred=('y_pred', 'mean'),
    mean_true=('y_true', 'mean'),
    count=('y_true', 'count'),
).reset_index()

fig, ax = plt.subplots(figsize=(8, 8))
ax.plot(calib['mean_pred'], calib['mean_true'], 'o-', color='steelblue', linewidth=2, markersize=10)
ax.plot([0, 25], [0, 25], 'r--', linewidth=2, label='Perfect calibration')

for _, row in calib.iterrows():
    ax.annotate(f"n={int(row['count'])}",
                (row['mean_pred'], row['mean_true']),
                fontsize=8, xytext=(5, 5), textcoords='offset points')

ax.set_xlabel('Mean Predicted (weeks)')
ax.set_ylabel('Mean Actual (weeks)')
ax.set_title('Calibration: Predicted vs Actual by Decile')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'calibration.png'), dpi=300)
plt.show()


# SUMMARY
mae  = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2   = r2_score(y_true, y_pred)

print("\nSUMMARY:")

print(f"MAE:              {mae:.3f} weeks")
print(f"RMSE:             {rmse:.3f} weeks")
print(f"R²:               {r2:.3f}")
print(f"Mean residual:    {residuals.mean():+.3f} weeks (bias)")
print(f"Slope (pred vs actual): {slope:.3f}")
print(f"\nFigures saved to: {FIGURES_DIR}/")