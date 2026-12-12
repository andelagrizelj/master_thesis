"""
tabpfn_v3-5.py
--------------------------------------------------------------------
TabPFN-3.5 regression on sick leave duration - GPU-optimized.

TabPFN-3.5 (released 15 Sep 2026) is the new Tabular Foundation Model
from Prior Labs. It handles mixed data types natively, including text 
and datetime columns.

TabPFN:
https://github.com/PriorLabs/tabpfn
https://priorlabs.ai/tabpfn-4
https://doi.org/10.48550/arXiv.2605.13986

KEY FEATURES USED:
  - device='cuda' for GPU acceleration
  - fit_mode='fit_with_cache' for fast repeated inference[reference:1]
  - n_estimators=8 (default, most accurate)[reference:2]
  - Native handling of missing values and categorical codes
"""

import numpy as np
import pandas as pd
import os
import json
import time
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

DEVICE = 'cuda'
MODEL_PATH = 'v3.5_default'
N_ESTIMATORS = 8
FIT_MODE = 'fit_with_cache'
SEED = 42

# Results directories
RESULTS_DIR = '../results/tabpfn35'
os.makedirs(RESULTS_DIR, exist_ok=True)

np.random.seed(SEED)

# LOAD AND PREPARE DATA
def load_and_prepare_data(pickle_path='../data/df_lean_with_both_secondary.pkl', train_ratio=0.80):
    """
    Load, encode categoricals, temporal split.

    TabPFN-3.5 can handle categorical codes directly.
    We keep them as integer codes --> TabPFN treats them as categorical internally.
    """
    df = pd.read_pickle(pickle_path)
    print(f"Data loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # Keep original index for tracing back
    df = df.reset_index().rename(columns={'index': 'original_index'})

    # Encode categoricals as integer codes (TabPFN-3.5 handles these natively)
    categorical_features = ['sex', 'age_group', 'sex_age_group','body_region', 'injury_mechanism', 'rupture_type']
    for col in categorical_features:
        if col in df.columns:
            df[col] = (df[col].astype(str).fillna('Unknown')
                       .astype('category').cat.codes)

    target = 'sickLeaveWeeks'
    exclude_cols = [target, 'sickLeaveStartDate', 'original_index']
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # Temporal split
    df_sorted = df.sort_values('sickLeaveStartDate').reset_index(drop=True)
    split_idx = int(train_ratio * len(df_sorted))

    X = df_sorted[feature_cols].values.astype(np.float32)
    y = df_sorted[target].values.astype(np.float32)

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    test_metadata = df_sorted.iloc[split_idx:][[
        'original_index', 'sickLeaveStartDate', 'sickLeaveWeeks',
        'sex', 'age_group', 'sex_age_group',
        'body_region', 'injury_mechanism', 'rupture_type'
    ]].reset_index(drop=True)

    print(f"Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,} | Features: {X_train.shape[1]}")
    return X_train, X_test, y_train, y_test, feature_cols, test_metadata


# TABPFN-3.5 TRAINING — GPU-OPTIMIZED
def train_tabpfn35_gpu(X_train, y_train, X_test, y_test):
    """
    Train and evaluate TabPFN-3.5 on GPU.

    Uses:
      - device='cuda' for GPU acceleration[reference:4]
      - fit_mode='fit_with_cache' for KV-cache (faster repeated predict)[reference:5]
      - n_estimators=8 (default) for maximum accuracy[reference:6]
    """
    regressor = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5)
    regressor.set_params(
        n_estimators=N_ESTIMATORS,
        device=DEVICE,
        fit_mode=FIT_MODE,
        random_state=SEED,
    )

    print(f"\nUsing TabPFN-3.5 on device='{DEVICE}'...")
    print(f"  n_estimators  = {N_ESTIMATORS}")
    print(f"  fit_mode      = {FIT_MODE}")

    # Fit (with KV-cache this compresses the training set once)
    print("\nFitting TabPFN-3.5...")
    t0 = time.time()
    regressor.fit(X_train, y_train)
    fit_time = time.time() - t0
    print(f"Fit completed in {fit_time:.1f}s")

    # Single predict() call for all test points (much faster than per-sample)[reference:7]
    print("Predicting on test set (single batch)...")
    t0 = time.time()
    y_pred = regressor.predict(X_test)
    pred_time = time.time() - t0
    print(f"Prediction completed in {pred_time:.1f}s")

    return y_pred, fit_time, pred_time

# EVALUATION
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# SAVE RESULTS
def save_results(y_true, y_pred, metrics, config, fit_time, pred_time, feature_cols, test_metadata, results_dir=RESULTS_DIR):
    os.makedirs(results_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    np.save(os.path.join(results_dir, 'y_true.npy'), y_true)
    np.save(os.path.join(results_dir, 'y_pred.npy'), y_pred)
    np.save(os.path.join(results_dir, 'residuals.npy'), y_pred - y_true)
    test_metadata.to_parquet(os.path.join(results_dir, 'test_metadata.parquet'), index=False)

    metrics_out = {
        'mae': float(metrics['mae']),
        'rmse': float(metrics['rmse']),
        'r2': float(metrics['r2']),
        'fit_time_seconds': float(fit_time),
        'prediction_time_seconds': float(pred_time),
        'n_test_samples': int(len(y_true)),
        'timestamp': timestamp,
    }
    with open(os.path.join(results_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics_out, f, indent=2)

    config_out = dict(config)
    config_out['feature_cols'] = list(feature_cols)
    with open(os.path.join(results_dir, 'config.json'), 'w') as f:
        json.dump(config_out, f, indent=2)

    print(f"\nResults saved to {results_dir}/")


if __name__ == "__main__":
    config = {
        'model': 'TabPFN-3.5 (GPU)',
        'model_path': MODEL_PATH,
        'device': DEVICE,
        'n_estimators': N_ESTIMATORS,
        'fit_mode': FIT_MODE,
        'seed': SEED,
        'train_ratio': 0.80,
    }

    # Load data
    X_train, X_test, y_train, y_test, feature_cols, test_metadata = load_and_prepare_data(train_ratio=config['train_ratio'])

    # Train and predict on GPU
    y_pred, fit_time, pred_time = train_tabpfn35_gpu(X_train, y_train, X_test, y_test)

    # Evaluate
    mae, rmse, r2 = evaluate(y_test, y_pred)
    print("\nTabPFN-3.5 GPU Performance:")
    print(f"MAE:  {mae:.3f} weeks")
    print(f"RMSE: {rmse:.3f} weeks")
    print(f"R²:   {r2:.3f}")

    # Save
    save_results(
        y_true=y_test, y_pred=y_pred,
        metrics={'mae': mae, 'rmse': rmse, 'r2': r2},
        config=config, fit_time=fit_time, pred_time=pred_time,
        feature_cols=feature_cols, test_metadata=test_metadata,
    )

    # Comparison table
    print("Model Comparison")
    print(f"{'Model':<28} {'MAE':>10} {'RMSE':>10} {'R²':>10}")
    print(f"{'XGBoost (baseline)':<28} {3.262:>10.3f} {4.721:>10.3f} {0.388:>10.3f}")
    print(f"{'Multi-Modal NN':<28} {3.156:>10.3f} {4.680:>10.3f} {0.398:>10.3f}")
    print(f"{'TabPFN-3.5 (GPU)':<28} {mae:>10.3f} {rmse:>10.3f} {r2:>10.3f}")