"""
reference_models_tiers.py
--------------------------------------------------------------------------------------------------------
Trains the three reference models (Lasso, Random Forest, XGBoost) twice:

- Tier "standard" : engineered tabular features only (18 numeric + 5 categorical)
- Tier "full": engineered tabular features + every representation used by the neural models
               (64 MedBERT-PCA + 32 diagnosis-VAE + 32 secondary-BERT + 32 secondary-VAE) 
                --> the identical input matrix the MoE/6-regressor models see

The original reference models were trained on different feature sets, so the
comparison "neural vs reference" confounded architecture with inputs. With both
tiers, the architecture question can be answered at fixed features.

Everything else is held constant: same temporal 80/20 split, same test rows,
same preprocessing convention (one-hot for categoricals, scaling only for Lasso).

Output: 
    - one folder per (tier, model) under results/reference_models_tiers/:
    y_pred.npy, y_true.npy, metrics.json, test_metadata.parquet, feature_importances.csv (RF / XGB only)
    + combined summary.csv at the top level

Use examples:
    python reference_models_tiers.py
    python reference_models_tiers.py --models lasso xgb --tiers full
"""
import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# CONFIG
DATA_PATH = '../data/df_lean_with_both_secondary.pkl'
OUT_ROOT = 'results/reference_models_tiers'
TARGET = 'sickLeaveWeeks'
DATE_COL = 'sickLeaveStartDate'
TEST_FRACTION = 0.20
SEED = 42
CANONICAL_Y = 'results/moe_v5/y_true.npy'

# all numerical features
BASE_NUMERIC = [
    'age', 'severity_num', 'is_fracture', 'is_open_fracture',
    'is_surgical', 'is_burn', 'burn_thermal_num', 'burn_chemical_num',
    'has_preexisting', 'has_complication', 'is_physical_worker',
    'is_mental_worker', 'fracture_complexity_num',
    'diag_sev_target_enc', 'diagnosis_root_target_enc',
    'severity_within_diag_rank', 'diag_severity_spread', 'severity_x_spread',
]

BASE_CAT = ['sex', 'age_group', 'sex_age_group', 'body_region', 'rupture_type']

# text and code embeddings
EMBEDDINGS = (
    [f'bert_pca_{i}' for i in range(64)]
    + [f'vae_diag_{i}' for i in range(32)]
    + [f'sec_bert_{i}' for i in range(32)]
    + [f'sec_vae_{i}' for i in range(32)]
)

# standard and full tiers of features
TIERS = {
    'standard': BASE_NUMERIC + BASE_CAT,
    'full': BASE_NUMERIC + BASE_CAT + EMBEDDINGS,
}

# parameters for XGBoost
XGB_PARAMS = dict(
    n_estimators=300, learning_rate=0.05, max_depth=5, subsample=0.6,
    colsample_bytree=0.9, reg_lambda=10.0, reg_alpha=0.1, min_child_weight=3,
    gamma=0.1, tree_method='hist', random_state=SEED, n_jobs=-1,
)


# DATA
def load_data():
    df = pd.read_pickle(DATA_PATH)

    split = int((1 - TEST_FRACTION) * len(df))
    train, test = df.iloc[:split], df.iloc[split:]

    y_tr = train[TARGET].values.astype(np.float64)
    y_te = test[TARGET].values.astype(np.float64)
    return train, test, y_tr, y_te

def make_preprocessor(numeric, categorical, scale):
    """
    Median imputation fitted on the training rows only.
    It is applied identically to both tiers, so they can be compared.
    """
    steps = [('imputer', SimpleImputer(strategy='median'))]
    if scale:
        steps.append(('scaler', StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ('num', Pipeline(steps), numeric),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
        ],
        remainder='drop',
        verbose_feature_names_out=False,
    )

def metrics(y, p):
    """
    Calculates all metrics for comparison: MAE, RMSE, R2, Bias, Recall..
    """
    r = p - y
    long_mask = y > 21
    return {
        'n': int(len(y)),
        'MAE': float(np.abs(r).mean()),
        'RMSE': float(np.sqrt((r ** 2).mean())),
        'R2': float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        'bias': float(r.mean()),
        'within2w': float((np.abs(r) <= 2).mean() * 100),
        'long_MAE': float(np.abs(r[long_mask]).mean()) if long_mask.any() else float('nan'),
        'long_bias': float(r[long_mask].mean()) if long_mask.any() else float('nan'),
        'recall12': float((p[y >= 12] >= 12).mean() * 100) if (y >= 12).any() else float('nan'),
        'pred_max': float(p.max()),
        'n_pred_gt20': int((p > 20).sum()),
    }


# MODELS
def fit_model(name, X_tr, y_tr, X_te):
    """
    Fit one reference model on already-transformed matrices.
    """
    # set up reference model parameters
    if name == 'lasso':
        model = LassoCV(cv=3, random_state=SEED, n_jobs=-1, max_iter=5000)
    elif name == 'rf':
        model = RandomForestRegressor(
            n_estimators=100, max_depth=15, random_state=SEED, n_jobs=-1)
    elif name == 'xgb':
        from xgboost import XGBRegressor
        model = XGBRegressor(**XGB_PARAMS)
    else:
        raise ValueError(name)

    t0 = time.time()
    model.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    pred = model.predict(X_te)
    return model, pred, elapsed

def feature_table(model, names, top_n=30):
    """
    Feature importances (RF/XGB) or absolute coefficients (Lasso).
    """
    if hasattr(model, 'feature_importances_'):
        vals = model.feature_importances_
        label = 'importance'
    elif hasattr(model, 'coef_'):
        vals = np.abs(model.coef_)
        label = 'abs_coef'
    else:
        return None
    order = np.argsort(-vals)[:top_n]
    return pd.DataFrame({'feature': np.asarray(names)[order], label: vals[order]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['lasso', 'rf', 'xgb'], choices=['lasso', 'rf', 'xgb'])
    ap.add_argument('--tiers', nargs='+', default=['standard', 'full'], choices=['standard', 'full'])
    ap.add_argument('--outdir', default=OUT_ROOT)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    
    train, test, y_tr, y_te = load_data()
    print(f'train {len(train):,} | test {len(test):,}')

    canonical = np.load(CANONICAL_Y) if os.path.exists(CANONICAL_Y) else None
    if canonical is not None and not args.quick:
        if len(canonical) != len(y_te) or not np.allclose(canonical, y_te, atol=0.01):
            raise SystemExit('Test targets do not match the canonical test split — aborting.')

    meta = test[['sex', 'age_group', 'sex_age_group', 'body_region', 'injury_mechanism', 'rupture_type', TARGET, DATE_COL]].reset_index(drop=True)

    summary = []
    for tier in args.tiers:
        cols = TIERS[tier]
        missing = [c for c in cols if c not in train.columns]
        if missing:
            raise SystemExit(f'{tier}: missing columns {missing[:5]}')

        numeric = [c for c in cols if c not in BASE_CAT]
        categorical = [c for c in cols if c in BASE_CAT]
        print(f'\ntier "{tier}": {len(cols)} raw features ({len(numeric)} numeric + {len(categorical)} categorical)')

        for name in args.models:
            # true for lasso
            scale = (name == 'lasso')

            pre = make_preprocessor(numeric, categorical, scale=scale)

            X_tr = pre.fit_transform(train[cols])
            X_te = pre.transform(test[cols])
            X_tr = np.asarray(X_tr, dtype=np.float32)
            X_te = np.asarray(X_te, dtype=np.float32)
            
            n_bad = int(np.isnan(X_tr).sum() + np.isnan(X_te).sum() + np.isinf(X_tr).sum() + np.isinf(X_te).sum())
            if n_bad:
                print(f'(sanitised {n_bad} non-finite values)', end=' ')
                X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
                X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
            names = pre.get_feature_names_out()

            print(f'  {name}: matrix {X_tr.shape[1]} columns ...', end=' ', flush=True)
            model, pred, secs = fit_model(name, X_tr, y_tr, X_te)
            m = metrics(y_te, pred)
            print(f'MAE {m["MAE"]:.3f} | {secs:.0f}s')

            run = f'{tier}_{name}'
            d = os.path.join(args.outdir, run)
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, 'y_pred.npy'), pred.astype(np.float32))
            np.save(os.path.join(d, 'y_true.npy'), y_te.astype(np.float32))
            meta.to_parquet(os.path.join(d, 'test_metadata.parquet'), index=False)

            run_info = {
                'model': name, 'tier': tier, 'run': run,
                'n_features_raw': len(cols), 'n_features_matrix': int(X_tr.shape[1]),
                'n_train': int(len(train)), 'n_test': int(len(test)),
                'target': TARGET, 'seed': SEED,
                'timestamp': datetime.now().isoformat(timespec='seconds'),
                'runtime_seconds': round(secs, 1),
                'params': ({'alpha': float(model.alpha_)} if name == 'lasso'
                           else XGB_PARAMS if name == 'xgb'
                           else {'n_estimators': 100, 'max_depth': 15}),
                'metrics': m,
            }
            with open(os.path.join(d, 'metrics.json'), 'w') as f:
                json.dump(run_info, f, indent=2)

            ft = feature_table(model, names)
            # save feature importances
            if ft is not None:
                ft.to_csv(os.path.join(d, 'feature_importances.csv'), index=False)

            summary.append({'run': run, 'tier': tier, 'model': name, 'n_features': len(cols), **m, 'seconds': round(secs, 1)})

    sdf = pd.DataFrame(summary).sort_values('MAE')
    sdf.to_csv(os.path.join(args.outdir, 'summary.csv'), index=False)

    print('\nREFERENCE MODEL BY FEATURE TIER:')
    print(f"{'run':<18}{'features':>10}{'MAE':>9}{'RMSE':>9}{'R2':>8}{'bias':>9}{'±2w':>7}{'long MAE':>10}{'recall12':>10}")
    print('-' * 92)
    for _, r in sdf.iterrows():
        print(f"{r.run:<18}{r.n_features:>10}{r.MAE:>9.3f}{r.RMSE:>9.3f}{r.R2:>8.3f}{r.bias:>+9.3f}{r.within2w:>6.1f}%{r.long_MAE:>10.2f}{r.recall12:>9.1f}%")
    print(f'\nSaved under {args.outdir}/')

if __name__ == '__main__':
    main()
