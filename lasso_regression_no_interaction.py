"""
lasso_regression_no_interaction.py
----------------------------------------------------------------------------------------
Ablation test: Lasso WITHOUT the 5 diagnosis x severity interaction features.

Purpose:
Compare directly against the Lasso with interaction features (3.324 MAE, 158 features).

Uses the SAME data file, only the feature list differs.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os
import json

# CONFIG
SEED = 42
RESULTS_DIR = '../results/lasso_no_interactions'
os.makedirs(RESULTS_DIR, exist_ok=True)
np.random.seed(SEED)


# LOADING DATA
print("Loading data...")
df = pd.read_pickle('../data/df_lean_with_interactions.pkl')
print(f"Data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

date_col = 'sickLeaveStartDate'
target_col = 'sickLeaveWeeks'
df_sorted = df.sort_values(date_col).reset_index(drop=True)
split_idx = int(0.8 * len(df_sorted))
train_df = df_sorted.iloc[:split_idx].copy()
test_df  = df_sorted.iloc[split_idx:].copy()
print(f"Train: {len(train_df):,} | Test: {len(test_df):,}")


# ----------------------------------------------------------------------------
categorical_features = ['sex', 'age_group', 'sex_age_group','body_region', 'rupture_type', 'injury_mechanism']

# only the 13 ORIGINAL engineered features (no interactions)
engineered_numeric_features = [
    'age', 'severity_num', 'is_fracture', 'is_open_fracture',
    'is_surgical', 'is_burn', 'burn_thermal_num', 'burn_chemical_num',
    'has_preexisting', 'has_complication', 'is_physical_worker',
    'is_mental_worker', 'fracture_complexity_num',
    # NOTE: The 5 interaction features are excluded on purpose:
    # 'diag_sev_target_enc',
    # 'diagnosis_root_target_enc',
    # 'severity_within_diag_rank',
    # 'diag_severity_spread',
    # 'severity_x_spread',
]

bert_pca_features = [f'bert_pca_{i}' for i in range(64)]
vae_features      = [f'vae_diag_{i}' for i in range(32)]

all_numeric = engineered_numeric_features + bert_pca_features + vae_features

print(f"\nNumeric features: {len(all_numeric)} (was 18 with interactions, now 13)")
print(f"Categorical features: {len(categorical_features)}")


# PREPARE X AND y
X_train = train_df[all_numeric + categorical_features].copy()
X_test  = test_df[all_numeric + categorical_features].copy()
y_train = train_df[target_col].values.astype(float)
y_test  = test_df[target_col].values.astype(float)

for col in categorical_features:
    X_train[col] = X_train[col].astype(str).fillna('Unknown')
    X_test[col]  = X_test[col].astype(str).fillna('Unknown')

for col in all_numeric:
    X_train[col] = X_train[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_test[col]  = X_test[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)


# PREPROCESSING + LASSO PIPELINE
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), all_numeric),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features),
    ]
)

model = Pipeline([
    ('preprocessor', preprocessor),
    ('lasso', LassoCV(
        alphas=np.logspace(-4, 2, 50),
        cv=5,
        max_iter=10000,
        random_state=SEED,
        n_jobs=-1,
    ))
])

print("\nFitting LassoCV (no interactions)...")
model.fit(X_train, y_train)
print("Fit complete")


# EVALUATE
y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)
bias = (y_pred - y_test).mean()

print("\nLASSO (NO INTERACTIONS) (Test Set Performance):")
print(f"  MAE:  {mae:.3f} weeks")
print(f"  RMSE: {rmse:.3f} weeks")
print(f"  R²:   {r2:.3f}")
print(f"  Bias: {bias:+.3f} weeks")
print(f"  Optimal Alpha (from CV): {model.named_steps['lasso'].alpha_:.6f}")


# FEATURE IMPORTANCE
num_names = all_numeric
cat_encoder = model.named_steps['preprocessor'].named_transformers_['cat']
cat_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
all_feature_names = num_names + cat_names

coefs = model.named_steps['lasso'].coef_

coef_df = pd.DataFrame({
    'feature': all_feature_names,
    'coefficient': coefs,
    'abs_coef': np.abs(coefs),
}).sort_values('abs_coef', ascending=False)

n_total = len(coef_df)
n_survived = int((coef_df['coefficient'] != 0).sum())
n_dropped = n_total - n_survived

print("\nFEATURE SELECTION:")
print(f"Total features:     {n_total}")
print(f"Survived:  {n_survived} ({n_survived/n_total*100:.1f}%)")
print(f"Dropped:   {n_dropped} ({n_dropped/n_total*100:.1f}%)")

print(f"\nTop 20 surviving features:")
print(f"{'Rank':>5} {'Feature':<40} {'Coef':>10}")
print("-" * 58)
for i, row in enumerate(coef_df[coef_df['coefficient'] != 0].head(20).itertuples(), 1):
    print(f"{i:>5} {row.feature:<40} {row.coefficient:>+10.3f}")


# DIRECT COEFFICIENT COMPARISON
print("\nCOEFFICIENT COMPARISON: WITH vs WITHOUT interactions:")

# Coefficients from the previous Lasso WITH interactions
coefs_with = {
    'diag_sev_target_enc': +2.389,
    'vae_diag_10': -1.789,
    'vae_diag_23': -1.574,
    'age_group_65+': -1.315,
    'injury_mechanism_Fracture/Tear': +0.988,
    'injury_mechanism_Luxation': +0.819,
    'age': +0.670,
    'severity_within_diag_rank': +0.538,
    'rupture_type_Total': +0.537,
    'injury_mechanism_Thermal/Chemical': -0.520,
    'injury_mechanism_Amputation': -0.508,
    'diagnosis_root_target_enc': +0.451,
    'is_fracture': -0.420,
    'rupture_type_Partial': -0.411,
}

coefs_without = dict(zip(coef_df['feature'], coef_df['coefficient']))

print(f"\n{'Feature':<40} {'With':>10} {'Without':>10} {'Δ':>10}")
print("-" * 75)
for feat, coef_with in coefs_with.items():
    coef_wo = coefs_without.get(feat, None)
    if coef_wo is None:
        continue
    delta = coef_wo - coef_with
    print(f"{feat:<40} {coef_with:>+10.3f} {coef_wo:>+10.3f} {delta:>+10.3f}")
print("-" * 75)


# PER FAMILY ANALYSIS (BERT, VAE, categorical, numerical)
def family(f):
    if f.startswith('bert_pca_'): return 'BERT PCA'
    if f.startswith('vae_diag_'): return 'VAE'
    if f in ['age','severity_num','is_fracture','is_open_fracture',
             'is_surgical','is_burn','burn_thermal_num','burn_chemical_num',
             'has_preexisting','has_complication','is_physical_worker',
             'is_mental_worker','fracture_complexity_num']:
        return 'Engineered'
    if any(f.startswith(cat + '_') or f == cat for cat in categorical_features):
        return 'Categorical'
    return 'Other'

coef_df['family'] = coef_df['feature'].apply(family)
survived_by_family = (coef_df[coef_df['coefficient'] != 0]
                       .groupby('family')
                       .agg(n_survived=('feature', 'count'),
                            mean_abs_coef=('abs_coef', 'mean'))
                       .round(3))
total_by_family = coef_df.groupby('family').size().rename('n_total')
survived_by_family = survived_by_family.join(total_by_family)
survived_by_family['pct_survived'] = (
    survived_by_family['n_survived'] / survived_by_family['n_total'] * 100
).round(1)

print("\nSURVIVING FEATURES BY FAMILY:")
print(survived_by_family)


# OVERALL COMPARISON
print("\nOVERALL COMPARISON:")
comparison = {
    'Weller (baseline)':        {'mae': 3.586, 'rmse': 5.394, 'r2': 0.200},
    'XGBoost':                  {'mae': 3.262, 'rmse': 4.721, 'r2': 0.388},
    'Single-Model NN':          {'mae': 3.156, 'rmse': 4.680, 'r2': 0.398},
    'Shared-Backbone MoE':      {'mae': 3.143, 'rmse': 4.685, 'r2': 0.397},
    '6 Regressors (v1)':        {'mae': 3.111, 'rmse': 4.702, 'r2': 0.393},
    '6 Regressors (v2)':        {'mae': 3.117, 'rmse': 4.703, 'r2': 0.393},
    'Lasso (WITH interactions)':{'mae': 3.324, 'rmse': 4.790, 'r2': 0.370},
    'Lasso (NO interactions)':  {'mae': mae,  'rmse': rmse,  'r2': r2},
}

# VISUALIZATION
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar Plot: Top 20 features without interactions
ax = axes[0]
top20 = coef_df[coef_df['coefficient'] != 0].head(20).iloc[::-1]
colors = ['steelblue' if c > 0 else 'coral' for c in top20['coefficient']]
ax.barh(top20['feature'], top20['coefficient'], color=colors, alpha=0.8)
ax.axvline(0, color='black', linewidth=0.5)
ax.set_xlabel('Lasso Coefficient (standardized features)')
ax.set_title(f'Top 20 Features (NO interactions)\n({n_survived}/{n_total} survived)')
ax.grid(axis='x', alpha=0.3)

# Bar Plot: Lasso vs other models
ax = axes[1]
names = list(comparison.keys())
maes = [m['mae'] for m in comparison.values()]
colors = ['gray'] * (len(names) - 1) + ['green']
bars = ax.barh(names, maes, color=colors, alpha=0.8)
for bar, m in zip(bars, maes):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2, f'{m:.3f}', va='center', fontsize=9)
ax.set_xlabel('MAE (weeks)')
ax.set_title('Lasso (no interactions) vs All Models')
ax.grid(axis='x', alpha=0.3)
ax.invert_yaxis()

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'lasso_ablation.png'), dpi=300)
plt.show()


# SAVE
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred.npy'), y_pred)
coef_df.to_csv(os.path.join(RESULTS_DIR, 'coefficients.csv'), index=False)

with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump({
        'lasso_no_int': {'mae': float(mae), 'rmse': float(rmse), 'r2': float(r2),
                         'bias': float(bias),
                         'alpha': float(model.named_steps['lasso'].alpha_),
                         'n_survived': int(n_survived),
                         'n_total': int(n_total)},
        'comparison': comparison,
        'families': survived_by_family.to_dict(),
    }, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/")