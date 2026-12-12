"""
lasso_regression.py
-----------------------------------------------------------------------
Lasso regression as reference model for sick leave prediction.

Purpose:
  1. Establish the best-possible LINEAR model as a comparison point
  2. Reveal which features carry independent signal (feature selection)
  3. Quantify how much of the prediction is nonlinear vs linear

Uses LassoCV to auto-tune the alpha (penalty strength) via internal CV.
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
RESULTS_DIR = '../results/lasso'
os.makedirs(RESULTS_DIR, exist_ok=True)
np.random.seed(SEED)

# LOAD DATA
print("Loading data...")
df = pd.read_pickle('../data/df_lean_with_interactions.pkl')
print(f"Data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# Temporal split (same as all other models)
date_col = 'sickLeaveStartDate'
target_col = 'sickLeaveWeeks'
df_sorted = df.sort_values(date_col).reset_index(drop=True)
split_idx = int(0.8 * len(df_sorted))
train_df = df_sorted.iloc[:split_idx].copy()
test_df  = df_sorted.iloc[split_idx:].copy()
print(f"Train: {len(train_df):,} | Test: {len(test_df):,}")


# 2. DEFINE FEATURE GROUPS
categorical_features = ['sex', 'age_group', 'sex_age_group','body_region', 'rupture_type', 'injury_mechanism',]

engineered_numeric_features = [
    'age', 'severity_num', 'is_fracture', 'is_open_fracture',
    'is_surgical', 'is_burn', 'burn_thermal_num', 'burn_chemical_num',
    'has_preexisting', 'has_complication', 'is_physical_worker',
    'is_mental_worker', 'fracture_complexity_num',
    'diag_sev_target_enc',
    'diagnosis_root_target_enc',
    'severity_within_diag_rank',
    'diag_severity_spread',
    'severity_x_spread',
]

bert_pca_features = [f'bert_pca_{i}' for i in range(64)]
vae_features      = [f'vae_diag_{i}' for i in range(32)]

all_numeric = engineered_numeric_features + bert_pca_features + vae_features

print(f"Numeric features: {len(all_numeric)}")
print(f"Categorical features: {len(categorical_features)}")

# 3. PREPARE X AND y
X_train = train_df[all_numeric + categorical_features].copy()
X_test  = test_df[all_numeric + categorical_features].copy()
y_train = train_df[target_col].values.astype(float)
y_test  = test_df[target_col].values.astype(float)

# Convert categoricals to strings for OneHotEncoder
for col in categorical_features:
    X_train[col] = X_train[col].astype(str).fillna('Unknown')
    X_test[col]  = X_test[col].astype(str).fillna('Unknown')

# Replace any remaining NaN/Inf in numeric features with 0
for col in all_numeric:
    X_train[col] = X_train[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_test[col]  = X_test[col].replace([np.inf, -np.inf], np.nan).fillna(0.0)


# 4. BUILD PREPROCESSING + LASSO PIPELINE
# CRITICAL: Lasso requires standardized features (L1 penalty is scale-sensitive)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), all_numeric),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
         categorical_features),
    ]
)

# LassoCV automatically tries a grid of alphas via internal cross-validation
model = Pipeline([
    ('preprocessor', preprocessor),
    ('lasso', LassoCV(
        alphas=np.logspace(-4, 2, 50), # 50 values from 1e-4 to 1e2
        cv=5, # 5-fold internal CV
        max_iter=10000,
        random_state=SEED,
        n_jobs=-1,
        verbose=1,
    ))
])

print("\nFitting LassoCV (this may take 1-2 minutes)...")
model.fit(X_train, y_train)
print("Fit complete")


# EVALUATE
y_pred = model.predict(X_test)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)
bias = (y_pred - y_test).mean()

print("\nLASSO REGRESSION (Test Set Performance):")
print(f"  MAE:  {mae:.3f} weeks")
print(f"  RMSE: {rmse:.3f} weeks")
print(f"  R²:   {r2:.3f}")
print(f"  Bias: {bias:+.3f} weeks")
print(f"  Optimal α (from CV): {model.named_steps['lasso'].alpha_:.6f}")


# FEATURE SELECTION ANALYSIS
# Recover feature names from the preprocessor
num_names = all_numeric
cat_encoder = model.named_steps['preprocessor'].named_transformers_['cat']
cat_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
all_feature_names = num_names + cat_names

# Coefficients (already on standardized scale because preprocessor standardized them)
coefs = model.named_steps['lasso'].coef_

# importance dataframe
coef_df = pd.DataFrame({
    'feature': all_feature_names,
    'coefficient': coefs,
    'abs_coef': np.abs(coefs),
}).sort_values('abs_coef', ascending=False)

# Count survived vs dropped features
n_total = len(coef_df)
n_survived = int((coef_df['coefficient'] != 0).sum())
n_dropped = n_total - n_survived

print("\nFEATURE SELECTION RESULTS:")
print(f"Total features:     {n_total}")
print(f"Survived:  {n_survived} ({n_survived/n_total*100:.1f}%)")
print(f"Dropped:   {n_dropped} ({n_dropped/n_total*100:.1f}%)")

print(f"\nTop 30 surviving features by abs(coefficient):")
print(f"{'Rank':>5} {'Feature':<35} {'Coef':>10} {'|Coef|':>10}")
print("-" * 65)
top30 = coef_df[coef_df['coefficient'] != 0].head(30)
for i, row in enumerate(top30.itertuples(), 1):
    print(f"{i:>5} {row.feature:<35} {row.coefficient:>+10.3f} {row.abs_coef:>10.3f}")

# Breakdown by feature family
print("SURVIVING FEATURES BY FAMILY")

def family(f):
    if f.startswith('bert_pca_'):
        return 'BERT PCA'
    if f.startswith('vae_diag_'):
        return 'VAE'
    if f in ['age','severity_num','is_fracture','is_open_fracture',
             'is_surgical','is_burn','burn_thermal_num','burn_chemical_num',
             'has_preexisting','has_complication','is_physical_worker',
             'is_mental_worker','fracture_complexity_num']:
        return 'Engineered'
    if f.startswith(('diag_sev_','diagnosis_root_','severity_within_',
                     'diag_severity_','severity_x_')):
        return 'Interactions'
    if any(f.startswith(cat + '_') or f == cat for cat in categorical_features):
        return 'Categorical'
    return 'Other'

coef_df['family'] = coef_df['feature'].apply(family)
survived_by_family = (coef_df[coef_df['coefficient'] != 0]
                       .groupby('family')
                       .agg(n_survived=('feature', 'count'), mean_abs_coef=('abs_coef', 'mean'))
                       .round(3))

total_by_family = coef_df.groupby('family').size().rename('n_total')

survived_by_family = survived_by_family.join(total_by_family)
survived_by_family['pct_survived'] = (survived_by_family['n_survived'] / survived_by_family['n_total'] * 100).round(1)
print(survived_by_family)


# COMPARISON WITH EXISTING MODELS
print("\nCOMPARISON WITH EXISTING MODELS:")

comparison = {
    'Weller (baseline)':      {'mae': 3.586, 'rmse': 5.394, 'r2': 0.200},
    'XGBoost':                {'mae': 3.262, 'rmse': 4.721, 'r2': 0.388},
    'Single-Model NN':        {'mae': 3.156, 'rmse': 4.680, 'r2': 0.398},
    'Shared-Backbone MoE':    {'mae': 3.143, 'rmse': 4.685, 'r2': 0.397},
    'Two-Stage (Fix #1)':     {'mae': 3.182, 'rmse': 4.711, 'r2': 0.391},
    '6 Regressors (v1)':      {'mae': 3.111, 'rmse': 4.702, 'r2': 0.393},
    '6 Regressors (v2)':      {'mae': 3.117, 'rmse': 4.703, 'r2': 0.393},
    'Lasso (this run)':       {'mae': mae,  'rmse': rmse,  'r2': r2},
}

print(f"\n{'Model':<30} {'MAE':>10} {'RMSE':>10} {'R²':>10}")
print("-" * 70)
for name, m in comparison.items():
    print(f"{name:<30} {m['mae']:>10.3f} {m['rmse']:>10.3f} {m['r2']:>10.3f}")
print("-" * 70)



# PER-MECHANISM LASSO PERFORMANCE
print("\nLASSO MAE BY MECHANISM (where linearity works, where it doesn't):")

mech_test = test_df['injury_mechanism'].astype(str).values
print(f"{'Mechanism':<26} {'n':>6} {'Lasso MAE':>12} {'NN MAE':>10} {'delta':>10}")
print("-" * 70)

# NOTE: HARD CODED!
nn_maes = {
    'Amputation': 4.079,
    'Fracture/Tear': 4.123,
    'Luxation': 4.829,
    'Other': 2.618,
    'Soft Tissue/Contusion': 2.596,
    'Thermal/Chemical': 2.068,
}

for mech in sorted(nn_maes.keys()):
    mask = mech_test == mech
    if mask.sum() < 10:
        continue
    lasso_mae = mean_absolute_error(y_test[mask], y_pred[mask])
    nn_mae = nn_maes[mech]
    print(f"{mech:<26} {mask.sum():>6,} {lasso_mae:>12.3f} {nn_mae:>10.3f} {lasso_mae - nn_mae:>+10.3f}")
print("-" * 70)
print("\n--> where NN beats Lasso by most, that's where nonlinearity brings the most gain")


# VISUALIZE
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar Plot: Top 20 features by abs(coefficient)
ax = axes[0]
top20 = coef_df[coef_df['coefficient'] != 0].head(20).iloc[::-1]
colors = ['steelblue' if c > 0 else 'coral' for c in top20['coefficient']]
ax.barh(top20['feature'], top20['coefficient'], color=colors, alpha=0.8)
ax.axvline(0, color='black', linewidth=0.5)
ax.set_xlabel('Lasso Coefficient (standardized features)')
ax.set_title(f'Top 20 Surviving Features\n({n_survived}/{n_total} survived)')
ax.grid(axis='x', alpha=0.3)

# Bar Plot: Model comparison
ax = axes[1]
names = list(comparison.keys())
maes = [m['mae'] for m in comparison.values()]
colors = ['gray'] * (len(names) - 1) + ['green']
bars = ax.barh(names, maes, color=colors, alpha=0.8)
for bar, m in zip(bars, maes):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2, f'{m:.3f}', va='center', fontsize=9)

ax.set_xlabel('MAE (weeks)')
ax.set_title('Lasso vs All Other Models')
ax.grid(axis='x', alpha=0.3)
ax.invert_yaxis()

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'lasso_analysis.png'), dpi=300)
plt.show()


# SAVE
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred.npy'), y_pred)
coef_df.to_csv(os.path.join(RESULTS_DIR, 'coefficients.csv'), index=False)

with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump({
        'lasso': {'mae': float(mae), 'rmse': float(rmse), 'r2': float(r2),
                  'bias': float(bias),
                  'alpha': float(model.named_steps['lasso'].alpha_),
                  'n_survived': int(n_survived),
                  'n_total': int(n_total)},
        'comparison': comparison,
        'families': survived_by_family.to_dict(),
    }, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/")
print(f"   - y_true.npy, y_pred.npy")
print(f"   - coefficients.csv (all features + coefficients)")
print(f"   - metrics.json")
print(f"   - lasso_analysis.png")