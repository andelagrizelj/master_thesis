"""
two_stage_routing_analysis.py
---------------------------------------------------------------------------
Compare six routing strategies for the two-stage model.

Loads trained classifier + short/long regressors, generates predictions on
the test set, then tests different routing rules against the ground truth.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os

# CONFIG
THRESHOLD_WEEKS = 8.0
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS_DIR = '../models'
RESULTS_DIR = '../results/nn_two_stage_routing'
os.makedirs(RESULTS_DIR, exist_ok=True)
np.random.seed(SEED)

# FEATURE GROUPS
target_col = 'sickLeaveWeeks'
date_col   = 'sickLeaveStartDate'

categorical_features = ['sex', 'age_group', 'sex_age_group', 'body_region', 'injury_mechanism', 'rupture_type']
engineered_numeric_features = [
    'age', 'severity_num', 'is_fracture', 'is_open_fracture',
    'is_surgical', 'is_burn', 'burn_thermal_num', 'burn_chemical_num',
    'has_preexisting', 'has_complication', 'is_physical_worker',
    'is_mental_worker', 'fracture_complexity_num',
]
bert_pca_features = [f'bert_pca_{i}' for i in range(64)]
vae_features      = [f'vae_diag_{i}' for i in range(32)]


# MULTI-MODAL NET
class MultiModalNet(nn.Module):
    def __init__(self, n_numeric, n_bert, n_vae, cat_cardinalities, emb_dim=8, hidden_dim=64, dropout=0.2):
        super().__init__()
        
        # SHARED ENCODERS
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, emb_dim) for card in cat_cardinalities
        ])
        cat_out_dim = len(cat_cardinalities) * emb_dim
        # numerical
        self.encoder_numeric = nn.Sequential(
            nn.Linear(n_numeric, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # categorical
        self.encoder_cat = nn.Sequential(
            nn.Linear(cat_out_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        # medBERT primary diag
        self.encoder_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # VAE primary code
        self.encoder_vae = nn.Sequential(
            nn.Linear(n_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
         # SHARED FUSION layer (4 x 64 = 256)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1))

    def forward(self, x_num, x_cat, x_bert, x_vae):
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(emb_list, dim=1)
        h_num  = self.encoder_numeric(x_num)
        h_cat  = self.encoder_cat(x_cat_emb)
        h_bert = self.encoder_bert(x_bert)
        h_vae  = self.encoder_vae(x_vae)
        h = torch.cat([h_num, h_cat, h_bert, h_vae], dim=1)
        return self.fusion(h).squeeze(-1)


# LOAD DATA
print("\nLoading data...")
df = pd.read_pickle('../../data/df_lean_for_models.pkl')
df_sorted = df.sort_values(date_col).reset_index(drop=True)
split_idx = int(0.8 * len(df_sorted))
train_df = df_sorted.iloc[:split_idx].copy()
test_df  = df_sorted.iloc[split_idx:].copy()

for col in categorical_features:
    full_col = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
    categories = sorted(full_col.unique())
    cat_map = {cat: i for i, cat in enumerate(categories)}
    train_df[col] = train_df[col].astype(str).map(cat_map).astype('int64')
    test_df[col]  = test_df[col].astype(str).map(cat_map).astype('int64')

cat_cardinalities = []
for col in categorical_features:
    n_train = int(train_df[col].max()) + 1
    n_test  = int(test_df[col].max()) + 1
    cat_cardinalities.append(max(n_train, n_test))


def extract(d):
    return {
        'numeric': d[engineered_numeric_features].values.astype(np.float32),
        'cat':     d[categorical_features].values.astype(np.int64),
        'bert':    d[bert_pca_features].values.astype(np.float32),
        'vae':     d[vae_features].values.astype(np.float32),
    }

# SPLITTING INTO TRAIN AND TEST SET
X_train = extract(train_df)
X_test  = extract(test_df)
y_train = train_df[target_col].values.astype(np.float32)
y_test  = test_df[target_col].values.astype(np.float32)

# Scaling (must match training)
scaler_num  = StandardScaler()
scaler_bert = StandardScaler()
scaler_vae  = StandardScaler()

X_train['numeric'] = scaler_num.fit_transform(X_train['numeric']).astype(np.float32)
X_test['numeric']  = scaler_num.transform(X_test['numeric']).astype(np.float32)
X_train['bert'] = scaler_bert.fit_transform(X_train['bert']).astype(np.float32)
X_test['bert']  = scaler_bert.transform(X_test['bert']).astype(np.float32)
X_train['vae'] = scaler_vae.fit_transform(X_train['vae']).astype(np.float32)
X_test['vae']  = scaler_vae.transform(X_test['vae']).astype(np.float32)

for name in ['numeric', 'bert', 'vae']:
    X_train[name] = np.nan_to_num(X_train[name], nan=0.0)
    X_test[name]  = np.nan_to_num(X_test[name], nan=0.0)

print(f"Train: {len(y_train):,} | Test: {len(y_test):,}")


# HELPER FUNC FOR INFERENCE
def predict_all(model, X_dict, batch_size=1024):
    model.eval()
    preds = []
    with torch.no_grad():
        n = len(X_dict['numeric'])
        for i in range(0, n, batch_size):
            sl = slice(i, i + batch_size)
            x_num  = torch.tensor(X_dict['numeric'][sl], dtype=torch.float32).to(DEVICE)
            x_cat  = torch.tensor(X_dict['cat'][sl],     dtype=torch.long).to(DEVICE)
            x_bert = torch.tensor(X_dict['bert'][sl],    dtype=torch.float32).to(DEVICE)
            x_vae  = torch.tensor(X_dict['vae'][sl],     dtype=torch.float32).to(DEVICE)
            preds.append(model(x_num, x_cat, x_bert, x_vae).cpu().numpy())
    return np.concatenate(preds)


# LOAD MODELS
print("\nLoading trained models...")

classifier = MultiModalNet(
    n_numeric=13, 
    n_bert=64, 
    n_vae=32,
    cat_cardinalities=cat_cardinalities,
    emb_dim=8, 
    hidden_dim=64, 
    dropout=0.2,
).to(DEVICE)
classifier.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'two_stage_classifier.pt'), map_location=DEVICE))

short_model = MultiModalNet(
    n_numeric=13, 
    n_bert=64, 
    n_vae=32,
    cat_cardinalities=cat_cardinalities,
    emb_dim=8, 
    hidden_dim=64, 
    dropout=0.2,
).to(DEVICE)
short_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'two_stage_short_regressor.pt'), map_location=DEVICE))

long_model = MultiModalNet(
    n_numeric=13, 
    n_bert=64, 
    n_vae=32,
    cat_cardinalities=cat_cardinalities,
    emb_dim=8, 
    hidden_dim=64, 
    dropout=0.2,
).to(DEVICE)
long_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'two_stage_long_regressor.pt'), map_location=DEVICE))

print("Models loaded")


# PREDICT ON TRAINING + TEST SETS
print("\nGenerating predictions...")

def get_predictions(X_dict):
    p_logits = predict_all(classifier, X_dict)
    p = 1 / (1 + np.exp(-p_logits))
    y_s = predict_all(short_model, X_dict)
    y_l = predict_all(long_model, X_dict)
    return p, y_s, y_l

# Training set — for fitting meta-model
p_train, y_short_train, y_long_train = get_predictions(X_train)
# Test set — for evaluation
p_test, y_short_test, y_long_test = get_predictions(X_test)

print(f"Training predictions: short mean={y_short_train.mean():.2f}, long mean={y_long_train.mean():.2f}")
print(f"Test predictions: short mean={y_short_test.mean():.2f}, long mean={y_long_test.mean():.2f}")


# ROUTING STRATEGIES
def metrics(y_true, y_pred, name):
    return {
        'strategy': name,
        'mae':  float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2':   float(r2_score(y_true, y_pred)),
        'bias': float((y_pred - y_true).mean()),
    }


results = []

# Baseline 1: Short regressor only
results.append(metrics(y_test, y_short_test, 'Short Regressor Only'))

# Baseline 2: Long regressor only
results.append(metrics(y_test, y_long_test, 'Long Regressor Only'))

# Baseline 3: Soft routing
y_soft = p_test * y_long_test + (1 - p_test) * y_short_test
results.append(metrics(y_test, y_soft, 'Soft Routing (baseline)'))

# Baseline 4: Hard routing
y_hard = np.where(p_test > 0.5, y_long_test, y_short_test)
results.append(metrics(y_test, y_hard, 'Hard Routing (baseline)'))

# Strategy 3: In-range weighting
y_short_safe = np.maximum(y_short_test, 0)
w_short = 1.0 / (1.0 + np.maximum(0, y_short_safe - 8.0)) * (1 - p_test)
w_long  = 1.0 / (1.0 + np.maximum(0, 8.0 - y_long_test)) * p_test
total_w = w_short + w_long + 1e-8
y_inrange = (w_short * y_short_test + w_long * y_long_test) / total_w
results.append(metrics(y_test, y_inrange, 'In-Range Weighting'))

# Strategy 4: Boundary-distance routing
y_boundary = np.where(
    (y_short_test < 6) & (p_test < 0.5), y_short_test,
    np.where((y_long_test > 10) & (p_test > 0.5), y_long_test, p_test * y_long_test + (1 - p_test) * y_short_test)
)
results.append(metrics(y_test, y_boundary, 'Boundary-Distance Routing'))

# Strategy 5: Median of three
y_classifier_implied = p_test * 15.0 + (1 - p_test) * 3.0
y_median = np.median(np.column_stack([y_short_test, y_long_test, y_classifier_implied]), axis=1)
results.append(metrics(y_test, y_median, 'Median of Three'))

# Strategy 6: Ridge stacking (fit on training predictions)
X_meta_train = np.column_stack([y_short_train, y_long_train, p_train])
X_meta_test  = np.column_stack([y_short_test,  y_long_test,  p_test])

from sklearn.preprocessing import StandardScaler as MetaScaler
meta_scaler = MetaScaler()
X_meta_train_scaled = meta_scaler.fit_transform(X_meta_train)
X_meta_test_scaled  = meta_scaler.transform(X_meta_test)
ridge = Ridge(alpha=10.0, fit_intercept=True).fit(X_meta_train_scaled, y_train)
y_stack_ridge = ridge.predict(X_meta_test_scaled)

#ridge = Ridge(alpha=1.0, fit_intercept=True).fit(X_meta_train, y_train)
#y_stack_ridge = ridge.predict(X_meta_test)
results.append(metrics(y_test, y_stack_ridge, 'Stacking (Ridge)'))

# Strategy 7: Ridge stacking with interactions
X_meta_train_v2 = np.column_stack([
    y_short_train, y_long_train, p_train,
    y_short_train * p_train,
    y_long_train * p_train,
    y_short_train * y_long_train,
    np.abs(y_short_train - y_long_train),
])

X_meta_test_v2 = np.column_stack([
    y_short_test, y_long_test, p_test,
    y_short_test * p_test,
    y_long_test * p_test,
    y_short_test * y_long_test,
    np.abs(y_short_test - y_long_test),
])
ridge_v2 = Ridge(alpha=1.0).fit(X_meta_train_v2, y_train)
y_stack_v2 = ridge_v2.predict(X_meta_test_v2)
results.append(metrics(y_test, y_stack_v2, 'Stacking (Ridge + Interactions)'))

# Strategy 8: XGBoost stacking
try:
    from xgboost import XGBRegressor
    xgb_meta = XGBRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        subsample=0.8, colsample_bytree=0.8, n_jobs=1,
        tree_method='hist', random_state=SEED, verbosity=0,
    )
    xgb_meta.fit(X_meta_train_v2, y_train)
    y_stack_xgb = xgb_meta.predict(X_meta_test_v2)
    
    results.append(metrics(y_test, y_stack_xgb, 'Stacking (XGBoost)'))

except Exception as e:
    print(f"XGBoost stacking skipped: {e}")


# RESULTS
print("\nROUTING STRATEGY COMPARISON:")
print(f"{'Strategy':<35} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'Bias':>10}")
print("-" * 90)
for r in results:
    print(f"{r['strategy']:<35} {r['mae']:>10.3f} {r['rmse']:>10.3f} "
          f"{r['r2']:>10.3f} {r['bias']:>+10.3f}")


# Reference: best single model
print(f"\n{'Reference: Multi-Modal NN (single model)':<35} {3.156:>10.3f} {4.680:>10.3f} {0.398:>10.3f} {0.043:>+10.3f}")


# DISAGREEMENT ANALYSIS
disagreement = np.abs(y_short_test - y_long_test)

print("\nDISAGREEMENT ANALYSIS:")

print(f"Disagreement stats (weeks):")
print(f"  Mean:   {disagreement.mean():.2f}")
print(f"  Median: {np.median(disagreement):.2f}")
print(f"  Max:    {disagreement.max():.2f}")

print(f"\nAccuracy by disagreement bucket:")
print(f"{'Disagreement':<20} {'n':>8} {'Short MAE':>12} {'Long MAE':>12} {'Soft MAE':>12}")
print("-" * 70)

for lo, hi in [(0, 1), (1, 3), (3, 5), (5, 10), (10, 100)]:
    mask = (disagreement >= lo) & (disagreement < hi)
    if mask.sum() == 0:
        continue
    
    mae_s = np.abs(y_short_test[mask] - y_test[mask]).mean()
    mae_l = np.abs(y_long_test[mask]  - y_test[mask]).mean()
    mae_soft = np.abs(y_soft[mask] - y_test[mask]).mean()
    
    print(f"{lo}–{hi} weeks{' ' * 8} {mask.sum():>8,} {mae_s:>12.3f} {mae_l:>12.3f} {mae_soft:>12.3f}")


# PLOT
strategies = [r['strategy'] for r in results]
maes = [r['mae'] for r in results]

# Bar Plot: Routing comparison
fig, ax = plt.subplots(figsize=(12, 7))
colors = ['gray' if 'baseline' in s.lower() else 'lightblue' for s in strategies]

# Highlight the best-performing strategy in green
best_idx = int(np.argmin(maes))
colors[best_idx] = 'green'

bars = ax.barh(strategies, maes, color=colors, alpha=0.85)
for bar, mae in zip(bars, maes):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2, f'{mae:.3f}', va='center', fontsize=10)

ax.axvline(x=3.156, color='red', linestyle='--', linewidth=2, label='Multi-Modal NN (best single model)')

ax.set_xlabel('MAE (weeks)')
ax.set_title('Routing Strategy Comparison')
ax.legend(loc='lower right')
ax.grid(axis='x', alpha=0.3)
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'routing_comparison.png'), dpi=300)
plt.show()

print(f"\nResults saved to {RESULTS_DIR}/")




# RANDOM CLASSIFIER BASELINE
print("\nRANDOM CLASSIFIER BASELINE:")

rng = np.random.RandomState(42)

# Strategy 1: Fixed p = 0.5 (the BEST possible random classifier)
y_rand_05 = 0.5 * y_long_test + 0.5 * y_short_test
results.append(metrics(y_test, y_rand_05, 'Random (p=0.5 fixed)'))

# Strategy 2: p = base rate (fraction of long cases in test set)
base_rate = float((y_test > THRESHOLD_WEEKS).mean())
y_rand_base = base_rate * y_long_test + (1 - base_rate) * y_short_test
results.append(metrics(y_test, y_rand_base, f'Random (p={base_rate:.2f} base rate)'))

# Strategy 3: Always short (equivalent to p=0)
results.append(metrics(y_test, y_short_test, 'Random (p=0, always short)'))

# Strategy 4: Always long (equivalent to p=1)
results.append(metrics(y_test, y_long_test, 'Random (p=1, always long)'))


# TRAINED vs RANDOM CLASSIFIER — DIRECT COMPARISON
print("\nTRAINED vs RANDOM CLASSIFIER COMPARISON:")

# Recompute the trained-classifier soft-routing metrics for clarity
mae_trained = float(mean_absolute_error(y_test, y_soft))
mae_random_05 = float(mean_absolute_error(y_test, y_rand_05))
mae_base_rate = float(mean_absolute_error(y_test, y_rand_base))

print(f"\n{'Classifier':<40} {'MAE':>10} {'Δ vs Random(p=0.5)':>20}")
print("-" * 75)
print(f"{'Trained (AUC 0.836) — soft routing':<40} {mae_trained:>10.3f} {mae_random_05 - mae_trained:>+20.3f}")
print(f"{'Random p=0.5 (best random)':<40} {mae_random_05:>10.3f} {0.0:>+20.3f}")
print(f"{'Random p=base_rate ({base_rate:.2f})':<40} {mae_base_rate:>10.3f} {mae_random_05 - mae_base_rate:>+20.3f}")

improvement = mae_random_05 - mae_trained
pct_improvement = improvement / mae_random_05 * 100
print(f"Imporvement: {improvement:.3f} weeks ({pct_improvement:.1f}%)")