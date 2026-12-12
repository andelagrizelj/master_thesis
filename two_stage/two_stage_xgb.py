"""
two_stage_xgb.py
----------------------------------------------------------------------
Two-stage modeling with XGBoost as the Stage-1 classifier.

Stage 1: XGBoost binary classifier — "Is this case >THRESHOLD_WEEKS?"
Stage 2: Reuses the NN regressors trained by two_stage_nn.py
Routing: Soft routing (weighted blend by classifier probability)

Compares against:
  - Single-model baseline
  - Two-stage with NN classifier (previous run)
  - Two-stage oracle (upper bound)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, accuracy_score, classification_report
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import os
import json

# CONFIG
THRESHOLD_WEEKS = 8.0
SEED            = 42
BATCH_SIZE      = 1024
RESULTS_DIR = '../../results/nn_two_stage_xgb'
MODELS_DIR  = '../../models'
FIGURES_DIR = '../../figures/nn_two_stage_xgb'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(SEED)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Threshold: {THRESHOLD_WEEKS} weeks")

# FEATURE GROUPS
target_col = 'sickLeaveWeeks'
date_col   = 'sickLeaveStartDate'

categorical_features = [
    'sex', 'age_group', 'sex_age_group', 'body_region', 'injury_mechanism', 'rupture_type',
]

engineered_numeric_features = [
    'age', 'severity_num', 'is_fracture', 'is_open_fracture',
    'is_surgical', 'is_burn', 'burn_thermal_num', 'burn_chemical_num',
    'has_preexisting', 'has_complication', 'is_physical_worker',
    'is_mental_worker', 'fracture_complexity_num',
]

bert_pca_features = [f'bert_pca_{i}' for i in range(64)]
vae_features      = [f'vae_diag_{i}' for i in range(32)]


# MULTI-MODAL NET (must match definition in two_stage_nn.py)
class MultiModalNet(nn.Module):
    def __init__(self, n_numeric, n_bert, n_vae, cat_cardinalities, emb_dim=8, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, emb_dim) for card in cat_cardinalities
        ])
        cat_out_dim = len(cat_cardinalities) * emb_dim
        # numerical
        self.encoder_numeric = nn.Sequential(
            nn.Linear(n_numeric, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        # categorical
        self.encoder_cat = nn.Sequential(
            nn.Linear(cat_out_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
        )
        # medBERT primary diag treatment text encoder
        self.encoder_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        )
        # VAE primary diag key encoder
        self.encoder_vae = nn.Sequential(
            nn.Linear(n_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
        )

        # 4 × 64 = 256 input to fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 4, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x_num, x_cat, x_bert, x_vae):
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(emb_list, dim=1)
        h_num  = self.encoder_numeric(x_num)
        h_cat  = self.encoder_cat(x_cat_emb)
        h_bert = self.encoder_bert(x_bert)
        h_vae  = self.encoder_vae(x_vae)
        h = torch.cat([h_num, h_cat, h_bert, h_vae], dim=1)
        return self.fusion(h).squeeze(-1)


# LOAD AND PREPARE DATA (identical to two_stage_nn.py)
print("\nLOADING DATA:")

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

print(f"Train: {len(train_df):,} | Test: {len(test_df):,}")


def extract_modalities(d):
    return {
        'numeric': d[engineered_numeric_features].values.astype(np.float32),
        'cat':     d[categorical_features].values.astype(np.int64),
        'bert':    d[bert_pca_features].values.astype(np.float32),
        'vae':     d[vae_features].values.astype(np.float32),
    }
# SPLITTING INTO TRAIN AND TEST SET
X_train = extract_modalities(train_df)
X_test  = extract_modalities(test_df)
y_train = train_df[target_col].values.astype(np.float32)
y_test  = test_df[target_col].values.astype(np.float32)

# Scaling — MUST match the scalers used when training the NN regressors
scaler_num  = StandardScaler()
scaler_bert = StandardScaler()
scaler_vae  = StandardScaler()

X_train['numeric'] = scaler_num.fit_transform(X_train['numeric']).astype(np.float32)
X_test['numeric']  = scaler_num.transform(X_test['numeric']).astype(np.float32)
X_train['bert']    = scaler_bert.fit_transform(X_train['bert']).astype(np.float32)
X_test['bert']     = scaler_bert.transform(X_test['bert']).astype(np.float32)
X_train['vae']     = scaler_vae.fit_transform(X_train['vae']).astype(np.float32)
X_test['vae']      = scaler_vae.transform(X_test['vae']).astype(np.float32)

for name in ['numeric', 'bert', 'vae']:
    X_train[name] = np.nan_to_num(X_train[name], nan=0.0, posinf=0.0, neginf=0.0)
    X_test[name]  = np.nan_to_num(X_test[name],  nan=0.0, posinf=0.0, neginf=0.0)

y_train_long = (y_train > THRESHOLD_WEEKS).astype(np.int32)
y_test_long  = (y_test  > THRESHOLD_WEEKS).astype(np.int32)

print(f"Long cases — Train: {y_train_long.sum():,} "
      f"({y_train_long.mean()*100:.1f}%) | "
      f"Test: {y_test_long.sum():,} ({y_test_long.mean()*100:.1f}%)")


# FLATTEN MULTI-MODAL DATA FOR XGBoost
# XGBoost wants a single 2D array, so we concatenate all modalities.
# This is fine for a classifier — unlike the NN, it doesn't need modality-
# specific encoders because it's just a routing signal.
def flatten(X_dict):
    return np.hstack([
        X_dict['numeric'],
        X_dict['cat'].astype(np.float32),
        X_dict['bert'],
        X_dict['vae'],
    ]).astype(np.float32)

X_train_flat = flatten(X_train)
X_test_flat  = flatten(X_test)
print(f"\nFlattened feature shape: {X_train_flat.shape}")


# TRAIN XGBOOST CLASSIFIER
print("\nSTAGE 1: TRAIN XGBoost CLASSIFIER")

# Handle class imbalance via scale_pos_weight
n_pos = int(y_train_long.sum())
n_neg = int((1 - y_train_long).sum())
scale_pos_weight = n_neg / max(n_pos, 1)
print(f"scale_pos_weight = {scale_pos_weight:.3f}")

xgb_classifier = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    scale_pos_weight=scale_pos_weight,
    random_state=SEED,
    tree_method='hist',
    eval_metric='auc',
    early_stopping_rounds=30,
    n_jobs=-1,
)

xgb_classifier.fit(
    X_train_flat, y_train_long,
    eval_set=[(X_test_flat, y_test_long)],
    verbose=False,
)

print(f"Best iteration: {xgb_classifier.best_iteration}")


# CLASSIFIER EVALUATION
classifier_probs = xgb_classifier.predict_proba(X_test_flat)[:, 1]
classifier_preds = (classifier_probs > 0.5).astype(int)

cls_auc = roc_auc_score(y_test_long, classifier_probs)
cls_acc = accuracy_score(y_test_long, classifier_preds)

print(f"\nXGBoost Classifier performance:")
print(f"  AUC:      {cls_auc:.4f}")
print(f"  Accuracy: {cls_acc:.4f}")
print(f"\nClassification report:")
print(classification_report(y_test_long, classifier_preds, target_names=['Short (≤8w)', 'Long (>8w)']))


# LOAD TRAINED NN REGRESSORS
print("\nLOADING TRAINED NN REGRESSORS:")

short_model = MultiModalNet(
    n_numeric=X_train['numeric'].shape[1],
    n_bert=X_train['bert'].shape[1],
    n_vae=X_train['vae'].shape[1],
    cat_cardinalities=cat_cardinalities,
    emb_dim=8, 
    hidden_dim=64, 
    dropout=0.2,
).to(device)
short_model.load_state_dict(
    torch.load(os.path.join(MODELS_DIR, 'two_stage_short_regressor.pt'), map_location=device)
)

long_model = MultiModalNet(
    n_numeric=X_train['numeric'].shape[1],
    n_bert=X_train['bert'].shape[1],
    n_vae=X_train['vae'].shape[1],
    cat_cardinalities=cat_cardinalities,
    emb_dim=8, 
    hidden_dim=64, 
    dropout=0.2,
).to(device)
long_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'two_stage_long_regressor.pt'), map_location=device)
)

print("Both regressors loaded from disk.")


# INFERENCE
def predict_all(model, X_dict, batch_size=BATCH_SIZE):
    model.eval()
    preds = []
    with torch.no_grad():
        n = len(X_dict['numeric'])
        for i in range(0, n, batch_size):
            sl = slice(i, i + batch_size)
            x_num  = torch.tensor(X_dict['numeric'][sl], dtype=torch.float32).to(device)
            x_cat  = torch.tensor(X_dict['cat'][sl],     dtype=torch.long).to(device)
            x_bert = torch.tensor(X_dict['bert'][sl],    dtype=torch.float32).to(device)
            x_vae  = torch.tensor(X_dict['vae'][sl],     dtype=torch.float32).to(device)
            preds.append(model(x_num, x_cat, x_bert, x_vae).cpu().numpy())
    return np.concatenate(preds)

short_preds_all = predict_all(short_model, X_test)
long_preds_all  = predict_all(long_model,  X_test)

# Soft routing with XGBoost probabilities
y_pred_soft_xgb = classifier_probs * long_preds_all + (1 - classifier_probs) * short_preds_all

# Hard routing (majority vote)
y_pred_hard_xgb = np.where(classifier_preds == 1, long_preds_all, short_preds_all)

# Oracle routing
y_pred_oracle = np.where(y_test_long == 1, long_preds_all, short_preds_all)


# EVALUATE
def metrics(y_true, y_pred):
    return {
        'mae':  float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2':   float(r2_score(y_true, y_pred)),
    }

results = {
    'single_model_baseline':  {'mae': 3.156, 'rmse': 4.680, 'r2': 0.398},
    'two_stage_NN_soft':      {'mae': 3.725, 'rmse': 5.003, 'r2': 0.312},
    'two_stage_XGB_hard':     metrics(y_test, y_pred_hard_xgb),
    'two_stage_XGB_soft':     metrics(y_test, y_pred_soft_xgb),
    'two_stage_oracle':       metrics(y_test, y_pred_oracle),
}

print("\nMODEL COMPARISON:")
print(f"{'Model':<28} {'MAE':>10} {'RMSE':>10} {'R²':>10}")
print("-" * 70)
for name, m in results.items():
    print(f"{name:<28} {m['mae']:>10.3f} {m['rmse']:>10.3f} {m['r2']:>10.3f}")
print("-" * 70)


# FEATURE IMPORTANCE (XGBoost classifier)
feature_names = (
    engineered_numeric_features
    + categorical_features
    + bert_pca_features
    + vae_features
)
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': xgb_classifier.feature_importances_,
}).sort_values('importance', ascending=False)

print("\nTop 15 features for the XGBoost classifier:")
print(importance_df.head(15).to_string(index=False))


# SAVE RESULTS
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred_soft.npy'), y_pred_soft_xgb)
np.save(os.path.join(RESULTS_DIR, 'y_pred_hard.npy'), y_pred_hard_xgb)
np.save(os.path.join(RESULTS_DIR, 'y_pred_oracle.npy'), y_pred_oracle)
np.save(os.path.join(RESULTS_DIR, 'classifier_probs.npy'), classifier_probs)
np.save(os.path.join(RESULTS_DIR, 'classifier_preds.npy'), classifier_preds)

test_metadata = test_df[[
    'sex', 'age_group', 'sex_age_group',
    'body_region', 'injury_mechanism', 'rupture_type',
    target_col, date_col,
]].reset_index(drop=True)
test_metadata['is_long_actual']    = y_test_long
test_metadata['is_long_predicted'] = classifier_preds
test_metadata['classifier_prob']   = classifier_probs
test_metadata.to_parquet(os.path.join(RESULTS_DIR, 'test_metadata.parquet'), index=False)

with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump({
        'threshold_weeks': THRESHOLD_WEEKS,
        'classifier': {
            'type': 'XGBoost',
            'auc': float(cls_auc),
            'accuracy': float(cls_acc),
            'best_iteration': int(xgb_classifier.best_iteration),
        },
        'results': {k: v for k, v in results.items()},
    }, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/")


# PLOTS
# Scatter Plot: actual vs predicted (realistic routing) duration
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

axes[0].scatter(y_test, y_pred_soft_xgb, alpha=0.1, s=3, color='steelblue')
axes[0].plot([0, 40], [0, 40], 'r--', linewidth=2)
axes[0].set_xlabel('Actual (weeks)'); axes[0].set_ylabel('Predicted (weeks)')
axes[0].set_title(f'XGB Soft Routing (MAE={results["two_stage_XGB_soft"]["mae"]:.3f})')
axes[0].set_xlim(0, 40); axes[0].set_ylim(0, 40); axes[0].grid(alpha=0.3)

# Scatter Plot: actual vs predicted (oracle routing) duration
axes[1].scatter(y_test, y_pred_oracle, alpha=0.1, s=3, color='green')
axes[1].plot([0, 40], [0, 40], 'r--', linewidth=2)
axes[1].set_xlabel('Actual (weeks)'); axes[1].set_ylabel('Predicted (weeks)')
axes[1].set_title('Oracle Routing')
axes[1].set_xlim(0, 40); axes[1].set_ylim(0, 40); axes[1].grid(alpha=0.3)

# Histogram: XGBoost classification accuracy
axes[2].hist(classifier_probs[y_test_long == 0], bins=50, alpha=0.6, label='Actual Short', color='steelblue')
axes[2].hist(classifier_probs[y_test_long == 1], bins=50, alpha=0.6, label='Actual Long', color='red')
axes[2].axvline(0.5, color='black', linestyle='--', linewidth=2)
axes[2].set_xlabel('XGBoost P(long)'); axes[2].set_ylabel('Count')
axes[2].set_title(f'XGBoost Classifier (AUC={cls_auc:.3f})')
axes[2].legend(); axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'two_stage_xgb_analysis.png'), dpi=300)
plt.show()

# SUMMARY
print("\nFINAL SUMMARY:")
print(f"XGBoost Classifier AUC: {cls_auc:.4f} (best iter: {xgb_classifier.best_iteration})")
print(f"XGBoost Classifier Acc: {cls_acc:.4f}")