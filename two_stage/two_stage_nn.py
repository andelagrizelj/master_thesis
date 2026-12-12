"""
two_stage_nn.py
----------------------------------------------------------------
Two-stage modeling for sick leave prediction.
The Multi-Modal Neural Network uses 4 modalities: numerical, 
categorical, medBERT embeddings for primary diag treatment text, 
VAE for primary diag keys

Stage 1: Binary classifier — "Is this case >THRESHOLD_WEEKS?"
Stage 2: Two specialized regressors — short cases vs long cases
Routing: Classifier decides which regressor to use at test time.

Script reports three sets of metrics:
  1. Baseline single-model NN (from previous run)
  2. Two-stage REALISTIC (uses classifier routing — deployable)
  3. Two-stage ORACLE (uses true label routing — upper bound)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score, accuracy_score, classification_report
import matplotlib.pyplot as plt
import time
import os
import joblib
import json

# CONFIG
THRESHOLD_WEEKS = 8.0 # Cases > this are long-term injuries
BATCH_SIZE      = 512
N_EPOCHS        = 100
PATIENCE        = 25
LR              = 1e-3
WEIGHT_DECAY    = 1e-4
DROPOUT         = 0.2
HIDDEN_DIM      = 64
EMB_DIM         = 8
SEED            = 42

RESULTS_DIR = '../../results/nn_two_stage'
MODELS_DIR  = '../../models'
FIGURES_DIR = '../../figures/nn_two_stage'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Reproducibility
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.backends.mps.is_available():
    torch.mps.manual_seed(SEED)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Threshold: {THRESHOLD_WEEKS} weeks (cases > threshold are 'long')")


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


# MULTI-MODAL NET (single class, task-agnostic output)
class MultiModalNet(nn.Module):
    """
    Multi-modal network.
    Output is a single number:
      - For regression: predicted sick leave (weeks)
      - For classification: logit for "long case" (apply sigmoid for probability)
    """
    def __init__(self, n_numeric, n_bert, n_vae,
                 cat_cardinalities, emb_dim=8,
                 hidden_dim=64, dropout=0.2):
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


# LOAD AND PREPARE DATA
print("\nLOADING DATA:")

df = pd.read_pickle('../../data/df_lean_for_models.pkl')
print(f"Data loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")

# Encode categoricals consistently across train/test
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
print(f"Categorical cardinalities: {dict(zip(categorical_features, cat_cardinalities))}")


def extract_modalities(d):
    return {
        'numeric': d[engineered_numeric_features].values.astype(np.float32),
        'cat':     d[categorical_features].values.astype(np.int64),
        'bert':    d[bert_pca_features].values.astype(np.float32),
        'vae':     d[vae_features].values.astype(np.float32),
    }

X_train = extract_modalities(train_df)
X_test  = extract_modalities(test_df)
y_train = train_df[target_col].values.astype(np.float32)
y_test  = test_df[target_col].values.astype(np.float32)

# Normalize (fit on train, apply to test)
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

print("Scaling complete.")


# BUILD CLASSIFICATION LABELS (short- and long-term cases)
y_train_long = (y_train > THRESHOLD_WEEKS).astype(np.float32)  # 1 = long, 0 = short
y_test_long  = (y_test  > THRESHOLD_WEEKS).astype(np.float32)

n_long_train  = int(y_train_long.sum())
n_short_train = int((1 - y_train_long).sum())
n_long_test   = int(y_test_long.sum())
n_short_test  = int((1 - y_test_long).sum())

print(f"\nClassification labels:")
print(f"  Train: {n_short_train:,} short | {n_long_train:,} long ({n_long_train / len(y_train) * 100:.1f}% long)")
print(f"  Test:  {n_short_test:,} short | {n_long_test:,} long ({n_long_test / len(y_test) * 100:.1f}% long)")


# CREATE DATALOADERS
def make_loader(X_dict, y, batch_size=BATCH_SIZE, shuffle=True):
    tensors = (
        torch.tensor(X_dict['numeric'], dtype=torch.float32),
        torch.tensor(X_dict['cat'],     dtype=torch.long),
        torch.tensor(X_dict['bert'],    dtype=torch.float32),
        torch.tensor(X_dict['vae'],     dtype=torch.float32),
        torch.tensor(y,                 dtype=torch.float32),
    )
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)


def subset_dict(X_dict, mask):
    """
    Return a dict with only the rows where mask is True
    """
    return {k: v[mask] for k, v in X_dict.items()}


# TRAINING
def train_model(model, train_loader, val_loader, task, save_path=None, model_name='model'):
    """
    task: 'regression' or 'classification'.
    Returns the trained model.
    """
    if task == 'regression':
        criterion = nn.MSELoss()
        best_metric = float('inf')  # lower is better
        metric_name = 'Val MAE'
    else:
        # Class-weighted BCE to handle imbalance
        n_pos = sum(batch[-1].sum().item() for batch in train_loader)
        n_neg = sum((1 - batch[-1]).sum().item() for batch in train_loader)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        best_metric = -float('inf')  # higher is better
        metric_name = 'Val AUC'

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    
    # reduce learning rate when approaching plateau
    scheduler = optim.lr_scheduler.ReduceLROnPlateau( optimizer, mode='min' if task == 'regression' else 'max', factor=0.5, patience=5,)

    epochs_no_improve = 0
    train_losses, val_metrics = [], []

    print(f"\n  Training {model_name} ({task})...")

    for epoch in range(N_EPOCHS):
        model.train()
        total_loss = 0
        for x_num, x_cat, x_bert, x_vae, y in train_loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            x_bert, x_vae = x_bert.to(device), x_vae.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            pred = model(x_num, x_cat, x_bert, x_vae)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * len(y)

        avg_loss = total_loss / len(train_loader.dataset)
        train_losses.append(avg_loss)

        # Validation
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for x_num, x_cat, x_bert, x_vae, y in val_loader:
                x_num, x_cat = x_num.to(device), x_cat.to(device)
                x_bert, x_vae = x_bert.to(device), x_vae.to(device)
                pred = model(x_num, x_cat, x_bert, x_vae)
                all_preds.append(pred.cpu().numpy())
                all_true.append(y.numpy())
        all_preds = np.concatenate(all_preds)
        all_true  = np.concatenate(all_true)

        if task == 'regression':
            val_metric = mean_absolute_error(all_true, all_preds)
        else:
            val_metric = roc_auc_score(all_true, all_preds)
        val_metrics.append(val_metric)

        scheduler.step(val_metric if task == 'classification' else val_metric)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:3d} | Train Loss: {avg_loss:.4f} | {metric_name}: {val_metric:.4f}")

        # Early stopping
        improved = (
            val_metric < best_metric if task == 'regression'
            else val_metric > best_metric
        )
        if improved:
            best_metric = val_metric
            epochs_no_improve = 0
            if save_path:
                torch.save(model.state_dict(), save_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"    Early stopping at epoch {epoch+1}")
                break

    print(f"    Best {metric_name}: {best_metric:.4f}")

    # Load best checkpoint
    if save_path and os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))

    return model, best_metric, train_losses, val_metrics


# STAGE 1: TRAIN CLASSIFIER
print("\nSTAGE 1: TRAIN CLASSIFIER (long vs short)")


# ---------------------------------------------------------------------------
# Internal train/val split for early stopping.
# Same convention as multi-modal_moe_v2.py / six_ind_regressors_v2.py:
# 15% of the TRAINING rows, drawn with RandomState(SEED).shuffle.
# The temporal test block is never used for stopping or checkpoint selection.
# ---------------------------------------------------------------------------
def split_train_val(n_rows, val_frac=0.15):
    n_val = int(val_frac * n_rows)
    idx = np.arange(n_rows)
    np.random.RandomState(SEED).shuffle(idx)
    return idx[n_val:], idx[:n_val]

idx_tr_cls, idx_va_cls = split_train_val(len(y_train_long))
X_tr_cls = subset_dict(X_train, idx_tr_cls)
X_va_cls = subset_dict(X_train, idx_va_cls)
y_tr_cls = y_train_long[idx_tr_cls]
y_va_cls = y_train_long[idx_va_cls]

print(f"Internal split (classifier): train={len(y_tr_cls):,} | val={len(y_va_cls):,} | test (untouched)={len(y_test_long):,}")

train_loader_cls = make_loader(X_tr_cls, y_tr_cls)
val_loader_cls   = make_loader(X_va_cls, y_va_cls, shuffle=False)

classifier = MultiModalNet(
    n_numeric=X_train['numeric'].shape[1],
    n_bert=X_train['bert'].shape[1],
    n_vae=X_train['vae'].shape[1],
    cat_cardinalities=cat_cardinalities,
    emb_dim=EMB_DIM, 
    hidden_dim=HIDDEN_DIM, 
    dropout=DROPOUT,
).to(device)

classifier, cls_auc, cls_train_losses, cls_val_metrics = train_model(
    classifier, train_loader_cls, val_loader_cls,
    task='classification',
    save_path=os.path.join(MODELS_DIR, 'two_stage_classifier.pt'),
    model_name='Classifier',
)


# STAGE 2: TRAIN TWO REGRESSORS
print("\nSTAGE 2: TRAIN TWO SPECIALIZED REGRESSORS")

# Short regressor (y <= threshold)
short_train_mask = y_train <= THRESHOLD_WEEKS
short_test_mask  = y_test  <= THRESHOLD_WEEKS

X_train_short = subset_dict(X_train, short_train_mask)
X_test_short  = subset_dict(X_test,  short_test_mask)
y_train_short = y_train[short_train_mask]
y_test_short  = y_test[short_test_mask]

print(f"\nShort-case subset: train={len(y_train_short):,}, test={len(y_test_short):,}")

short_tr_idx, short_va_idx = split_train_val(len(y_train_short))
short_loader_train = make_loader(subset_dict(X_train_short, short_tr_idx), y_train_short[short_tr_idx])
short_loader_val   = make_loader(subset_dict(X_train_short, short_va_idx), y_train_short[short_va_idx], shuffle=False)

print(f"  Short regressor split: train={len(short_tr_idx):,} | val={len(short_va_idx):,}")

short_model = MultiModalNet(
    n_numeric=X_train['numeric'].shape[1],
    n_bert=X_train['bert'].shape[1],
    n_vae=X_train['vae'].shape[1],
    cat_cardinalities=cat_cardinalities,
    emb_dim=EMB_DIM, 
    hidden_dim=HIDDEN_DIM, 
    dropout=DROPOUT,
).to(device)

short_model, short_mae, short_losses, short_metrics = train_model(
    short_model, short_loader_train, short_loader_val,
    task='regression',
    save_path=os.path.join(MODELS_DIR, 'two_stage_short_regressor.pt'),
    model_name='Short Regressor',
)

# Long regressor (y > threshold)
long_train_mask = y_train > THRESHOLD_WEEKS
long_test_mask  = y_test  > THRESHOLD_WEEKS

X_train_long = subset_dict(X_train, long_train_mask)
X_test_long  = subset_dict(X_test,  long_test_mask)
y_train_long_reg = y_train[long_train_mask]
y_test_long_reg  = y_test[long_test_mask]

print(f"\nLong-case subset: train={len(y_train_long_reg):,}, test={len(y_test_long_reg):,}")

long_tr_idx, long_va_idx = split_train_val(len(y_train_long_reg))
long_loader_train = make_loader(subset_dict(X_train_long, long_tr_idx), y_train_long_reg[long_tr_idx])
long_loader_val   = make_loader(subset_dict(X_train_long, long_va_idx), y_train_long_reg[long_va_idx],shuffle=False)

print(f"  Long regressor split:  train={len(long_tr_idx):,} | val={len(long_va_idx):,}")

long_model = MultiModalNet(
    n_numeric=X_train['numeric'].shape[1],
    n_bert=X_train['bert'].shape[1],
    n_vae=X_train['vae'].shape[1],
    cat_cardinalities=cat_cardinalities,
    emb_dim=EMB_DIM, 
    hidden_dim=HIDDEN_DIM, 
    dropout=DROPOUT,
).to(device)

long_model, long_mae, long_losses, long_metrics = train_model(
    long_model, long_loader_train, long_loader_val,
    task='regression',
    save_path=os.path.join(MODELS_DIR, 'two_stage_long_regressor.pt'),
    model_name='Long Regressor',
)


# INFERENCE: ROUTE TEST SAMPLES
print("\nINFERENCE: TWO-STAGE ROUTING:")

def predict_all(model, X_dict, batch_size=1024):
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

# Classifier probabilities
classifier_logits = predict_all(classifier, X_test)
classifier_probs  = 1 / (1 + np.exp(-classifier_logits))  # sigmoid
classifier_preds  = (classifier_probs > 0.5).astype(int)

# Both regressors on ALL test rows
short_preds_all = predict_all(short_model, X_test)
long_preds_all  = predict_all(long_model,  X_test)

# Routing — REALISTIC (using classifier prediction)
#y_pred_two_stage_realistic = np.where(classifier_preds == 1, long_preds_all, short_preds_all,)
y_pred_two_stage_realistic = classifier_probs * long_preds_all + (1 - classifier_probs) * short_preds_all

# Routing — ORACLE (using TRUE label)
y_pred_two_stage_oracle = np.where(y_test_long == 1, long_preds_all, short_preds_all)

# Classifier metrics
cls_acc = accuracy_score(y_test_long, classifier_preds)
print(f"\nClassifier performance:")
print(f"  AUC: {roc_auc_score(y_test_long, classifier_probs):.4f}")
print(f"  Accuracy: {cls_acc:.4f}")
print(f"\nClassification report:")
print(classification_report(y_test_long, classifier_preds, target_names=['Short (<=8w)', 'Long (>8w)']))


# EVALUATE ALL VARIANTS
def metrics(y_true, y_pred):
    return {
        'mae':  float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2':   float(r2_score(y_true, y_pred)),
    }

# NOTE: previous model's results are HARD CODED!
results = {
    'single_model_baseline': {'mae': 3.135, 'rmse': 4.693, 'r2': 0.395},  # previous result from multimodal nn
    'two_stage_realistic':   metrics(y_test, y_pred_two_stage_realistic),
    'two_stage_oracle':      metrics(y_test, y_pred_two_stage_oracle),
}

print("\nMODEL COMPARISON:")
print(f"{'Model':<28} {'MAE':>10} {'RMSE':>10} {'R²':>10}")
print("-" * 70)
for name, m in results.items():
    print(f"{name:<28} {m['mae']:>10.3f} {m['rmse']:>10.3f} {m['r2']:>10.3f}")
print("-" * 70)


# SAVE RESULTS
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred_two_stage_realistic.npy'), y_pred_two_stage_realistic)
np.save(os.path.join(RESULTS_DIR, 'y_pred_two_stage_oracle.npy'), y_pred_two_stage_oracle)
np.save(os.path.join(RESULTS_DIR, 'classifier_probs.npy'), classifier_probs)
np.save(os.path.join(RESULTS_DIR, 'classifier_preds.npy'), classifier_preds)

# Metadata for fairness analysis
test_metadata = test_df[[
    'sex', 'age_group', 'sex_age_group',
    'body_region', 'injury_mechanism', 'rupture_type',
    target_col, date_col,
]].reset_index(drop=True)
test_metadata['is_long_actual']    = y_test_long.astype(int)
test_metadata['is_long_predicted'] = classifier_preds.astype(int)
test_metadata['classifier_prob']   = classifier_probs
test_metadata.to_parquet(os.path.join(RESULTS_DIR, 'test_metadata.parquet'), index=False)

print(f"\nResults saved to {RESULTS_DIR}/")


# PLOTS
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

# Scatter Plot: Predicted vs Actual - Two-Stage REALISTIC
axes[0].scatter(y_test, y_pred_two_stage_realistic, alpha=0.1, s=3, color='steelblue')
axes[0].plot([0, 40], [0, 40], 'r--', linewidth=2)
axes[0].set_xlabel('Actual (weeks)')
axes[0].set_ylabel('Predicted (weeks)')
axes[0].set_title('Two-Stage (Realistic)')
axes[0].set_xlim(0, 40); axes[0].set_ylim(0, 40)
axes[0].grid(alpha=0.3)

# Scatter Plot: Predicted vs Actual - Two-Stage ORACLE
axes[1].scatter(y_test, y_pred_two_stage_oracle, alpha=0.1, s=3, color='green')
axes[1].plot([0, 40], [0, 40], 'r--', linewidth=2)
axes[1].set_xlabel('Actual (weeks)')
axes[1].set_ylabel('Predicted (weeks)')
axes[1].set_title('Two-Stage (Oracle)')
axes[1].set_xlim(0, 40); axes[1].set_ylim(0, 40)
axes[1].grid(alpha=0.3)

# Histogram: Classifier probabilities
axes[2].hist(classifier_probs[y_test_long == 0], bins=50, alpha=0.6, label='Actual Short', color='steelblue')
axes[2].hist(classifier_probs[y_test_long == 1], bins=50, alpha=0.6, label='Actual Long',  color='red')
axes[2].axvline(0.5, color='black', linestyle='--', linewidth=2)
axes[2].set_xlabel('Classifier P(long)')
axes[2].set_ylabel('Count')
axes[2].set_title(f'Stage-1 Classifier (AUC={cls_auc:.3f})')
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'two_stage_analysis.png'), dpi=300)
plt.show()


# TRAINING CURVES
fig, axes = plt.subplots(1, 3, figsize=(20, 5))

axes[0].plot(cls_train_losses, label='Train Loss')
axes[0].plot(cls_val_metrics,  label='Val AUC')
axes[0].set_xlabel('Epoch'); axes[0].set_title('Stage 1: Classifier')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(short_losses, label='Train Loss')
axes[1].plot(short_metrics, label='Val MAE')
axes[1].set_xlabel('Epoch'); axes[1].set_title('Stage 2a: Short Regressor')
axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(long_losses, label='Train Loss')
axes[2].plot(long_metrics, label='Val MAE')
axes[2].set_xlabel('Epoch'); axes[2].set_title('Stage 2b: Long Regressor')
axes[2].legend(); axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'two_stage_training_curves.png'), dpi=300)
plt.show()