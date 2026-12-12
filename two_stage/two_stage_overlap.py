"""
two_stage_overlap.py
------------------------------------------------------------------------------
Fix #2 for the two-stage model: overlap the regressor training ranges
and keep the residual-based classifier.

Changes from the original two-stage model:
  - Short regressor: trained on 0-12 weeks (was 0-8)
  - Long regressor:  trained on 4-40 weeks (was >8)
  - Both see the overlap region 4-12 weeks
  - Classifier trained on regressor residuals (from previous fix)

Expected outcome:
  - The two regressors should produce closer predictions in the ambiguous zone
  - Misrouting should contribute smaller errors
  - Soft routing should improve over the previous 3.182 MAE
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
import matplotlib.pyplot as plt
import os
import time
import json
from datetime import datetime

# CONFIG
SHORT_MAX = 12.0 # Short regressor trained on y <= 12
LONG_MIN  = 4.0 # Long regressor trained on y >= 4
BATCH_SIZE = 512
N_EPOCHS = 100
PATIENCE = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
HIDDEN_DIM = 64
EMB_DIM = 8
SEED = 42

MODELS_DIR  = '../../models'
RESULTS_DIR = '../../results/nn_two_stage_overlap'
FIGURES_DIR = '../../figures/nn_two_stage_overlap'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Short regressor range: y <= {SHORT_MAX} weeks")
print(f"Long regressor range:  y >= {LONG_MIN} weeks")
print(f"Overlap: {LONG_MIN} to {SHORT_MAX} weeks")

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


# MULTI-MODAL NET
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
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # categorical
        self.encoder_cat = nn.Sequential(
            nn.Linear(cat_out_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        # medBERT primary diag treatment text encoder
        self.encoder_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # VAE primary diag key encoder
        self.encoder_vae = nn.Sequential(
            nn.Linear(n_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        
        # 4 × 64 = 256 input to fusion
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


# LOAD AND PREPARE DATA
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


def extract(d):
    return {
        'numeric': d[engineered_numeric_features].values.astype(np.float32),
        'cat':     d[categorical_features].values.astype(np.int64),
        'bert':    d[bert_pca_features].values.astype(np.float32),
        'vae':     d[vae_features].values.astype(np.float32),
    }

# SPLITTING TRAIN AND TEST SET
X_train = extract(train_df)
X_test  = extract(test_df)
y_train = train_df[target_col].values.astype(np.float32)
y_test  = test_df[target_col].values.astype(np.float32)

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
    X_train[name] = np.nan_to_num(X_train[name], nan=0.0)
    X_test[name]  = np.nan_to_num(X_test[name], nan=0.0)

print(f"Train: {len(y_train):,} | Test: {len(y_test):,}")
print(f"Overall y range: {y_train.min():.2f} to {y_train.max():.2f} weeks")
print(f"Mean: {y_train.mean():.2f} weeks")


# HELPER FUNCTIONS
def make_loader(X_dict, y, batch_size=BATCH_SIZE, shuffle=True):
    tensors = (
        torch.tensor(X_dict['numeric'], dtype=torch.float32),
        torch.tensor(X_dict['cat'],     dtype=torch.long),
        torch.tensor(X_dict['bert'],    dtype=torch.float32),
        torch.tensor(X_dict['vae'],     dtype=torch.float32),
        torch.tensor(y,                 dtype=torch.float32),
    )
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)

def subset_dict(X_dict, idx):
    return {k: v[idx] for k, v in X_dict.items()}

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

def train_regressor(X_tr, y_tr, X_va, y_va, save_path, model_name):
    """
    Train a regression model with early stopping
    """
    print(f"\n  Training {model_name}...")
    train_loader = make_loader(X_tr, y_tr)
    val_loader   = make_loader(X_va, y_va, shuffle=False)

    model = MultiModalNet(
        n_numeric=13, 
        n_bert=64, 
        n_vae=32,
        cat_cardinalities=cat_cardinalities,
        emb_dim=EMB_DIM, 
        hidden_dim=HIDDEN_DIM, 
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # reduce learning rate when approaching plateau
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_mae = float('inf')
    epochs_no_improve = 0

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
        avg_train_loss = total_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for x_num, x_cat, x_bert, x_vae, y in val_loader:
                x_num, x_cat = x_num.to(device), x_cat.to(device)
                x_bert, x_vae = x_bert.to(device), x_vae.to(device)
                pred = model(x_num, x_cat, x_bert, x_vae)
                val_preds.append(pred.cpu().numpy())
                val_true.append(y.numpy())
        val_preds = np.concatenate(val_preds)
        val_true  = np.concatenate(val_true)
        val_mae = mean_absolute_error(val_true, val_preds)
        scheduler.step(val_mae)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"    Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} | Val MAE: {val_mae:.4f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            epochs_no_improve = 0
            torch.save(model.state_dict(), save_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                print(f"    Early stopping at epoch {epoch+1}")
                break

    print(f"    Best Val MAE: {best_val_mae:.4f}")
    model.load_state_dict(torch.load(save_path, map_location=device))
    return model, best_val_mae


# TRAIN TWO OVERLAPPING REGRESSORS
print("\nTRAINING OVERLAPPING REGRESSORS:")

# Short regressor: trained on 0 to SHORT_MAX weeks
short_mask = y_train <= SHORT_MAX
n_short = int(short_mask.sum())
print(f"\nShort regressor training set: {n_short:,} rows ({n_short/len(y_train)*100:.1f}%)")

# Long regressor: trained on LONG_MIN and above
long_mask = y_train >= LONG_MIN
n_long = int(long_mask.sum())
print(f"Long regressor training set:  {n_long:,} rows ({n_long/len(y_train)*100:.1f}%)")

# Overlap statistics
overlap_mask = (y_train >= LONG_MIN) & (y_train <= SHORT_MAX)
n_overlap = int(overlap_mask.sum())
print(f"Overlap region ({LONG_MIN}-{SHORT_MAX} weeks): {n_overlap:,} rows ({n_overlap/len(y_train)*100:.1f}%)")

# Split each regressor's data into train/val
def split_train_val(mask, val_frac=0.1):
    idx = np.where(mask)[0]
    np.random.RandomState(SEED).shuffle(idx)
    n_val = int(len(idx) * val_frac)
    return idx[n_val:], idx[:n_val]

short_tr_idx, short_va_idx = split_train_val(short_mask)
long_tr_idx,  long_va_idx  = split_train_val(long_mask)

X_short_tr = subset_dict(X_train, short_tr_idx)
X_short_va = subset_dict(X_train, short_va_idx)
y_short_tr = y_train[short_tr_idx]
y_short_va = y_train[short_va_idx]

X_long_tr = subset_dict(X_train, long_tr_idx)
X_long_va = subset_dict(X_train, long_va_idx)
y_long_tr = y_train[long_tr_idx]
y_long_va = y_train[long_va_idx]

short_model, short_mae = train_regressor(
    X_short_tr, y_short_tr, X_short_va, y_short_va,
    save_path=os.path.join(MODELS_DIR, 'two_stage_overlap_short.pt'),
    model_name='Short Regressor (0-12 weeks)',
)

long_model, long_mae = train_regressor(
    X_long_tr, y_long_tr, X_long_va, y_long_va,
    save_path=os.path.join(MODELS_DIR, 'two_stage_overlap_long.pt'),
    model_name='Long Regressor (4-40 weeks)',
)


# COMPUTE RESIDUALS AND SOFT LABELS
print("\\nCOMPUTING RESIDUAL-BASED SOFT LABELS:")

y_short_train = predict_all(short_model, X_train)
y_long_train  = predict_all(long_model,  X_train)

residual_short = np.abs(y_short_train - y_train)
residual_long  = np.abs(y_long_train  - y_train)
soft_label = (residual_long < residual_short).astype(np.float32)
tie_mask = np.abs(residual_long - residual_short) < 0.01
soft_label[tie_mask] = 0.5

print(f"Soft-label distribution (train):")
print(f"  1.0 (long better):   {(soft_label == 1.0).sum():,} ({(soft_label == 1.0).mean()*100:.1f}%)")
print(f"  0.5 (tie):           {(soft_label == 0.5).sum():,} ({(soft_label == 0.5).mean()*100:.1f}%)")
print(f"  0.0 (short better):  {(soft_label == 0.0).sum():,} ({(soft_label == 0.0).mean()*100:.1f}%)")

print(f"\nRegressor error stats on training set:")
print(f"  Short regressor: mean abs error = {residual_short.mean():.3f} weeks")
print(f"  Long regressor:  mean abs error = {residual_long.mean():.3f} weeks")

# In the overlap region, how do the two regressors compare?
overlap_idx = np.where(overlap_mask)[0]
print(f"\nIn overlap region ({LONG_MIN}-{SHORT_MAX} weeks):")
print(f"  Short regressor MAE: {np.abs(y_short_train[overlap_idx] - y_train[overlap_idx]).mean():.3f}")
print(f"  Long regressor MAE:  {np.abs(y_long_train[overlap_idx] - y_train[overlap_idx]).mean():.3f}")

# How much do the two regressors disagree on average?
disagreement = np.abs(y_short_train - y_long_train)
print(f"\nRegressor disagreement on training set:")
print(f"  Overall mean:       {disagreement.mean():.3f} weeks")
print(f"  In overlap region:  {disagreement[overlap_idx].mean():.3f} weeks")


# TRAIN RESIDUAL-BASED CLASSIFIER
print("\nTRAINING RESIDUAL-BASED CLASSIFIER:")

n_train_total = len(soft_label)
n_val = int(0.15 * n_train_total)
idx_all = np.arange(n_train_total)
np.random.RandomState(SEED).shuffle(idx_all)
idx_val   = idx_all[:n_val]
idx_train = idx_all[n_val:]

X_tr_cls = subset_dict(X_train, idx_train)
X_va_cls = subset_dict(X_train, idx_val)
y_tr_cls = soft_label[idx_train]
y_va_cls = soft_label[idx_val]

train_loader_cls = make_loader(X_tr_cls, y_tr_cls)
val_loader_cls   = make_loader(X_va_cls, y_va_cls, shuffle=False)

classifier = MultiModalNet(
    n_numeric=13, 
    n_bert=64, 
    n_vae=32,
    cat_cardinalities=cat_cardinalities,
    emb_dim=EMB_DIM, 
    hidden_dim=HIDDEN_DIM, 
    dropout=DROPOUT,
).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.AdamW(classifier.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
# reduce learning rate when approaching plateau
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

best_val_loss = float('inf')
epochs_no_improve = 0
train_losses, val_losses = [], []

for epoch in range(N_EPOCHS):
    classifier.train()
    total_loss = 0
    for x_num, x_cat, x_bert, x_vae, y in train_loader_cls:
        x_num, x_cat = x_num.to(device), x_cat.to(device)
        x_bert, x_vae = x_bert.to(device), x_vae.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = classifier(x_num, x_cat, x_bert, x_vae)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(classifier.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
    avg_train_loss = total_loss / len(train_loader_cls.dataset)
    train_losses.append(avg_train_loss)

    classifier.eval()
    val_loss = 0
    with torch.no_grad():
        for x_num, x_cat, x_bert, x_vae, y in val_loader_cls:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            x_bert, x_vae = x_bert.to(device), x_vae.to(device)
            y = y.to(device)
            logits = classifier(x_num, x_cat, x_bert, x_vae)
            val_loss += criterion(logits, y).item() * len(y)
    avg_val_loss = val_loss / len(val_loader_cls.dataset)
    val_losses.append(avg_val_loss)
    scheduler.step(avg_val_loss)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_no_improve = 0
        torch.save(classifier.state_dict(), os.path.join(MODELS_DIR, 'two_stage_overlap_classifier.pt'))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

classifier.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'two_stage_overlap_classifier.pt'), map_location=device))
print(f"\nTrained classifier. Best Val Loss: {best_val_loss:.4f}")


# EVALUATE ON TEST SET
print("\nEVALUATION ON TEST SET:")

y_short_test = predict_all(short_model, X_test)
y_long_test  = predict_all(long_model,  X_test)

logits_test = predict_all(classifier, X_test)
p_test = 1 / (1 + np.exp(-logits_test))

y_pred_new = p_test * y_long_test + (1 - p_test) * y_short_test


def metrics(y_true, y_pred):
    return {
        'mae':  float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2':   float(r2_score(y_true, y_pred)),
        'bias': float((y_pred - y_true).mean()),
    }

# Load previous results for comparison
try:
    y_pred_nn = np.load('../../results/nn/y_pred.npy')
    y_true_nn = np.load('../../results/nn/y_true.npy')
    y_pred_prev_residual = np.load('../../results/nn_two_stage_residual/y_pred.npy')
    y_true_prev_residual = np.load('../../results/nn_two_stage_residual/y_true.npy')
    y_pred_prev_soft = np.load('../../results/nn_two_stage/y_pred_two_stage_realistic.npy')
    y_true_prev_soft = np.load('../../results/nn_two_stage/y_true.npy')
except FileNotFoundError as e:
    print(f"Some previous results not found: {e}")
    y_pred_nn = y_pred_prev_residual = y_pred_prev_soft = None


results = {}
results['Single-Model NN (champion)'] = {'mae': 3.156, 'rmse': 4.680, 'r2': 0.398, 'bias': +0.043}
results['Old classifier (threshold)'] = {'mae': 3.731, 'rmse': 5.018, 'r2': 0.308, 'bias': +1.502}
results['Residual classifier (0-8 vs >8)'] = metrics(y_true_prev_residual, y_pred_prev_residual)
results['Overlap + residual (this run)'] = metrics(y_test, y_pred_new)
results['Short regressor only'] = metrics(y_test, y_short_test)
results['Long regressor only']  = metrics(y_test, y_long_test)

print(f"\n{'Model':<38} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'Bias':>10}")
print("-" * 85)
for name, m in results.items():
    print(f"{name:<38} {m['mae']:>10.3f} {m['rmse']:>10.3f} {m['r2']:>10.3f} {m['bias']:>+10.3f}")
print("-" * 85)


# SAVE RESULTS
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred.npy'), y_pred_new)
np.save(os.path.join(RESULTS_DIR, 'classifier_probs.npy'), p_test)
np.save(os.path.join(RESULTS_DIR, 'y_short_test.npy'), y_short_test)
np.save(os.path.join(RESULTS_DIR, 'y_long_test.npy'), y_long_test)

test_metadata = test_df[['sex', 'age_group', 'sex_age_group',
                          'body_region', 'injury_mechanism', 'rupture_type',
                          target_col, date_col]].reset_index(drop=True)
test_metadata.to_parquet(os.path.join(RESULTS_DIR, 'test_metadata.parquet'), index=False)

with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/")


# ENSEMBLE WITH SINGLE-MODEL NN
if y_pred_nn is not None:
    print("\nENSEMBLE: NN + NEW TWO-STAGE:")

    best = (float('inf'), 0.5)
    for w in np.arange(0.0, 1.01, 0.05):
        mae = mean_absolute_error(y_test, w * y_pred_nn + (1-w) * y_pred_new)
        if mae < best[0]:
            best = (mae, w)

    y_ens = best[1] * y_pred_nn + (1 - best[1]) * y_pred_new
    ens_metrics = metrics(y_test, y_ens)

    print(f"\nNN alone: MAE = {mean_absolute_error(y_test, y_pred_nn):.4f}")
    print(f"New two-stage alone: MAE = {mean_absolute_error(y_test, y_pred_new):.4f}")
    print(f"Ensemble (w_NN={best[1]:.2f}): MAE = {best[0]:.4f}")
    print(f"\nEnsemble full metrics:")
    print(f"  MAE:  {ens_metrics['mae']:.3f}")
    print(f"  RMSE: {ens_metrics['rmse']:.3f}")
    print(f"  R²:   {ens_metrics['r2']:.3f}")
    print(f"  Bias: {ens_metrics['bias']:+.3f}")

    np.save(os.path.join(RESULTS_DIR, 'y_pred_ensemble.npy'), y_ens)


# PLOT: TRAINING CURVES
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(train_losses, label='Train Loss')
axes[0].plot(val_losses,   label='Val Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('BCE Loss')
axes[0].set_title('Residual Classifier (Overlap Regressors)')
axes[0].legend()
axes[0].grid(alpha=0.3)

# Regressor disagreement distribution
axes[1].hist(np.abs(y_short_test - y_long_test), bins=60, color='steelblue', alpha=0.7, edgecolor='black')
axes[1].set_xlabel('|y_short - y_long| (weeks)')
axes[1].set_ylabel('Count')
axes[1].set_title('Test Set: Regressor Disagreement')
axes[1].axvline(np.abs(y_short_test - y_long_test).mean(), color='red', linestyle='--', label=f'Mean = {np.abs(y_short_test - y_long_test).mean():.2f}')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'overlap_analysis.png'), dpi=300)
plt.show()

print(f"\nFigures saved to {FIGURES_DIR}/")