"""
two_stage_residual_classifier.py
---------------------------------------------------------------------------
Fix #1 for the two-stage model: train the classifier on regressor residuals
instead of the 8-week threshold

Key idea:
  - Old classifier target: y_train > 8 weeks
  - New classifier target: which regressor makes a smaller error on this case

New target formula:
    soft_label = (|y_long - y| < |y_short - y|)   # 1.0 = long is better
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score,roc_auc_score, accuracy_score
import matplotlib.pyplot as plt
import os
import time
import json
from datetime import datetime

# CONFIG
THRESHOLD_WEEKS = 8.0
SEED = 42
BATCH_SIZE = 512
N_EPOCHS = 100
PATIENCE = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
HIDDEN_DIM = 64
EMB_DIM = 8

MODELS_DIR  = '../../models'
RESULTS_DIR = '../../results/nn_two_stage_residual'
FIGURES_DIR = '../../figures/nn_two_stage_residual'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Threshold (for regressor training): {THRESHOLD_WEEKS} weeks")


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
        self.embeddings = nn.ModuleList([nn.Embedding(card, emb_dim) for card in cat_cardinalities])
        cat_out_dim = len(cat_cardinalities) * emb_dim

        # numerical
        self.encoder_numeric = nn.Sequential(
            # layer 1
            nn.Linear(n_numeric, hidden_dim), 
            nn.ReLU(), 
            nn.Dropout(dropout),
            # layer 2
            nn.Linear(hidden_dim, hidden_dim), 
            nn.ReLU()
        )
        # categorical
        self.encoder_cat = nn.Sequential(
            # layer 1
            nn.Linear(cat_out_dim, hidden_dim), 
            nn.ReLU(), 
            nn.Dropout(dropout)
        )
        # medBERT primary diag treatment text encoder
        self.encoder_bert = nn.Sequential(
            # layer 1
            nn.Linear(n_bert, hidden_dim), 
            nn.ReLU(), 
            nn.Dropout(dropout),
            # layer 2
            nn.Linear(hidden_dim, hidden_dim), 
            nn.ReLU()
        )
         # VAE primary diag key encoder
        self.encoder_vae = nn.Sequential(
            # layer 1
            nn.Linear(n_vae, hidden_dim), 
            nn.ReLU(), 
            nn.Dropout(dropout)
        )
        
        self.fusion = nn.Sequential(
            # layer 1
            nn.Linear(hidden_dim * 4, 128), 
            nn.ReLU(), 
            nn.Dropout(dropout),
            # layer 2
            nn.Linear(128, 64), 
            nn.ReLU(), 
            nn.Dropout(dropout),
            # layer 3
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


# LOAD TRAINED SHORT AND LONG REGRESSORS
print("\nLOADING TRAINED REGRESSORS:")

def load_model(path):
    m = MultiModalNet(
        n_numeric=13, 
        n_bert=64, 
        n_vae=32,
        cat_cardinalities=cat_cardinalities,
        emb_dim=EMB_DIM, 
        hidden_dim=HIDDEN_DIM, 
        dropout=DROPOUT,
    ).to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    m.eval()
    return m

short_model = load_model(os.path.join(MODELS_DIR, 'two_stage_short_regressor.pt'))
long_model  = load_model(os.path.join(MODELS_DIR, 'two_stage_long_regressor.pt'))
print("Loaded short and long regressors.")


# PREDICTION HELPER FUNCTION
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


# COMPUTE RESIDUALS AND SOFT LABELS ON TRAINING SET
print("\nCOMPUTING RESIDUAL-BASED SOFT LABELS:")

# Get regressor predictions on the FULL training set
y_short_train = predict_all(short_model, X_train)
y_long_train  = predict_all(long_model,  X_train)

# Residuals (absolute error) for each regressor
residual_short = np.abs(y_short_train - y_train)
residual_long  = np.abs(y_long_train  - y_train)

# Soft label: 1.0 = long regressor was better, 0.0 = short regressor was better
soft_label = (residual_long < residual_short).astype(np.float32)

# Handle ties (rare): if residual difference is < 0.01, use the average (0.5)
tie_mask = np.abs(residual_long - residual_short) < 0.01
soft_label[tie_mask] = 0.5

print(f"Soft-label distribution (train):")
print(f"  1.0 (long better):   {(soft_label == 1.0).sum():,} ({(soft_label == 1.0).mean()*100:.1f}%)")
print(f"  0.5 (tie):           {(soft_label == 0.5).sum():,} ({(soft_label == 0.5).mean()*100:.1f}%)")
print(f"  0.0 (short better):  {(soft_label == 0.0).sum():,} ({(soft_label == 0.0).mean()*100:.1f}%)")

print(f"\nRegressor error stats on training set:")
print(f"  Short regressor: mean abs error = {residual_short.mean():.3f} weeks")
print(f"  Long regressor:  mean abs error = {residual_long.mean():.3f} weeks")


# TRAIN THE NEW CLASSIFIER ON SOFT LABELS
print("\nTRAINING RESIDUAL-BASED CLASSIFIER:")

# Split training data into train/val for the classifier
n_train_total = len(soft_label)
n_val = int(0.15 * n_train_total)
idx_all = np.arange(n_train_total)
np.random.RandomState(SEED).shuffle(idx_all)
idx_val   = idx_all[:n_val]
idx_train = idx_all[n_val:]

def subset_dict(X_dict, idx):
    return {k: v[idx] for k, v in X_dict.items()}

X_tr_cls = subset_dict(X_train, idx_train)
X_va_cls = subset_dict(X_train, idx_val)
y_tr_cls = soft_label[idx_train]
y_va_cls = soft_label[idx_val]


def make_loader(X_dict, y, batch_size=BATCH_SIZE, shuffle=True):
    tensors = (
        torch.tensor(X_dict['numeric'], dtype=torch.float32),
        torch.tensor(X_dict['cat'],     dtype=torch.long),
        torch.tensor(X_dict['bert'],    dtype=torch.float32),
        torch.tensor(X_dict['vae'],     dtype=torch.float32),
        torch.tensor(y,                 dtype=torch.float32),
    )
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)

train_loader_cls = make_loader(X_tr_cls, y_tr_cls)
val_loader_cls   = make_loader(X_va_cls, y_va_cls, shuffle=False)

classifier_v2 = MultiModalNet(
    n_numeric=13, 
    n_bert=64, 
    n_vae=32,
    cat_cardinalities=cat_cardinalities,
    emb_dim=EMB_DIM, 
    hidden_dim=HIDDEN_DIM, 
    dropout=DROPOUT,
).to(device)

# BCEWithLogitsLoss supports soft targets in [0, 1]
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.AdamW(classifier_v2.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

# reduce learning rate when approaching plateau
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

best_val_loss = float('inf')
epochs_no_improve = 0
train_losses, val_losses = [], []

for epoch in range(N_EPOCHS):
    classifier_v2.train()
    total_loss = 0
    for x_num, x_cat, x_bert, x_vae, y in train_loader_cls:
        x_num, x_cat = x_num.to(device), x_cat.to(device)
        x_bert, x_vae = x_bert.to(device), x_vae.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = classifier_v2(x_num, x_cat, x_bert, x_vae)
        loss = criterion(logits, y)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(classifier_v2.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item() * len(y)
    avg_train_loss = total_loss / len(train_loader_cls.dataset)
    train_losses.append(avg_train_loss)

    # Validation
    classifier_v2.eval()
    val_loss = 0
    with torch.no_grad():
        for x_num, x_cat, x_bert, x_vae, y in val_loader_cls:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            x_bert, x_vae = x_bert.to(device), x_vae.to(device)
            y = y.to(device)
            logits = classifier_v2(x_num, x_cat, x_bert, x_vae)
            
            loss = criterion(logits, y)
            val_loss += loss.item() * len(y)
    avg_val_loss = val_loss / len(val_loader_cls.dataset)
    val_losses.append(avg_val_loss)
    scheduler.step(avg_val_loss)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_no_improve = 0
        torch.save(classifier_v2.state_dict(), os.path.join(MODELS_DIR, 'two_stage_classifier_residual.pt'))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

# Reload best
classifier_v2.load_state_dict(torch.load(
    os.path.join(MODELS_DIR, 'two_stage_classifier_residual.pt'),
    map_location=device))
print(f"\nTrained new classifier. Best Val Loss: {best_val_loss:.4f}")


# EVALUATE ON TEST SET
print("\nEVALUATION ON TEST SET:")

# Get test predictions
y_short_test = predict_all(short_model, X_test)
y_long_test  = predict_all(long_model,  X_test)

# Get classifier probabilities
logits_test = predict_all(classifier_v2, X_test)
p_test_new = 1 / (1 + np.exp(-logits_test))

# Soft routing with the new classifier
y_pred_new = p_test_new * y_long_test + (1 - p_test_new) * y_short_test


def metrics(y_true, y_pred):
    return {
        'mae':  float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2':   float(r2_score(y_true, y_pred)),
        'bias': float((y_pred - y_true).mean()),
    }

results = {
    'New classifier (residual)':   metrics(y_test, y_pred_new),
    'Short regressor only':        metrics(y_test, y_short_test),
    'Long regressor only':         metrics(y_test, y_long_test),
}

print(f"\n{'Model':<32} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'Bias':>10}")
print("-" * 80)
for name, m in results.items():
    print(f"{name:<32} {m['mae']:>10.3f} {m['rmse']:>10.3f} {m['r2']:>10.3f} {m['bias']:>+10.3f}")
print("-" * 80)


# 7. SAVE RESULTS
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred.npy'), y_pred_new)
np.save(os.path.join(RESULTS_DIR, 'classifier_probs.npy'), p_test_new)

test_metadata = test_df[['sex', 'age_group', 'sex_age_group',
                          'body_region', 'injury_mechanism', 'rupture_type',
                          target_col, date_col]].reset_index(drop=True)
test_metadata.to_parquet(os.path.join(RESULTS_DIR, 'test_metadata.parquet'), index=False)

with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/")


# PLOT: Training curves
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(train_losses, label='Train Loss')
ax.plot(val_losses,   label='Val Loss')
ax.set_xlabel('Epoch')
ax.set_ylabel('BCE Loss')
ax.set_title('New Classifier (Residual-Based) Training')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'training_curves.png'), dpi=300)
plt.show()