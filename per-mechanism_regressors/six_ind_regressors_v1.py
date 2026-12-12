"""
six_ind_regressors_v1.py
---------------------------------------------------------------------------------
Trains 6 fully independent Multi-Modal Neural Networks, one per injury mechanism.

Uses 4 modalities: numerical, categorical, medBERT embeddings for primary diag treatment text, 
VAE for primary diag keys

Routing is deterministic: a test sample is passed to the regressor corresponding to its known 
injury mechanism.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import os
import json

# CONFIG
BATCH_SIZE = 512
N_EPOCHS = 100
PATIENCE = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
HIDDEN_DIM = 64
EMB_DIM = 8
SEED = 42

MODELS_DIR  = '../../models/six_regressors'
RESULTS_DIR = '../../results/six_regressors'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# FEATURE GROUPS
target_col = 'sickLeaveWeeks'
date_col   = 'sickLeaveStartDate'

# Note: injury_mechanism is NOT in categorical_features, it's the routing label
categorical_features = [
    'sex', 'age_group', 'sex_age_group', 'body_region', 'rupture_type', 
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

# DATA LOADING & ENCODING
print("\nLoading data...")
df = pd.read_pickle('../../data/df_lean_for_models.pkl')
df_sorted = df.sort_values(date_col).reset_index(drop=True)
split_idx = int(0.8 * len(df_sorted))
train_df = df_sorted.iloc[:split_idx].copy()
test_df  = df_sorted.iloc[split_idx:].copy()

# Encode categorical features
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

# Encode injury_mechanism for routing
mech_categories = sorted(df['injury_mechanism'].astype(str).unique())
mech_map = {cat: i for i, cat in enumerate(mech_categories)}
train_df['mech_code'] = train_df['injury_mechanism'].astype(str).map(mech_map).astype('int64')
test_df['mech_code']  = test_df['injury_mechanism'].astype(str).map(mech_map).astype('int64')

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
mech_train = train_df['mech_code'].values
mech_test  = test_df['mech_code'].values

# Scale
scaler_num, scaler_bert, scaler_vae = StandardScaler(), StandardScaler(), StandardScaler()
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

def subset(X_dict, idx):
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

# TRAIN 6 INDEPENDENT MODELS
print("\nTRAINING 6 INDEPENDENT REGRESSORS:")

for mech_name, mech_code in mech_map.items():
    print(f"\n--- {mech_name} (code {mech_code}) ---")
    
    # Filter data
    tr_mask = mech_train == mech_code
    va_mask = mech_test == mech_code
    
    X_tr_full = subset(X_train, tr_mask)
    y_tr_full = y_train[tr_mask]
    X_va = subset(X_test, va_mask)
    y_va = y_test[va_mask]
    
    n_total = len(y_tr_full)
    n_val = int(0.15 * n_total) if n_total > 100 else 0
    
    if n_total < 100:
        print(f"Skipping: only {n_total} training samples (too few)")
        continue
    
    if n_val > 0:
        idx_all = np.arange(n_total)
        np.random.RandomState(SEED).shuffle(idx_all)
        idx_va = idx_all[:n_val]
        idx_tr = idx_all[n_val:]
        X_tr = subset(X_tr_full, idx_tr)
        y_tr = y_tr_full[idx_tr]
        X_va_internal = subset(X_tr_full, idx_va)
        y_va_internal = y_tr_full[idx_va]
    else:
        X_tr, y_tr = X_tr_full, y_tr_full
        X_va_internal, y_va_internal = X_va, y_va

    train_loader = make_loader(X_tr, y_tr)
    val_loader   = make_loader(X_va_internal, y_va_internal, shuffle=False)
    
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
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    best_val_mae = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(N_EPOCHS):
        model.train()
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
        
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, f'mech_{mech_code}.pt'))
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                break

    print(f"Trained on {n_total:,} samples. Best internal Val MAE: {best_val_mae:.3f}")

# EVALUATION
print("\nEVALUATION:")

y_pred_final = np.zeros_like(y_test)

for mech_name, mech_code in mech_map.items():
    va_mask = mech_test == mech_code
    if va_mask.sum() == 0:
        continue
    
    model_path = os.path.join(MODELS_DIR, f'mech_{mech_code}.pt')
    if not os.path.exists(model_path):
        print(f"Model for {mech_name} not found")
        continue
        
    model = MultiModalNet(
        n_numeric=13, 
        n_bert=64, 
        n_vae=32,
        cat_cardinalities=cat_cardinalities,
        emb_dim=EMB_DIM, 
        hidden_dim=HIDDEN_DIM, 
        dropout=DROPOUT,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    X_mech = subset(X_test, va_mask)
    y_pred_final[va_mask] = predict_all(model, X_mech)
    
    mae = mean_absolute_error(y_test[va_mask], y_pred_final[va_mask])
    bias = (y_pred_final[va_mask] - y_test[va_mask]).mean()
    print(f"  {mech_name}: n={va_mask.sum():,} | MAE={mae:.3f} | Bias={bias:+.3f}")

# Overall metrics
def metrics(y_true, y_pred):
    return {
        'mae':  float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2':   float(r2_score(y_true, y_pred)),
        'bias': float((y_pred - y_true).mean()),
    }

# NOTE: other models' results are HARD CODED!
results = {
    'Single-Model NN (champion)': {'mae': 3.156, 'rmse': 4.680, 'r2': 0.398, 'bias': +0.043},
    'Shared-Backbone MoE':        {'mae': 3.143, 'rmse': 4.685, 'r2': 0.397, 'bias': -0.044},
    '6 Independent Regressors':   metrics(y_test, y_pred_final),
}

print(f"\n{'Model':<32} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'Bias':>10}")
print("-" * 80)
for name, m in results.items():
    print(f"{name:<32} {m['mae']:>10.3f} {m['rmse']:>10.3f} {m['r2']:>10.3f} {m['bias']:>+10.3f}")
print("-" * 80)

# Save
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred.npy'), y_pred_final)
with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/")