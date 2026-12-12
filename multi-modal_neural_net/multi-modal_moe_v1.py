"""
multi-modal_moe_v1.py
-----------------------------------------------------------------------
Mixture of Experts (MoE) based on injury_mechanism with 4 modalities.

Architecture:
  - Shared Multi-Modal Encoders (Numeric, Categorical, BERT, VAE)
  - Shared Fusion MLP
  - 6 Specialized Output Heads (one per injury mechanism)

Routing:
  - Uses the KNOWN 'injury_mechanism' feature (0-5).
  - During training: Loss is computed only on the active head.
  - During inference: Prediction comes from the active head.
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
N_MECHANISMS = 6  # number of in injury_mechanism

MODELS_DIR  = '../../models'
RESULTS_DIR = '../../results/multi_modal_moe'
FIGURES_DIR = '../../figures/multi_modal_moe'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# FEATURE GROUPS
target_col = 'sickLeaveWeeks'
date_col   = 'sickLeaveStartDate'

categorical_features = [
    'sex', 'age_group', 'sex_age_group', 'body_region', 'rupture_type',  # note: removed injury_mechanism from here
]
engineered_numeric_features = [
    'age', 'severity_num', 'is_fracture', 'is_open_fracture',
    'is_surgical', 'is_burn', 'burn_thermal_num', 'burn_chemical_num',
    'has_preexisting', 'has_complication', 'is_physical_worker',
    'is_mental_worker', 'fracture_complexity_num',
]
bert_pca_features = [f'bert_pca_{i}' for i in range(64)]
vae_features      = [f'vae_diag_{i}' for i in range(32)]


# MULTI-MODAL Mixture Of Experts
class MultiModalMoE(nn.Module):
    def __init__(self, n_numeric, n_bert, n_vae, cat_cardinalities, n_mechanisms, emb_dim=8, hidden_dim=64, dropout=0.2):
        super().__init__()
        
        # SHARED BACKBONE (same as before)
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, emb_dim) for card in cat_cardinalities
        ])
        cat_out_dim = len(cat_cardinalities) * emb_dim
        # numerical
        self.encoder_numeric = nn.Sequential(
            nn.Linear(n_numeric, hidden_dim), nn.ReLU(), nn.Dropout(dropout), # 18 --> 64
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # categorical
        self.encoder_cat = nn.Sequential(
            nn.Linear(cat_out_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)) # 5 --> 64
        # medBERT text embeddings primary diag
        self.encoder_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout), # 64 --> 64
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # VAE codes primary diag
        self.encoder_vae = nn.Sequential(
            nn.Linear(n_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout)) # 32 --> 64
        
        # SHARED FUSION layer (64 x 4 = 256)
        self.fusion_base = nn.Sequential(
            nn.Linear(hidden_dim * 4, 128), nn.ReLU(), nn.Dropout(dropout), # 256 --> 128
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout))
        
        # 6 SPECIALIZED MECHANISM HEADS
        self.heads = nn.ModuleList([
            nn.Linear(64, 1) for _ in range(n_mechanisms) # 64 --> 1
        ])

    def forward(self, x_num, x_cat, x_bert, x_vae):
        # Shared encoding
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(emb_list, dim=1)
        h_num  = self.encoder_numeric(x_num)
        h_cat  = self.encoder_cat(x_cat_emb)
        h_bert = self.encoder_bert(x_bert)
        h_vae  = self.encoder_vae(x_vae)
        
        h = torch.cat([h_num, h_cat, h_bert, h_vae], dim=1)
        shared = self.fusion_base(h)
        
        # each head predicts one value per sample
        # stacking them gives shape (batch, n_mechanisms)
        outputs = torch.cat([head(shared) for head in self.heads], dim=1)
        return outputs  # (batch, n_mechanisms)


# LOAD AND PREPARE DATA
print("\nLOADING DATA..")

df = pd.read_pickle('../../data/df_lean_for_models.pkl')
df_sorted = df.sort_values(date_col).reset_index(drop=True)
split_idx = int(0.8 * len(df_sorted))
train_df = df_sorted.iloc[:split_idx].copy()
test_df  = df_sorted.iloc[split_idx:].copy()

# IMPORTANT: injury_mechanism must be encoded as integer 0-5
# and kept OUT of the categorical_features list (bcs it's used for routing)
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
    """
    Returns dictionary with each modality as element 'modality' : [column_values]
    """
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

# Extract the mechanism labels (0-5) for routing
mech_train = train_df['injury_mechanism'].values.astype(np.int64)
mech_test  = test_df['injury_mechanism'].values.astype(np.int64)

# Scaling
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


# DATALOADERS
def make_loader(X_dict, y, mech, batch_size=BATCH_SIZE, shuffle=True):
    """
    Transforms all arrays from data dictionary into tensors and makes a DataLoader out of them
    """
    tensors = (
        torch.tensor(X_dict['numeric'], dtype=torch.float32),
        torch.tensor(X_dict['cat'],     dtype=torch.long),
        torch.tensor(X_dict['bert'],    dtype=torch.float32),
        torch.tensor(X_dict['vae'],     dtype=torch.float32),
        torch.tensor(y,                 dtype=torch.float32),
        torch.tensor(mech,              dtype=torch.long),
    )
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)

# Split training data into train/val for early stopping
n_train_total = len(y_train)
n_val = int(0.15 * n_train_total)
idx_all = np.arange(n_train_total)
np.random.RandomState(SEED).shuffle(idx_all)
idx_val = idx_all[:n_val]
idx_tr  = idx_all[n_val:]

def subset(X_dict, idx):
    return {k: v[idx] for k, v in X_dict.items()}

X_tr = subset(X_train, idx_tr)
X_va = subset(X_train, idx_val)
y_tr = y_train[idx_tr]
y_va = y_train[idx_val]
mech_tr = mech_train[idx_tr]
mech_va = mech_train[idx_val]

train_loader = make_loader(X_tr, y_tr, mech_tr)
val_loader   = make_loader(X_va, y_va, mech_va, shuffle=False)


# TRAIN MULTI-MODAL MoE
print("\nTRAINING MULTI-MODAL MOE:")

model = MultiModalMoE(
    n_numeric=13, 
    n_bert=64, 
    n_vae=32,
    cat_cardinalities=cat_cardinalities,
    n_mechanisms=N_MECHANISMS,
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
train_losses, val_maes = [], []

for epoch in range(N_EPOCHS):
    model.train()
    total_loss = 0
    for x_num, x_cat, x_bert, x_vae, y, mech in train_loader:
        x_num, x_cat = x_num.to(device), x_cat.to(device)
        x_bert, x_vae = x_bert.to(device), x_vae.to(device)
        y = y.to(device)
        mech = mech.to(device)
        
        optimizer.zero_grad()
        preds_all = model(x_num, x_cat, x_bert, x_vae)  # (batch, 6)
        
        # select the prediction of the head matching the true mechanism
        batch_size = len(y)
        active_preds = preds_all[torch.arange(batch_size), mech]  # (batch,)
        
        loss = criterion(active_preds, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y)
    
    avg_train_loss = total_loss / len(train_loader.dataset)
    train_losses.append(avg_train_loss)
    
    # Validation
    model.eval()
    val_preds, val_true = [], []
    with torch.no_grad():
        for x_num, x_cat, x_bert, x_vae, y, mech in val_loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            x_bert, x_vae = x_bert.to(device), x_vae.to(device)
            mech = mech.to(device)
            preds_all = model(x_num, x_cat, x_bert, x_vae)
            batch_size = len(mech)
            active_preds = preds_all[torch.arange(batch_size), mech]
            val_preds.append(active_preds.cpu().numpy())
            val_true.append(y.numpy())
    
    val_preds = np.concatenate(val_preds)
    val_true  = np.concatenate(val_true)
    val_mae = mean_absolute_error(val_true, val_preds)
    val_maes.append(val_mae)
    scheduler.step(val_mae)
    
    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} | Val MAE: {val_mae:.4f}")
    
    if val_mae < best_val_mae:
        best_val_mae = val_mae
        epochs_no_improve = 0
        torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'multi_modal_moe.pt'))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'multi_modal_moe.pt'), map_location=device))
print(f"\nTraining complete. Best Val MAE: {best_val_mae:.4f}")


# EVALUATE ON TEST SET
print("\nEVALUATION ON TEST SET:")

# Make predictions on test set
def predict_all(model, X_dict, mech_array, batch_size=1024):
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
            mech_batch = torch.tensor(mech_array[sl],    dtype=torch.long).to(device)
            
            preds_all = model(x_num, x_cat, x_bert, x_vae)
            active_preds = preds_all[torch.arange(len(mech_batch)), mech_batch]
            preds.append(active_preds.cpu().numpy())
    return np.concatenate(preds)

y_pred_moe = predict_all(model, X_test, mech_test)

def metrics(y_true, y_pred):
    """
    Calculates needed metrics (MAE, RMSE, R2, Bias) and retruns as dictionary
    """
    return {
        'mae':  float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2':   float(r2_score(y_true, y_pred)),
        'bias': float((y_pred - y_true).mean()),
    }

# The results of previous models are HARD CODED!
results = {
    'Single-Model NN':  {'mae': 3.156, 'rmse': 4.680, 'r2': 0.398, 'bias': +0.043},
    'Multi-Modal MoE (Mechanism)':  metrics(y_test, y_pred_moe),
    'Two-Stage (Fix #1)': {'mae': 3.182, 'rmse': 4.711, 'r2': 0.391, 'bias': -0.034},
}

print("\nMODEL COMPARISON")
print("\nThe results of models that are not MoE v1 are HARD CODED!\n")
print(f"\n{'Model':<32} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'Bias':>10}")
print("-" * 80)
for name, m in results.items():
    print(f"{name:<32} {m['mae']:>10.3f} {m['rmse']:>10.3f} {m['r2']:>10.3f} {m['bias']:>+10.3f}")
print("-" * 80)


# PER-MECHANISM PERFORMANCE
print("\nPER-MECHANISM PERFORMANCE (Test Set):")

mech_names = ['Amputation', 'Fracture/Tear', 'Luxation', 'Other', 'Soft Tissue/Contusion', 'Thermal/Chemical']

print(f"{'Mechanism':<24} {'n':>6} {'MAE':>10} {'Bias':>10}")
print("-" * 55)
for m_val in range(N_MECHANISMS):
    mask = mech_test == m_val
    if mask.sum() == 0:
        continue
    mae = np.abs(y_pred_moe[mask] - y_test[mask]).mean()
    bias = (y_pred_moe[mask] - y_test[mask]).mean()
    print(f"{mech_names[m_val]:<24} {mask.sum():>6,} {mae:>10.3f} {bias:>+10.3f}")


# SAVE RESULTS
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred.npy'), y_pred_moe)

with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/")