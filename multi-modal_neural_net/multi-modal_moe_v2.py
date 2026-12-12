"""
multi-modal_moe_v2.py
--------------------------------------------------------------------------
Multi-Modal Mixture of Experts based on injury_mechanism with 6 modalities:
  - Numeric (18)
  - Categorical (5 columns, embedded)
  - Primary BERT (64 PCA)
  - Primary VAE (32)
  - Secondary BERT (32)
  - Secondary VAE (32)

Architecture:
  - Shared backbone: 6 encoders --> fusion --> 64-dim shared representation
  - 6 mechanism-specific heads (Linear(64→1))
  - Loss computed only on the active head (per-sample routing)
  - Prediction from the active head (routing by known injury_mechanism)

Compares against:
  - 6 Regressors 2 (same 6 modalities, independent per mechanism)
  - MoE v3.143 (shared backbone, no secondary features)
  - All prior models
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import json

# CONFIG
BATCH_SIZE   = 512
N_EPOCHS     = 100
PATIENCE     = 25
LR           = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT      = 0.2
HIDDEN_DIM   = 64
EMB_DIM      = 8
N_SEC_BERT   = 32
N_SEC_VAE    = 32
SEED         = 42

MODELS_DIR  = '../../models/moe_v2'
RESULTS_DIR = '../../results/moe_v2'
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# FEATURE GROUPS
target_col = 'sickLeaveWeeks'
date_col   = 'sickLeaveStartDate'

categorical_features = [
    'sex', 'age_group', 'sex_age_group', 'body_region', 'rupture_type',
]

engineered_numeric_features = [
    'age', 'severity_num', 'is_fracture', 'is_open_fracture',
    'is_surgical', 'is_burn', 'burn_thermal_num', 'burn_chemical_num',
    'has_preexisting', 'has_complication', 'is_physical_worker',
    'is_mental_worker', 'fracture_complexity_num',
    'diag_sev_target_enc', 'diagnosis_root_target_enc',
    'severity_within_diag_rank', 'diag_severity_spread', 'severity_x_spread',
]
N_NUMERIC = len(engineered_numeric_features)  # 18

bert_pca_features       = [f'bert_pca_{i}' for i in range(64)]
vae_features            = [f'vae_diag_{i}' for i in range(32)]
secondary_bert_features = [f'sec_bert_{i}' for i in range(N_SEC_BERT)]
secondary_vae_features  = [f'sec_vae_{i}'  for i in range(N_SEC_VAE)]

# MULTI-MODAL Mixture Of Experts — 6 MODALITIES
class MultiModalMoE(nn.Module):
    def __init__(self, n_numeric, n_bert, n_vae, n_sec_bert, n_sec_vae, cat_cardinalities, 
                 n_mechanisms, emb_dim=8, hidden_dim=64, dropout=0.2):
        super().__init__()

        # SHARED ENCODERS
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
        # medBERT primary diag
        self.encoder_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout), # 64 --> 64
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # VAE primary code
        self.encoder_vae = nn.Sequential(
            nn.Linear(n_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout)) # 32 --> 64
        # medBERT secondary diag
        self.encoder_sec_bert = nn.Sequential(
            nn.Linear(n_sec_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout)) # 32 --> 64
        # VAE secondary codes
        self.encoder_sec_vae = nn.Sequential(
            nn.Linear(n_sec_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout)) # 32 --> 64

        # SHARED FUSION layer (6 x 64 = 384)
        self.fusion_base = nn.Sequential(
            nn.Linear(hidden_dim * 6, 128), nn.ReLU(), nn.Dropout(dropout), # 384 --> 128
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout)) # 128 --> 64

        # 6 MECHANISM HEADS
        self.heads = nn.ModuleList([
            nn.Linear(64, 1) for _ in range(n_mechanisms) # 64 --> 1
        ])

    def forward(self, x_num, x_cat, x_bert, x_vae, x_sec_bert, x_sec_vae):
        # Shared encoding
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(emb_list, dim=1)

        h_num = self.encoder_numeric(x_num)
        h_cat = self.encoder_cat(x_cat_emb)
        h_bert = self.encoder_bert(x_bert)
        h_vae = self.encoder_vae(x_vae)
        h_sb = self.encoder_sec_bert(x_sec_bert)
        h_sv = self.encoder_sec_vae(x_sec_vae)

        h = torch.cat([h_num, h_cat, h_bert, h_vae, h_sb, h_sv], dim=1)
        shared = self.fusion_base(h)

        # Each head produces one scalar per sample → (batch, n_mechanisms)
        outputs = torch.cat([head(shared) for head in self.heads], dim=1)
        return outputs


# LOAD DATA
print("LOADING DATA (MoE v2: 6 modalities)")

df = pd.read_pickle('../../data/df_lean_with_both_secondary.pkl')
print(f"Data loaded: {df.shape[0]:,} × {df.shape[1]}")

required = (['diag_sev_target_enc'] + secondary_bert_features[:3] + secondary_vae_features[:3])
missing = [c for c in required if c not in df.columns]
if missing:
    raise SystemExit(f"Missing features: {missing}")
print("All modalities are present!")

df_sorted = df.sort_values(date_col).reset_index(drop=True)
split_idx = int(0.8 * len(df_sorted))
train_df = df_sorted.iloc[:split_idx].copy()
test_df  = df_sorted.iloc[split_idx:].copy()
print(f"Train: {len(train_df):,} | Test: {len(test_df):,}")

# Encode categoricals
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

# Mechanism routing
mech_categories = sorted(df['injury_mechanism'].astype(str).unique())
mech_map = {cat: i for i, cat in enumerate(mech_categories)}
N_MECHANISMS = len(mech_categories)
print(f"\nInjury mechanisms:")
for cat, idx in mech_map.items():
    print(f"  {idx}: {cat}")

train_df['mech_code'] = train_df['injury_mechanism'].astype(str).map(mech_map).astype('int64')
test_df['mech_code']  = test_df['injury_mechanism'].astype(str).map(mech_map).astype('int64')


def extract(d):
    """
    Returns dictionary with each modality as element 'modality' : [column_values]
    """
    return {
        'numeric':  d[engineered_numeric_features].values.astype(np.float32),
        'cat':      d[categorical_features].values.astype(np.int64),
        'bert':     d[bert_pca_features].values.astype(np.float32),
        'vae':      d[vae_features].values.astype(np.float32),
        'sec_bert': d[secondary_bert_features].values.astype(np.float32),
        'sec_vae':  d[secondary_vae_features].values.astype(np.float32),
    }

X_train = extract(train_df)
X_test  = extract(test_df)
y_train = train_df[target_col].values.astype(np.float32)
y_test  = test_df[target_col].values.astype(np.float32)
mech_train = train_df['mech_code'].values
mech_test  = test_df['mech_code'].values

# Scale each continuous modality
scaler_num      = StandardScaler()
scaler_bert     = StandardScaler()
scaler_vae      = StandardScaler()
scaler_sec_bert = StandardScaler()
scaler_sec_vae  = StandardScaler()

X_train['numeric']  = scaler_num.fit_transform(X_train['numeric']).astype(np.float32)
X_test['numeric']   = scaler_num.transform(X_test['numeric']).astype(np.float32)
X_train['bert']     = scaler_bert.fit_transform(X_train['bert']).astype(np.float32)
X_test['bert']      = scaler_bert.transform(X_test['bert']).astype(np.float32)
X_train['vae']      = scaler_vae.fit_transform(X_train['vae']).astype(np.float32)
X_test['vae']       = scaler_vae.transform(X_test['vae']).astype(np.float32)
X_train['sec_bert'] = scaler_sec_bert.fit_transform(X_train['sec_bert']).astype(np.float32)
X_test['sec_bert']  = scaler_sec_bert.transform(X_test['sec_bert']).astype(np.float32)
X_train['sec_vae']  = scaler_sec_vae.fit_transform(X_train['sec_vae']).astype(np.float32)
X_test['sec_vae']   = scaler_sec_vae.transform(X_test['sec_vae']).astype(np.float32)

for name in ['numeric', 'bert', 'vae', 'sec_bert', 'sec_vae']:
    n_tr = int(np.isnan(X_train[name]).sum())
    n_te = int(np.isnan(X_test[name]).sum())
    if n_tr + n_te > 0:
        print(f"  Sanitizing {name}: {n_tr} NaN train, {n_te} NaN test")
    X_train[name] = np.nan_to_num(X_train[name], nan=0.0)
    X_test[name]  = np.nan_to_num(X_test[name], nan=0.0)


# HELPER FUNCTIONS
def make_loader(X_dict, y, mech, batch_size=BATCH_SIZE, shuffle=True):
    """
    Transforms all arrays from data dictionary into tensors and makes a DataLoader out of them
    """
    tensors = (
        torch.tensor(X_dict['numeric'],  dtype=torch.float32),
        torch.tensor(X_dict['cat'],      dtype=torch.long),
        torch.tensor(X_dict['bert'],     dtype=torch.float32),
        torch.tensor(X_dict['vae'],      dtype=torch.float32),
        torch.tensor(X_dict['sec_bert'], dtype=torch.float32),
        torch.tensor(X_dict['sec_vae'],  dtype=torch.float32),
        torch.tensor(y,                  dtype=torch.float32),
        torch.tensor(mech,               dtype=torch.long),
    )
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle)

def subset(X_dict, idx):
    return {k: v[idx] for k, v in X_dict.items()}

def predict_all(model, X_dict, mech_array, batch_size=1024):
    """
    Predicts by selecting the active head's output per sample
    """
    model.eval()
    preds = []
    with torch.no_grad():
        n = len(X_dict['numeric'])
        for i in range(0, n, batch_size):
            sl = slice(i, i + batch_size)
            x_num  = torch.tensor(X_dict['numeric'][sl],  dtype=torch.float32).to(device)
            x_cat  = torch.tensor(X_dict['cat'][sl],      dtype=torch.long).to(device)
            x_bert = torch.tensor(X_dict['bert'][sl],     dtype=torch.float32).to(device)
            x_vae  = torch.tensor(X_dict['vae'][sl],      dtype=torch.float32).to(device)
            x_sb   = torch.tensor(X_dict['sec_bert'][sl], dtype=torch.float32).to(device)
            x_sv   = torch.tensor(X_dict['sec_vae'][sl],  dtype=torch.float32).to(device)
            mech_batch = torch.tensor(mech_array[sl],     dtype=torch.long).to(device)

            preds_all = model(x_num, x_cat, x_bert, x_vae, x_sb, x_sv)
            active = preds_all[torch.arange(len(mech_batch)), mech_batch]
            preds.append(active.cpu().numpy())
    return np.concatenate(preds)


# TRAIN THE MoE
print("\nTRAINING MULTI-HEAD MOE (v2: 6 modalities)")

# Internal train/val split (15% of training data for early stopping)
n_train_total = len(y_train)
n_val = int(0.15 * n_train_total)
idx_all = np.arange(n_train_total)
np.random.RandomState(SEED).shuffle(idx_all)
idx_val = idx_all[:n_val]
idx_tr  = idx_all[n_val:]

X_tr = subset(X_train, idx_tr)
X_va = subset(X_train, idx_val)
y_tr = y_train[idx_tr]
y_va = y_train[idx_val]
mech_tr = mech_train[idx_tr]
mech_va = mech_train[idx_val]

train_loader = make_loader(X_tr, y_tr, mech_tr)
val_loader   = make_loader(X_va, y_va, mech_va, shuffle=False)

model = MultiModalMoE(
    n_numeric=N_NUMERIC,
    n_bert=64,
    n_vae=32,
    n_sec_bert=N_SEC_BERT,
    n_sec_vae=N_SEC_VAE,
    cat_cardinalities=cat_cardinalities,
    n_mechanisms=N_MECHANISMS,
    emb_dim=EMB_DIM,
    hidden_dim=HIDDEN_DIM,
    dropout=DROPOUT,
).to(device)

print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

best_val_mae = float('inf')
epochs_no_improve = 0
train_losses, val_maes = [], []

for epoch in range(N_EPOCHS):
    model.train()
    total_loss = 0
    for x_num, x_cat, x_bert, x_vae, x_sb, x_sv, y, mech in train_loader:
        x_num, x_cat = x_num.to(device), x_cat.to(device)
        x_bert, x_vae = x_bert.to(device), x_vae.to(device)
        x_sb, x_sv = x_sb.to(device), x_sv.to(device)
        y = y.to(device)
        mech = mech.to(device)

        optimizer.zero_grad()
        preds_all = model(x_num, x_cat, x_bert, x_vae, x_sb, x_sv)  # (batch, 6)

        # select the prediction of the head matching the true mechanism!
        active = preds_all[torch.arange(len(y)), mech]
        loss = criterion(active, y)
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
        for x_num, x_cat, x_bert, x_vae, x_sb, x_sv, y, mech in val_loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            x_bert, x_vae = x_bert.to(device), x_vae.to(device)
            x_sb, x_sv = x_sb.to(device), x_sv.to(device)
            mech = mech.to(device)
            
            preds_all = model(x_num, x_cat, x_bert, x_vae, x_sb, x_sv)
            active = preds_all[torch.arange(len(mech)), mech]
            
            val_preds.append(active.cpu().numpy())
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
        torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'moe_v2.pt'))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'moe_best.pt'), map_location=device))
print(f"\nTraining complete. Best Val MAE: {best_val_mae:.4f}")


# EVALUATE ON TEST SET
print("\nEVALUATION ON TEST SET:")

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
    'Weller (baseline)':          {'mae': 3.586, 'rmse': 5.394, 'r2': 0.200, 'bias': None},
    'XGBoost':                    {'mae': 3.262, 'rmse': 4.721, 'r2': 0.388, 'bias': None},
    'Single-Model NN':            {'mae': 3.156, 'rmse': 4.680, 'r2': 0.398, 'bias': +0.043},
    'Shared-Backbone MoE (v1)':   {'mae': 3.143, 'rmse': 4.685, 'r2': 0.397, 'bias': -0.044},
    'Two-Stage (Fix #1)':         {'mae': 3.182, 'rmse': 4.711, 'r2': 0.391, 'bias': -0.034},
    '6 Regressors (v1)':          {'mae': 3.111, 'rmse': 4.702, 'r2': 0.393, 'bias': -0.205},
    '6 Regressors (v2, +int)':    {'mae': 3.117, 'rmse': 4.703, 'r2': 0.393, 'bias': -0.142},
    '6 Regressors (v3, +sBERT)':  {'mae': 3.120, 'rmse': 4.681, 'r2': 0.398, 'bias': -0.061},
    'MoE (v2, +both)':            metrics(y_test, y_pred_moe),
}

print("\nMODEL COMPARISON")
print("\nThe results of models that are not MoE v2 are HARD CODED!\n")
print(f"{'Model':<32} {'MAE':>10} {'RMSE':>10} {'R²':>10} {'Bias':>10}")
print("-" * 90)
for name, m in results.items():
    bias_str = f"{m['bias']:+.3f}" if m['bias'] is not None else "  —"
    print(f"{name:<32} {m['mae']:>10.3f} {m['rmse']:>10.3f} "
          f"{m['r2']:>10.3f} {bias_str:>10}")
print("-" * 90)

# MoE v2 (this newest version)
moe_v2 = results['MoE (2, +both)']['mae']
# MoE v2 (4 blocks, instead of 6, previous result)
mae_moe_v1 = results['Shared-Backbone MoE (v1)']['mae']
# Weller Rule
mae_w = results['Weller (baseline)']['mae']

print(f"\nKey comparisons:")
print(f"   MoE v2 vs MoE v1:    {moe_v2 - mae_moe_v1:+.3f} weeks "
      f"({(moe_v2-mae_moe_v1)/mae_moe_v1*100:+.1f}%)")
print(f"   MoE v2 vs Weller:    {moe_v2 - mae_w:+.3f} weeks "
      f"({(moe_v2-mae_w)/mae_w*100:+.1f}%)")


# PER-MECHANISM BREAKDOWN
print("\nPER-MECHANISM PERFORMANCE (on test set):")

mech_names = list(mech_map.keys())
print(f"{'Mechanism':<24} {'n':>6} {'MAE':>10} {'Bias':>10}")
print("-" * 55)
for m_val in range(N_MECHANISMS):
    mask = mech_test == m_val
    if mask.sum() == 0:
        continue
    mae  = np.abs(y_pred_moe[mask] - y_test[mask]).mean()
    bias = (y_pred_moe[mask] - y_test[mask]).mean()
    print(f"{mech_names[m_val]:<24} {mask.sum():>6,} {mae:>10.3f} {bias:>+10.3f}")


# PER-SEVERITY vs WELLER
print("\nPER-SEVERITY COMPARISON vs WELLER:")

try:
    df_base = pd.read_pickle('../../data/df_with_engineered_features.pkl')
    df_base_sorted = df_base.sort_values(date_col).reset_index(drop=True)
    severity_test = df_base_sorted.iloc[split_idx:]['weller_severity'].values
    assert len(severity_test) == len(y_test)

    weller_maes = {'Leicht': 2.845, 'Mittel': 4.224, 'Schwer': 6.276}
    print(f"\n{'Severity':<12} {'n':>8} {'Weller MAE':>12} {'MoE v2 MAE':>12} {'delta':>10}")
    print("-" * 62)
    for sev in ['Leicht', 'Mittel', 'Schwer']:
        mask = severity_test == sev
        if mask.sum() < 10:
            continue
        w_mae = weller_maes[sev]
        m_mae = mean_absolute_error(y_test[mask], y_pred_moe[mask])
        print(f"{sev:<12} {mask.sum():>8,} {w_mae:>12.3f} {m_mae:>12.3f} {m_mae - w_mae:>+10.3f}")
    print("-" * 62)
except Exception as e:
    print(f"Per-severity comparison skipped: {e}")


# SAVE
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred.npy'), y_pred_moe)
np.save(os.path.join(RESULTS_DIR, 'y_mech_test.npy'), mech_test)

test_metadata = test_df[['sex', 'age_group', 'sex_age_group', 'body_region', 'rupture_type', target_col, date_col]].reset_index(drop=True)
test_metadata.to_parquet(os.path.join(RESULTS_DIR, 'test_metadata.parquet'), index=False)

with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/")