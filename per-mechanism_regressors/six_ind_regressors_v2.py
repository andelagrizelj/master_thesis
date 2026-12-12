"""
six_ind_regressors_v2.py
----------------------------------------------------------------------------
6 independent regressors (one per injury mechanism) with 6 input modalities:
  - Numeric (18: 13 engineered + 5 interactions)
  - Categorical (5 columns, embedded)
  - Primary BERT (64 PCA dims from wellerMethod_diag1)
  - Primary VAE (32 latent dims from wellerKey_diag1)
  - Secondary BERT (32 PCA dims from wellerMethod_diag2/3/4)
  - Secondary VAE (32 latent dims from wellerKey_diag2/3/4)

This is the full model — all available signals combined.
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
BATCH_SIZE  = 512
N_EPOCHS    = 100
PATIENCE    = 25
LR          = 1e-3
WEIGHT_DECAY= 1e-4
DROPOUT     = 0.2
HIDDEN_DIM  = 64
EMB_DIM     = 8
N_SEC_BERT  = 32
N_SEC_VAE   = 32
SEED        = 42

MODELS_DIR  = '../../models/six_regressors_v5'
RESULTS_DIR = '../../results/six_regressors_v5'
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


# MULTI-MODAL NET - 6 MODALITIES
class MultiModalNet(nn.Module):
    def __init__(self, n_numeric, n_bert, n_vae, n_sec_bert, n_sec_vae, cat_cardinalities, emb_dim=8, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, emb_dim) for card in cat_cardinalities
        ])
        cat_out_dim = len(cat_cardinalities) * emb_dim
        
        # numerical encoder
        self.encoder_numeric = nn.Sequential(
            nn.Linear(n_numeric, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # categorical encoder
        self.encoder_cat = nn.Sequential(
            nn.Linear(cat_out_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        # medBERT primary diag treatment text encoder
        self.encoder_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # VAE primary diag key encoder
        self.encoder_vae = nn.Sequential(
            nn.Linear(n_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        # medBERT secondary diag treatment textsencoder
        self.encoder_sec_bert = nn.Sequential(
            nn.Linear(n_sec_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        # VAE secondary diag key encoder
        self.encoder_sec_vae = nn.Sequential(
            nn.Linear(n_sec_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        # 6 × 64 = 384 input to fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 6, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1))

    def forward(self, x_num, x_cat, x_bert, x_vae, x_sec_bert, x_sec_vae):
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(emb_list, dim=1)

        h_num = self.encoder_numeric(x_num)
        h_cat = self.encoder_cat(x_cat_emb)
        h_bert = self.encoder_bert(x_bert)
        h_vae = self.encoder_vae(x_vae)
        h_sb = self.encoder_sec_bert(x_sec_bert)
        h_sv = self.encoder_sec_vae(x_sec_vae)

        h = torch.cat([h_num, h_cat, h_bert, h_vae, h_sb, h_sv], dim=1)
        return self.fusion(h).squeeze(-1)


# LOAD DATA
print("\nLOADING DATA (v2: BERT + VAE for secondary diagnoses)")

df = pd.read_pickle('../../data/df_lean_with_both_secondary.pkl')
print(f"Data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# all modalities present
required = (['diag_sev_target_enc']
            + secondary_bert_features[:3]
            + secondary_vae_features[:3]
            + bert_pca_features[:3]
            + vae_features[:3])

# Temporal split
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

# Mechanism routing label
mech_categories = sorted(df['injury_mechanism'].astype(str).unique())
mech_map = {cat: i for i, cat in enumerate(mech_categories)}
print(f"\nInjury mechanisms:")
for cat, idx in mech_map.items():
    print(f"  {idx}: {cat}")

train_df['mech_code'] = train_df['injury_mechanism'].astype(str).map(mech_map).astype('int64')
test_df['mech_code']  = test_df['injury_mechanism'].astype(str).map(mech_map).astype('int64')


def extract(d):
    """
    Extract all 6 modalities from a dataframe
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

# Scale each continuous modality independently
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

# Sanitize NaN/Inf in all continuous modalities
for name in ['numeric', 'bert', 'vae', 'sec_bert', 'sec_vae']:
    n_tr = int(np.isnan(X_train[name]).sum())
    n_te = int(np.isnan(X_test[name]).sum())
    if n_tr + n_te > 0:
        print(f"  Sanitizing {name}: {n_tr} NaN train, {n_te} test")
    X_train[name] = np.nan_to_num(X_train[name], nan=0.0)
    X_test[name]  = np.nan_to_num(X_test[name], nan=0.0)


# HELPER FUNCTIONS
def make_loader(X_dict, y, batch_size=BATCH_SIZE, shuffle=True):
    tensors = (
        torch.tensor(X_dict['numeric'],  dtype=torch.float32),
        torch.tensor(X_dict['cat'],      dtype=torch.long),
        torch.tensor(X_dict['bert'],     dtype=torch.float32),
        torch.tensor(X_dict['vae'],      dtype=torch.float32),
        torch.tensor(X_dict['sec_bert'], dtype=torch.float32),
        torch.tensor(X_dict['sec_vae'],  dtype=torch.float32),
        torch.tensor(y,                  dtype=torch.float32),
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
            x_num  = torch.tensor(X_dict['numeric'][sl],  dtype=torch.float32).to(device)
            x_cat  = torch.tensor(X_dict['cat'][sl],      dtype=torch.long).to(device)
            x_bert = torch.tensor(X_dict['bert'][sl],     dtype=torch.float32).to(device)
            x_vae  = torch.tensor(X_dict['vae'][sl],      dtype=torch.float32).to(device)
            x_sb   = torch.tensor(X_dict['sec_bert'][sl], dtype=torch.float32).to(device)
            x_sv   = torch.tensor(X_dict['sec_vae'][sl],  dtype=torch.float32).to(device)
            preds.append(model(x_num, x_cat, x_bert, x_vae, x_sb, x_sv).cpu().numpy())
    return np.concatenate(preds)


# TRAIN 6 INDEPENDENT REGRESSORS
print("\nTRAINING 6 INDEPENDENT REGRESSORS (v2: 6 modalities):")
# for each injury mechanism, one multi-modal neural network
for mech_name, mech_code in mech_map.items():
    print(f"\n{mech_name} (code {mech_code}):")

    tr_mask = mech_train == mech_code
    va_mask = mech_test == mech_code

    X_tr_full = subset(X_train, tr_mask)
    y_tr_full = y_train[tr_mask]

    n_total = len(y_tr_full)
    if n_total < 100:
        print(f"Skipping: only {n_total} samples")
        continue

    n_val = int(0.15 * n_total)
    idx_all = np.arange(n_total)
    np.random.RandomState(SEED).shuffle(idx_all)
    idx_va = idx_all[:n_val]
    idx_tr = idx_all[n_val:]

    X_tr = subset(X_tr_full, idx_tr)
    y_tr = y_tr_full[idx_tr]
    X_va_internal = subset(X_tr_full, idx_va)
    y_va_internal = y_tr_full[idx_va]

    train_loader = make_loader(X_tr, y_tr)
    val_loader   = make_loader(X_va_internal, y_va_internal, shuffle=False)

    model = MultiModalNet(
        n_numeric=N_NUMERIC, 
        n_bert=64, 
        n_vae=32,
        n_sec_bert=N_SEC_BERT, 
        n_sec_vae=N_SEC_VAE,
        cat_cardinalities=cat_cardinalities,
        emb_dim=EMB_DIM, 
        hidden_dim=HIDDEN_DIM, 
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_val_mae = float('inf')
    epochs_no_improve = 0

    for epoch in range(N_EPOCHS):
        model.train()
        # 7 items in the loop
        for x_num, x_cat, x_bert, x_vae, x_sb, x_sv, y in train_loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            x_bert, x_vae = x_bert.to(device), x_vae.to(device)
            x_sb, x_sv = x_sb.to(device), x_sv.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            pred = model(x_num, x_cat, x_bert, x_vae, x_sb, x_sv)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for x_num, x_cat, x_bert, x_vae, x_sb, x_sv, y in val_loader:
                x_num, x_cat = x_num.to(device), x_cat.to(device)
                x_bert, x_vae = x_bert.to(device), x_vae.to(device)
                x_sb, x_sv = x_sb.to(device), x_sv.to(device)
                pred = model(x_num, x_cat, x_bert, x_vae, x_sb, x_sv)
                val_preds.append(pred.cpu().numpy())
                val_true.append(y.numpy())

        val_preds = np.concatenate(val_preds)
        val_true  = np.concatenate(val_true)
        val_mae = mean_absolute_error(val_true, val_preds)
        scheduler.step(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            epochs_no_improve = 0
            torch.save(model.state_dict(),
                       os.path.join(MODELS_DIR, f'mech_{mech_code}.pt'))
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= PATIENCE:
                break

    print(f"Trained on {n_total:,} samples | Best internal Val MAE: {best_val_mae:.3f}")


# EVALUATE
print("\nEVALUATION ON TEST SET:")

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
        n_numeric=N_NUMERIC, 
        n_bert=64, 
        n_vae=32,
        n_sec_bert=N_SEC_BERT, 
        n_sec_vae=N_SEC_VAE,
        cat_cardinalities=cat_cardinalities,
        emb_dim=EMB_DIM, 
        hidden_dim=HIDDEN_DIM, 
        dropout=DROPOUT,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))

    X_mech = subset(X_test, va_mask)
    y_pred_final[va_mask] = predict_all(model, X_mech)

    mae  = mean_absolute_error(y_test[va_mask], y_pred_final[va_mask])
    bias = (y_pred_final[va_mask] - y_test[va_mask]).mean()
    print(f"  {mech_name:<24} n={va_mask.sum():>6,} | MAE={mae:.3f} | Bias={bias:+.3f}")


def metrics(y_true, y_pred):
    return {
        'mae':  float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'r2':   float(r2_score(y_true, y_pred)),
        'bias': float((y_pred - y_true).mean()),
    }

results = metrics(y_test, y_pred_final)
print(metrics)

# PER-SEVERITY vs WELLER
print("\nPER-SEVERITY COMPARISON vs WELLER:")

try:
    # Load base data with weller_severity, sorted to match
    df_base = pd.read_pickle('../../data/df_base_with_weller.pkl')
    df_base_sorted = df_base.sort_values(date_col).reset_index(drop=True)
    test_base = df_base_sorted.iloc[split_idx:]
    
    severity_test = test_base['weller_severity'].values

    weller_maes = {'Leicht': 2.845, 'Mittel': 4.224, 'Schwer': 6.276}
    
    print(f"\n{'Severity':<12} {'n':>8} {'Weller MAE':>12} {'v5 MAE':>10} {'Δ':>10}")
    print("-" * 60)
    for sev in ['Leicht', 'Mittel', 'Schwer']:
        mask = severity_test == sev
        if mask.sum() < 10:
            continue
        w_mae = weller_maes[sev]
        v5_mae = mean_absolute_error(y_test[mask], y_pred_final[mask])
        print(f"{sev:<12} {mask.sum():>8,} {w_mae:>12.3f} {v5_mae:>10.3f} {v5_mae - w_mae:>+10.3f}")
    print("-" * 60)
except Exception as e:
    print(f"Per-severity comparison skipped: {e}")


# SAVE
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_test)
np.save(os.path.join(RESULTS_DIR, 'y_pred.npy'), y_pred_final)
np.save(os.path.join(RESULTS_DIR, 'y_mech_test.npy'), mech_test)

test_metadata = test_df[['sex', 'age_group', 'sex_age_group', 'body_region', 'rupture_type', target_col, date_col]].reset_index(drop=True)
test_metadata.to_parquet(os.path.join(RESULTS_DIR, 'test_metadata.parquet'), index=False)

with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {RESULTS_DIR}/")