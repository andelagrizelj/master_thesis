"""
multi-modal_neural_network.py
-----------------------------------------------------------------------
Multi-Modal Neural Network with 4 encoder modalities: numerical, categorical, 
medBERT for primary diagnosis treatment text, VAE for primary diagnosis Weller key

Architecture:
  - Shared Multi-Modal Encoders (Numeric, Categorical, BERT, VAE)
  - Shared Fusion MLP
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
import time
import os
import joblib
import json

# Set seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

# Load dataset (117 columns)
df = pd.read_pickle('../../data/df_lean_for_models.pkl')
print(f"Data loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")
print(f"\nColumn names (first 25):")
print(df.columns.tolist()[:25])

# Defining feature groups by modality
target_col = 'sickLeaveWeeks'
date_col   = 'sickLeaveStartDate'

# Categorical features (embeddings)
categorical_features = [
    'sex',
    'age_group',
    'sex_age_group',
    'body_region',
    'injury_mechanism',
    'rupture_type',
]

# Engineered numeric features
engineered_numeric_features = [
    'age',
    'severity_num',
    'is_fracture',
    'is_open_fracture',
    'is_surgical',
    'is_burn',
    'burn_thermal_num',
    'burn_chemical_num',
    'has_preexisting',
    'has_complication',
    'is_physical_worker',
    'is_mental_worker',
    'fracture_complexity_num',
]

# BERT PCA features (64 dims)
bert_pca_features = [f'bert_pca_{i}' for i in range(64)]

# VAE latent features (32 dims)
vae_features = [f'vae_diag_{i}' for i in range(32)]

# Sanity check: all should exist in df
all_features = (
    categorical_features
    + engineered_numeric_features
    + bert_pca_features
    + vae_features
)
missing = [c for c in all_features if c not in df.columns]
print(f"\nMissing features: {missing}")
print(f"\nFeature group sizes:")
print(f"  Categorical:         {len(categorical_features)}")
print(f"  Engineered numeric:  {len(engineered_numeric_features)}")
print(f"  BERT PCA:            {len(bert_pca_features)}")
print(f"  VAE latent:          {len(vae_features)}")
print(f"  TOTAL:               {len(all_features)}")

# Temporal Train / Test split
# Sort by date, reset index
df_sorted = df.sort_values(date_col).reset_index(drop=True)
split_idx = int(0.8 * len(df_sorted))

train_df = df_sorted.iloc[:split_idx].copy()
test_df  = df_sorted.iloc[split_idx:].copy()

print(f"Temporal split complete")
print(f"   Train: {len(train_df):,} rows (earliest 80%)")
print(f"   Test:  {len(test_df):,} rows (latest 20%)")

#--------------------------------------------------------------
# Encoding categorcals as integers (for embedding lookup)
# 
# Embedding layers need integer codes (0, 1, 2, …) so we build 
# a consistent mapping across train/test
#--------------------------------------------------------------

# Convert categorical columns to 'category' dtype, then to codes
for col in categorical_features:
    # Combine train + test to get consistent category mapping
    full_col = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
    categories = sorted(full_col.unique())
    cat_map = {cat: i for i, cat in enumerate(categories)}
    
    train_df[col] = train_df[col].astype(str).map(cat_map).astype('int64')
    test_df[col]  = test_df[col].astype(str).map(cat_map).astype('int64')

# Compute cardinality (number of unique categories per column)
# Count categories using the SAME mapping we used for encoding
cat_cardinalities = []
for col in categorical_features:
    n_train = train_df[col].max() + 1
    n_test = test_df[col].max() + 1
    cat_cardinalities.append(max(n_train, n_test))

# Show result
print(f"\nCategorical cardinalities:")
for col, card in zip(categorical_features, cat_cardinalities):
    print(f"   {col}: {card}")

# Extract feature metrics per modality
def extract_modalities(df_):
    return {
        'numeric': df_[engineered_numeric_features].values.astype(np.float32),
        'cat':     df_[categorical_features].values.astype(np.int64),
        'bert':    df_[bert_pca_features].values.astype(np.float32),
        'vae':     df_[vae_features].values.astype(np.float32),
    }

X_train = extract_modalities(train_df)
X_test  = extract_modalities(test_df)

y_train = train_df[target_col].values.astype(np.float32)
y_test  = test_df[target_col].values.astype(np.float32)

print(f"\nModality shapes:")
print(f"   Train numeric: {X_train['numeric'].shape}")
print(f"   Train cat:     {X_train['cat'].shape}")
print(f"   Train bert:    {X_train['bert'].shape}")
print(f"   Train vae:     {X_train['vae'].shape}")
print(f"   Train target:  {y_train.shape}")

#--------------------------------------------------------------
# Normalize continuous modalities (fit on train, transform on test) 
# (we fit the scaler on training data only to avoid data leakage)
#--------------------------------------------------------------
scaler_num  = StandardScaler()
scaler_bert = StandardScaler()
scaler_vae  = StandardScaler()

X_train['numeric'] = scaler_num.fit_transform(X_train['numeric']).astype(np.float32)
X_test['numeric']  = scaler_num.transform(X_test['numeric']).astype(np.float32)

X_train['bert'] = scaler_bert.fit_transform(X_train['bert']).astype(np.float32)
X_test['bert']  = scaler_bert.transform(X_test['bert']).astype(np.float32)

X_train['vae'] = scaler_vae.fit_transform(X_train['vae']).astype(np.float32)
X_test['vae']  = scaler_vae.transform(X_test['vae']).astype(np.float32)

# Sanitize NaN/Inf that may have crept in during scaling
for name in ['numeric', 'bert', 'vae']:
    X_train[name] = np.nan_to_num(X_train[name], nan=0.0, posinf=0.0, neginf=0.0)
    X_test[name]  = np.nan_to_num(X_test[name],  nan=0.0, posinf=0.0, neginf=0.0)

print("Sanitized NaN/Inf values in all continuous modalities.")

#--------------------------------------------------------------
# Defining the Multi-Modal Neural Network
# - Separate encoders per modality so each one is transformed optimally before fusion
# - Embeddings for categoricals to learn similarities (55-64 close to 65+)
# - Dropout 0.2 to prevent overfitting
# - Fusion MLP to learn cross-modal interactions
#--------------------------------------------------------------
class MultiModalNet(nn.Module):
    def __init__(self, n_numeric, n_bert, n_vae,
                 cat_cardinalities, emb_dim=8,
                 hidden_dim=64, dropout=0.2):
        super().__init__()
        
        # Categorical embeddings (one per categorical column)
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, emb_dim) for card in cat_cardinalities
        ])
        cat_out_dim = len(cat_cardinalities) * emb_dim
        
        # Numeric encoder
        self.encoder_numeric = nn.Sequential(
            nn.Linear(n_numeric, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Categorical encoder
        self.encoder_cat = nn.Sequential(
            nn.Linear(cat_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # BERT encoder
        self.encoder_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # VAE encoder
        self.encoder_vae = nn.Sequential(
            nn.Linear(n_vae, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        
        # Fusion MLP
        fusion_dim = hidden_dim * 4
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
    
    def forward(self, x_num, x_cat, x_bert, x_vae):
        # Embed categoricals
        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(emb_list, dim=1)
        
        # Encode each modality
        h_num  = self.encoder_numeric(x_num)
        h_cat  = self.encoder_cat(x_cat_emb)
        h_bert = self.encoder_bert(x_bert)
        h_vae  = self.encoder_vae(x_vae)
        
        # Fusion
        h = torch.cat([h_num, h_cat, h_bert, h_vae], dim=1)
        return self.fusion(h).squeeze(-1)

# Instantiate the model
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

model = MultiModalNet(
    n_numeric=X_train['numeric'].shape[1],
    n_bert=X_train['bert'].shape[1],
    n_vae=X_train['vae'].shape[1],
    cat_cardinalities=cat_cardinalities,
    emb_dim=8,
    hidden_dim=64,
    dropout=0.2,
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total trainable parameters: {total_params:,}")

# Dataloaders
def to_tensor(arr, dtype=torch.float32):
    return torch.tensor(arr, dtype=dtype)

# ---------------------------------------------------------------------------
# Internal train/val split for early stopping.
# Same convention as multi-head_moe_v2.py / six_ind_regressors_v1.py:
# 15% of the TRAINING rows, drawn with RandomState(SEED).shuffle. The temporal
# test block is never used for stopping, checkpointing or LR scheduling.
# ---------------------------------------------------------------------------
SEED = 42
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
print(f"\nInternal split -> train: {len(y_tr):,} | val: {len(y_va):,} | "
      f"test (untouched): {len(y_test):,}")

train_tensors = (
    to_tensor(X_tr['numeric']),
    to_tensor(X_tr['cat'], dtype=torch.long),
    to_tensor(X_tr['bert']),
    to_tensor(X_tr['vae']),
    to_tensor(y_tr),
)

val_tensors = (
    to_tensor(X_va['numeric']),
    to_tensor(X_va['cat'], dtype=torch.long),
    to_tensor(X_va['bert']),
    to_tensor(X_va['vae']),
    to_tensor(y_va),
)

test_tensors = (
    to_tensor(X_test['numeric']),
    to_tensor(X_test['cat'], dtype=torch.long),
    to_tensor(X_test['bert']),
    to_tensor(X_test['vae']),
    to_tensor(y_test),
)

batch_size = 512
train_loader = DataLoader(TensorDataset(*train_tensors), batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(TensorDataset(*val_tensors),   batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(TensorDataset(*test_tensors),  batch_size=batch_size, shuffle=False)

print("\nINPUT DATA CHECK:")
for name in ['numeric', 'cat', 'bert', 'vae']:
    X = X_train[name]
    n_nan = np.isnan(X).sum() if X.dtype.kind == 'f' else 0
    n_inf = np.isinf(X).sum() if X.dtype.kind == 'f' else 0
    print(f"  {name:8s}: NaN={n_nan}, Inf={n_inf}, shape={X.shape}, dtype={X.dtype}")

print(f"  y_train : NaN={np.isnan(y_train).sum()}, Inf={np.isinf(y_train).sum()}")

# Training loop
#criterion = nn.HuberLoss(delta=1.0)  # Robust to outliers
criterion = nn.MSELoss()  # Pure MSE (matches XGBoost's objective)
#criterion = torch.nn.functional.smooth_l1_loss # Log-cosh (smooth, robust, but MSE-like for small errors)

optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x_num, x_cat, x_bert, x_vae, y in loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            x_bert, x_vae = x_bert.to(device), x_vae.to(device)
            pred = model(x_num, x_cat, x_bert, x_vae)
            preds.append(pred.cpu().numpy())
            targets.append(y.numpy())
    return np.concatenate(preds), np.concatenate(targets)

n_epochs = 100
patience = 25
best_val_mae = float('inf')
epochs_no_improve = 0
train_losses, val_maes = [], []

print("\nStarting training...")
start_time = time.time()

for epoch in range(n_epochs):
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

        # gradient clipping (solves exploding gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss += loss.item() * len(y)
    
    avg_train_loss = total_loss / len(train_loader.dataset)
    val_preds, val_true = evaluate(model, val_loader)
    val_mae = mean_absolute_error(val_true, val_preds)
    
    train_losses.append(avg_train_loss)
    val_maes.append(val_mae)
    scheduler.step(val_mae)
    
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} | Val MAE: {val_mae:.4f}")
    
    # Early stopping + best model checkpoint
    if val_mae < best_val_mae:
        best_val_mae = val_mae
        epochs_no_improve = 0
        os.makedirs('models', exist_ok=True)
        torch.save(model.state_dict(), 'models/multimodal_nn_best2.pt')
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

train_time = time.time() - start_time
print(f"\nTraining complete in {train_time:.1f} seconds.")
print(f"Best internal Val MAE (early stopping): {best_val_mae:.4f} weeks")

model.load_state_dict(torch.load('models/multimodal_nn_best2.pt'))
y_pred_nn, y_true_nn = evaluate(model, test_loader)

mae_nn  = mean_absolute_error(y_true_nn, y_pred_nn)
rmse_nn = np.sqrt(mean_squared_error(y_true_nn, y_pred_nn))
r2_nn   = r2_score(y_true_nn, y_pred_nn)

print("\nSTATISTICS:")
print("MAE = " + str(mae_nn))
print("RMSE = " + str(rmse_nn))
print("R² = " + str(r2_nn))


# PLOT TRAINING CURVES
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

#ax1.plot(train_losses, label='Train Loss (Huber)', color='steelblue')
ax1.plot(train_losses, label='Train Loss (MSE)', color='steelblue')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.set_title('Training Loss')
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(val_maes, label='Validation MAE', color='red')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('MAE (weeks)')
ax2.set_title('Validation MAE')
ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../../figures/nn_training_curves.png', dpi=300)
plt.show()


# SAVE MODEL + SCALERS
torch.save(model.state_dict(), 'models/multimodal_nn_final2.pt')
joblib.dump(scaler_num,  'models/scaler_num2.pkl')
joblib.dump(scaler_bert, 'models/scaler_bert2.pkl')
joblib.dump(scaler_vae,  'models/scaler_vae2.pkl')
print("\nModel + scalers saved.")

# SAVE PREDICTIONS + TEST METADATA FOR DOWNSTREAM ANALYSIS
# Directory setup
RESULTS_DIR = '../../results/multi-modal_neural_network'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Save predictions and ground truth
np.save(os.path.join(RESULTS_DIR, 'y_true.npy'), y_true_nn)
np.save(os.path.join(RESULTS_DIR, 'y_pred.npy'), y_pred_nn)
np.save(os.path.join(RESULTS_DIR, 'residuals.npy'), y_pred_nn - y_true_nn)

# Save test metadata (aligned with predictions, temporally sorted)
test_metadata = test_df[[
    'sex', 'age_group', 'sex_age_group',
    'body_region', 'injury_mechanism', 'rupture_type',
    target_col, date_col
]].reset_index(drop=True)
test_metadata.to_parquet(os.path.join(RESULTS_DIR, 'test_metadata.parquet'), index=False)

# Save metrics
with open(os.path.join(RESULTS_DIR, 'metrics.json'), 'w') as f:
    json.dump({
        'mae':  float(mae_nn),
        'rmse': float(rmse_nn),
        'r2':   float(r2_nn),
    }, f, indent=2)

# Save feature group definitions for reproducibility
with open(os.path.join(RESULTS_DIR, 'feature_groups.json'), 'w') as f:
    json.dump({
        'categorical_features': categorical_features,
        'engineered_numeric_features': engineered_numeric_features,
        'bert_pca_features': bert_pca_features,
        'vae_features': vae_features,
    }, f, indent=2)

print(f"\nAnalysis files saved to {RESULTS_DIR}/")
print(f"   - y_true.npy, y_pred.npy, residuals.npy")
print(f"   - test_metadata.parquet")
print(f"   - metrics.json, feature_groups.json")