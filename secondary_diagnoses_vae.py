"""
secondary_diagnoses_vae.py
======================
Train a VAE on the multi-hot matrix of secondary diagnosis codes
(wellerKey_diag2 + diag3 + diag4) --> 32 latent dimensions.

Key design decisions:
  - Multi-hot matrix across all 3 secondary columns (305 unique codes)
  - VAE trained ONLY on patients with at least one secondary (25.3%)
    --> prevents posterior collapse from 74.7% zero rows
  - For patients without secondaries: latent is set to zero (a distinct
    "no secondary" marker that the NN can recognize)
  - Latent extraction on all 145,850 rows for downstream use
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MultiLabelBinarizer
from tqdm import tqdm
import os
import json

# CONFIG
LATENT_DIM   = 32
HIDDEN_DIM   = 128
N_EPOCHS     = 200
PATIENCE     = 20
LR           = 1e-3
BATCH_SIZE   = 256
BETA         = 1.0
SEED         = 42

RESULTS_DIR = '../results/secondary_vae'
os.makedirs(RESULTS_DIR, exist_ok=True)

np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# LOAD DATA AND BUILD MULTI-HOT MATRIX
print("\nLOADING DATA...")

df = pd.read_pickle('../data/df_with_engineered_features.pkl')
df = df.sort_values('sickLeaveStartDate').reset_index(drop=True)
print(f"Data loaded: {df.shape}")

# Extract secondary codes as list per patient
# column names: wellerKey_diag2, wellerKey_diag3, wellerKey_diag4
def get_secondary_codes(row):
    codes = []
    for col in ['wellerKey_diag2', 'wellerKey_diag3', 'wellerKey_diag4']:
        val = row[col]
        if pd.notna(val) and str(val).strip() not in ['', 'nan', 'None']:
            codes.append(str(val).strip())
    return codes

df['secondary_codes'] = df.apply(get_secondary_codes, axis=1)

# Statistics
n_with_sec = df['secondary_codes'].apply(len).gt(0).sum()
print(f"Patients with secondary codes: {n_with_sec:,} ({n_with_sec/len(df)*100:.1f}%)")

# Build multi-hot matrix
mlb = MultiLabelBinarizer()
matrix = mlb.fit_transform(df['secondary_codes']).astype(np.float32)
print(f"Multi-hot matrix: {matrix.shape} ({matrix.shape[1]} unique secondary codes)")
print(f"Mean codes per patient: {matrix.sum(axis=1).mean():.2f}")
print(f"Max codes per patient: {int(matrix.sum(axis=1).max())}")

# Save the encoder classes for reference
np.save(os.path.join(RESULTS_DIR, 'secondary_code_classes.npy'), mlb.classes_)

# Which columns to extract latent for? ALL 145,850 rows
# (including zero-rows, so the downstream model has a feature for everyone)
has_secondary = matrix.sum(axis=1) > 0

# TEMPORAL SPLIT (train VAE on training rows only)
split_idx = int(0.8 * len(df))
train_mask = np.zeros(len(df), dtype=bool)
train_mask[:split_idx] = True

# VAE trains ONLY on training rows that have at least one secondary
train_vae_mask = train_mask & has_secondary
n_train_vae = int(train_vae_mask.sum())
print(f"\nVAE training rows (train + has secondary): {n_train_vae:,}")

# Validation: 15% of training-with-secondary
np.random.seed(SEED)
vae_train_idx = np.where(train_vae_mask)[0]
np.random.shuffle(vae_train_idx)
n_val = int(0.15 * n_train_vae)
val_idx = vae_train_idx[:n_val]
trn_idx = vae_train_idx[n_val:]

X_trn = matrix[trn_idx]
X_val = matrix[val_idx]
print(f"  VAE train: {len(trn_idx):,} | VAE val: {len(val_idx):,}")

# VAE MODEL
class SecondaryVAE(nn.Module):
    def __init__(self, input_dim, latent_dim=32, hidden_dim=128):
        super().__init__()
        # Encoder
        self.enc_fc1 = nn.Linear(input_dim, hidden_dim)
        self.enc_fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc_mu     = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim // 2, latent_dim)
        
        # Decoder
        self.dec_fc1 = nn.Linear(latent_dim, hidden_dim // 2)
        self.dec_fc2 = nn.Linear(hidden_dim // 2, hidden_dim)
        self.dec_fc3 = nn.Linear(hidden_dim, input_dim)

    def encode(self, x):
        h = F.relu(self.enc_fc1(x))
        h = F.relu(self.enc_fc2(h))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = F.relu(self.dec_fc1(z))
        h = F.relu(self.dec_fc2(h))
        return torch.sigmoid(self.dec_fc3(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

input_dim = matrix.shape[1]
model = SecondaryVAE(input_dim, latent_dim=LATENT_DIM, hidden_dim=HIDDEN_DIM).to(device)
print(f"\nVAE: {input_dim} --> {LATENT_DIM}")
print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

# TRAINING LOOP
trn_loader = DataLoader(TensorDataset(torch.tensor(X_trn)), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.tensor(X_val)), batch_size=BATCH_SIZE, shuffle=False)

optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)

def evaluate(model, loader):
    model.eval()
    total_recon = 0
    total_kl = 0
    n = 0
    with torch.no_grad():
        for (x,) in loader:
            x = x.to(device)
            recon, mu, logvar = model(x)
            recon_loss = F.binary_cross_entropy(recon, x, reduction='sum')
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            total_recon += recon_loss.item()
            total_kl += kl_loss.item()
            n += len(x)
    return total_recon / n, total_kl / n

print("\nTRAINING SECONDARY VAE...")

best_val_loss = float('inf')
epochs_no_improve = 0
history = []

for epoch in range(N_EPOCHS):
    model.train()
    total_loss = 0
    n = 0
    for (x,) in trn_loader:
        x = x.to(device)
        optimizer.zero_grad()
        recon, mu, logvar = model(x)
        recon_loss = F.binary_cross_entropy(recon, x, reduction='sum')
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        loss = (recon_loss + BETA * kl_loss) / len(x)
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
       
        optimizer.step()
        total_loss += loss.item() * len(x)
        n += len(x)

    avg_train_loss = total_loss / n
    val_recon, val_kl = evaluate(model, val_loader)
    val_loss = val_recon + BETA * val_kl
    scheduler.step(val_loss)
    history.append({'epoch': epoch+1, 'train': avg_train_loss, 'val_recon': val_recon, 'val_kl': val_kl, 'val_total': val_loss})

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"Epoch {epoch+1:3d} | Train: {avg_train_loss:.4f} | Val Recon: {val_recon:.4f} | Val KL: {val_kl:.4f} | Val Total: {val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        torch.save(model.state_dict(), os.path.join(RESULTS_DIR, 'secondary_vae_best.pt'))
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= PATIENCE:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

print(f"\nBest validation loss: {best_val_loss:.4f}")

# EXTRACT LATENT FOR ALL ROWS
print("\nEXTRACTING LATENT FEATURES...")

model.load_state_dict(torch.load(os.path.join(RESULTS_DIR, 'secondary_vae_best.pt'), map_location=device))
model.eval()

# Encode ALL 145,850 rows
all_tensor = torch.tensor(matrix, dtype=torch.float32)
batch_size = 1024
all_mu = []
with torch.no_grad():
    for i in range(0, len(all_tensor), batch_size):
        batch = all_tensor[i:i+batch_size].to(device)
        mu, _ = model.encode(batch)
        all_mu.append(mu.cpu().numpy())
latent = np.vstack(all_mu)

# For rows WITHOUT secondaries: set latent to 0 (a distinct marker)
latent[~has_secondary] = 0.0
print(f"Latent shape: {latent.shape}")
print(f"Non-zero latents (patients with secondaries): {(np.abs(latent).sum(axis=1) > 0).sum():,}")

# SANITY CHECK — Does the latent space preserve structure?
print("\nLatent space structure:")

# Does the latent space preserve code identity? Check a few codes
# Compute mean latent per top-10 secondary codes and see if they differ
from collections import defaultdict
latent_by_code = defaultdict(list)
for i, codes in enumerate(df['secondary_codes']):
    for code in codes:
        latent_by_code[code].append(latent[i])

# Get top-10 codes by frequency
code_counts = df['secondary_codes'].explode().value_counts()
top_codes = code_counts.head(10).index.tolist()

print(f"\nMean latent vector per top-10 code (should differ across codes if VAE captured structure):")
print(f"{'Code':<16} {'n':>8} {'|mean| latent':>16}")
print("-" * 50)
for code in top_codes:
    vecs = np.array(latent_by_code[code])
    mean_magnitude = np.abs(vecs.mean(axis=0)).mean()
    print(f"{code:<16} {len(vecs):>8,} {mean_magnitude:>16.3f}")

# Correlation between latent dimensions and target
print(f"\nCorrelation of each latent dim with sickLeaveWeeks:")
corrs = []
for j in range(LATENT_DIM):
    # Only on patients with secondaries
    mask = has_secondary
    corr = np.corrcoef(latent[mask, j], df.loc[mask, 'sickLeaveWeeks'])[0, 1]
    corrs.append(corr)

corrs = np.array(corrs)
print(f"  Mean |corr|: {np.abs(corrs).mean():.3f}")
print(f"  Max |corr|:  {np.abs(corrs).max():.3f} (dim {np.abs(corrs).argmax()})")
print(f"  Top 5 dims by |corr|: "
      f"{np.argsort(np.abs(corrs))[-5:][::-1].tolist()}")

# SAVE
latent_df = pd.DataFrame(
    latent,
    columns=[f'sec_vae_{i}' for i in range(LATENT_DIM)]
)
latent_df['has_secondary_flag'] = has_secondary.astype(int)
latent_df.to_pickle('../data/secondary_vae_latent.pkl')
print(f"\n Saved latent to ../data/secondary_vae_latent.pkl")
print(f"   Shape: {latent_df.shape}")