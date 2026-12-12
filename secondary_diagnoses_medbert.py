"""
secondary_diagnoses_medbert.py
-----------------------------------------------------------------------
BERT-embed the concatenated secondary diagnosis text (diag2-4 methods)
Produces 32 PCA components per patient.
Saves to ../data/secondary_bert_pca.pkl
"""
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.decomposition import PCA
from tqdm import tqdm
import os

# CONFIG
N_PCA_COMPONENTS = 32
MAX_LENGTH = 128
BATCH_SIZE = 64
SEED = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "mps")
print(f"Using device: {device}")

# LOAD BASE DATA
df = pd.read_pickle('../data/df_with_engineered_features.pkl')

# Ensure temporal sort matches df_lean
df = df.sort_values('sickLeaveStartDate').reset_index(drop=True)
print(f"Data loaded: {df.shape}")

# BUILD SECONDARY TEXT (diag2 + diag3 + diag4 methods)
# column names: wellerMethod_diag2, wellerMethod_diag3, wellerMethod_diag4

def safe_str(x):
    return '' if pd.isna(x) else str(x).strip()

df['secondary_text'] = (
    df['wellerMethod_diag2'].apply(safe_str) + ' ' +
    df['wellerMethod_diag3'].apply(safe_str) + ' ' +
    df['wellerMethod_diag4'].apply(safe_str)
).str.strip()

# Stats
n_with_text = (df['secondary_text'] != '').sum()
print(f"\nPatients with non-empty secondary text: {n_with_text:,} ({n_with_text/len(df)*100:.1f}%)")

# Length distribution
lengths = df['secondary_text'].str.len()
print(f"Secondary text length: mean={lengths.mean():.1f}, median={lengths.median():.0f}, max={lengths.max()}")

# Replace empty strings with a placeholder so BERT processes them uniformly
df['secondary_text'] = df['secondary_text'].replace('', 'no secondary diagnosis')

# LOAD MEDBERT
print("\nLoading medBERT...")
model_name = "GerMedBERT/medbert-512"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name).to(device)
model.eval()
print("GerMedBERT loaded")

# EXTRACT [CLS] EMBEDDINGS
texts = df['secondary_text'].tolist()
print(f"\nExtracting CLS embeddings for {len(texts):,} texts...")

all_embeddings = []
for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Batches"):
    batch_texts = texts[i:i+BATCH_SIZE]
    encoded = tokenizer(
        batch_texts,
        padding=True, truncation=True,
        max_length=MAX_LENGTH,
        return_tensors='pt'
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with torch.no_grad():
        outputs = model(**encoded)
    cls_emb = outputs.last_hidden_state[:, 0, :].cpu().numpy()
    all_embeddings.append(cls_emb)

embeddings = np.vstack(all_embeddings)
print(f"Embeddings shape: {embeddings.shape}")  # (N, 768)

# PCA (FIT ON TRAIN ONLY)
print(f"\nApplying PCA to {N_PCA_COMPONENTS} components...")

# Temporal split: fit PCA on train 80% only, transform test 20%
split_idx = int(0.8 * len(embeddings))
emb_train = embeddings[:split_idx]
emb_test  = embeddings[split_idx:]

pca = PCA(n_components=N_PCA_COMPONENTS, random_state=SEED)
pca.fit(emb_train)
pca_train = pca.transform(emb_train)
pca_test  = pca.transform(emb_test)

secondary_pca = np.vstack([pca_train, pca_test])
print(f"Explained variance: {pca.explained_variance_ratio_.sum():.3f}")

# SAVE
pca_df = pd.DataFrame(
    secondary_pca,
    columns=[f'sec_bert_{i}' for i in range(N_PCA_COMPONENTS)]
)
pca_df['wellerKey_diag1_raw'] = df['wellerKey_diag1'].values

pca_df.to_pickle('../data/secondary_bert_pca.pkl')
print(f"\nSaved to ../data/secondary_bert_pca.pkl")
print(f"   Shape: {pca_df.shape}")
print(f"   Columns: sec_bert_0 to sec_bert_{N_PCA_COMPONENTS-1}")