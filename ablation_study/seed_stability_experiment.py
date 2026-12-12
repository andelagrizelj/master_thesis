"""
seed_stability_experiment.py
----------------------------------------------------------------------------------
How much does the result depend on the random seed, and
is the MoE-vs-6-regressors difference larger than that noise?

Trains, for several seeds:
  moe     - MultiModalMoE v2 (shared backbone, 6 mechanism heads, 6 modalities)
  sixreg  - 6 independent per-mechanism regressors (same 6 modalities)

Everything except the seed is held fixed: same temporal split, same features,
same architecture hyperparameters, same early-stopping criterion (validation MAE
in weeks), same epoch budget as the thesis models (100 epochs, patience 25).

Outputs (../results/seed_stability/):
    <model>_seed<seed>/y_pred.npy, y_true.npy, metrics.json
    summary.csv          one row per run
    aggregate.csv        mean +- SD per model
    comparison.csv       per-seed MoE-vs-sixreg difference

Usage examples:
    python seed_stability.py
    python seed_stability.py --seeds 42 43 44 45
    python seed_stability.py --models moe
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# CONFIG
DATA_PATH = '../../data/df_lean_with_both_secondary.pkl'
OUT_ROOT = '../results/seed_stability'
TARGET = 'sickLeaveWeeks'
DATE_COL = 'sickLeaveStartDate'
TEST_FRACTION = 0.20
VAL_FRACTION = 0.15

BATCH_SIZE = 512
EPOCHS = 100
PATIENCE = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
HIDDEN_DIM = 64
EMB_DIM = 8
MIN_MECH_SAMPLES = 100

CAT = ['sex', 'age_group', 'sex_age_group', 'body_region', 'rupture_type']
NUM = ['age', 'severity_num', 'is_fracture', 'is_open_fracture',
    'is_surgical', 'is_burn', 'burn_thermal_num', 'burn_chemical_num',
    'has_preexisting', 'has_complication', 'is_physical_worker',
    'is_mental_worker', 'fracture_complexity_num',
    'diag_sev_target_enc', 'diagnosis_root_target_enc',
    'severity_within_diag_rank', 'diag_severity_spread', 'severity_x_spread',
]
BERT = [f'bert_pca_{i}' for i in range(64)]
VAE = [f'vae_diag_{i}' for i in range(32)]
SBERT = [f'sec_bert_{i}' for i in range(32)]
SVAE = [f'sec_vae_{i}' for i in range(32)]
KEYS = ['numeric', 'cat', 'bert', 'vae', 'sec_bert', 'sec_vae']


# MODELS
# Multi-Modal MoE
class MultiModalMoE(nn.Module):
    """ 
    Shared backbone + one head per mechanism (MoE v2) 
    """

    def __init__(self, n_num, n_bert, n_vae, n_sbert, n_svae, cards, n_mech,
                 emb_dim=EMB_DIM, hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()

        self.emb = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cards])
        cat_out = len(cards) * emb_dim

        # Baseline numerical features
        self.enc_num = nn.Sequential(
            nn.Linear(n_num, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        
        # Baseline categorical features
        self.enc_cat = nn.Sequential(nn.Linear(cat_out, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        # Primary PCA medBERT wellerMethod-text embeddings
        self.enc_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        
        # Primary VAE Diagnosis codes
        self.enc_vae = nn.Sequential(nn.Linear(n_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        # Secondary PCA medBERT wellerMethod-text embeddings
        self.enc_sb = nn.Sequential(nn.Linear(n_sbert, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        
        # Secondary VAE Diagnosis codes
        self.enc_sv = nn.Sequential(nn.Linear(n_svae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        # MLP fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 6, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout))
        
        # Output Heads - Experts (one per injury_mechanism)
        self.heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(n_mech)])

    def forward(self, x_num, x_cat, x_bert, x_vae, x_sb, x_sv):
        c = torch.cat([e(x_cat[:, i]) for i, e in enumerate(self.emb)], dim=1)
        # All encoders
        h = torch.cat([self.enc_num(x_num), self.enc_cat(c), self.enc_bert(x_bert),
                       self.enc_vae(x_vae), self.enc_sb(x_sb), self.enc_sv(x_sv)], dim=1)
        shared = self.fusion(h)
        # Send through expert heads
        return torch.cat([head(shared) for head in self.heads], dim=1)

# Single NN for each independent Regressor
class MultiModalNet(nn.Module):
    """ 
    Single-output network used for the independent per-mechanism regressors 
    """
    def __init__(self, n_num, n_bert, n_vae, n_sbert, n_svae, cards,
                 emb_dim=EMB_DIM, hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cards])
        cat_out = len(cards) * emb_dim
        
        self.enc_num = nn.Sequential(
            nn.Linear(n_num, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
       
        self.enc_cat = nn.Sequential(nn.Linear(cat_out, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        
        self.enc_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        
        self.enc_vae = nn.Sequential(nn.Linear(n_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        
        self.enc_sb = nn.Sequential(nn.Linear(n_sbert, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        
        self.enc_sv = nn.Sequential(nn.Linear(n_svae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 6, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1))

    def forward(self, x_num, x_cat, x_bert, x_vae, x_sb, x_sv):
        c = torch.cat([e(x_cat[:, i]) for i, e in enumerate(self.emb)], dim=1)
        h = torch.cat([self.enc_num(x_num), self.enc_cat(c), self.enc_bert(x_bert),
                       self.enc_vae(x_vae), self.enc_sb(x_sb), self.enc_sv(x_sv)], dim=1)
        return self.fusion(h).squeeze(-1)

# Makes dictionary with all modalities
def extract(d):
    return {
        'numeric': d[NUM].values.astype(np.float32),
        'cat': d[CAT].values.astype(np.int64),
        'bert': d[BERT].values.astype(np.float32),
        'vae': d[VAE].values.astype(np.float32),
        'sec_bert': d[SBERT].values.astype(np.float32),
        'sec_vae': d[SVAE].values.astype(np.float32),
    }

# DATA
def load_data():
    df = pd.read_pickle(DATA_PATH)

    split = int((1 - TEST_FRACTION) * len(df))
    tr, te = df.iloc[:split].copy(), df.iloc[split:].copy()

    for col in CAT:
        full = pd.concat([tr[col], te[col]], axis=0).astype(str)
        mapping = {c: i for i, c in enumerate(sorted(full.unique()))}
        tr[col] = tr[col].astype(str).map(mapping).astype('int64')
        te[col] = te[col].astype(str).map(mapping).astype('int64')
    cards = [int(max(tr[c].max(), te[c].max())) + 1 for c in CAT]

    mechs = sorted(df['injury_mechanism'].astype(str).unique())
    mmap = {m: i for i, m in enumerate(mechs)}

    X_tr, X_te = extract(tr), extract(te)
    
    # Scale with training statistics
    from sklearn.preprocessing import StandardScaler
    for k in ['numeric', 'bert', 'vae', 'sec_bert', 'sec_vae']:
        sc = StandardScaler()
        X_tr[k] = sc.fit_transform(X_tr[k]).astype(np.float32)
        X_te[k] = sc.transform(X_te[k]).astype(np.float32)
        X_tr[k] = np.nan_to_num(X_tr[k], nan=0.0)
        X_te[k] = np.nan_to_num(X_te[k], nan=0.0)

    return dict(
        X_tr=X_tr, X_te=X_te,
        y_tr=tr[TARGET].values.astype(np.float32),
        y_te=te[TARGET].values.astype(np.float32),
        mech_tr=tr['injury_mechanism'].astype(str).map(mmap).values.astype('int64'),
        mech_te=te['injury_mechanism'].astype(str).map(mmap).values.astype('int64'),
        cards=cards, n_mech=len(mechs),
        meta=te[['sex', 'age_group', 'sex_age_group', 'body_region',
                 'injury_mechanism', 'rupture_type', TARGET, DATE_COL]].reset_index(drop=True),
    )

def subset(X, idx):
    return {k: v[idx] for k, v in X.items()}

def loader(X, y, mech, seed, shuffle=True):
    t = (torch.tensor(X['numeric']), torch.tensor(X['cat'], dtype=torch.long),
         torch.tensor(X['bert']), torch.tensor(X['vae']),
         torch.tensor(X['sec_bert']), torch.tensor(X['sec_vae']),
         torch.tensor(y, dtype=torch.float32), torch.tensor(mech, dtype=torch.long))
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(TensorDataset(*t), batch_size=BATCH_SIZE, shuffle=shuffle, generator=g)

def to_device(batch, device):
    return [b.to(device) for b in batch]

def predict(model, X, mech, device, heads=True, batch=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X['numeric']), batch):
            s = slice(i, i + batch)
            xb = [torch.tensor(X[k][s], dtype=torch.long if k == 'cat' else torch.float32).to(device)
                  for k in KEYS]
            if heads:
                m = torch.tensor(mech[s], dtype=torch.long).to(device)
                raw = model(*xb)
                out.append(raw[torch.arange(len(m)), m].cpu().numpy())
            else:
                out.append(model(*xb).cpu().numpy())
    return np.concatenate(out)

# Function to train single model (used for both types of NNs)
def train_single(model, X_tr, y_tr, mech_tr, X_va, y_va, mech_va, seed, device, heads):
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    crit = nn.MSELoss()
    tl = loader(X_tr, y_tr, mech_tr, seed)
    vl = loader(X_va, y_va, mech_va, seed, shuffle=False)
    best, bad, best_state = float('inf'), 0, None

    for _ in range(EPOCHS):
        model.train()
        for batch in tl:
            *xb, y, m = to_device(batch, device)
            opt.zero_grad()
            if heads:
                raw = model(*xb)[torch.arange(len(m)), m]
            else:
                raw = model(*xb)
            loss = crit(raw, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        vp = predict(model, X_va, mech_va, device, heads=heads)
        vmae = float(np.abs(vp - y_va).mean())
        sched.step(vmae)
        if vmae < best - 1e-5:
            best, bad = vmae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


# RUNNING MOE AND 6 REGRESSORS
def run_moe(data, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(data['y_tr'])
    idx = np.arange(n)
    np.random.RandomState(seed).shuffle(idx)
    n_val = int(VAL_FRACTION * n)
    va, tr = idx[:n_val], idx[n_val:]

    model = MultiModalMoE(len(NUM), len(BERT), len(VAE), len(SBERT), len(SVAE),
                          data['cards'], data['n_mech']).to(device)
    model, vmae = train_single(model, subset(data['X_tr'], tr), data['y_tr'][tr],
                               data['mech_tr'][tr], subset(data['X_tr'], va),
                               data['y_tr'][va], data['mech_tr'][va], seed, device, True)
    pred = predict(model, data['X_te'], data['mech_te'], device, heads=True)
    return pred, vmae

def run_sixreg(data, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    pred = np.zeros(len(data['y_te']), dtype=np.float32)
    val_maes = []

    for mech in range(data['n_mech']):
        tr_mask = data['mech_tr'] == mech
        te_mask = data['mech_te'] == mech
        if tr_mask.sum() < MIN_MECH_SAMPLES or te_mask.sum() == 0:
            continue

        X_m = subset(data['X_tr'], tr_mask)
        y_m = data['y_tr'][tr_mask]
        m_m = data['mech_tr'][tr_mask]

        n = len(y_m)
        idx = np.arange(n)
        np.random.RandomState(seed + mech).shuffle(idx)
        n_val = int(VAL_FRACTION * n)
        va, tr = idx[:n_val], idx[n_val:]

        model = MultiModalNet(len(NUM), len(BERT), len(VAE), len(SBERT), len(SVAE),
                              data['cards']).to(device)
        model, vmae = train_single(model, subset(X_m, tr), y_m[tr], m_m[tr],
                                   subset(X_m, va), y_m[va], m_m[va], seed + mech,
                                   device, False)
        val_maes.append(vmae)
        pred[te_mask] = predict(model, subset(data['X_te'], te_mask),
                                data['mech_te'][te_mask], device, heads=False)

    return pred, float(np.mean(val_maes))

# Calculate metrcis
def metrics(y, p):
    r = p - y
    return {
        'n': int(len(y)),
        'MAE': float(np.abs(r).mean()),
        'RMSE': float(np.sqrt((r ** 2).mean())),
        'R2': float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        'bias': float(r.mean()),
        'within2w': float((np.abs(r) <= 2).mean() * 100),
        'long_MAE': float(np.abs(r[y > 21]).mean()),
        'recall12': float((p[y >= 12] >= 12).mean() * 100),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='+', default=['moe', 'sixreg'], choices=['moe', 'sixreg'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--outdir', default=OUT_ROOT)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'device: {device}')

    data = load_data()
    y = data['y_te']
    print(f"train {len(data['y_tr']):,} | test {len(y):,} | mechanisms {data['n_mech']}")

    rows = []
    per_seed = {}
    for model_name in args.models:
        for seed in args.seeds:
            t0 = time.time()
            print(f'\n=== {model_name} seed {seed} ===')
            if model_name == 'moe':
                pred, vmae = run_moe(data, seed, device)
            else:
                pred, vmae = run_sixreg(data, seed, device)
            m = metrics(y, pred)
            secs = time.time() - t0

            run = f'{model_name}_seed{seed}'
            d = os.path.join(args.outdir, run)
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, 'y_pred.npy'), pred.astype(np.float32))
            np.save(os.path.join(d, 'y_true.npy'), y.astype(np.float32))
            data['meta'].to_parquet(os.path.join(d, 'test_metadata.parquet'), index=False)
            with open(os.path.join(d, 'metrics.json'), 'w') as f:
                json.dump({'model': model_name, 'seed': seed, 'val_mae': vmae,
                           'runtime_seconds': round(secs, 1), **m}, f, indent=2)

            rows.append({'run': run, 'model': model_name, 'seed': seed,
                         'val_mae': vmae, **m, 'seconds': round(secs, 1)})
            per_seed.setdefault(model_name, {})[seed] = m
            print(f"  MAE {m['MAE']:.3f} | RMSE {m['RMSE']:.3f} | R2 {m['R2']:.3f} "
                  f"| recall12 {m['recall12']:.1f}% | {secs:.0f}s")

    df = pd.DataFrame(rows).sort_values(['model', 'seed'])
    df.to_csv(os.path.join(args.outdir, 'summary.csv'), index=False)

    agg = (df.groupby('model')
             .agg(MAE_mean=('MAE', 'mean'), MAE_sd=('MAE', 'std'),
                  RMSE_mean=('RMSE', 'mean'), RMSE_sd=('RMSE', 'std'),
                  R2_mean=('R2', 'mean'), R2_sd=('R2', 'std'),
                  bias_mean=('bias', 'mean'), recall12_mean=('recall12', 'mean'),
                  recall12_sd=('recall12', 'std'), n_runs=('seed', 'size'))
             .round(4))
    agg.to_csv(os.path.join(args.outdir, 'aggregate.csv'))

    print('\n' + '=' * 78)
    print('SEED STABILITY')
    print('=' * 78)
    print(df[['run', 'MAE', 'RMSE', 'R2', 'bias', 'recall12', 'seconds']]
          .round(3).to_string(index=False))
    print('\n--- aggregate (mean ± SD over seeds) ---')
    for model_name, r in agg.iterrows():
        print(f"  {model_name:8s} MAE {r.MAE_mean:.3f} ± {r.MAE_sd:.3f} | "
              f"RMSE {r.RMSE_mean:.3f} ± {r.RMSE_sd:.3f} | "
              f"R2 {r.R2_mean:.3f} ± {r.R2_sd:.3f} | recall12 {r.recall12_mean:.1f}%")

    if 'moe' in per_seed and 'sixreg' in per_seed:
        common = sorted(set(per_seed['moe']) & set(per_seed['sixreg']))
        comp = pd.DataFrame([{
            'seed': s,
            'moe_MAE': per_seed['moe'][s]['MAE'],
            'sixreg_MAE': per_seed['sixreg'][s]['MAE'],
            'delta_sixreg_minus_moe': per_seed['sixreg'][s]['MAE'] - per_seed['moe'][s]['MAE'],
        } for s in common])
        comp.to_csv(os.path.join(args.outdir, 'comparison.csv'), index=False)
        d = comp['delta_sixreg_minus_moe']
        print('\n--- per-seed difference (sixreg − moe) ---')
        print(comp.round(3).to_string(index=False))
        print(f"  mean {d.mean():+.3f} | SD {d.std():.3f} | "
              f"sixreg better in {(d < 0).sum()}/{len(d)} seeds")

    print(f'\nSaved under {args.outdir}/')


if __name__ == '__main__':
    main()
