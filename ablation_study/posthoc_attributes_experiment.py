"""
posthoc_attribues_experiment.py
------------------------------------------------------------------------------------------
What happens if the one feature that is not available at intake
(`has_complication`) is removed?

Variants (same architecture, split, seed, budget. Only the numeric block changes):
    full                18 numeric features (reference)
    no_complication     17 features: - has_complication
    no_comp_no_surgery  16 features: - has_complication - is_surgical   (sensitivity)

severity_num, fracture_complexity_num and the burn-degree features are kept:
-->they are documented at intake

Outputs (../results/posthoc_ablation/):
    <variant>/y_pred.npy, y_true.npy, metrics.json, test_metadata.parquet
    summary.csv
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

DATA_PATH = '../../data/df_lean_with_both_secondary.pkl'
OUT_ROOT = '../results/posthoc_ablation'
TARGET = 'sickLeaveWeeks'
DATE_COL = 'sickLeaveStartDate'
TEST_FRACTION, VAL_FRACTION = 0.20, 0.15
SEED = 42
BATCH_SIZE, EPOCHS, PATIENCE = 512, 100, 25
LR, WEIGHT_DECAY, DROPOUT, HIDDEN, EMB = 1e-3, 1e-4, 0.2, 64, 8

CAT = ['sex', 'age_group', 'sex_age_group', 'body_region', 'rupture_type']
NUM_FULL = ['age', 'severity_num', 'is_fracture', 'is_open_fracture',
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

VARIANTS = [
    ('full', 'All features (reference)', NUM_FULL),
    ('no_complication', '− Komplikationen',
     [c for c in NUM_FULL if c != 'has_complication']),
    ('no_comp_no_surgery', '− Komplikationen − Operationsflag',
     [c for c in NUM_FULL if c not in ('has_complication', 'is_surgical')]),
]

class NumericMoE(nn.Module):
    """
    MoE v2 with a variable-size numeric block
    """
    def __init__(self, n_num, cards, n_mech):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(c, EMB) for c in cards])
        cat_out = len(cards) * EMB
        
        self.enc_num = nn.Sequential(
            # variable number of input numerical features
            nn.Linear(n_num, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU())
        
        self.enc_cat = nn.Sequential(nn.Linear(cat_out, HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT))
        
        self.enc_bert = nn.Sequential(
            nn.Linear(len(BERT), HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU())
        
        self.enc_vae = nn.Sequential(nn.Linear(len(VAE), HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT))
        
        self.enc_sb = nn.Sequential(nn.Linear(len(SBERT), HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT))
        
        self.enc_sv = nn.Sequential(nn.Linear(len(SVAE), HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT))
        
        self.fusion = nn.Sequential(
            nn.Linear(HIDDEN * 6, 128), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(DROPOUT))
        
        self.heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(n_mech)])

    def forward(self, x_num, x_cat, x_bert, x_vae, x_sb, x_sv):
        c = torch.cat([e(x_cat[:, i]) for i, e in enumerate(self.emb)], dim=1)
        h = torch.cat([self.enc_num(x_num), self.enc_cat(c), self.enc_bert(x_bert), self.enc_vae(x_vae), self.enc_sb(x_sb), self.enc_sv(x_sv)], dim=1)
        shared = self.fusion(h)
        
        return torch.cat([head(shared) for head in self.heads], dim=1)

# Makes dictionary with all modalities
def extract(d):
    return {
        'cat': d[CAT].values.astype(np.int64),
        'bert': d[BERT].values.astype(np.float32),
        'vae': d[VAE].values.astype(np.float32),
        'sec_bert': d[SBERT].values.astype(np.float32),
        'sec_vae': d[SVAE].values.astype(np.float32)
    }

def load_data():
    df = pd.read_pickle(DATA_PATH)
    
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    split = int((1 - TEST_FRACTION) * len(df))
    tr, te = df.iloc[:split].copy(), df.iloc[split:].copy()

    for col in CAT:
        full = pd.concat([tr[col], te[col]], axis=0).astype(str)
        m = {c: i for i, c in enumerate(sorted(full.unique()))}
        tr[col] = tr[col].astype(str).map(m).astype('int64')
        te[col] = te[col].astype(str).map(m).astype('int64')
    cards = [int(max(tr[c].max(), te[c].max())) + 1 for c in CAT]

    mechs = sorted(df['injury_mechanism'].astype(str).unique())
    mmap = {m: i for i, m in enumerate(mechs)}

    X_tr, X_te = extract(tr), extract(te)
    for k in ['bert', 'vae', 'sec_bert', 'sec_vae']:
        sc = StandardScaler()
        X_tr[k] = sc.fit_transform(X_tr[k]).astype(np.float32)
        X_te[k] = sc.transform(X_te[k]).astype(np.float32)
        X_tr[k] = np.nan_to_num(X_tr[k], nan=0.0)
        X_te[k] = np.nan_to_num(X_te[k], nan=0.0)

    return dict(tr=tr, te=te, X_tr=X_tr, X_te=X_te,
                cards=cards, n_mech=len(mechs),
                y_tr=tr[TARGET].values.astype(np.float32),
                y_te=te[TARGET].values.astype(np.float32),
                mech_tr=tr['injury_mechanism'].astype(str).map(mmap).values.astype('int64'),
                mech_te=te['injury_mechanism'].astype(str).map(mmap).values.astype('int64'))


def loader(X, y, mech, shuffle=True):
    t = (torch.tensor(X['numeric']), torch.tensor(X['cat'], dtype=torch.long),
         torch.tensor(X['bert']), torch.tensor(X['vae']),
         torch.tensor(X['sec_bert']), torch.tensor(X['sec_vae']),
         torch.tensor(y, dtype=torch.float32), torch.tensor(mech, dtype=torch.long))
    
    g = torch.Generator()
    g.manual_seed(SEED)
    
    return DataLoader(TensorDataset(*t), batch_size=BATCH_SIZE, shuffle=shuffle, generator=g)


def predict(model, X, mech, device, batch=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X['numeric']), batch):
            s = slice(i, i + batch)
            xb = [torch.tensor(X[k][s], dtype=torch.long if k == 'cat' else torch.float32).to(device)
                  for k in ['numeric', 'cat', 'bert', 'vae', 'sec_bert', 'sec_vae']]
            m = torch.tensor(mech[s], dtype=torch.long).to(device)
            raw = model(*xb)
            out.append(raw[torch.arange(len(m)), m].cpu().numpy())
    return np.concatenate(out)


def run_variant(data, numeric, device):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    def sub(X):
        return {'numeric': X['numeric'], **{k: X[k] for k in ['cat', 'bert', 'vae', 'sec_bert', 'sec_vae']}}

    X_tr = sub(data['X_tr'])
    X_te = sub(data['X_te'])

    n = len(data['y_tr'])
    idx = np.arange(n)
    np.random.RandomState(SEED).shuffle(idx)
    n_val = int(VAL_FRACTION * n)
    va, tr = idx[:n_val], idx[n_val:]

    tl = loader({k: v[tr] for k, v in X_tr.items()}, data['y_tr'][tr], data['mech_tr'][tr])
    model = NumericMoE(len(numeric), data['cards'], data['n_mech']).to(device)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    crit = nn.MSELoss()
    best, bad, best_state = float('inf'), 0, None

    for _ in range(EPOCHS):
        model.train()
        for batch in tl:
            *xb, y, m = [b.to(device) for b in batch]
            opt.zero_grad()
            raw = model(*xb)[torch.arange(len(m)), m]
            loss = crit(raw, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        vp = predict(model, {k: v[va] for k, v in X_tr.items()}, data['mech_tr'][va], device)
        vmae = float(np.abs(vp - data['y_tr'][va]).mean())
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
    return predict(model, X_te, data['mech_te'], device), best


def metrics(y, p):
    r = p - y
    return {'n': int(len(y)), 'MAE': float(np.abs(r).mean()),
            'RMSE': float(np.sqrt((r ** 2).mean())),
            'R2': float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            'bias': float(r.mean()),
            'within2w': float((np.abs(r) <= 2).mean() * 100),
            'long_MAE': float(np.abs(r[y > 21]).mean()),
            'recall12': float((p[y >= 12] >= 12).mean() * 100)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default=OUT_ROOT)
    ap.add_argument('--n-boot', type=int, default=2000)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'device: {device}')
    
    data = load_data()
    y = data['y_te']
    print(f"train {len(data['y_tr']):,} | test {len(y):,}")

    rows, boots = [], {}
    for key, label, numeric in VARIANTS:
        for c in numeric:
            if c not in data['tr'].columns:
                raise SystemExit(f'missing feature {c}')
        data['X_tr']['numeric'] = data['tr'][numeric].values.astype(np.float32)
        data['X_te']['numeric'] = data['te'][numeric].values.astype(np.float32)
        
        sc = StandardScaler()
        data['X_tr']['numeric'] = sc.fit_transform(data['X_tr']['numeric']).astype(np.float32)
        data['X_te']['numeric'] = sc.transform(data['X_te']['numeric']).astype(np.float32)
        data['X_tr']['numeric'] = np.nan_to_num(data['X_tr']['numeric'], nan=0.0)
        data['X_te']['numeric'] = np.nan_to_num(data['X_te']['numeric'], nan=0.0)

        print(f'\n{key}: {label} ({len(numeric)} numeric features)')
        t0 = time.time()
        
        pred, vmae = run_variant(data, numeric, device)
        secs = time.time() - t0
        m = metrics(y, pred)
        boots[key] = np.abs(pred - y)
        print(f"  MAE {m['MAE']:.3f} | R2 {m['R2']:.3f} | bias {m['bias']:+.3f} | {secs:.0f}s")

        d = os.path.join(args.outdir, key)
        os.makedirs(d, exist_ok=True)
        # save the data this run worked with (predicted and observed values of the test set)
        np.save(os.path.join(d, 'y_pred.npy'), pred.astype(np.float32))
        np.save(os.path.join(d, 'y_true.npy'), y.astype(np.float32))
        
        # save test set metadata to a .parquet file
        data['te'][['sex', 'age_group', 'sex_age_group', 'body_region', 'injury_mechanism', 'rupture_type', TARGET, DATE_COL]].reset_index(drop=True).to_parquet(os.path.join(d, 'test_metadata.parquet'), index=False)
        
        # save all metric into a .json file
        with open(os.path.join(d, 'metrics.json'), 'w') as f:
            json.dump({'variant': key, 'label': label, 'n_numeric': len(numeric),
                       'dropped': [c for c in NUM_FULL if c not in numeric],
                       'val_mae': vmae, 'runtime_seconds': round(secs, 1), **m}, f, indent=2)

        rows.append({'variant': key, 'label': label, 'n_numeric': len(numeric), 'val_mae': vmae, **m, 'seconds': round(secs, 1)})

    # save the whole results data frame to a .csv file
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(y), size=(args.n_boot, len(y)))
    base = boots['full']
    for i, r in df.iterrows():
        d = boots[r.variant] - base
        bs = d[idx].mean(1)
        df.loc[i, 'dMAE_vs_full'] = float(d.mean())
        df.loc[i, 'dMAE_lo'] = float(np.quantile(bs, 0.025))
        df.loc[i, 'dMAE_hi'] = float(np.quantile(bs, 0.975))
        df.loc[i, 'p_worse'] = float((bs > 0).mean())

    df.to_csv(os.path.join(args.outdir, 'summary.csv'), index=False)

    print(f"\nSaved to {args.outdir}/")


if __name__ == '__main__':
    main()
