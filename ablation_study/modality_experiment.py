"""
modality_experiment.py
-------------------------------------------------------------------------------
How much does each information source add?

Five nested variants of the SAME architecture (MoE v2: shared backbone, six
mechanism heads), differing only in which feature blocks are fed in:

    V1  Tabular only            numeric (18) + categorical (5)
    V2  + primary text           + 64 MedBERT-PCA of wellerMethod_diag1
    V3  + diagnosis VAE          + 32 VAE latent of wellerKey_diag1
    V4  + secondary text         + 32 BERT-PCA of secondary method text
    V5  + secondary VAE (=full)  + 32 VAE latent of secondary diagnosis codes

Everything else is fixed: same temporal split, same 15 % internal validation,
same seed, same early-stopping rule (validation MAE in weeks), same optimiser
and epoch budget (100 / patience 25).

Outputs (../results/modality_ablation/):
    <variant>/y_pred.npy, y_true.npy, metrics.json, test_metadata.parquet
    summary.csv

Usage examples:
    python modality_ablation.py
    python modality_ablation.py --variants v1 v5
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

# CONFIG
DATA_PATH = '../../data/df_lean_with_both_secondary.pkl'
OUT_ROOT = '../results/modality_ablation'
TARGET = 'sickLeaveWeeks'
DATE_COL = 'sickLeaveStartDate'
TEST_FRACTION = 0.20
VAL_FRACTION = 0.15
SEED = 42

BATCH_SIZE = 512
EPOCHS = 100
PATIENCE = 25
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
HIDDEN_DIM = 64
EMB_DIM = 8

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

# key, label, blocks added CUMULATIVELY
VARIANTS = [
    ('v1', 'Tabular only',                    ['numeric', 'cat']),
    ('v2', '+ primary text (MedBERT)',        ['numeric', 'cat', 'bert']),
    ('v3', '+ diagnosis VAE',                 ['numeric', 'cat', 'bert', 'vae']),
    ('v4', '+ secondary text',                ['numeric', 'cat', 'bert', 'vae', 'sec_bert']),
    ('v5', '+ secondary VAE (full)',          ['numeric', 'cat', 'bert', 'vae', 'sec_bert', 'sec_vae']),
]


# MODEL
class AblationMoE(nn.Module):
    """
    MoE v2 with a adjustable set of input modalities
    """
    def __init__(self, blocks, cards, n_mech, emb_dim=EMB_DIM, hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()
        self.blocks = list(blocks)
        self.has_cat = 'cat' in self.blocks
        self.optional = [b for b in self.blocks if b not in ('numeric', 'cat')]

        if self.has_cat:
            self.emb = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cards])
            self.enc_cat = nn.Sequential(
                nn.Linear(len(cards) * emb_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        self.enc_num = nn.Sequential(
            nn.Linear(len(NUM), hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())

        dims = {'bert': len(BERT), 'vae': len(VAE), 'sec_bert': len(SBERT), 'sec_vae': len(SVAE)}
        self.encs = nn.ModuleDict()

        # Based on the modality version, add modules from the dims dictionary accordingly
        for b in self.optional:
            two_layer = (b == 'bert')
            layers = [nn.Linear(dims[b], hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            if two_layer:
                layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU()]
            self.encs[b] = nn.Sequential(*layers)

        n_parts = (1 if 'numeric' in self.blocks else 0) + (1 if self.has_cat else 0) + len(self.optional)
        
        # FUSION layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * n_parts, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout))
        
        # Expert Heads
        self.heads = nn.ModuleList([nn.Linear(64, 1) for _ in range(n_mech)])

    def forward(self, x_num, x_cat, x_bert, x_vae, x_sb, x_sv):
        parts = []
        if 'numeric' in self.blocks:
            parts.append(self.enc_num(x_num))
        
        if self.has_cat:
            c = torch.cat([e(x_cat[:, i]) for i, e in enumerate(self.emb)], dim=1)
            parts.append(self.enc_cat(c))
        arrays = {'bert': x_bert, 'vae': x_vae, 'sec_bert': x_sb, 'sec_vae': x_sv}
        
        for b in self.optional:
            parts.append(self.encs[b](arrays[b]))
        shared = self.fusion(torch.cat(parts, dim=1))
        
        return torch.cat([head(shared) for head in self.heads], dim=1)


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
def load_data(quik):
    df = pd.read_pickle(DATA_PATH)
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    
    # Split data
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
    for k in ['numeric', 'bert', 'vae', 'sec_bert', 'sec_vae']:
        sc = StandardScaler()
        X_tr[k] = sc.fit_transform(X_tr[k]).astype(np.float32)
        X_te[k] = sc.transform(X_te[k]).astype(np.float32)
        X_tr[k] = np.nan_to_num(X_tr[k], nan=0.0)
        X_te[k] = np.nan_to_num(X_te[k], nan=0.0)

    return dict(X_tr=X_tr, X_te=X_te,
                y_tr=tr[TARGET].values.astype(np.float32),
                y_te=te[TARGET].values.astype(np.float32),
                mech_tr=tr['injury_mechanism'].astype(str).map(mmap).values.astype('int64'),
                mech_te=te['injury_mechanism'].astype(str).map(mmap).values.astype('int64'),
                cards=cards, n_mech=len(mechs),
                meta=te[['sex', 'age_group', 'sex_age_group', 'body_region',
                         'injury_mechanism', 'rupture_type', TARGET, DATE_COL]].reset_index(drop=True))

def subset(X, idx):
    return {k: v[idx] for k, v in X.items()}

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


def train(model, data, device, seed=SEED):
    n = len(data['y_tr'])
    idx = np.arange(n)

    # set seed
    np.random.RandomState(seed).shuffle(idx)
    # validation set (15% of training)
    n_val = int(VAL_FRACTION * n)
    va, tr = idx[:n_val], idx[n_val:]

    # get DataLaoder
    tl = loader(subset(data['X_tr'], tr), data['y_tr'][tr], data['mech_tr'][tr])
    # optimizer
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # scheduler
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=5)
    best, bad, best_state = float('inf'), 0, None

    for _ in range(EPOCHS):
        model.train()
        for batch in tl:
            *xb, y, m = [b.to(device) for b in batch]
            opt.zero_grad()
            raw = model(*xb)[torch.arange(len(m)), m]
            # calc MSE loss
            loss = nn.MSELoss(raw, y)
            loss.backward()
            # gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        vp = predict(model, subset(data['X_tr'], va), data['mech_tr'][va], device)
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
    return model, best


# METRICS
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

# calculate Confidence Interval
def bootstrap_ci(ae, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(ae)
    out = np.empty(n_boot)
    for b in range(n_boot):
        out[b] = ae[rng.integers(0, n, n)].mean()
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975)), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=[v[0] for v in VARIANTS])
    ap.add_argument('--quick', type=int, default=0)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--outdir', default=OUT_ROOT)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'device: {device}')

    data = load_data(args.quick)
    y = data['y_te']
    print(f"train {len(data['y_tr']):,} | test {len(y):,}")

    chosen = [v for v in VARIANTS if v[0] in args.variants]
    rows, boots, aes = [], {}, {}

    for key, label, blocks in chosen:
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model = AblationMoE(blocks, data['cards'], data['n_mech']).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        n_feats = (len(NUM) + len(CAT) + len(BERT) * ('bert' in blocks)
                   + len(VAE) * ('vae' in blocks)
                   + len(SBERT) * ('sec_bert' in blocks)
                   + len(SVAE) * ('sec_vae' in blocks))

        print(f'\n=== {key}: {label} | {n_feats} features | {n_params:,} params ===')
        t0 = time.time()
        model, vmae = train(model, data, device)
        pred = predict(model, data['X_te'], data['mech_te'], device)
        secs = time.time() - t0

        m = metrics(y, pred)
        ae = np.abs(pred - y)
        lo, hi, bsample = bootstrap_ci(ae, args.n_boot)
        boots[key] = bsample
        aes[key] = ae

        d = os.path.join(args.outdir, key)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, 'y_pred.npy'), pred.astype(np.float32))
        np.save(os.path.join(d, 'y_true.npy'), y.astype(np.float32))
        data['meta'].to_parquet(os.path.join(d, 'test_metadata.parquet'), index=False)
        with open(os.path.join(d, 'metrics.json'), 'w') as f:
            json.dump({'variant': key, 'label': label, 'blocks': blocks,
                       'n_features': n_feats, 'n_params': int(n_params),
                       'val_mae': vmae, 'runtime_seconds': round(secs, 1),
                       'MAE_ci_lo': lo, 'MAE_ci_hi': hi, **m}, f, indent=2)

        rows.append({'variant': key, 'label': label, 'blocks': '+'.join(blocks),
                     'n_features': n_feats, 'n_params': int(n_params),
                     'val_mae': vmae, 'MAE_lo': lo, 'MAE_hi': hi, **m,
                     'seconds': round(secs, 1)})
        print(f"  MAE {m['MAE']:.3f} [{lo:.3f}, {hi:.3f}] | R2 {m['R2']:.3f} "
              f"| recall12 {m['recall12']:.1f}% | {secs:.0f}s")

    df = pd.DataFrame(rows).set_index('variant').loc[[k for k, _, _ in chosen]].reset_index()
    df.to_csv(os.path.join(args.outdir, 'summary.csv'), index=False)

    # incremental deltas vs previous variant and vs base
    base = df.iloc[0]
    df['dMAE_prev'] = df['MAE'].diff()
    df['dMAE_base'] = df['MAE'] - base['MAE']

    # paired bootstrap delta vs base
    if 'v1' in boots:
        lo_l, hi_l = [], []
        for k in df['variant']:
            d = boots[k] - boots['v1']
            lo_l.append(float(np.quantile(d, 0.025)))
            hi_l.append(float(np.quantile(d, 0.975)))
        df['dMAE_base_lo'] = lo_l
        df['dMAE_base_hi'] = hi_l

    df.to_csv(os.path.join(args.outdir, 'summary.csv'), index=False)

    # ---- console -----------------------------------------------------------
    print('\n' + '=' * 104)
    print('MODALITY ABLATION (nested variants, same architecture and seed)')
    print('=' * 104)
    print(f"{'':<28}{'feat':>6}{'params':>9}{'MAE':>8}{'95% CI':>17}{'R2':>7}"
          f"{'bias':>8}{'±2w':>7}{'recall12':>9}{'dMAE':>8}")
    print('-' * 104)
    for i, (_, r) in enumerate(df.iterrows(), 1):
        d_prev = '        —' if i == 1 else f"{r.dMAE_prev:>+8.3f}"
        print(f"{r.label[:27]:<28}{r.n_features:>6}{r.n_params:>9,}{r.MAE:>8.3f}"
              f"{'[' + format(r.MAE_lo, '.3f') + ', ' + format(r.MAE_hi, '.3f') + ']':>17}"
              f"{r.R2:>7.3f}{r.bias:>+8.3f}{r.within2w:>6.1f}%{r.recall12:>8.1f}%{d_prev}")

    # ---- markdown ----------------------------------------------------------
    lines = ['| # | Variant | Features | Params | MAE | 95 % CI | R² | Bias | ±2 w | Recall@12 | Δ vs previous | Δ vs tabular |',
             '|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for i, (_, r) in enumerate(df.iterrows(), 1):
        d_prev = '—' if i == 1 else f"{r.dMAE_prev:+.3f}"
        d_base = '—' if i == 1 else f"{r.dMAE_base:+.3f}"
        lines.append(
            f"| {i} | {r.label} | {r.n_features} | {r.n_params:,} | {r.MAE:.3f} | "
            f"[{r.MAE_lo:.3f}, {r.MAE_hi:.3f}] | {r.R2:.3f} | {r.bias:+.3f} | "
            f"{r.within2w:.1f} % | {r.recall12:.1f} % | {d_prev} | {d_base} |")
    with open(os.path.join(args.outdir, 'table_5.2.md'), 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(f"\nSaved to {args.outdir}/ (summary.csv, table_5.2.md)")


if __name__ == '__main__':
    main()
