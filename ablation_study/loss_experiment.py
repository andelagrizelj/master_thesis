"""
loss_experiment.py
------------------------------------------------------------------------------------
Ablation study: Does changing the training loss improve tail predictions of the
MoE v2 architecture?

Everything except the loss is held fixed: same dataset, same temporal split, same
internal validation split, same seed, same architecture, same early-stopping
criterion (validation MAE in weeks for every loss, so model selection is
comparable across losses).

Losses:
  mse       L2 on weeks (MSE)             --> conditional mean
  l1        L1 on weeks                   --> conditional median
  huber     Huber(delta) on weeks         --> mean, robust to extremes
  log_mse   L2 on log1p(weeks)            --> geometric mean
  gamma     Gamma NLL with log link       --> conditional mean, variance ~ mean^2

Usage examples: choose loss, epochs and patience
  python loss_experiments.py # all losses, 60 epochs
  python loss_experiments.py --losses mse gamma
  python loss_experiments.py --epochs 100 --patience 25
  python loss_experiments.py --outdir OUTPUT/DIRECTORY

Outputs (../results/loss_comparison/)
  <loss>_pred.npy, <loss>_true.npy, summary.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# CONFIG
DATA_PATH = '../../data/df_lean_with_both_secondary.pkl'
OUT_DIR = '../results/loss_comparison'

TARGET = 'sickLeaveWeeks'
DATE_COL = 'sickLeaveStartDate'
TEST_FRACTION = 0.20    # temporal hold-out, identical to multi-modal_moe_evaluation.py
VAL_FRACTION = 0.15     # of the training rows, identical to multi-modal_moe_evaluation.py
BATCH_SIZE = 512
LR = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.2
HIDDEN_DIM = 64
EMB_DIM = 8
HUBER_DELTA = 2.0   # weeks
MIN_PRED = 0.01     # weeks

CATEGORICAL_FEATURES = ['sex', 'age_group', 'sex_age_group', 'body_region', 'rupture_type']

ENGINEERED_NUMERIC = [
    'age', 'severity_num', 'is_fracture', 'is_open_fracture',
    'is_surgical', 'is_burn', 'burn_thermal_num', 'burn_chemical_num',
    'has_preexisting', 'has_complication', 'is_physical_worker',
    'is_mental_worker', 'fracture_complexity_num',
    'diag_sev_target_enc', 'diagnosis_root_target_enc',
    'severity_within_diag_rank', 'diag_severity_spread', 'severity_x_spread',
]
BERT_PCA = [f'bert_pca_{i}' for i in range(64)]
VAE = [f'vae_diag_{i}' for i in range(32)]
SEC_BERT = [f'sec_bert_{i}' for i in range(32)]
SEC_VAE = [f'sec_vae_{i}' for i in range(32)]


# MODEL (identical to multi-modal_moe_v2.MultiModalMoE)
class MultiModalMoE(nn.Module):
    def __init__(self, n_numeric, n_bert, n_vae, n_sec_bert, n_sec_vae,
                 cat_cardinalities, n_mechanisms,
                 emb_dim=EMB_DIM, hidden_dim=HIDDEN_DIM, dropout=DROPOUT):
        super().__init__()

        # SHARED ENCODERS
        self.embeddings = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cat_cardinalities])
        cat_out = len(cat_cardinalities) * emb_dim
        # numerical
        self.encoder_numeric = nn.Sequential(
            nn.Linear(n_numeric, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # categorical
        self.encoder_cat = nn.Sequential(
            nn.Linear(cat_out, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        # medBERT primary diag
        self.encoder_bert = nn.Sequential(
            nn.Linear(n_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        # VAE primary code
        self.encoder_vae = nn.Sequential(
            nn.Linear(n_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        # medBERT secondary diag
        self.encoder_sec_bert = nn.Sequential(
            nn.Linear(n_sec_bert, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        # VAE secondary codes
        self.encoder_sec_vae = nn.Sequential(
            nn.Linear(n_sec_vae, hidden_dim), nn.ReLU(), nn.Dropout(dropout))

        # SHARED FUSION layer (6 x 64 = 384)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 6, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout))
        
        # 6 MECHANISM HEADS
        self.heads = nn.ModuleList([
            nn.Linear(64, 1) for _ in range(n_mechanisms)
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


# LOSSES
def make_loss(name):
    """
    Return (loss_fn, output_mode). output_mode tells how to map raw -> weeks
    """
    if name == 'mse':
        return nn.MSELoss(), 'identity'
    if name == 'l1':
        return nn.L1Loss(), 'identity'
    if name == 'huber':
        return nn.HuberLoss(delta=HUBER_DELTA), 'identity'
    if name == 'log_mse':
        return nn.MSELoss(), 'expm1'
    if name == 'gamma':
        return None, 'exp'          # handled inline (Gamma NLL, log link)
    raise ValueError(f'unknown loss: {name}')


def to_weeks(raw, mode):
    if mode == 'identity':
        out = raw
    elif mode == 'expm1':
        out = torch.expm1(torch.clamp(raw, -6.0, 4.0))
    elif mode == 'exp':
        out = torch.exp(torch.clamp(raw, -6.0, 4.0))
    else:
        raise ValueError(mode)
    return out.clamp_min(MIN_PRED)


def loss_value(name, raw, y_weeks, y_fit, criterion):
    """
    y_weeks = target in weeks (for gamma)
    y_fit = target in the fitting space
    """
    if name == 'gamma':
        mu = to_weeks(raw, 'exp')
        return (y_weeks / mu + torch.log(mu)).mean()
    return criterion(raw, y_fit)

def prepare_targets(y_weeks, name):
    y = torch.tensor(y_weeks, dtype=torch.float32)
    if name == 'log_mse':
        return torch.log1p(y), y
    return y, y

def extract(d):
    return {
        'numeric': d[ENGINEERED_NUMERIC].values.astype(np.float32),
        'cat': d[CATEGORICAL_FEATURES].values.astype(np.int64),
        'bert': d[BERT_PCA].values.astype(np.float32),
        'vae': d[VAE].values.astype(np.float32),
        'sec_bert': d[SEC_BERT].values.astype(np.float32),
        'sec_vae': d[SEC_VAE].values.astype(np.float32),
    }

# DATA
def load_and_split(seed):
    df = pd.read_pickle(DATA_PATH)
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    split_idx = int((1 - TEST_FRACTION) * len(df))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    for col in CATEGORICAL_FEATURES:
        full = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
        mapping = {c: i for i, c in enumerate(sorted(full.unique()))}
        train_df[col] = train_df[col].astype(str).map(mapping).astype('int64')
        test_df[col] = test_df[col].astype(str).map(mapping).astype('int64')

    cards = [int(max(train_df[c].max(), test_df[c].max())) + 1 for c in CATEGORICAL_FEATURES]

    mechanisms = sorted(df['injury_mechanism'].astype(str).unique())
    mech_map = {m: i for i, m in enumerate(mechanisms)}
    train_mech = train_df['injury_mechanism'].astype(str).map(mech_map).values.astype('int64')
    test_mech = test_df['injury_mechanism'].astype(str).map(mech_map).values.astype('int64')

    X_train, X_test = extract(train_df), extract(test_df)
    y_train = train_df[TARGET].values.astype(np.float32)
    y_test = test_df[TARGET].values.astype(np.float32)

    for key in ['numeric', 'bert', 'vae', 'sec_bert', 'sec_vae']:
        sc = StandardScaler()
        X_train[key] = sc.fit_transform(X_train[key]).astype(np.float32)
        X_test[key] = sc.transform(X_test[key]).astype(np.float32)
        X_train[key] = np.nan_to_num(X_train[key], nan=0.0)
        X_test[key] = np.nan_to_num(X_test[key], nan=0.0)

    return dict(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test,
                mech_train=train_mech, mech_test=test_mech,
                cards=cards, n_mech=len(mechanisms), mechanisms=mechanisms)


def subset(X, idx):
    return {k: v[idx] for k, v in X.items()}

def make_loader(X, y_fit, mech, batch_size, shuffle, seed):
    tensors = (
        torch.tensor(X['numeric'], dtype=torch.float32),
        torch.tensor(X['cat'], dtype=torch.long),
        torch.tensor(X['bert'], dtype=torch.float32),
        torch.tensor(X['vae'], dtype=torch.float32),
        torch.tensor(X['sec_bert'], dtype=torch.float32),
        torch.tensor(X['sec_vae'], dtype=torch.float32),
        torch.tensor(y_fit, dtype=torch.float32),
        torch.tensor(mech, dtype=torch.long),
    )
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, generator=gen)


# TRAIN / PREDICT
def predict(model, X, mech, device, batch_size=2048):
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X['numeric']), batch_size):
            sl = slice(i, i + batch_size)
            xb = [torch.tensor(X[k][sl], dtype=torch.long if k == 'cat' else torch.float32).to(device)
                  for k in ['numeric', 'cat', 'bert', 'vae', 'sec_bert', 'sec_vae']]
            mech_b = torch.tensor(mech[sl], dtype=torch.long).to(device)
            raw = model(*xb)
            outs.append(raw[torch.arange(len(mech_b)), mech_b].cpu().numpy())
    return np.concatenate(outs)

def train_one(name, data, args, device):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    n_train = len(data['y_train'])
    n_val = int(VAL_FRACTION * n_train)
    idx = np.arange(n_train)
    np.random.RandomState(args.seed).shuffle(idx)
    idx_val, idx_tr = idx[:n_val], idx[n_val:]

    y_tr_fit, y_tr_weeks = prepare_targets(data['y_train'][idx_tr], name)
    y_va_fit, y_va_weeks = prepare_targets(data['y_train'][idx_val], name)

    train_loader = make_loader(subset(data['X_train'], idx_tr), y_tr_fit.numpy(), data['mech_train'][idx_tr], BATCH_SIZE, True, args.seed)
    val_loader = make_loader(subset(data['X_train'], idx_val), y_va_fit.numpy(), data['mech_train'][idx_val], BATCH_SIZE, False, args.seed)

    model = MultiModalMoE(
        n_numeric=len(ENGINEERED_NUMERIC), n_bert=len(BERT_PCA), n_vae=len(VAE),
        n_sec_bert=len(SEC_BERT), n_sec_vae=len(SEC_VAE),
        cat_cardinalities=data['cards'], n_mechanisms=data['n_mech'],
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val, bad_epochs, best_state = float('inf'), 0, None
    t0 = time.time()
    criterion, out_mode = make_loss(name)

    for epoch in range(args.epochs):
        model.train()
        for x_num, x_cat, x_bert, x_vae, x_sb, x_sv, y_fit, mech in train_loader:
            x_num, x_cat = x_num.to(device), x_cat.to(device)
            x_bert, x_vae = x_bert.to(device), x_vae.to(device)
            x_sb, x_sv = x_sb.to(device), x_sv.to(device)
            y_fit, mech = y_fit.to(device), mech.to(device)
            y_weeks = torch.expm1(y_fit) if name == 'log_mse' else y_fit

            optimizer.zero_grad()
            raw_all = model(x_num, x_cat, x_bert, x_vae, x_sb, x_sv)
            raw = raw_all[torch.arange(len(mech)), mech]
            loss = loss_value(name, raw, y_weeks, y_fit, criterion)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Early stopping on validation MAE, identical for all losses.
        val_pred = to_weeks(torch.tensor(predict(model, subset(data['X_train'], idx_val), data['mech_train'][idx_val], device)), out_mode).numpy()
        val_mae = float(np.abs(val_pred - data['y_train'][idx_val]).mean())
        scheduler.step(val_mae)

        if val_mae < best_val - 1e-5:
            best_val, bad_epochs = val_mae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    elapsed = time.time() - t0
    test_pred = to_weeks(torch.tensor(predict(model, data['X_test'], data['mech_test'], device)), out_mode).numpy()
    
    return test_pred, best_val, elapsed, epoch + 1


# METRICS (tail-focused)
def metrics(y, p):
    r = p - y
    long_mask = y > 21
    very_long = y > 20
    return {
        'MAE': float(np.abs(r).mean()),
        'RMSE': float(np.sqrt((r ** 2).mean())),
        'R2': float(r2_score(y, p)),
        'bias': float(r.mean()),
        'within2w': float((np.abs(r) <= 2).mean() * 100),
        'long_MAE': float(np.abs(r[long_mask]).mean()),
        'long_bias': float(r[long_mask].mean()),
        'recall12': float((p[y >= 12] >= 12).mean() * 100),
        'far12': float((p[y < 12] >= 12).mean() * 100),
        'pred_max': float(p.max()),
        'pred_p99': float(np.percentile(p, 99)),
        'n_pred_gt20': int((p > 20).sum()),
        'n_actual_gt20': int(very_long.sum()),
        'coverage20': float((p[very_long] > 20).mean() * 100),
    }

# MAIN
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--losses', nargs='+', default=['mse', 'l1', 'huber', 'log_mse', 'gamma'])
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--patience', type=int, default=15)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--outdir', default=OUT_DIR)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available()
                          else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'device: {device}')

    data = load_and_split(args.seed)
    y = data['y_test']
    print(f"train {len(data['y_train']):,} | test {len(y):,} | mechanisms {data['n_mech']} | losses {args.losses}")

    rows = []
    for name in args.losses:
        print(f'\n{name}')
        pred, val_mae, secs, epochs_run = train_one(name, data, args, device)
        np.save(os.path.join(args.outdir, f'{name}_pred.npy'), pred)
        np.save(os.path.join(args.outdir, f'{name}_true.npy'), y)

        m = metrics(y, pred)
        m.update({'loss': name, 'val_mae': val_mae, 'epochs': epochs_run, 'seconds': secs})
        rows.append(m)
        print(f"  val MAE {val_mae:.3f} | test MAE {m['MAE']:.3f} | long bias {m['long_bias']:+.2f} | recall@12 {m['recall12']:.1f}% | max pred {m['pred_max']:.1f} | {secs:.0f}s")

    df = pd.DataFrame(rows).set_index('loss')
    df.to_csv(os.path.join(args.outdir, 'summary.csv'))

    cols = ['MAE', 'RMSE', 'R2', 'bias', 'within2w', 'long_MAE', 'long_bias', 'recall12', 'far12', 'pred_max', 'pred_p99', 'n_pred_gt20', 'coverage20']

    print('LOSS COMPARISON — tail metrics')
    print(df[cols].round(3).to_string())
    print('\nreference (MoE v2, MSE, 100 epochs): MAE 3.119 | long_bias -13.77 | recall@12 42.1% | pred_max 29.7 | n_pred>20 195 of 1116')
    print(f"\nSaved to {args.outdir}/summary.csv")


if __name__ == '__main__':
    main()
