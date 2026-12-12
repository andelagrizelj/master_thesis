"""
fairness_analysis.py
-----------------------------------------------------------------------------------------
This script checks if there is group-level miscalibration once case mix is controlled for.

Three layers, increasing strength of control:
1.  Descriptive group tables (sex, age, occupation, severity) with bootstrap CIs for 
    MAE and bias. Comparable to what multi-modal_moe_evaluation.py already reports.

2.  Stratification by severity x mechanism (cells with n >= 30).
3.  Diagnosis fixed-effects regression: residual (bias) and abs(residual) (MAE)
    regressed on group indicators AFTER demeaning by weller_base. This removes
    all between-diagnosis variation: the case-mix confound that makes raw
    group MAE differences uninterpretable (corr(MAE, mean duration) = 0.989).
    Inference by cluster bootstrap over diagnoses.

Model: the reference MoE v2 predictions (./results/moe_v2).

Outputs (./results/fairness_anlysis/):
    group_<axis>.csv
    strata_severity_x_mechanism.csv
    fixed_effects_bias.csv, fixed_effects_mae.csv
    table_A5.md
"""
import os
import json
import numpy as np
import pandas as pd

RESULTS = './results'
LEAN_PATH = '../data/df_lean_with_both_secondary.pkl'
BASE_PATH = '../data/df_with_engineered_features.pkl'
OUT_DIR = './results/fairness_analysis'
TARGET = 'sickLeaveWeeks'
DATE_COL = 'sickLeaveStartDate'
TEST_FRACTION = 0.20
N_BOOT = 1000
SEED = 42

FINGERPRINT_COLS = [
    'sickLeaveStartDate', 'sickLeaveWeeks', 'age', 'age_group', 'sex',
    'body_region', 'injury_mechanism', 'rupture_type', 'severity_num',
    'is_fracture', 'is_open_fracture', 'is_surgical', 'is_burn',
    'burn_thermal_num', 'burn_chemical_num',
    'is_physical_worker', 'is_mental_worker', 'fracture_complexity_num',
]

# Helper function: performs join with fingerprint
def add_row_fingerprint(df):
    parts = []
    for col in FINGERPRINT_COLS:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            parts.append(s.astype('int64').astype('string'))
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            parts.append(s.round(6).astype('string'))
        else:
            parts.append(s.astype('string'))
    fp = parts[0].fillna('<NA>')
    for part in parts[1:]:
        fp = fp.str.cat(part.fillna('<NA>'), sep='|')
    out = df.copy()
    out['__fp'] = fp.fillna('<NA>')
    out['__occ'] = out.groupby('__fp', sort=False).cumcount()
    return out


def build_analysis():
    """
    Builds analysis dataframe. Makes sure that all used data aligns, that is that 
    the rows are in the same order.
    """
    y = np.load(os.path.join(RESULTS, 'moe_v2', 'y_true.npy')).astype(float)
    p = np.load(os.path.join(RESULTS, 'moe_v2', 'y_pred.npy')).astype(float)

    lean = pd.read_pickle(LEAN_PATH).sort_values(DATE_COL).reset_index(drop=True)
    split = int((1 - TEST_FRACTION) * len(lean))
    lean_test = lean.iloc[split:].reset_index(drop=True)
    # check if data sets align (the one used in MoE and the lean one for model training)
    assert np.allclose(lean_test[TARGET].values, y, atol=0.01), 'lean test misaligned'

    base = pd.read_pickle(BASE_PATH)
    # Add fingerprints for merge
    lk = add_row_fingerprint(lean_test)
    bk = add_row_fingerprint(base)
    
    lookup = bk[['__fp', '__occ', 'weller_severity', 'weller_base', 'weller_predicted_weeks', 'wellerOccupationGroup_diag1']]
    
    merged = lk[['__fp', '__occ']].merge(
        lookup.drop_duplicates(['__fp', '__occ']),
        on=['__fp', '__occ'], how='left', validate='many_to_one')
    # if join fails, assert error
    assert not merged['weller_base'].isna().any(), 'diagnosis join failed'

    occ_raw = merged['wellerOccupationGroup_diag1'].astype('string').fillna('').str.strip()
    occ_map = {'K': 'Physical (K)', 'M': 'Mental (M)', 'G': 'Mixed (G)', '': 'Unknown'}
    occ = occ_raw.map(occ_map).fillna('Unknown')

    df = pd.DataFrame({
        'y': y, 'p': p,
        'sex': lean_test['sex'].astype('string').fillna('Unknown').values,
        'age_group': lean_test['age_group'].astype('string').fillna('Unknown').values,
        'body_region': lean_test['body_region'].astype('string').fillna('Unknown').values,
        'mechanism': lean_test['injury_mechanism'].astype('string').fillna('Unknown').values,
        'severity': merged['weller_severity'].astype('string').fillna('Unknown').values,
        'diagnosis': merged['weller_base'].astype('string').fillna('Unknown').values,
    })
    df['occupation'] = occ.values

    df['resid'] = df['p'] - df['y']
    df['abs_err'] = df['resid'].abs()
    return df

# Confidence Interval
def boot_ci(values, stat=np.mean, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(values)
    out = np.array([stat(values[rng.integers(0, n, n)]) for _ in range(n_boot)])
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))

def group_table(df, axis, min_n=30):
    rows = []
    for grp, sub in df.groupby(axis):
        if len(sub) < min_n:
            continue
        # calibration slope: actual ~ predicted
        slope = np.polyfit(sub['p'], sub['y'], 1)[0] if sub['p'].std() > 1e-9 else np.nan
        lo_m, hi_m = boot_ci(sub['abs_err'].values)
        lo_b, hi_b = boot_ci(sub['resid'].values)
        rows.append({
            'group': grp, 'n': len(sub),
            'actual': sub['y'].mean(), 'pred': sub['p'].mean(),
            'MAE': sub['abs_err'].mean(), 'MAE_lo': lo_m, 'MAE_hi': hi_m,
            'bias': sub['resid'].mean(), 'bias_lo': lo_b, 'bias_hi': hi_b,
            'calib_slope': slope,
        })
    return pd.DataFrame(rows).sort_values('MAE', ascending=False)

# Functions for xixed-effects regression by within-diagnosis demeaning
def design_matrix(df):
    """
    Group dummies. Reference categories: 
    - sex: 'M', 'W'
    - age: ['25-34', '35-44', '45-54', '55-64', '65+']
    - occupation: ['Mental (M)', 'Mixed (G)', 'Unknown']
    """
    cols = {}
    cols['sex_W'] = (df['sex'] == 'W').astype(float).values
    for a in ['25-34', '35-44', '45-54', '55-64', '65+']:
        cols[f'age_{a}'] = (df['age_group'] == a).astype(float).values
    for o in ['Mental (M)', 'Mixed (G)', 'Unknown']:
        cols[f'occ_{o}'] = (df['occupation'] == o).astype(float).values
    names = list(cols)
    return np.column_stack([cols[k] for k in names]), names

def demean_by(M, groups):
    d = pd.DataFrame(M)
    return (d - d.groupby(groups).transform('mean')).values

def fe_fit(y, X, groups):
    yd = demean_by(y.reshape(-1, 1), groups).ravel()
    Xd = demean_by(X, groups)
    beta, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    return beta

def fe_regression(df, outcome, n_boot=300, seed=SEED):
    y = df[outcome].values.astype(float)
    X, names = design_matrix(df)
    groups = df['diagnosis'].values

    beta = fe_fit(y, X, groups)

    # cluster bootstrap over diagnoses
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        boots.append(fe_fit(y[idx], X[idx], groups[idx]))
    boots = np.array(boots)

    rows = []
    for i, name in enumerate(names):
        rows.append({
            'term': name,
            'coef': beta[i],
            'lo': np.quantile(boots[:, i], 0.025),
            'hi': np.quantile(boots[:, i], 0.975),
            'p_negative': float((boots[:, i] < 0).mean()),
        })
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = build_analysis()
    print(f'analysis rows: {len(df):,} | diagnoses: {df.diagnosis.nunique()}')

    print('\n1) descriptive group tables')
    for axis in ['sex', 'age_group', 'occupation', 'severity', 'mechanism', 'body_region']:
        t = group_table(df, axis)
        t.round(3).to_csv(os.path.join(OUT_DIR, f'group_{axis}.csv'), index=False)
        print(f'   {axis}: {len(t)} groups -> group_{axis}.csv')

    print('\n2) severity x mechanism strata')
    strata = (df.groupby(['severity', 'mechanism'])
                .agg(n=('y', 'size'), actual=('y', 'mean'), pred=('p', 'mean'), MAE=('abs_err', 'mean'), bias=('resid', 'mean'))
                .query('n >= 30').round(3).sort_values('bias'))
    strata.to_csv(os.path.join(OUT_DIR, 'strata_severity_x_mechanism.csv'))
    print(f'   {len(strata)} cells')

    print('\n3) diagnosis fixed-effects regressions (cluster bootstrap)')
    fe_bias = fe_regression(df, 'resid')
    fe_mae = fe_regression(df, 'abs_err')
    fe_bias.round(4).to_csv(os.path.join(OUT_DIR, 'fixed_effects_bias.csv'), index=False)
    fe_mae.round(4).to_csv(os.path.join(OUT_DIR, 'fixed_effects_mae.csv'), index=False)

    print('\nraw vs within-diagnosis group effects')
    raw = df.groupby('sex').agg(n=('y', 'size'), bias=('resid', 'mean'), MAE=('abs_err', 'mean'))
    print(raw.round(3).to_string())
    
    print('\nbias model coefficients (weeks, within diagnosis):')
    print(fe_bias.round(3).to_string(index=False))
    
    print('\nMAE model coefficients (weeks, within diagnosis):')
    print(fe_mae.round(3).to_string(index=False))

    print(f'\nSaved to {OUT_DIR}/')


if __name__ == '__main__':
    main()
