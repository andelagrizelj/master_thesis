"""
multi-modal_moe_evaluation.py
---------------------------------------------------------------------------
Comprehensive evaluation of MoE v2 (winner model)

NOTE: internally this is MoE v2 (shared backbone + 2 secondary encoders + 6 mechanism heads)

Covers:
    1.  Overall metrics + bootstrap 95% CI
    2.  Residual distribution + overall calibration
    3.  Duration-bucket analysis (regression-to-the-mean)
    4.  Protected groups (sex, age, sex x age, occupation) with bootstrap CIs and calibration slopes
    5.  Tail fairness (MAE on long cases, per group)
    6.  Intersectional analysis (sex_age x mechanism)
    7.  Per-mechanism analysis (six heads)
    8.  Per-diagnosis analysis (granular wellerKey + broader weller_desc)
    9.  Per-severity analysis (Leicht / Mittel / Schwer / Gesamt)
    10. Worst-case analysis
    11. Comparison with Weller on the same test set (paired bootstrap)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score
from scipy import stats

# CONFIG
RESULTS_DIR = '../../results/moe_v2_evaluation'
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

LEAN_PATH = '../../data/df_lean_with_both_secondary.pkl'
BASE_PATH = '../../data/df_with_engineered_features.pkl'
PRED_DIR  = '../../results/moe_v5'

MIN_DIAG_N  = 50
N_BOOTSTRAP = 500
ALPHA       = 0.05
RNG         = np.random.default_rng(42)

# HELPER FUNCTIONS
def metrics(y_true, y_pred):
    resid = y_pred - y_true
    return {
        'n':            int(len(y_true)),
        'mae':          float(np.abs(resid).mean()),
        'rmse':         float(np.sqrt((resid ** 2).mean())),
        'r2':           float(r2_score(y_true, y_pred)),
        'bias':         float(resid.mean()),
        'std':          float(resid.std()),
        'pct_within_2w': float((np.abs(resid) <= 2).mean() * 100),
        'pct_under':     float((resid > 0).mean() * 100),
        'actual_mean':   float(y_true.mean()),
        'pred_mean':     float(y_pred.mean()),
    }

def bootstrap_mae_ci(residuals, n_boot=N_BOOTSTRAP, alpha=ALPHA, rng=RNG):
    n = len(residuals)
    if n < 10:
        return np.nan, np.nan
    abs_r = np.abs(residuals)
    maes = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        maes[i] = abs_r[idx].mean()
    return float(np.quantile(maes, alpha / 2)), float(np.quantile(maes, 1 - alpha / 2))

def calibration_slope(y_true, y_pred):
    if len(y_true) < 10 or y_pred.std() < 1e-6:
        return np.nan, np.nan
    
    slope, intercept = np.polyfit(y_pred, y_true, 1)
    return float(slope), float(intercept)

def group_table(df, group_col, group_label, min_n=10):
    rows = []

    for grp in sorted(df[group_col].astype(str).unique()):
        sub = df[df[group_col].astype(str) == grp]
        if len(sub) < min_n:
            continue
        m = metrics(sub['y_true'].values, sub['y_pred'].values)
        lo, hi = bootstrap_mae_ci(sub['residual'].values)
        slope, intercept = calibration_slope(sub['y_true'].values, sub['y_pred'].values)
        m.update({
            'group': grp,
            'mae_ci_lo': lo, 'mae_ci_hi': hi,
            'calib_slope': slope, 'calib_intercept': intercept,
        })
        rows.append(m)

    out = pd.DataFrame(rows).sort_values('mae', ascending=False)
    out.to_csv(os.path.join(RESULTS_DIR, f'group_{group_col}.csv'), index=False)

    print(f"\n{group_label}:")
    print(f"{'Group':<26} {'n':>7} {'actual':>7} {'pred':>7} {'MAE':>6} {'95% CI':>16} {'Bias':>8} {'slope':>7} {'±2w':>6}")
    print('-' * 105)

    for _, r in out.iterrows():
        ci = f"[{r['mae_ci_lo']:.2f}, {r['mae_ci_hi']:.2f}]"
        print(f"{str(r['group'])[:25]:<26} {int(r['n']):>7,} {r['actual_mean']:>7.2f} {r['pred_mean']:>7.2f} "
              f"{r['mae']:>6.2f} {ci:>16} {r['bias']:>+8.3f} {r['calib_slope']:>7.3f} {r['pct_within_2w']:>5.1f}%")
    
    # Group-difference tests
    groups_resid = [df[df[group_col].astype(str) == g]['residual'].values
                    for g in out['group'] if
                    len(df[df[group_col].astype(str) == g]) > min_n]
    groups_abs = [np.abs(r) for r in groups_resid]

    if len(groups_abs) == 2:
        t, p = stats.ttest_ind(*groups_abs, equal_var=False)
        print(f"\n  MAE t-test: t={t:.3f}, p={p:.4f}")
    elif len(groups_abs) > 2:
        f, p = stats.f_oneway(*groups_abs)
        print(f"\n  MAE ANOVA: F={f:.3f}, p={p:.4f}")
        f, p = stats.f_oneway(*groups_resid)
        print(f"  Bias ANOVA: F={f:.3f}, p={p:.4f}")

    return out

# ROW ALIGNMENT HELPERS
# Columns shared by both pickles, used to re-identify a case independently of
# the physical row order.  They are invariant per case, so the combination is a
# content key (verified below: 0 duplicate keys in either frame).
FINGERPRINT_COLS = [
    'sickLeaveStartDate', 'sickLeaveWeeks', 'age', 'age_group', 'sex',
    'body_region', 'injury_mechanism', 'rupture_type', 'severity_num',
    'is_fracture', 'is_open_fracture', 'is_surgical', 'is_burn',
    'burn_thermal_num', 'burn_chemical_num',
    'is_physical_worker', 'is_mental_worker', 'fracture_complexity_num',
]

def add_row_fingerprint(df):
    """
    Return `df` plus `__fp` (content key) and `__occ` (nth duplicate).

    df_lean and df_base hold the same cases in different physical orders, and
    both get re-sorted on a date column with heavy ties. pandas' default sort
    is not stable, so positional joins mis-assign rows. Joining on
    (__fp, __occ) is order-independent and 1:1.
    """
    missing = [c for c in FINGERPRINT_COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"Fingerprint columns missing from frame: {missing}")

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


# LOAD PREDICTIONS
print("\nLoading predictions...")
y_test = np.load('../../results/moe_v5/y_true.npy')
y_pred = np.load('../../results/moe_v5/y_pred.npy')
mech_test = np.load('../../results/moe_v5/y_mech_test.npy')
print(f"Test predictions: {len(y_test):,}")

# LOAD LEAN DATASET (engineered features)
print("\nLoading lean dataset...")
df_lean = pd.read_pickle(LEAN_PATH)
print(f"   Lean shape: {df_lean.shape}")

# NOTE: keeping the default quicksort here.
# y_test.npy was written by re-sorting this same pickle with default settings, so this call reproduces the
# exact row order of the saved predictions. Switching to kind='stable' would reorder the test block and break 
# the assertion below.
df_lean_sorted = add_row_fingerprint(df_lean.sort_values('sickLeaveStartDate').reset_index(drop=True))
split_idx = int(0.8 * len(df_lean_sorted))
lean_test = df_lean_sorted.iloc[split_idx:].reset_index(drop=True)
print(f"   Lean test: {lean_test.shape}")

assert len(lean_test) == len(y_test), \
    f"Lean test length {len(lean_test)} != predictions {len(y_test)}"
assert np.allclose(lean_test['sickLeaveWeeks'].values, y_test, atol=0.01), \
    "Lean test set misaligned with predictions"
print("Lean test aligned with predictions")


# LOAD BASE DATASET (Weller diagnostic columns)
print("\nLoading base dataset (Weller columns)...")
df_base = pd.read_pickle(BASE_PATH)
print(f"   Base shape: {df_base.shape}")

# Verify required columns exist
REQUIRED_BASE = ['weller_severity', 'wellerKey_diag1', 'weller_desc', 'sickLeaveStartDate']
missing = [c for c in REQUIRED_BASE if c not in df_base.columns]
if missing:
    raise SystemExit(
        f"Base pickle missing columns: {missing}\n"
        f"   Available columns (sample): {df_base.columns.tolist()[:25]}"
    )

# Attach the Weller columns by CONTENT, not by row position
base_keys = add_row_fingerprint(df_base)
assert len(base_keys) == len(df_lean_sorted), (
    f"Row count mismatch: base={len(base_keys)}, lean={len(df_lean_sorted)}"
)

# The fingerprint must be unique per case, otherwise the join is ambiguous
n_dup_base = int(base_keys.duplicated(['__fp', '__occ']).sum())
n_dup_lean = int(df_lean_sorted.duplicated(['__fp', '__occ']).sum())
if n_dup_base or n_dup_lean:
    raise SystemExit(
        f"Fingerprint is not unique (base={n_dup_base}, lean={n_dup_lean} "
        f"duplicates). Add more columns to FINGERPRINT_COLS."
    )

BASE_PAYLOAD = REQUIRED_BASE + [
    'sickLeaveWeeks',                # verification target
    'weller_predicted_weeks',        # Section 11 baseline
    'wellerOccupationGroup_diag1',   # Section 4 occupation axis
]
base_lookup = base_keys[['__fp', '__occ'] + BASE_PAYLOAD]

base_test = (
    lean_test[['__fp', '__occ']]
    .merge(base_lookup, on=['__fp', '__occ'], how='left', validate='many_to_one')
    .reset_index(drop=True)
)

n_unmatched = int(base_test['weller_predicted_weeks'].isna().sum())
if n_unmatched:
    raise SystemExit(
        f"{n_unmatched} lean test rows could not be matched to a base row."
    )

# The join is correct only if the base target matches the lean target for every
# row: equal fingerprints must describe the same case!
assert np.allclose(base_test['sickLeaveWeeks'].values, lean_test['sickLeaveWeeks'].values, atol=1e-6), \
    "Fingerprint join produced inconsistent targets"

print(f"   Base test: {base_test.shape}")
print("Base test aligned by content fingerprint")

# Weller MAE computed inside the base frame itself
_w_base = df_base['weller_predicted_weeks'].astype(float).values
_y_base = df_base['sickLeaveWeeks'].astype(float).values
_w_test = base_test['weller_predicted_weeks'].astype(float).values

print(f"   Weller MAE (whole base frame):    {np.abs(_w_base - _y_base).mean():.3f}")
print(f"   Weller MAE (aligned test subset): {np.abs(_w_test - y_test).mean():.3f}")



# BUILD ANALYSIS DATAFRAME
print("\nBuilding analysis dataframe...")

# Derive mechanism label from lean (avoids relying on numeric codes)
mechanism_categories = sorted(df_lean['injury_mechanism'].astype(str).unique())
code_to_mech = {i: m for i, m in enumerate(mechanism_categories)}

analysis = pd.DataFrame({'y_true': y_test, 'y_pred': y_pred})
for c in ['sex', 'age_group', 'sex_age_group', 'body_region', 'injury_mechanism', 'rupture_type', 'is_physical_worker', 'is_mental_worker']:
    analysis[c] = lean_test[c].values

for c in ['weller_severity', 'wellerKey_diag1', 'weller_desc', 'weller_predicted_weeks']:
    analysis[c] = base_test[c].values

analysis['residual']   = analysis['y_pred'] - analysis['y_true']
analysis['abs_error']  = analysis['residual'].abs()
analysis['mechanism']  = analysis['injury_mechanism'].astype(str)
analysis['weller_severity'] = analysis['weller_severity'].astype(str)

# Cross-check mech codes vs lean strings
mech_from_codes = pd.Series(mech_test).map(code_to_mech).values
assert np.array_equal(mech_from_codes, analysis['mechanism'].values), \
    "mech_test numeric codes do not match lean injury_mechanism"
print(f"  mechanism categories: {mechanism_categories}")

# Occupation from raw field (preserves Mixed vs Unknown)
occ_raw = base_test['wellerOccupationGroup_diag1'].astype(str).str.strip()
occ_raw = occ_raw.where(~occ_raw.isin(['', 'nan', 'None']), '')
occ_map = {'K': 'Physical (K)', 'M': 'Mental (M)', 'G': 'Mixed (G)', '': 'Unknown'}
analysis['occupation'] = occ_raw.map(occ_map).fillna('Unknown').values

print(f"  analysis shape: {analysis.shape}")

# OVERALL METRICS
print("\nOVERALL PERFORMANCE:")

overall = metrics(y_test, y_pred)
lo, hi = bootstrap_mae_ci(analysis['residual'].values)
overall['mae_ci_lo'] = lo
overall['mae_ci_hi'] = hi
print(f"  n:           {overall['n']:,}")
print(f"  MAE:         {overall['mae']:.3f}  (95% CI: {lo:.3f} – {hi:.3f})")
print(f"  RMSE:        {overall['rmse']:.3f}")
print(f"  R²:          {overall['r2']:.3f}")
print(f"  Bias:        {overall['bias']:+.3f}")
print(f"  Std residual:{overall['std']:.3f}")
print(f"  Within ±2w:  {overall['pct_within_2w']:.1f}%")
print(f"  Under-pred:  {overall['pct_under']:.1f}%")
pd.DataFrame([overall]).to_csv(os.path.join(RESULTS_DIR, 'overall_metrics.csv'), index=False)

# RESIDUALS + CALIBRATION
print("RESIDUALS + CALIBRATION:")

slope_all, intercept_all = calibration_slope(y_test, y_pred)
print(f"  Calibration slope:     {slope_all:.3f}")
print(f"  Calibration intercept: {intercept_all:+.3f}")
print(f"  Residual skewness: {stats.skew(analysis['residual']):.3f}")
print(f"  Residual kurtosis: {stats.kurtosis(analysis['residual']):.3f}")

# DURATION BUCKETS
print("\nDURATION BUCKETS:")

bins   = [0, 2, 4, 6, 8, 12, 20, 100]
labels = ['0-2', '2-4', '4-6', '6-8', '8-12', '12-20', '20+']
analysis['duration_bucket'] = pd.cut(analysis['y_true'], bins=bins, labels=labels, right=False)

print(f"\n{'Bucket':<8} {'n':>7} {'%data':>6} {'MAE':>6} {'Bias':>8} {'%under':>7} {'%±2w':>6}")
print('-' * 55)
dur_rows = []
for label in labels:
    sub = analysis[analysis['duration_bucket'] == label]
    if len(sub) == 0:
        continue
    m = metrics(sub['y_true'].values, sub['y_pred'].values)
    m['bucket'] = label
    m['pct_of_data'] = len(sub) / len(analysis) * 100
    dur_rows.append(m)
    print(f"{label:<8} {m['n']:>7,} {m['pct_of_data']:>5.1f}% {m['mae']:>6.2f} {m['bias']:>+8.3f} {m['pct_under']:>6.1f}% {m['pct_within_2w']:>5.1f}%")
dur_df = pd.DataFrame(dur_rows)
dur_df.to_csv(os.path.join(RESULTS_DIR, 'duration_buckets.csv'), index=False)

# PROTECTED GROUPS
print("\nPROTECTED GROUPS:")
sex_results    = group_table(analysis, 'sex',           'SEX')
age_results    = group_table(analysis, 'age_group',     'AGE GROUP')
sexage_results = group_table(analysis, 'sex_age_group', 'SEX x AGE')
occ_results    = group_table(analysis, 'occupation',    'OCCUPATION')

# TAIL FAIRNESS (long cases per group)
print("\nTAIL FAIRNESS (actual >= 12 weeks)")
long_df = analysis[analysis['y_true'] >= 12].copy()
print(f"  n long cases (≥ 12w): {len(long_df):,} ({len(long_df)/len(analysis)*100:.1f}% of test)")
tail = group_table(long_df, 'sex_age_group', 'LONG CASES BY SEX x AGE')
tail.to_csv(os.path.join(RESULTS_DIR, 'tail_fairness.csv'), index=False)

# INTERSECTIONAL x MECHANISM
print("\nSEX x AGE × MECHANISM (fairness × routing):")
cross = (analysis
         .groupby(['sex_age_group', 'mechanism'])
         .agg(n=('abs_error', 'count'),
              mae=('abs_error', 'mean'),
              bias=('residual', 'mean'))
         .reset_index()
         .query('n >= 20'))
cross.to_csv(os.path.join(RESULTS_DIR, 'sexage_mechanism_fairness.csv'), index=False)
print(f"  {len(cross)} (group x mechanism) cells with n >= 20")
print(cross.sort_values('mae', ascending=False).head(15).to_string(index=False))

# PER-MECHANISM
print("\nPER-MECHANISM (six heads):")
mech_results = group_table(analysis, 'mechanism', 'MECHANISM')

# PER-DIAGNOSIS
print("\nPER-DIAGNOSIS:")

def diagnose_rankings(df, diag_col, min_n=MIN_DIAG_N):
    rows = []
    for diag, sub in df.groupby(diag_col):
        if len(sub) < min_n:
            continue
        m = metrics(sub['y_true'].values, sub['y_pred'].values)
        r = (np.corrcoef(sub['y_true'], sub['y_pred'])[0, 1]
             if sub['y_true'].std() > 0 and sub['y_pred'].std() > 0 else np.nan)
        m['diagnosis'] = diag
        m['corr']      = r
        m['weller_predicted_weeks'] = np.mean(sub['weller_predicted_weeks'])
        rows.append(m)
    return pd.DataFrame(rows)

def print_diag_row(row, df):
    desc = df[df['wellerKey_diag1'] == row['diagnosis']]['weller_desc']
    desc = str(desc.iloc[0])[:28] if len(desc) > 0 else 'Unknown'
    print(f"  {str(row['diagnosis']):<14} {desc:<28} {int(row['n']):>5} "
          f"{row['actual_mean']:>7.2f} {row['pred_mean']:>7.2f} {row['weller_predicted_weeks']} "
          f"{row['mae']:>6.2f} {row['bias']:>+7.2f} {row['corr']:>7.3f}")

diag_rank = diagnose_rankings(analysis, 'wellerKey_diag1')
print(f"  {len(diag_rank)} diagnoses with n ≥ {MIN_DIAG_N}")

print(f"\n  HARDEST 15 (highest MAE):")
print(f"  {'Diag':<14} {'Desc':<28} {'n':>5} {'actual':>7} {'pred':>7} {'weller_pred':>7} {'MAE':>6} {'Bias':>7} {'corr':>7}")
print('  ' + '-' * 88)
for _, r in diag_rank.sort_values('mae', ascending=False).head(15).iterrows():
    print_diag_row(r, analysis)

print(f"\n  EASIEST 15 (lowest MAE):")
print('  ' + '-' * 88)
for _, r in diag_rank.sort_values('mae').head(15).iterrows():
    print_diag_row(r, analysis)

print(f"\n  MOST UNDER-predicted 10 (bias < 0):")
for _, r in diag_rank.sort_values('bias').head(10).iterrows():
    print_diag_row(r, analysis)

print(f"\n  MOST OVER-predicted 10 (bias > 0):")
for _, r in diag_rank.sort_values('bias', ascending=False).head(10).iterrows():
    print_diag_row(r, analysis)

diag_rank.to_csv(os.path.join(RESULTS_DIR, 'diagnosis_granular.csv'), index=False)

# bigger diagnosis view
desc_rank = diagnose_rankings(analysis, 'weller_desc')
desc_rank.to_csv(os.path.join(RESULTS_DIR, 'diagnosis_broader.csv'), index=False)

# PER-SEVERITY (Weller severity)
print("PER-WELLER-SEVERITY")
sev_results = group_table(analysis, 'weller_severity', 'WELLER SEVERITY')

# WORST CASES
print("WORST CASES")
worst = (analysis.sort_values('abs_error', ascending=False)
         .head(20)[['y_true', 'y_pred', 'residual', 'wellerKey_diag1', 'weller_desc', 'weller_severity', 'mechanism',
                    'sex_age_group', 'occupation', 'weller_predicted_weeks']])
worst.to_csv(os.path.join(RESULTS_DIR, 'worst_cases.csv'), index=False)
print(worst.to_string(index=False))



# COMPARISON with WELLER
print("\nCOMPARISON with WELLER (same test set):")

weller = analysis['weller_predicted_weeks'].values.astype(float)
weller_valid = ~np.isnan(weller)
print(f"  Weller predictions available: {weller_valid.sum():,} / {len(weller):,}")

def paired_mae_test(resid_a, resid_b, n_boot=N_BOOTSTRAP, rng=RNG):
    n = len(resid_a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = np.abs(resid_a[idx]).mean() - np.abs(resid_b[idx]).mean()
    return diffs

subsets = {
    'ALL': np.ones(len(analysis), bool),
    'Short (actual <= 21w)':  analysis['y_true'].values <= 21,
    'Long (actual > 21w)':   analysis['y_true'].values > 21,
}
rows = []
for name, mask in subsets.items():
    m = mask & weller_valid
    if m.sum() < 10:
        continue
    yt = analysis['y_true'].values[m]
    yp = analysis['y_pred'].values[m]
    yw = weller[m]
    model_m = metrics(yt, yp)
    weller_m = metrics(yt, yw)
    diff = paired_mae_test(yp - yt, yw - yt)
    model_better = (diff < 0).mean()
    rows.append({
        'subset': name, 'n': int(m.sum()),
        'model_mae': model_m['mae'], 'weller_mae': weller_m['mae'],
        'delta_mae': model_m['mae'] - weller_m['mae'],
        'delta_ci_lo': float(np.quantile(diff, 0.025)),
        'delta_ci_hi': float(np.quantile(diff, 0.975)),
        'p_model_better': float(model_better),
        'model_rmse': model_m['rmse'], 'weller_rmse': weller_m['rmse'],
        'model_r2': model_m['r2'], 'weller_r2': weller_m['r2'],
        'model_bias': model_m['bias'], 'weller_bias': weller_m['bias'],
    })
comparison_df = pd.DataFrame(rows)
comparison_df.to_csv(os.path.join(RESULTS_DIR, 'weller_comparison.csv'), index=False)
print(comparison_df.to_string(index=False))

# VISUALIZATIONS
print("\nFIGURES:")

# F1: Duration MAE / bias / %under
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, col, color, title in [
    (axes[0], 'mae',         'steelblue', 'MAE by Duration'),
    (axes[1], 'bias',        'coral',     'Bias by Duration'),
    (axes[2], 'pct_under',   'seagreen',  '% Under-prediction by Duration'),
]:
    ax.bar(dur_df['bucket'], dur_df[col], color=color, alpha=0.8)
    ax.axhline(0, color='black', linewidth=0.5)
    for bar, v in zip(ax.patches, dur_df[col]):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + (0.05 if v >= 0 else -0.15),
                f'{v:.2f}', ha='center', va='bottom' if v >= 0 else 'top',
                fontsize=9)
    ax.set_xlabel('Actual Duration (weeks)')
    ax.set_title(title)
    ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'duration_analysis.png'), dpi=300)
plt.close()

# F2: Protected group MAE
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for ax, res, title in [
    (axes[0], age_results,    'MAE by Age Group'),
    (axes[1], sex_results,    'MAE by Sex'),
    (axes[2], sexage_results, 'MAE by Sex x Age'),
]:
    res_sorted = res.sort_values('mae')
    err_lo = res_sorted['mae'] - res_sorted['mae_ci_lo']
    err_hi = res_sorted['mae_ci_hi'] - res_sorted['mae']
    ax.barh(res_sorted['group'], res_sorted['mae'],
            xerr=[err_lo, err_hi], color='steelblue', alpha=0.8, capsize=3)
    for i, m in enumerate(res_sorted['mae']):
        ax.text(m + 0.05, i, f'{m:.2f}', va='center', fontsize=9)
    ax.set_xlabel('MAE (weeks)')
    ax.set_title(title)
    ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'protected_group_mae.png'), dpi=300)
plt.close()

# F3: Sex x Age heatmap of bias
pivot_bias = analysis.pivot_table(
    index='age_group', columns='sex', values='residual', aggfunc='mean')
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(pivot_bias, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, cbar_kws={'label': 'Bias (weeks)'})
ax.set_title('Bias (Pred − Actual) by Sex × Age')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'sexage_bias_heatmap.png'), dpi=300)
plt.close()

# F4: Sex-age x mechanism heatmap (MAE)
pivot_mech = cross.pivot_table(index='sex_age_group', columns='mechanism', values='mae', aggfunc='mean')
fig, ax = plt.subplots(figsize=(11, 6))
sns.heatmap(pivot_mech, annot=True, fmt='.1f', cmap='RdYlGn_r', ax=ax, cbar_kws={'label': 'MAE (weeks)'})
ax.set_title('MAE by Sex × Age × Mechanism (n ≥ 20 per cell)')
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'sexage_mechanism_heatmap.png'), dpi=300)
plt.close()

# F5: Residual distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(analysis['residual'], bins=80, color='steelblue', alpha=0.7, edgecolor='black')
axes[0].axvline(0, color='red', linestyle='--', label='Zero')
axes[0].axvline(analysis['residual'].mean(), color='orange', linestyle='--', label=f'Mean {analysis["residual"].mean():+.3f}')
axes[0].set_xlabel('Residual (weeks)'); axes[0].set_title('Residuals')
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].scatter(analysis['y_pred'], analysis['residual'], alpha=0.1, s=3, color='steelblue')
axes[1].axhline(0, color='red', linestyle='--', linewidth=2)
axes[1].set_xlabel('Predicted (weeks)'); axes[1].set_ylabel('Residual')
axes[1].set_title('Residual vs Predicted'); axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'residuals.png'), dpi=300)
plt.close()

# F6: Calibration deciles
pred_bins = pd.qcut(analysis['y_pred'], q=10, duplicates='drop')
calib = (analysis.assign(pb=pred_bins)
         .groupby('pb', observed=True)
         .agg(pred=('y_pred', 'mean'),
              actual=('y_true', 'mean'),
              n=('y_true', 'count')).reset_index())
fig, ax = plt.subplots(figsize=(7, 7))
ax.plot(calib['pred'], calib['actual'], 'o-', color='steelblue', linewidth=2, markersize=9)
ax.plot([0, 25], [0, 25], 'r--', label='Perfect')
for _, r in calib.iterrows():
    ax.annotate(f"n={int(r['n'])}", (r['pred'], r['actual']), fontsize=8, xytext=(5, 5), textcoords='offset points')
ax.set_xlabel('Mean Predicted (weeks)'); ax.set_ylabel('Mean Actual (weeks)')
ax.set_title('Calibration by Predicted Decile'); ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'calibration_deciles.png'), dpi=300)
plt.close()

# F7: Hardest / Easiest diagnoses
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
top = diag_rank.sort_values('mae', ascending=False).head(15).iloc[::-1]
axes[0].barh(top['diagnosis'], top['mae'], color=['coral' if b > 0 else 'steelblue' for b in top['bias']], alpha=0.8)
axes[0].set_xlabel('MAE (weeks)'); axes[0].set_title('15 HARDEST Diagnoses')
axes[0].grid(axis='x', alpha=0.3)
top = diag_rank.sort_values('mae').head(15).iloc[::-1]
axes[1].barh(top['diagnosis'], top['mae'], color='seagreen', alpha=0.8)
axes[1].set_xlabel('MAE (weeks)'); axes[1].set_title('15 EASIEST Diagnoses')
axes[1].grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'hardest_easiest.png'), dpi=300)
plt.close()

# F8: Weller comparison bars
fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(comparison_df))
w = 0.35
ax.bar(x - w/2, comparison_df['model_mae'],  w, label='MoE v2', color='steelblue')
ax.bar(x + w/2, comparison_df['weller_mae'], w, label='Weller', color='gray')
ax.set_xticks(x)
ax.set_xticklabels(comparison_df['subset'], rotation=15)
ax.set_ylabel('MAE (weeks)')
ax.set_title('MoE v2 vs Weller on the same test subset')
ax.legend(); ax.grid(axis='y', alpha=0.3)

for i, (m, w_) in enumerate(zip(comparison_df['model_mae'], comparison_df['weller_mae'])):
    ax.text(i - w/2, m + 0.05, f'{m:.2f}', ha='center', fontsize=9)
    ax.text(i + w/2, w_ + 0.05, f'{w_:.2f}', ha='center', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'weller_comparison.png'), dpi=300)
plt.close()

# WORST IDs INVESTIGATION
print("\nWORST IDs INVESTIGATION:")
worst_ids = analysis.sort_values('abs_error', ascending=False).head(100)
worst_ids_with_lean = worst_ids.join(lean_test[['has_complication', 'has_preexisting', 'is_surgical']], how='left')
print(worst_ids_with_lean[['y_true', 'y_pred', 'weller_severity', 'has_complication', 'has_preexisting', 'is_surgical']]
      .value_counts(subset=['weller_severity', 'has_complication'])
      .head(20))
print("\n")