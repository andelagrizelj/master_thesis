"""
secondary_diagnoses_analysis.py
---------------------------------------------------
Does having a secondary diagnosis add information?
"""
import numpy as np
import pandas as pd

# Load base pickle (has all diag2/3/4 columns)
df = pd.read_pickle('../data/df_with_engineered_features.pkl')

# secondary diagnosis Weller key code and free-text treatmentmethod
key_2 = 'wellerKey_diag2'
key_3 = 'wellerKey_diag3'
key_4 = 'wellerKey_diag4'
meth_2 = 'wellerMethod_diag2'
meth_3 = 'wellerMethod_diag3'
meth_4 = 'wellerMethod_diag4'

print(f"Using columns:")
print(f"  key_2:  {key_2}")
print(f"  key_3:  {key_3}")
print(f"  key_4:  {key_4}")
print(f"  meth_2: {meth_2}")
print(f"  meth_3: {meth_3}")
print(f"  meth_4: {meth_4}")

# -------------------------------------------------------------------------------------
# HOW MANY PATIENTS HAVE EACH LEVEL OF SECONDARY DIAGNOSIS?
def is_empty(x):
    """
    Check if empty. Handle also empty strings, nan and None.
    """
    return pd.isna(x) or str(x).strip() in ['', 'nan', 'None']

df['n_diags'] = (
    (~df[key_2].apply(is_empty)).astype(int)
    + (~df[key_3].apply(is_empty)).astype(int)
    + (~df[key_4].apply(is_empty)).astype(int)
    + 1  # always has primary diagnosis
)

print(f"\nDistribution of diagnosis count:")
counts = df['n_diags'].value_counts().sort_index()
for n, cnt in counts.items():
    print(f"  {n} diagnosis(es): {cnt:>7,} ({cnt/len(df)*100:>5.1f}%)")

# -------------------------------------------------------------------------------------
# DOES DURATION DIFFER BY NUMBER OF DIAGNOSES?
print(f"\nSick leave duration by number of diagnoses")
print(f"{'n_diags':<10} {'n':>8} {'mean_w':>10} {'median_w':>10} {'std_w':>10}")
print("-" * 55)
for n in sorted(df['n_diags'].unique()):
    subset = df[df['n_diags'] == n]['sickLeaveWeeks']
    print(f"{n:<10} {len(subset):>8,} {subset.mean():>10.2f} {subset.median():>10.2f} {subset.std():>10.2f}")

# -------------------------------------------------------------------------------------
# AMONG PATIENTS WITH A SECONDARY DIAG, DOES THE SECONDARY'S CONTENT ADD SIGNAL BEYOND JUST "HAVING ONE"?
print(f"\nDoes the secondary diagnosis CODE matter (beyond count)?")

# 2-diagnosis patients only (the biggest secondary group)
two_diag = df[df['n_diags'] == 2].copy()
print(f"Patients with exactly 2 diagnoses: {len(two_diag):,}")

# count of distinct secondary codes
n_unique_secondary = two_diag[key_2].nunique()
print(f"Distinct secondary codes: {n_unique_secondary:,}")

# Top 15 most common secondary codes and their mean duration
top_secondary = two_diag.groupby(key_2).agg(
    n=('sickLeaveWeeks', 'count'),
    mean_w=('sickLeaveWeeks', 'mean'),
    std_w=('sickLeaveWeeks', 'std'),
).sort_values('n', ascending=False).head(15)

print(f"\nTop 15 secondary codes (2-diagnosis patients only):")
print(f"{'Code':<16} {'n':>8} {'mean_w':>10} {'std_w':>10}")
print("-" * 48)
for code, row in top_secondary.iterrows():
    print(f"{str(code)[:15]:<16} {int(row['n']):>8,} {row['mean_w']:>10.2f} {row['std_w']:>10.2f}")

# -------------------------------------------------------------------------------------
# KEY COMPARISON: within 2-diagnosis patients, does secondary identity explain variance?
# If different secondary codes have different means --> the content matters
overall_2diag_mean = two_diag['sickLeaveWeeks'].mean()
overall_2diag_std = two_diag['sickLeaveWeeks'].std()

print(f"\nAll 2-diagnosis patients:")
print(f"  Overall mean: {overall_2diag_mean:.2f} weeks")
print(f"  Overall std:  {overall_2diag_std:.2f} weeks")

# Variation explained by secondary code (top-15 codes)
top15_codes = top_secondary.index.tolist()
top15_data = two_diag[two_diag[key_2].isin(top15_codes)]
between_group_var = top15_data.groupby(key_2)['sickLeaveWeeks'].mean().var()
print(f"\n  Variance BETWEEN top-15 secondary codes: {between_group_var:.2f}")


# -------------------------------------------------------------------------------------
# DOES TREATMENT TEXT (wellerMethod_diag2) CONTAIN CLINICAL INFO?
if meth_2:
    print(f"\nSample treatment text from secondary diagnosis:")
    sample_texts = two_diag[meth_2].dropna().astype(str).head(10)
    for i, txt in enumerate(sample_texts, 1):
        txt = txt[:80] + '...' if len(txt) > 80 else txt
        print(f"  {i}. {txt}")
    
    # word frequency check —-> how much content is there?
    if len(two_diag) > 0:
        non_empty_text = two_diag[meth_2].apply(
            lambda x: not is_empty(x)
        ).sum()
        print(f"\n  Non-empty treatment text: {non_empty_text:,} of "
              f"{len(two_diag):,} 2-diagnosis patients "
              f"({non_empty_text/len(two_diag)*100:.1f}%)")