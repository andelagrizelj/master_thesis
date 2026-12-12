"""
injury_mechanism.py
-------------------------------------------------------------------------------
Check the distribution of injury_mechanism and the mean duration per mechanism.
"""
import pandas as pd
import numpy as np

print("Loading data...")
df = pd.read_pickle('../data/df_lean_for_models.pkl')

# count per mechanism
dist = df.groupby('injury_mechanism').agg(
    count=('sickLeaveWeeks', 'count'),
    mean_weeks=('sickLeaveWeeks', 'mean'),
    median_weeks=('sickLeaveWeeks', 'median'),
    std_weeks=('sickLeaveWeeks', 'std')
).sort_values('count', ascending=False)

# percentage
dist['pct'] = (dist['count'] / len(df) * 100).round(2)

print("\nINJURY MECHANISM DISTRIBUTION:")
print(dist.to_string())