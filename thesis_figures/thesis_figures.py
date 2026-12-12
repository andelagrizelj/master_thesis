"""
thesis_figures.py
---------------------------------------------------------------------------------------
Generates the figures for Chapter 5 in a single, consistent style:
English labels, no in-figure titles (the LaTeX caption is used),
vector PDF plus a PNG preview, sized for \\textwidth.

Figures:
  weller     Weller prediction vs observed duration, density by severity   -> 5.2
  residuals  residual distribution and residual vs prediction              -> 5.7.1
  buckets    MAE and bias by actual duration                               -> 5.7.2
  range      prediction vs outcome distribution, and tail coverage         -> 5.7.3
  modality   modality-ablation waterfall                                   -> 5.4 (optional)
  losses     MAE by duration bucket for each objective                     -> 5.6 (optional)
  mechanism  MAE by injury mechanism with confidence intervals             -> 5.5 (optional)
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.stats import gaussian_kde

DATA_LEAN = '../../data/df_lean_with_both_secondary.pkl'
DATA_BASE = '../../data/df_with_engineered_features_v2.pkl'
RESULTS = '../../results'
OUT = '../../figures/thesis'

# STYLE
MODEL_C, RULE_C, ALT_C = '#B03A3A', '#6E6E6E', '#4C78A8'
GREY = '#9A9A9A'
BUCKET_EDGES = [0, 2, 4, 6, 8, 12, 20, 100]
BUCKET_LABELS = ['0–2', '2–4', '4–6', '6–8', '8–12', '12–20', '20+']
FINGERPRINT = ['sickLeaveStartDate', 'sickLeaveWeeks', 'age', 'age_group', 'sex',
               'body_region', 'injury_mechanism', 'rupture_type', 'severity_num',
               'is_fracture', 'is_open_fracture', 'is_surgical', 'is_burn',
               'burn_thermal_num', 'burn_chemical_num', 'is_physical_worker',
               'is_mental_worker', 'fracture_complexity_num']


def style():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.size': 9,
        'axes.labelsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linewidth': 0.6,
        'lines.linewidth': 1.4,
        'figure.dpi': 150,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,
    })

def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    pdf = os.path.join(OUT, f'{name}.pdf')
    png = os.path.join(OUT, f'{name}.png')
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    plt.close(fig)
    print(f'  wrote {pdf}')

# DATA
def _fingerprint(df):
    parts = []
    for c in FINGERPRINT:
        s = df[c]
        if pd.api.types.is_datetime64_any_dtype(s):
            parts.append(s.astype('int64').astype('string'))
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            parts.append(s.round(6).astype('string'))
        else:
            parts.append(s.astype('string'))
    fp = parts[0].fillna('<NA>')
    for p in parts[1:]:
        fp = fp.str.cat(p.fillna('<NA>'), sep='|')
    fp = fp.fillna('<NA>')
    return fp, fp.groupby(fp).cumcount()

def load_core():
    lean = pd.read_pickle(DATA_LEAN).sort_values('sickLeaveStartDate').reset_index(drop=True)
    base = pd.read_pickle(DATA_BASE)
    y = np.load(f'{RESULTS}/moe_v5/y_true.npy').astype(float)
    p = np.load(f'{RESULTS}/moe_v5/y_pred.npy').astype(float)

    split = int(0.8 * len(lean))
    test = lean.iloc[split:].reset_index(drop=True)

    lfp, locc = _fingerprint(test)
    bfp, bocc = _fingerprint(base)
    look = base.assign(__fp=bfp, __occ=bocc)[
        ['__fp', '__occ', 'weller_predicted_weeks', 'weller_severity', 'sickLeaveWeeks']]
    m = (test.assign(__fp=lfp, __occ=locc)[['__fp', '__occ']].merge(look.drop_duplicates(['__fp', '__occ']), on=['__fp', '__occ'], how='left', validate='many_to_one'))
    assert not m['weller_predicted_weeks'].isna().any(), 'Weller join failed'
    assert np.allclose(m['sickLeaveWeeks'].values, y, atol=0.01), 'join misaligned'

    return dict(y=y, p=p, w=m['weller_predicted_weeks'].astype(float).values,
                severity=m['weller_severity'].astype('string').fillna('Unknown').values,
                mechanism=test['injury_mechanism'].astype('string').fillna('Unknown').values,
                region=test['body_region'].astype('string').fillna('Unknown').values)

# FIGURES
def fig_weller(d):
    """Density of observed duration against Weller prediction, by severity."""
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    order = [('Leicht', '#4C9F70'), ('Mittel', '#E0A33C'), ('Schwer', '#C0504D')]
    for sev, colour in order:
        k = d['severity'] == sev
        x, yv = d['w'][k], d['y'][k]
        sel = np.random.default_rng(0).choice(len(x), size=min(3000, len(x)), replace=False)
        xy = np.vstack([x[sel], yv[sel]])
        kde = gaussian_kde(xy)
        xi, yi = np.mgrid[0:22:120j, 0:30:150j]
        zi = kde(np.vstack([xi.ravel(), yi.ravel()])).reshape(xi.shape)
        levels = np.linspace(0.25 * zi.max(), zi.max(), 4)
        ax.contourf(xi, yi, zi, levels=levels, colors=[colour], alpha=0.30)
        ax.contour(xi, yi, zi, levels=levels, colors=[colour], linewidths=0.5, alpha=0.9)

    lim = 37
    ax.plot([0, lim], [0, lim], ls='--', color='0.25', lw=1, label='Perfect ($y=x$)')
    slope, intercept = np.polyfit(d['w'], d['y'], 1)
    xs = np.array([0, 36])
    ax.plot(xs, slope * xs + intercept, color='0.35', lw=1.2, label=f'Regression (slope {slope:.2f})')
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 30)
    ax.set_xlabel('Weller prediction (weeks)')
    ax.set_ylabel('Observed duration (weeks)')
    handles = [plt.Line2D([], [], color=c, lw=4, alpha=0.5, label=s) for s, c in order]
    handles += [plt.Line2D([], [], ls='--', color='0.25', label='Perfect ($y=x$)'),
                plt.Line2D([], [], color='0.35', label=f'Regression (slope {slope:.2f})')]
    ax.legend(handles=handles, loc='upper left', frameon=False)
    save(fig, 'fig_weller_density')


def fig_calibration(d):
    """
    Three-panel calibration figure: scatter, deciles, residuals
    """
    y, p = d['y'], d['p']
    r = p - y
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # (a) predicted vs observed
    ax = axes[0]
    hb = ax.hexbin(p, y, gridsize=55, bins='log', cmap='Blues', mincnt=1, linewidths=0)
    lim = 39
    ax.plot([0, lim], [0, lim], ls='--', color='0.25', lw=1)
    slope, intercept = np.polyfit(p, y, 1)
    xs = np.array([0, p.max()])
    ax.plot(xs, slope * xs + intercept, color=MODEL_C, lw=1.2)
    ax.set_xlim(0, 32)
    ax.set_ylim(0, lim)
    ax.set_xlabel('Predicted duration (weeks)')
    ax.set_ylabel('Observed duration (weeks)')
    ax.text(0.04, 0.96, f'slope {slope:.2f}\nintercept {intercept:+.2f}', transform=ax.transAxes, va='top', fontsize=7)

    # (b) decile means
    ax = axes[1]
    q = pd.qcut(p, 10, labels=False, duplicates='drop')
    dec = pd.DataFrame({'q': q, 'p': p, 'y': y}).groupby('q').agg(pred=('p', 'mean'), obs=('y', 'mean'))
    ax.plot([0, 25], [0, 25], ls='--', color='0.25', lw=1)
    ax.plot(dec['pred'], dec['obs'], 'o-', ms=3.5, color=ALT_C)
    ax.set_xlim(0, 25)
    ax.set_ylim(0, 25)
    ax.set_xlabel('Mean predicted (weeks)')
    ax.set_ylabel('Mean observed (weeks)')

    # (c) residuals
    ax = axes[2]
    ax.hist(r, bins=100, range=(-40, 25), color=ALT_C, edgecolor='none')
    ax.axvline(0, color='0.25', ls='--', lw=0.9)
    ax.set_xlabel('Residual (weeks)')
    ax.set_ylabel('Cases')

    fig.tight_layout()
    save(fig, 'fig_calibration')


def fig_residuals(d):
    # Histogram
    r = d['p'] - d['y']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    ax.hist(r, bins=120, range=(-40, 25), color=ALT_C, edgecolor='none')
    ax.axvline(0, color='0.25', ls='--', lw=0.9)
    ax.set_xlabel('Residual (predicted $-$ observed, weeks)')
    ax.set_ylabel('Cases')

    # Scatter Plot: Predicted vs Residuals
    ax = axes[1]
    ax.scatter(d['p'], r, s=1.5, alpha=0.12, color=ALT_C, edgecolors='none', rasterized=True)
    ax.axhline(0, color='0.25', ls='--', lw=0.9)
    ax.set_xlabel('Predicted duration (weeks)')
    ax.set_ylabel('Residual (weeks)')
    fig.tight_layout()
    save(fig, 'fig_residuals')

def fig_buckets(d):
    y, p = d['y'], d['p']
    r = p - y
    mae, bias, ns = [], [], []
    for a, b in zip(BUCKET_EDGES[:-1], BUCKET_EDGES[1:]):
        k = (y >= a) & (y < b)
        ns.append(k.sum())
        mae.append(np.abs(r[k]).mean())
        bias.append(r[k].mean())

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(BUCKET_LABELS))

    # Bar Plot: Actual vs MAE of predicted per duration bucket
    ax = axes[0]
    ax.bar(x, mae, color=ALT_C, width=0.65)
    ax.set_xticks(x, BUCKET_LABELS)
    ax.set_xlabel('Actual duration (weeks)')
    ax.set_ylabel('MAE (weeks)')
    for xi, v in zip(x, mae):
        ax.text(xi, v + 0.25, f'{v:.1f}', ha='center', fontsize=7)

    # Bar Plot: Actual vs Bias of predicted per duration bucket
    ax = axes[1]
    colours = [MODEL_C if v > 0 else ALT_C for v in bias]
    ax.bar(x, bias, color=colours, width=0.65)
    ax.axhline(0, color='0.25', lw=0.9)
    ax.set_xticks(x, BUCKET_LABELS)
    ax.set_xlabel('Actual duration (weeks)')
    ax.set_ylabel('Bias (weeks)')
    fig.tight_layout()
    save(fig, 'fig_buckets')


def fig_range(d):
    y, p = d['y'], d['p']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))

    ax = axes[0]
    for vals, colour, label in [(y, GREY, 'Observed'), (p, MODEL_C, 'Predicted')]:
        xs = np.sort(vals)
        ax.step(xs, np.arange(1, len(xs) + 1) / len(xs) * 100, color=colour, label=label)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 102)
    ax.set_xlabel('Duration (weeks)')
    ax.set_ylabel('Cumulative share of cases (%)')
    ax.axvline(y.max(), color=GREY, lw=0.7, ls=':')
    ax.axvline(p.max(), color=MODEL_C, lw=0.7, ls=':')
    ax.legend(frameon=False, loc='lower right')

    ax = axes[1]
    thresholds = np.arange(3, 26)
    recall = [(p[y >= 12] >= t).mean() * 100 for t in thresholds]
    far = [(p[y < 12] >= t).mean() * 100 for t in thresholds]
    
    ax.plot(thresholds, recall, color=MODEL_C, label='Recall of $y \\geq 12$ weeks')
    ax.plot(thresholds, far, color=GREY, ls='--', label='False alarms on $y < 12$')
    ax.axvline(12, color='0.6', lw=0.8, ls=':')
    
    ax.set_xlabel('Prediction threshold (weeks)')
    ax.set_ylabel('Cases (%)')
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    save(fig, 'fig_range_coverage')


def fig_modality():
    """
    Cumulative waterfall of MAE across the five variants
    """
    d = pd.read_csv(f'{RESULTS}/modality_ablation/summary.csv')
    labels = ['V1', '+ text', '+ VAE', '+ sec.\ntext', '+ sec.\nVAE']
    mae = d['MAE'].values
    deltas = np.diff(mae)

    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    for i, delta in enumerate(deltas):
        bottom = mae[i]
        colour = ALT_C if delta < 0 else MODEL_C
        ax.bar(i + 1, delta, bottom=bottom, color=colour, width=0.6)
        ax.text(i + 1, bottom + delta + 0.004 * (1 if delta > 0 else -1),
                f'{delta:+.3f}', ha='center', va='bottom' if delta > 0 else 'top', fontsize=7)
    
    ax.bar(0, mae[0], color=GREY, width=0.6)
    ax.text(0, mae[0] + 0.004, f'{mae[0]:.3f}', ha='center', fontsize=7)
    ax.plot([0, 5], [mae[-1], mae[-1]], color='0.4', lw=0.8, ls=':')
    ax.set_xticks(range(5), labels)
    ax.set_ylim(3.05, 3.23)
    
    ax.set_xlabel('Variant (one feature block added per step)')
    ax.set_ylabel('MAE (weeks)')
    fig.tight_layout()
    save(fig, 'fig_modality_waterfall')


def fig_losses():
    path = f'{RESULTS}/loss_comparison'
    y = np.load(f'{path}/mse_true.npy').astype(float)
    losses = ['mse', 'l1', 'huber', 'log_mse', 'gamma']
    labels = {'mse': 'MSE', 'l1': 'L1', 'huber': 'Huber', 'log_mse': 'Log-MSE', 'gamma': 'Gamma'}
    colours = {'mse': '#222222', 'l1': ALT_C, 'huber': '#7FA65A', 'log_mse': '#8E6BB5', 'gamma': MODEL_C}
    mids, curves = [], {}
    for a, b in zip(BUCKET_EDGES[:-1], BUCKET_EDGES[1:]):
        mids.append(np.median(y[(y >= a) & (y < b)]))
    
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    
    for loss in losses:
        p = np.load(f'{path}/{loss}_pred.npy').astype(float)
        c = [np.abs(p[(y >= a) & (y < b)] - y[(y >= a) & (y < b)]).mean()
             for a, b in zip(BUCKET_EDGES[:-1], BUCKET_EDGES[1:])]
        ax.plot(mids, c, marker='o', ms=3, color=colours[loss], label=labels[loss])
    
    ax.set_xscale('log')
    ax.set_xlabel('Actual duration (weeks, log scale)')
    ax.set_ylabel('MAE (weeks)')
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, 'fig_loss_buckets')


def fig_mechanism(d):
    y, p, mech = d['y'], d['p'], d['mechanism']
    order = ['Thermal/Chemical', 'Other', 'Soft Tissue/Contusion', 'Amputation',
             'Luxation', 'Fracture/Tear']
    rng = np.random.default_rng(0)
    mae, lo, hi = [], [], []
    
    for m in order:
        k = mech == m
        ae = np.abs(p[k] - y[k])
        bs = ae[rng.integers(0, len(ae), size=(1000, len(ae)))].mean(1)
        mae.append(ae.mean())
        lo.append(mae[-1] - np.quantile(bs, 0.025))
        hi.append(np.quantile(bs, 0.975) - mae[-1])
    
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ypos = np.arange(len(order))
    
    ax.barh(ypos, mae, color=ALT_C, height=0.6, xerr=[lo, hi], capsize=3, error_kw=dict(lw=0.8, color='0.3'))
    ax.set_yticks(ypos, order)
    ax.set_xlabel('MAE (weeks)')
    fig.tight_layout()
    save(fig, 'fig_mechanism')


def main():
    style()
    d = load_core()

    for name, fn in [
        ('weller',      fig_weller),
        ('calibration', fig_calibration),
        ('residuals',   fig_residuals),
        ('buckets',     fig_buckets),
        ('range',       fig_range),
        ('mechanism',   fig_mechanism),
    ]:
        print(f'[{name}]')
        fn(d)

    for name, fn in [('modality', fig_modality), ('losses',   fig_losses)]:
        print(f'[{name}]')
        fn()


if __name__ == '__main__':
    main()

