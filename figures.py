# -*- coding: utf-8 -*-
"""Figures 2 and 3 of the paper (four conditions: young adults, older adults, PD first and last session).

Figure 2  (a, b) fitted velocity weight x w0 per walker (median over cells), ML and AP; the pendulum's weight is 1.
          (c, d) gain in correlation with the landing from the velocity term at toe-off (XCoM minus position only).
Figure 3  (a, b) SFP minus Wang & Srinivasan held-out error by calibration length (calibrated once on the first n steps,
          scored from step 100) and refitted on all steps; mean and SE over walkers; + = fitted weights better.
          (c, d) SD of the SPE per walker over steady steps (steady_spe_walkers.csv of crossings.py).
Reads   results/walkers.csv, groups.json, steady_spe_walkers.csv     Writes  results/fig2.png, fig3.png, figures.json
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import utf8_stdout, res, save_json, load_json, CONDS, cond_of, pair_of

utf8_stdout()
A = pd.read_csv(res('walkers.csv'))
G = load_json('groups.json')
SP = pd.read_csv(res('steady_spe_walkers.csv'))
SP = pd.concat([SP[['cond', 'pair']].assign(ax=a, sd_reg=SP[f'steady_{a}']) for a in ('ML', 'AP')])
A = A.merge(SP.dropna(subset=['sd_reg']).groupby(['cond', 'pair', 'ax'])['sd_reg'].mean().rename('spe_reg').reset_index(),
            on=['cond', 'pair', 'ax'], how='left')
FJ = {}
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5})
COL = {'YA': '#4C72B0', 'OA': '#55A868', 'PD1': '#C44E52', 'PD2': '#8172B2'}
LAB = {'YA': 'young', 'OA': 'older', 'PD1': 'PD first', 'PD2': 'PD last'}
X = {c: i for i, c in enumerate(CONDS)}
rng = np.random.default_rng(1)
JIT = {c: rng.uniform(-0.12, 0.12, 10) for c in CONDS}   # one horizontal offset per pair, the same in every panel


def strip(a, col, ylab, ref=None, title='', star=None):
    out, xy = {}, {}
    for c in CONDS:
        d = A[(A.cond == c) & (A.ax == col[1])].set_index('pair')[col[0]]
        x = X[c] + JIT[c][d.index.values - 1]
        xy[c] = dict(zip(d.index, zip(x, d.values)))
        a.scatter(x, d.values, s=14, color=COL[c], alpha=0.85, lw=0, zorder=3)
        med = float(np.nanmedian(d.values))
        a.plot([X[c] - 0.28, X[c] + 0.28], [med, med], color='k', lw=1.6, zorder=4)
        out[c] = dict(median=med, n=int(d.notna().sum()))
    # PD first -> last, same participant
    for k in set(xy['PD1']) & set(xy['PD2']):
        (x1, y1), (x2, y2) = xy['PD1'][k], xy['PD2'][k]
        a.plot([x1, x2], [y1, y2], color='0.8', lw=0.6, zorder=1)
    if ref is not None:
        a.axhline(ref, color='0.35', ls='--', lw=0.9, zorder=0)
    a.set_xticks(range(len(CONDS))); a.set_xticklabels([LAB[c] for c in CONDS])
    a.set_xlim(-0.6, len(CONDS) - 0.4)
    a.set_ylabel(ylab)
    a.set_title(title, loc='left')
    return out


# ------------------------------------------------------------------ Figure 2
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
FJ['fig2'] = {}
for a, ax, tag in ((axs[0, 0], 'ML', '(a)'), (axs[0, 1], 'AP', '(b)')):
    FJ['fig2'][f'b2w0_{ax}'] = strip(a, ('b2w0', ax), f'fitted velocity weight × $\\omega_0$, {ax}', ref=1.0,
                                     title=f'{tag} velocity weight, {ax}')
for a, ax, tag in ((axs[1, 0], 'ML', '(c)'), (axs[1, 1], 'AP', '(d)')):
    FJ['fig2'][f'dr_{ax}'] = strip(a, ('dr', ax), f'correlation gain, {ax}', ref=0.0,
                                   title=f'{tag} velocity term at toe-off, {ax}')
fig.tight_layout(h_pad=1.2, w_pad=1.2)
fig.savefig(res('fig2.png'), dpi=300); plt.close(fig)

# ------------------------------------------------------------------ Figure 3
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
CAL = [10, 20, 30, 50, 100]
FJ['fig3'] = {}
for a, ax, tag in ((axs[0, 0], 'ML', '(a)'), (axs[0, 1], 'AP', '(b)')):
    xs = np.arange(len(CAL) + 1)
    FJ['fig3'][ax] = {}
    for k, c in enumerate(CONDS):
        d = A[(A.cond == c) & (A.ax == ax)]
        cols = [f'gap_cal{n}' for n in CAL] + ['gap_all']
        m = [d[cc].mean() for cc in cols]
        se = [d[cc].std(ddof=1) / np.sqrt(d[cc].notna().sum()) for cc in cols]
        off = (k - 1.5) * 0.09
        a.errorbar(xs + off, m, yerr=se, color=COL[c], marker='o', ms=3.5, lw=1.3, capsize=2, label=LAB[c])
        ps = [G[f'gap_cal{n}_{c}_{ax}']['p'] for n in CAL] + [G[f'gap_all_{c}_{ax}']['p']]
        for x_, m_, s_, p_ in zip(xs + off, m, se, ps):
            if p_ < 0.05:
                a.annotate('*', xy=(x_, m_ + s_ if m_ > 0 else m_ - s_), xytext=(0, 0 if m_ > 0 else -8),
                           textcoords='offset points', ha='center', fontsize=10, color=COL[c])
        FJ['fig3'][ax][c] = dict(mean=m, se=se, p=ps)
    a.axhline(0, color='0.35', lw=0.9)
    a.set_xticks(xs); a.set_xticklabels([str(n) for n in CAL] + ['all,\nrefitted'])
    a.set_xlabel('steps in the calibration')
    a.set_ylabel(f'SFP − fitted error, {ax} (mm)')
    a.set_title(f'{tag} fixed against fitted weights, {ax}', loc='left')
axs[0, 0].legend(frameon=False, loc='lower right', ncol=2)
for a, ax, tag in ((axs[1, 0], 'ML', '(c)'), (axs[1, 1], 'AP', '(d)')):
    FJ['fig3'][f'spe_{ax}'] = strip(a, ('spe_reg', ax), f'SD of the SPE, {ax} (mm)', title=f'{tag} stable placement error, {ax}')
    lo, hi = a.get_ylim(); a.set_ylim(0, hi)
fig.tight_layout(h_pad=1.2, w_pad=1.2)
fig.savefig(res('fig3.png'), dpi=300); plt.close(fig)
save_json(FJ, 'figures.json')
print('saved fig2.png, fig3.png')
