# -*- coding: utf-8 -*-
"""Figures 2 and 3 of the paper (7.0 x 5.6 in, 300 dpi).

Figure 2  weights of each walker-session from the mixed model of v8.py (fixed + participant + session effects), in
          units of the pendulum's: (a, b) velocity, (c, d) position; dashed line, the pendulum; grey band, 95% CI of
          the shared weight; bars, group medians; grey lines join each PD participant's two sessions.
Figure 3  (a, b) held-out error of the SFP and the Wang & Srinivasan regression, both updated from a cell's first step,
          by the number of earlier steps of the same foot (mean and SE of 30 participants); (c, d) SFP minus W&S error
          when both are calibrated once on a cell's first 10-100 steps (scored after step 100) or refitted after every
          step (scored after step 50); stars, Wilcoxon p < 0.05.
Reads   results/lmm_blups.csv, fig3_data.csv, v8.json     Writes  results/fig2.png, fig3.png
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import res, load_json

J = load_json('v8.json')
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
                     'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5})
CONDS = ['YA', 'OA', 'PD1', 'PD2']
COL = {'YA': '#4C72B0', 'OA': '#55A868', 'PD1': '#C44E52', 'PD2': '#8172B2'}
LAB = {'YA': 'young', 'OA': 'older', 'PD1': 'PD first', 'PD2': 'PD last'}
X = {c: i for i, c in enumerate(CONDS)}
rng = np.random.default_rng(1)
JIT = {c: rng.uniform(-0.12, 0.12, 10) for c in CONDS}

# ------------------------------------------------------------------ Figure 2
B = pd.read_csv(res('lmm_blups.csv'))
B['pair'] = B['sub'].str[1:3].astype(int)
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
for a, ax, col, tag, name in ((axs[0, 0], 'ML', 'b2', '(a)', 'velocity'), (axs[0, 1], 'AP', 'b2', '(b)', 'velocity'),
                              (axs[1, 0], 'ML', 'b1', '(c)', 'position'), (axs[1, 1], 'AP', 'b1', '(d)', 'position')):
    L = J[f'lmm_all|{ax}']
    lo, hi = (L['b2_lo'], L['b2_hi']) if col == 'b2' else (L['b1_lo'], L['b1_hi'])
    a.axhspan(lo, hi, color='0.88', zorder=0)
    a.axhline(1.0, color='0.35', ls='--', lw=0.9, zorder=1)
    xy = {}
    for c in CONDS:
        d = B[(B.cond == c) & (B.ax == ax)].set_index('pair')[col]
        x = X[c] + JIT[c][d.index.values - 1]
        xy[c] = dict(zip(d.index, zip(x, d.values)))
        a.scatter(x, d.values, s=14, color=COL[c], alpha=0.85, lw=0, zorder=3)
        med = float(np.median(d.values))
        a.plot([X[c] - 0.28, X[c] + 0.28], [med, med], color='k', lw=1.6, zorder=4)
    for k in set(xy['PD1']) & set(xy['PD2']):
        (x1, y1), (x2, y2) = xy['PD1'][k], xy['PD2'][k]
        a.plot([x1, x2], [y1, y2], color='0.75', lw=0.6, zorder=2)
    a.set_xticks(range(4)); a.set_xticklabels([LAB[c] for c in CONDS]); a.set_xlim(-0.6, 3.6)
    unit = r'$\times\,1/\omega_0$' if col == 'b2' else r'$\times\,1$'
    a.set_ylabel(f'{name} weight, {ax} ({unit})')
    a.set_title(f'{tag} {name}, {ax}', loc='left')
    a.set_ylim(0.0, 1.9)
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(res('fig2.png'), dpi=300)
plt.close(fig)

# ------------------------------------------------------------------ Figure 3
F = pd.read_csv(res('fig3_data.csv'))
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
for a, ax, tag in ((axs[0, 0], 'ML', '(a)'), (axs[0, 1], 'AP', '(b)')):
    d = F[(F.kind == 'learn') & (F.ax == ax)].sort_values('lo')
    hi = d.hi.where(d.hi < 10 ** 5, 200)
    xm = np.sqrt(d.lo * (hi - 1).clip(lower=d.lo)).values   # geometric bin centre
    labels = [f"{int(l)}–{int(h) - 1}" if h < 10 ** 5 else f"{int(l)}+" for l, h in zip(d.lo, d.hi)]
    top = 45 if ax == 'ML' else 50
    for nm, c, mk, ls in (('SFP', '#2b6cb0', 'o', '-'), ('WS', '#dd6b20', 's', '--')):
        yv = d[nm].values; se = d[nm + '_se'].values
        shown = yv <= top
        a.errorbar(xm[shown], yv[shown], yerr=se[shown], color=c, marker=mk, ms=4, lw=1.4, ls=ls, capsize=2,
                    label='SFP' if nm == 'SFP' else 'W&S regression')
        for x_, y_ in zip(xm[~shown], yv[~shown]):
            a.annotate(f'{y_:.0f} mm', xy=(x_, top), xytext=(x_ * 1.25, top - 4), color=c, fontsize=7.5,
                       arrowprops=dict(arrowstyle='->', color=c, lw=0.8))
            a.plot([x_], [top], marker='^', color=c, ms=5, clip_on=False)
        if (~shown).any():
            first = np.where(shown)[0][0]
            a.plot([xm[~shown][-1], xm[first]], [top, yv[first]], color=c, ls=ls, lw=1.0, alpha=0.6)
    for k, (lo, ok) in enumerate(zip(d.lo, d.hi)):
        r = J[f'learn{int(lo)}|{ax}']
        if r['p'] < 0.05:
            a.text(xm[k], 14.5 if ax == 'ML' else 15.5, '*', ha='center', fontsize=10)
    a.set_xscale('log'); a.set_xticks(xm); a.set_xticklabels(labels, rotation=35, ha='right'); a.minorticks_off()
    a.set_xlabel('earlier steps of the same foot'); a.set_ylabel(f'held-out error, {ax} (mm)')
    a.set_ylim(13, top); a.set_title(f'{tag} updated from the first step, {ax}', loc='left')
    a.legend(frameon=False, loc='upper right')
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
for a, ax, tag in ((axs[1, 0], 'ML', '(c)'), (axs[1, 1], 'AP', '(d)')):
    d = F[(F.kind == 'cal') & (F.ax == ax)].sort_values('lo')
    r = F[(F.kind == 'refit') & (F.ax == ax)]
    xs = list(range(len(d))) + [len(d) + 0.6]
    ys = list(d['diff']) + list(r['diff']); es = list(d.se) + list(r.se)
    keys = [f'cal{int(n)}|{ax}' for n in d.lo] + [f'refit|{ax}']
    a.axhline(0, color='0.35', lw=0.9)
    a.errorbar(xs, ys, yerr=es, fmt='o', color='k', ms=4, capsize=2)
    for x_, y_, e_, k in zip(xs, ys, es, keys):
        if J[k]['p'] < 0.05:
            a.text(x_, (y_ - e_ - 0.55) if y_ < 0 else (y_ + e_ + 0.15), '*', ha='center', fontsize=10)
    a.set_xticks(xs); a.set_xticklabels([str(int(n)) for n in d.lo] + ['every\nstep'])
    a.set_xlabel('calibrated on the first n steps'); a.set_ylabel(f'SFP − W&S error, {ax} (mm)')
    a.set_ylim(-4.6, 1.8); a.set_title(f'{tag} calibrated once or refitted, {ax}', loc='left')
    for s in ('top', 'right'):
        a.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(res('fig3.png'), dpi=300)
plt.close(fig)
print('written fig2.png, fig3.png')
