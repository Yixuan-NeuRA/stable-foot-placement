# -*- coding: utf-8 -*-
"""Per-walker metrics and the comparisons within and between conditions (YA, OA, PD1, PD2).

Within a condition: Wilcoxon signed-rank tests across its 10 walkers (as compare.py does across all).
Between conditions:
  PD1 vs OA    matched pairs (age and sex): Wilcoxon signed-rank on the pair differences
  PD1 vs PD2   the same people, first and last training session: Wilcoxon signed-rank
  OA vs YA     independent groups (sex-matched): Mann-Whitney U
Every metric is a per-walker mean (or median, for the fitted weights) over that walker's cells.

Reads   results/steps.csv, compare_all.csv, calib_all.csv, learning_all.csv, weights_all.csv, velocity_all.csv,
        spe_all.csv, transfer_all.csv, step_blocks.csv
Writes  results/walkers.csv, groups.txt, groups.json
"""
import numpy as np, pandas as pd
from scipy import stats
from common import (utf8_stdout, res, save_json, Report, CELL, WARM as W, CONDS, CNAME, cond_of, pair_of,
                    is_obstacle_block, arg)

utf8_stdout()
w = Report()
J = {}
TAG = arg('--tag', '_all')          # which compare.py run to read
OUT = '' if TAG == '_all' else TAG
PSUF = arg('--steps')  # steps file of the same processing as the compare run
S = pd.read_csv(res(f'steps{PSUF}.csv')).sort_values(CELL + ['t_hs']).reset_index(drop=True)
R = pd.read_csv(res(f'compare{TAG}.csv'))
S = S[S.set_index(['sub', 'blk']).index.isin(R.set_index(['sub', 'blk']).index)]
CAL = pd.read_csv(res(f'calib{TAG}.csv'))
LC = pd.read_csv(res(f'learning{TAG}.csv'))
CO = pd.read_csv(res(f'weights{TAG}.csv'))
VEL = pd.read_csv(res(f'velocity{TAG}.csv'))
SP = pd.read_csv(res(f'spe{TAG}.csv'))
TR = pd.read_csv(res(f'transfer{TAG}.csv'))
BL = pd.read_csv(res(f'step_blocks{PSUF}.csv'))

# ------------------------------------------------------------------ one row per walker and axis
A = R.groupby(['sub', 'ax'])[['A_MA_expand', 'B_MA_expand', 'B_MA_frozen', 'A_MA_frozen', 'A_MA_window10',
                               'B_MA_window10', 'A_MA_window50', 'B_MA_window50', 'B_LS_expand',
                               'A_best_constant', 'B_best_constant']].mean()
A = A.rename(columns={'A_MA_expand': 'WS', 'B_MA_expand': 'SFP'})
A = A.join(CAL.set_index(['sub', 'ax']))
for (lo, hi), g in LC.groupby(['lo', 'hi']):
    tag = f'{lo}-{hi - 1}' if hi < 10 ** 6 else f'{lo}+'
    A = A.join(g.set_index(['sub', 'ax'])[['SFP', 'WS']].rename(columns={'SFP': f'LC_SFP_{tag}', 'WS': f'LC_WS_{tag}'}))
wt = CO.groupby(['sub', 'ax'])[['b1', 'b2w0']].median()
A = A.join(wt)
A = A.join(VEL.set_index(['sub', 'ax'])[['pos', 'xcom']].rename(columns={'pos': 'pos_rmse', 'xcom': 'xcom_rmse'}))
A = A.join(SP.groupby(['sub', 'ax'])[['sd', 'bias']].mean().rename(columns={'sd': 'spe_sd', 'bias': 'spe_bias'}))
A = A.join(TR.set_index(['sub', 'ax'])[['SFP', 'WS']].rename(columns={'SFP': 'TR_SFP', 'WS': 'TR_WS'}))

# correlation of the landing with sacrum position and with the XCoM at toe-off
rows = []
for (sub, blk, foot), g in S.groupby(CELL):
    for ax in ('ML', 'AP'):
        p = g[ax + '_p'].values
        rows.append(dict(sub=sub, ax=ax, r_pos=np.corrcoef(g[ax + '_pos'].values, p)[0, 1],
                         r_xcom=np.corrcoef(g[ax + '_xiTO'].values, p)[0, 1]))
A = A.join(pd.DataFrame(rows).groupby(['sub', 'ax']).mean())
A['dr'] = A.r_xcom - A.r_pos
A['gap_all'] = A.SFP - A.WS                       # + : fitted weights better (refitted on all steps)
for n in (10, 20, 30, 50, 100):
    A[f'gap_cal{n}'] = A[f'SFP_{n}'] - A[f'WS_{n}']
A = A.reset_index()
A['cond'] = A['sub'].map(cond_of)
A['pair'] = A['sub'].map(pair_of)

# descriptives per walker (Table 1)
d = S.copy()
d['step_len'] = 1000 * (d.AP_p - d.AP_other)
d['step_wid'] = 1000 * (d.ML_p - d.ML_other).abs()
st = []
for (sub, blk), g in d.groupby(['sub', 'blk']):
    st.append(dict(sub=sub, st=float(np.median(np.diff(np.sort(g.t_hs.values))))))
D1 = d.groupby('sub').agg(speed=('speed', 'mean'), swing=('Tc', 'mean'), leg=('h', 'mean'), w0=('w0', 'mean'),
                          step_len=('step_len', 'mean'), step_wid=('step_wid', 'mean'), n_steps=('t_hs', 'size'),
                          n_blocks=('blk', 'nunique'))
D1['step_time'] = pd.DataFrame(st).groupby('sub').st.mean()
D1['cadence'] = 60.0 / D1.step_time
for sub, g in d.groupby('sub'):
    for k, (ax, end) in {'mHS_ML': ('ML', 'xiHS'), 'mHS_AP': ('AP', 'xiHS'), 'mTO_ML': ('ML', 'xiTO'),
                         'mTO_AP': ('AP', 'xiTO')}.items():
        v = g.groupby('foot').apply(lambda x: 1000 * (x[ax + '_p'] - x[f'{ax}_{end}']).mean(), include_groups=False)
        D1.loc[sub, k] = float(np.mean(np.abs(v))) if ax == 'ML' else float(v.mean())
D1['belt'] = BL.groupby('sub').belt.mean()
D1['scored'] = S.groupby(CELL).size().clip(lower=W).sub(W).groupby('sub').sum()
D1 = D1.reset_index()
D1['cond'] = D1['sub'].map(cond_of)
D1['pair'] = D1['sub'].map(pair_of)
A.to_csv(res(f'walkers{OUT}.csv'), index=False)
D1.to_csv(res(f'walkers_descriptives{OUT}.csv'), index=False)


# ------------------------------------------------------------------ tests
def wil(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    try:
        return stats.wilcoxon(x).pvalue
    except ValueError:
        return np.nan


def within(cond, ax, col, ref=0.0):
    x = A[(A.cond == cond) & (A.ax == ax)][col].values - ref
    return dict(mean=np.nanmean(x) + ref, sd=np.nanstd(x, ddof=1), median=np.nanmedian(x) + ref,
                q1=np.nanpercentile(x, 25) + ref, q3=np.nanpercentile(x, 75) + ref,
                p=wil(x), pos=int((x > 0).sum()), n=int(np.isfinite(x).sum()))


def between(c1, c2, ax, col, frame=None):
    F = A if frame is None else frame
    a = F[(F.cond == c1) & (F.ax == ax)].set_index('pair')[col] if 'ax' in F else F[F.cond == c1].set_index('pair')[col]
    b = F[(F.cond == c2) & (F.ax == ax)].set_index('pair')[col] if 'ax' in F else F[F.cond == c2].set_index('pair')[col]
    if {c1, c2} == {'OA', 'YA'}:
        p = stats.mannwhitneyu(a.dropna(), b.dropna(), method='exact').pvalue
        return dict(m1=a.mean(), m2=b.mean(), diff=a.mean() - b.mean(), p=p, test='Mann-Whitney', n=(len(a), len(b)))
    k = a.index.intersection(b.index)
    dd = (a.loc[k] - b.loc[k]).dropna()
    return dict(m1=a.loc[k].mean(), m2=b.loc[k].mean(), diff=dd.mean(), p=wil(dd), test='Wilcoxon (paired)',
                n=len(dd), higher=int((dd > 0).sum()))


PAIRS = [('PD1', 'OA'), ('PD1', 'PD2'), ('OA', 'YA')]


def report(title, col, ref=0.0, nd=1, key=None):
    w(f"{title}")
    for ax in ('ML', 'AP'):
        parts = []
        for c in CONDS:
            r = within(c, ax, col, ref)
            J[f'{key or col}_{c}_{ax}'] = r
            parts.append(f"{c} {r['mean']:.{nd}f}±{r['sd']:.{nd}f} (p {r['p']:.3f}, {r['pos']}/{r['n']})")
        w(f"  {ax}  " + " | ".join(parts))
        bp = []
        for c1, c2 in PAIRS:
            r = between(c1, c2, ax, col)
            J[f'{key or col}_{c1}v{c2}_{ax}'] = r
            bp.append(f"{c1}-{c2} {r['diff']:+.{nd}f} p {r['p']:.3f}")
        w(f"      between: " + " | ".join(bp))


w("Walkers: " + ", ".join(f"{c} {A[A.cond == c]['sub'].nunique()}" for c in CONDS))
w(f"steps {len(S)}, cells {S.groupby(CELL).ngroups}, blocks {S.groupby(['sub', 'blk']).ngroups}")
w("")
w("Table 1 rows, per condition: mean ± SD (range)")
J['table1'] = {}
for col, lab, nd in (('belt', 'belt speed (m/s)', 2), ('speed', 'gait speed (m/s)', 2), ('cadence', 'cadence', 0),
                     ('step_time', 'step time (s)', 3), ('swing', 'swing time (s)', 3), ('step_len', 'step length', 0),
                     ('step_wid', 'step width', 0), ('leg', 'leg length (m)', 2), ('w0', 'w0', 2),
                     ('mHS_ML', 'margin HS ML', 0), ('mHS_AP', 'margin HS AP', 0), ('mTO_ML', 'margin TO ML', 0),
                     ('mTO_AP', 'margin TO AP', 0), ('n_steps', 'steps', 0), ('scored', 'scored steps', 0),
                     ('n_blocks', 'blocks', 0)):
    parts = []
    J['table1'][col] = {}
    for c in CONDS:
        v = D1[D1.cond == c][col]
        J['table1'][col][c] = dict(mean=v.mean(), sd=v.std(ddof=1), lo=v.min(), hi=v.max(), sum=v.sum())
        parts.append(f"{c} {v.mean():.{nd}f}±{v.std(ddof=1):.{nd}f} ({v.min():.{nd}f}-{v.max():.{nd}f})")
    bp = []
    for c1, c2 in PAIRS:
        r = between(c1, c2, None, col, frame=D1)
        J['table1'][col][f'{c1}v{c2}'] = r
        bp.append(f"{c1}-{c2} p {r['p']:.3f}")
    w(f"  {lab:18s} " + " | ".join(parts) + "   [" + ", ".join(bp) + "]")
for ax in ('ML', 'AP'):
    parts = []
    for c in CONDS:
        v = A[(A.cond == c) & (A.ax == ax)].spe_sd
        J['table1'][f'spe_{ax}'] = J['table1'].get(f'spe_{ax}', {})
        J['table1'][f'spe_{ax}'][c] = dict(mean=v.mean(), sd=v.std(ddof=1), lo=v.min(), hi=v.max())
        parts.append(f"{c} {v.mean():.1f}±{v.std(ddof=1):.1f} ({v.min():.1f}-{v.max():.1f})")
    w(f"  SPE SD {ax:11s} " + " | ".join(parts))

w("")
report("Fitted velocity weight x w0 (median per walker; tested against 1)", 'b2w0', ref=1.0, nd=2)
report("Fitted position weight (median per walker; tested against 1)", 'b1', ref=1.0, nd=2)
report("Velocity term: r(XCoM) - r(position) at toe-off", 'dr', nd=3)
report("Correlation of the landing with the XCoM at toe-off", 'r_xcom', nd=3)
report("SFP error, refitted running mean (mm)", 'SFP')
report("Wang & Srinivasan error, refitted on all steps (mm)", 'WS')
report("SFP minus W&S, refitted on all steps (mm; + = fitted better)", 'gap_all', nd=2)
for n in (10, 20, 30, 50, 100):
    report(f"SFP minus W&S, calibrated once on {n} steps (+ = fitted better)", f'gap_cal{n}', nd=2)
report("SFP minus W&S, transferred to another block (+ = fitted better)", 'TR_SFP', nd=2, key='TR_SFP')
A['gap_tr'] = A.TR_SFP - A.TR_WS
report("Transfer gap (SFP - W&S)", 'gap_tr', nd=2)
for tag in ('10-19', '20-29', '50-99', '100+'):
    A[f'gap_lc_{tag}'] = A[f'LC_SFP_{tag}'] - A[f'LC_WS_{tag}']
    report(f"From the first step, {tag} steps before: SFP - W&S", f'gap_lc_{tag}', nd=2)
A['gap_vel'] = A.pos_rmse - A.xcom_rmse
report("Velocity term in the target: position-only minus XCoM error (mm)", 'gap_vel', nd=2)
A['gap_unfreeze'] = A.B_MA_frozen - A.SFP
report("Frozen minus refitted running mean (mm)", 'gap_unfreeze', nd=2)
report("SPE SD (mm)", 'spe_sd')
A['spe_rel'] = np.nan
lg = D1.set_index('sub').leg
for ax in ('ML', 'AP'):
    m = A.ax == ax
    A.loc[m, 'spe_rel'] = A.loc[m, 'spe_sd'] / (1000 * A.loc[m, 'sub'].map(lg))
report("SPE SD relative to leg length (x 1000)", 'spe_rel', nd=4)

w("")
w("Per walker (ML/AP): b2w0, SFP, W&S, SPE SD")
for c in CONDS:
    d_ = A[A.cond == c].pivot(index='sub', columns='ax', values=['b2w0', 'SFP', 'WS', 'spe_sd'])
    w(f"  {c}: " + "  ".join(f"{s} {d_.loc[s, ('b2w0', 'ML')]:.2f}/{d_.loc[s, ('b2w0', 'AP')]:.2f} "
                              f"{d_.loc[s, ('SFP', 'ML')]:.0f}/{d_.loc[s, ('SFP', 'AP')]:.0f} "
                              f"{d_.loc[s, ('WS', 'ML')]:.0f}/{d_.loc[s, ('WS', 'AP')]:.0f}" for s in d_.index))
A.to_csv(res(f'walkers{OUT}.csv'), index=False)
w.save(f'groups{OUT}.txt')
save_json(J, f'groups{OUT}.json')
