# -*- coding: utf-8 -*-
"""The velocity term (r of the landing with the XCoM minus r with sacral position, at toe-off) per group under every
processing variant and block, tested with the Wilcoxon signed-rank test across the walkers of a group (the test the
manuscript states; analyses.py used the paired t-test for these rows).
Reads   results/steps.csv, steps_cut4.csv, steps_cut10.csv, steps_causal.csv
Writes  results/robust.json, robust.txt
"""
import numpy as np, pandas as pd
from scipy import stats
from common import utf8_stdout, res, save_json, Report, CELL, CONDS, cond_of

utf8_stdout()
w = Report()
J = {}


def dr_table(S):
    rows = []
    for (sub, blk, foot), g in S.groupby(CELL):
        for ax in ('ML', 'AP'):
            p = g[ax + '_p'].values
            rows.append(dict(sub=sub, ax=ax, dr=np.corrcoef(g[ax + '_xiTO'].values, p)[0, 1]
                             - np.corrcoef(g[ax + '_pos'].values, p)[0, 1]))
    T = pd.DataFrame(rows).groupby(['sub', 'ax']).dr.mean().reset_index()
    T['cond'] = T['sub'].map(cond_of)
    return T


VARIANTS = [('main', 'steps.csv', None), ('cut4', 'steps_cut4.csv', None), ('cut10', 'steps_cut10.csv', None),
            ('causal', 'steps_causal.csv', None), ('V1', 'steps.csv', 'V1'), ('V2', 'steps.csv', 'V2'),
            ('V3', 'steps.csv', 'V3')]
for name, fn, blk in VARIANTS:
    S = pd.read_csv(res(fn))
    if blk:
        S = S[S.blk == blk]
    T = dr_table(S.sort_values(CELL + ['t_hs']))
    for c in CONDS:
        for ax in ('ML', 'AP'):
            x = T[(T.cond == c) & (T.ax == ax)].dr.values
            p = stats.wilcoxon(x).pvalue
            J[f'{name}_{c}_{ax}'] = dict(dr=float(x.mean()), p=float(p), up=int((x > 0).sum()), n=len(x))
    w(f"{name:7s} " + ' | '.join(f"{c} " + ' '.join(f"{ax} {J[f'{name}_{c}_{ax}']['dr']:+.3f} (p {J[f'{name}_{c}_{ax}']['p']:.3f}, "
                                                   f"{J[f'{name}_{c}_{ax}']['up']}/{J[f'{name}_{c}_{ax}']['n']})"
                                                   for ax in ('ML', 'AP')) for c in CONDS))
rob = [J[f'{v}_{c}_{ax}']['p'] < 0.05 for v in ('cut4', 'cut10', 'causal') for c in CONDS for ax in ('ML', 'AP')]
J['robust_n'], J['robust_of'] = int(sum(rob)), len(rob)
w(f"significant in {sum(rob)} of {len(rob)} group x axis x processing combinations (4 Hz, 10 Hz, causal)")
w.save('robust.txt')
save_json(J, 'robust.json')
