# -*- coding: utf-8 -*-
"""The SPE spread against plain step-to-step variability.

Per cell, over the scored steps (from step 50): SD of the SPE (spe_all.csv) and SD of step width (ML landing minus
stance foot at heel strike) and step length (AP); averaged per walker. Spearman correlation across the 40 walker-sessions;
PD first session against matched older adults for both measures (paired Wilcoxon, as groups.py, and the area under the
ROC curve, AUC = P(PD value > older-adult value)).
Reads   results/steps.csv, spe_all.csv     Writes  results/spe_variability.json, .txt
"""
import numpy as np, pandas as pd
from scipy import stats
from common import utf8_stdout, res, save_json, Report, CELL, WARM, cond_of, pair_of

utf8_stdout()
w = Report()
S = pd.read_csv(res('steps.csv')).sort_values(CELL + ['t_hs'])
S['k'] = S.groupby(CELL).cumcount()
S = S[S.k >= WARM]
S['sw'] = 1000 * (S.ML_p - S.ML_other)
S['sl'] = 1000 * (S.AP_p - S.AP_other)
V = S.groupby(CELL).agg(sw=('sw', 'std'), sl=('sl', 'std')).groupby('sub').mean()
SP = pd.read_csv(res('spe_all.csv')).groupby(['sub', 'ax']).sd.mean().unstack()
T = V.join(SP)
T['cond'] = [cond_of(s) for s in T.index]
T['pair'] = [pair_of(s) for s in T.index]
J = {}
for ax, v in (('ML', 'sw'), ('AP', 'sl')):
    rho, p = stats.spearmanr(T[ax], T[v])
    a = T[T.cond == 'PD1'].set_index('pair'); b = T[T.cond == 'OA'].set_index('pair')
    out = dict(rho=rho, p_rho=p, ratio=float((T[ax] / T[v]).mean()))
    for name, col in (('spe', ax), ('raw', v)):
        dd = (a[col] - b[col]).dropna()
        auc = stats.mannwhitneyu(a[col], b[col]).statistic / (len(a) * len(b))
        out[name] = dict(pd1=a[col].mean(), oa=b[col].mean(), p=stats.wilcoxon(dd).pvalue, auc=auc,
                         higher=int((dd > 0).sum()))
    J[ax] = out
    w(f"{ax}: SPE SD vs SD of step {'width' if v == 'sw' else 'length'}: rho {rho:+.2f} (p {p:.2g}); SPE/raw "
      f"{out['ratio']:.2f}. PD1 vs OA: SPE {out['spe']['pd1']:.1f} vs {out['spe']['oa']:.1f} (p {out['spe']['p']:.3f}, AUC "
      f"{out['spe']['auc']:.2f}); raw SD {out['raw']['pd1']:.1f} vs {out['raw']['oa']:.1f} (p {out['raw']['p']:.3f}, AUC "
      f"{out['raw']['auc']:.2f})")
w.save('spe_variability.txt')
save_json(J, 'spe_variability.json')
