# -*- coding: utf-8 -*-
"""How the fitted velocity weights (b2 x w0, one per cell) vary: between walkers or within.
ICC(1) from a one-way random-effects decomposition over cells by walker, and the median range across a walker's blocks
of the side-averaged weight (walkers with more than one block). Also the median weight per walker pooled over young
adults, older adults and the first PD session (30 walkers) with a bootstrap 95% CI (20,000 resamples, seed 1).
Reads   results/weights_all.csv     Writes  results/weights_icc.json, .txt
"""
import numpy as np, pandas as pd
from common import utf8_stdout, res, save_json, Report

utf8_stdout()
w = Report()
CO = pd.read_csv(res('weights_all.csv'))
J = {}
for ax in ('ML', 'AP'):
    d = CO[CO.ax == ax]
    g = d.groupby('sub').b2w0
    n_i = g.size(); k = len(d); m = g.ngroups
    n0 = (k - (n_i ** 2).sum() / k) / (m - 1)
    msb = (n_i * (g.mean() - d.b2w0.mean()) ** 2).sum() / (m - 1)
    msw = ((d.b2w0 - d['sub'].map(g.mean())) ** 2).sum() / (k - m)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    blk = d.groupby(['sub', 'blk']).b2w0.mean().groupby('sub')
    rng = blk.agg(lambda v: v.max() - v.min())[blk.size() > 1]
    J[ax] = dict(icc=icc, block_range_median=float(rng.median()), n_walkers=int(len(rng)),
                 iqr=float(d.b2w0.quantile(.75) - d.b2w0.quantile(.25)))
    w(f"{ax}: ICC {icc:.2f}; side-averaged range across a walker's blocks median {rng.median():.2f} "
      f"({len(rng)} walkers); IQR across cells {J[ax]['iqr']:.2f}")
wt = CO.groupby(['sub', 'ax']).b2w0.median().unstack()
pool = wt[wt.index.str.match(r'^(Y|O)\d\d$|^P\d\d_1$')]
rng = np.random.default_rng(1)
for ax in ('ML', 'AP'):
    x = pool[ax].to_numpy()
    lo, hi = np.percentile(np.median(rng.choice(x, (20000, len(x))), axis=1), [2.5, 97.5])
    J[ax].update(pooled_median=float(np.median(x)), pooled_ci95=[float(lo), float(hi)], pooled_n=int(len(x)))
    w(f"{ax}: median weight per walker, YA + OA + PD first session ({len(x)} walkers) {np.median(x):.2f} "
      f"(bootstrap 95% CI {lo:.2f}-{hi:.2f})")
w.save('weights_icc.txt')
save_json(J, 'weights_icc.json')
