# -*- coding: utf-8 -*-
"""The SPE spread compared between groups three ways.

  all       per-walker mean over all cells of the SD of the scored SPE (as groups.py)
  regular   the same over steps that did not cross an obstacle (sd_reg in spe_all.csv; cells with > 5 such steps)
  matched   within each pair, only the blocks both walkers have with the same obstacle status (V1 of PD last sessions,
            P03_1 and P08_1 had obstacles); unpaired OA vs YA uses blocks of the same label and obstacle status
            present in both members of the triplet as well
Tests: PD1 vs OA and PD1 vs PD2 paired Wilcoxon, OA vs YA Mann-Whitney (exact where scipy allows), as groups.py.
Reads   results/spe_all.csv     Writes  results/spe_groups.json, .txt
"""
import numpy as np, pandas as pd
from scipy import stats
from common import utf8_stdout, res, save_json, Report, cond_of, pair_of, obstacle_blocks

utf8_stdout()
w = Report()
SP = pd.read_csv(res('spe_all.csv'))
OB = obstacle_blocks()
SP['obst'] = [(s, b) in OB for s, b in zip(SP['sub'], SP.blk)]
SP['cond'] = SP['sub'].map(cond_of)
SP['pair'] = SP['sub'].map(pair_of)
J = {}


def walker_means(D, col):
    return D.dropna(subset=[col]).groupby(['cond', 'pair', 'ax'])[col].mean()


def test(c1, c2, ax, s):
    a = s.xs((c1, ax), level=('cond', 'ax')); b = s.xs((c2, ax), level=('cond', 'ax'))
    if {c1, c2} == {'OA', 'YA'}:
        p = stats.mannwhitneyu(a, b, method='exact').pvalue
        return dict(m1=a.mean(), m2=b.mean(), diff=a.mean() - b.mean(), p=p, n=(len(a), len(b)))
    k = a.index.intersection(b.index)
    d = a.loc[k] - b.loc[k]
    return dict(m1=a.loc[k].mean(), m2=b.loc[k].mean(), diff=d.mean(), p=stats.wilcoxon(d).pvalue, n=len(d),
                higher=int((d > 0).sum()))


def matched(c1, c2):
    """cells of c1 and c2 restricted, pair by pair, to blocks both have with the same obstacle status"""
    keep = []
    for pr in range(1, 11):
        a = SP[(SP.cond == c1) & (SP.pair == pr)]; b = SP[(SP.cond == c2) & (SP.pair == pr)]
        ka = set(zip(a.blk, a.obst)); kb = set(zip(b.blk, b.obst))
        common = ka & kb
        keep.append(a[[k in common for k in zip(a.blk, a.obst)]])
        keep.append(b[[k in common for k in zip(b.blk, b.obst)]])
    return pd.concat(keep)


for c1, c2 in (('PD1', 'OA'), ('PD1', 'PD2'), ('OA', 'YA')):
    for ax in ('ML', 'AP'):
        r_all = test(c1, c2, ax, walker_means(SP, 'sd'))
        r_reg = test(c1, c2, ax, walker_means(SP, 'sd_reg'))
        r_mat = test(c1, c2, ax, walker_means(matched(c1, c2), 'sd'))
        J[f'{c1}v{c2}_{ax}'] = dict(all=r_all, regular=r_reg, matched=r_mat)
        w(f"{c1} vs {c2} {ax}: all {r_all['m1']:.1f} vs {r_all['m2']:.1f} (p {r_all['p']:.3f}) | without crossing steps "
          f"{r_reg['m1']:.1f} vs {r_reg['m2']:.1f} (p {r_reg['p']:.3f}) | matched blocks {r_mat['m1']:.1f} vs "
          f"{r_mat['m2']:.1f} (p {r_mat['p']:.3f}, n {r_mat['n']})")
for c in ('YA', 'OA', 'PD1', 'PD2'):
    for ax in ('ML', 'AP'):
        s = walker_means(SP, 'sd_reg').xs((c, ax), level=('cond', 'ax'))
        J[f'reg_{c}_{ax}'] = dict(mean=s.mean(), sd=s.std(ddof=1))
w('SPE SD without crossing steps: ' + ' | '.join(
    f"{c} {J[f'reg_{c}_ML']['mean']:.1f}/{J[f'reg_{c}_AP']['mean']:.1f}" for c in ('YA', 'OA', 'PD1', 'PD2')))
w.save('spe_groups.txt')
save_json(J, 'spe_groups.json')
