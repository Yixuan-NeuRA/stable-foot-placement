# -*- coding: utf-8 -*-
"""Obstacle crossings, recovery and conventional foot placement control (manuscript 2.4, 3.3, Table 3, Table 1 R2 rows, Figure 3c,d): the SPE around crossings
against the foot placement error (FPE) of conventional foot placement control, recovery after crossings, the R2 of
conventional foot placement control, and the SPE spread on steady steps (the group comparison set of §2.4 / §3.3).

Definitions (one place; the manuscript and Table 3 use exactly these):
* SPE: landing minus the SFP (refitted running mean, Eq. 3), scored after a cell's 50th step (compare.py).
* FPE: residual of the Wang-Srinivasan regression fitted in sample to all of a cell's steps (state at toe-off);
  compared with the SPE on the same scored steps.
* Position: steps of a block in time order (both feet; a gap > 1.2 s ends a sequence); a crossing is a step with
  the kinematic crossing label of compare.py; 'lead' is the first crossing step of a run, 'trail' any later one;
  'k before' / 'k after' count steps to the next / from the last crossing run within the sequence.
* Steady steps: steps of obstacle-free blocks, and steps of obstacle blocks more than two steps before and more than
  three steps after a crossing, not crossing themselves.
* Ratios: RMS of the error over a walker-session's steps at that position divided by its RMS over that
  walker-session's steady steps; mean over walker-sessions with at least 5 steps at that position.
* R2: per cell (>= 30 steady steps), 1 - var(residual)/var(landing about the stance foot) of the in-sample fit on
  steady steps; mean over cells per walker-session.
* Recovery: after each crossing run followed by at least six steps in sequence without another crossing, the first
  step whose SPE lies within 2 SD of the walker-session's steady-step SPE on both axes (7 if none of six).
* SPE spread: SD of the SPE over a cell's steady scored steps (cells with > 5), mean over cells per walker-session.
Tests as in groups.py: PD1 vs matched OA and PD1 vs PD2 Wilcoxon signed-rank (pairs), OA vs YA exact Mann-Whitney.
Reads   results/steps.csv, data/sfp_v2_blocks.csv     Writes  results/crossings.json, crossings.txt, steady_spe_walkers.csv"""

import numpy as np, pandas as pd
from scipy import stats
from common import utf8_stdout, res, save_json, CELL, WARM, cond_of, pair_of, is_obstacle_block

utf8_stdout()
OUT, J = [], {}
def w(s=''):
    print(s); OUT.append(s)

S = pd.read_csv(res('steps.csv')).sort_values(CELL + ['t_hs']).reset_index(drop=True)
S['obst'] = is_obstacle_block(S)
S['cross'] = S['cross'].astype(bool)
G4 = ['YA', 'OA', 'PD1', 'PD2']; AX = ('ML', 'AP')
SUBS = pd.Index(S['sub'].unique())
cond = pd.Series([cond_of(x) for x in SUBS], index=SUBS)
pair = pd.Series([pair_of(x) for x in SUBS], index=SUBS)

# ---------------- SPE (held out) and FPE (in sample), toe-off state
for _, g in S.groupby(CELL):
    for ax in AX:
        y = (g[ax + '_p'] - g[ax + '_stanceTO']).values
        Z = np.c_[np.ones(len(y)), (g[ax + '_pos'] - g[ax + '_stanceTO']).values, g[ax + '_v'].values]
        m = y - Z[:, 1] - Z[:, 2] / g.w0.iloc[0]
        cs = np.r_[0, np.cumsum(m)]
        f = np.full(len(y), np.nan)
        f[1:] = Z[1:, 1] + Z[1:, 2] / g.w0.iloc[0] + cs[1:-1] / np.arange(1, len(y))
        e = 1000 * (y - f); e[:WARM] = np.nan
        S.loc[g.index, f'spe_{ax}'] = e
        beta = np.linalg.lstsq(Z, y, rcond=None)[0]
        fpe = 1000 * (y - Z @ beta); fpe[:WARM] = np.nan
        S.loc[g.index, f'fpe_{ax}'] = fpe

# ---------------- position in the block's step sequence
S['before'] = 99; S['after'] = 99; S['lead'] = False; S['run_end'] = False
for _, g in S.sort_values(['sub', 'blk', 't_hs']).groupby(['sub', 'blk']):
    idx = g.index.values; t = g.t_hs.values; cr = g['cross'].values; n = len(idx)
    seg = np.r_[0, np.cumsum(np.diff(t) > 1.2)]
    same_prev = np.r_[False, seg[1:] == seg[:-1]]
    same_next = np.r_[seg[1:] == seg[:-1], False]
    before = np.full(n, 99); after = np.full(n, 99); last = None; nxt = None
    for i in range(n):
        if not same_prev[i]:
            last = None
        if cr[i]:
            last = i
        elif last is not None:
            after[i] = i - last
    for i in range(n - 1, -1, -1):
        if not same_next[i]:
            nxt = None
        if cr[i]:
            nxt = i
        elif nxt is not None:
            before[i] = nxt - i
    S.loc[idx, 'before'] = before; S.loc[idx, 'after'] = after
    S.loc[idx, 'lead'] = cr & ~(np.r_[False, cr[:-1]] & same_prev)
    S.loc[idx, 'run_end'] = cr & ~(np.r_[cr[1:], False] & same_next)
S['steady'] = ~S.obst | ((~S['cross']) & (S.before > 2) & (S.after > 3))

def position(r):
    if not r.obst:
        return 'free'
    if r.cross:
        return 'lead' if r.lead else 'trail'
    if r.after <= 4:
        return f'after {r.after}'
    if r.before <= 2:
        return f'before {r.before}'
    return 'steady' if r.steady else 'other'
S['pos'] = [position(r) for r in S.itertuples()]
J['n_crossing_steps'] = int((S['cross'] & S.obst & S.spe_ML.notna()).sum())
J['n_steady_scored'] = int((S.steady & S.spe_ML.notna()).sum())
J['n_scored'] = int(S.spe_ML.notna().sum())

# ---------------- tests
def tests(series):
    s = series.dropna()
    Gs = {g: s[[x for x in s.index if cond[x] == g]] for g in G4}
    byp = {g: pd.Series(Gs[g].values, index=[pair[x] for x in Gs[g].index]) for g in G4}
    def paired(a, b):
        k = byp[a].index.intersection(byp[b].index)
        return float(stats.wilcoxon(byp[a][k], byp[b][k]).pvalue)
    return dict(mean={g: float(Gs[g].mean()) for g in G4}, sd={g: float(Gs[g].std(ddof=1)) for g in G4},
                n={g: int(len(Gs[g])) for g in G4}, p_PD1_OA=paired('PD1', 'OA'), p_PD1_PD2=paired('PD1', 'PD2'),
                p_OA_YA=float(stats.mannwhitneyu(Gs['OA'], Gs['YA'], method='exact').pvalue))

def show(lab, d, fmt='.1f'):
    w(f"  {lab:30s} " + ' '.join(f"{g} {d['mean'][g]:{fmt}}±{d['sd'][g]:{fmt}}" for g in G4) +
      f" | PD1-OA p {d['p_PD1_OA']:.3f} PD1-PD2 p {d['p_PD1_PD2']:.3f} OA-YA p {d['p_OA_YA']:.3f}")

# ---------------- SPE spread: steady steps (new set) and the former non-crossing set (check)
w('SPE SD per walker-session (cell SD over > 5 scored steps, mean over cells)')
WS = {}
for setname, mask in (('steady', S.steady), ('noncross', ~S['cross'])):
    for ax in AX:
        d = S[mask & S[f'spe_{ax}'].notna()]
        sd = d.groupby(CELL)[f'spe_{ax}'].agg(['std', 'size'])
        sd = sd[sd['size'] > 5]['std'].groupby(level=0).mean()
        WS[(setname, ax)] = sd
        J[f'spe_sd_{setname}_{ax}'] = tests(sd)
        show(f'{setname} {ax} (mm)', J[f'spe_sd_{setname}_{ax}'])
pd.DataFrame({f'{s}_{a}': v for (s, a), v in WS.items()}).assign(
    cond=lambda x: x.index.map(cond), pair=lambda x: x.index.map(pair)).to_csv(
    res('steady_spe_walkers.csv'), index_label='sub')

# ---------------- conventional foot placement control: R2 on steady steps
w('')
w('Conventional foot placement control, R2 of the in-sample Wang-Srinivasan fit on steady steps')
for state in ('TO', 'MS'):
    rows = []
    for key, g in S[S.steady].groupby(CELL):
        if len(g) < 30:
            continue
        for ax in AX:
            y = (g[ax + '_p'] - g[ax + '_stanceTO']).values
            if state == 'TO':
                x1 = (g[ax + '_pos'] - g[ax + '_stanceTO']).values; x2 = g[ax + '_v'].values
            else:
                x1 = (g[ax + '_rMS'] - g[ax + '_stanceMS']).values; x2 = g[ax + '_vMS'].values
            Z = np.c_[np.ones(len(y)), x1, x2]
            ok = np.isfinite(Z).all(1) & np.isfinite(y)
            resid = y[ok] - Z[ok] @ np.linalg.lstsq(Z[ok], y[ok], rcond=None)[0]
            rows.append(dict(sub=key[0], ax=ax, r2=1 - resid.var() / y[ok].var()))
    R = pd.DataFrame(rows).groupby(['sub', 'ax']).r2.mean().unstack()
    for ax in AX:
        J[f'r2_{state}_{ax}'] = tests(R[ax])
        show(f'R2 {ax}, state at {state}', J[f'r2_{state}_{ax}'], '.2f')

# ---------------- Table 3: profile around crossings
w('')
w('Table 3: RMS relative to the walker-session\'s steady steps (mean over walker-sessions, >= 5 steps), SPE | FPE; '
  'signed SPE (mm) mean over walker-sessions')
POS = ['before 2', 'before 1', 'lead', 'trail', 'after 1', 'after 2', 'after 3', 'after 4']
T3 = {}
O = S[S.spe_ML.notna()]
for ax in AX:
    for col in ('spe', 'fpe'):
        v = O[['sub', 'pos', f'{col}_{ax}']].dropna()
        cnt = v.groupby(['sub', 'pos']).size().unstack()
        rms = v.groupby(['sub', 'pos'])[f'{col}_{ax}'].apply(lambda x: np.sqrt(np.mean(x ** 2))).unstack()
        st = O[O.steady].groupby('sub')[f'{col}_{ax}'].apply(lambda x: np.sqrt(np.nanmean(x ** 2)))
        for p in POS:
            ok = cnt[p] >= 5
            r = (rms[p][ok] / st[ok.index[ok]]).dropna()
            T3[f'{p}|{ax}|{col}'] = dict(ratio=float(r.mean()), n=int(len(r)))
    v = O[['sub', 'pos', f'spe_{ax}']].dropna()
    cnt = v.groupby(['sub', 'pos']).size().unstack()
    bias = v.groupby(['sub', 'pos'])[f'spe_{ax}'].mean().unstack()
    for p in POS:
        ok = cnt[p] >= 5
        T3[f'{p}|{ax}|bias'] = float(bias[p][ok].mean())
        T3[f'{p}|{ax}|bias_by_group'] = {g: float(bias[p][ok][[x for x in bias.index[ok] if cond[x] == g]].mean())
                                         for g in G4}
J['table3'] = T3
for p in POS:
    w(f"  {p:9s} ML x{T3[f'{p}|ML|spe']['ratio']:.2f} | x{T3[f'{p}|ML|fpe']['ratio']:.2f}  "
      f"AP x{T3[f'{p}|AP|spe']['ratio']:.2f} | x{T3[f'{p}|AP|fpe']['ratio']:.2f}  "
      f"signed ML {T3[f'{p}|ML|bias']:+.1f} AP {T3[f'{p}|AP|bias']:+.1f}  n {T3[f'{p}|ML|spe']['n']}  "
      f"AP signed by group " + ' '.join(f"{g} {T3[f'{p}|AP|bias_by_group'][g]:+.0f}" for g in G4))

# ---------------- recovery
w('')
w('Recovery after crossing runs (first step with both axes within 2 SD of the walker-session\'s steady SPE)')
sd = {(s, ax): S[S.steady & (S['sub'] == s)][f'spe_{ax}'].std() for s in S['sub'].unique() for ax in AX}
rows = []
for _, g in S.sort_values(['sub', 'blk', 't_hs']).groupby(['sub', 'blk']):
    if not g.obst.iloc[0]:
        continue
    t = g.t_hs.values; s = g['sub'].iloc[0]
    for i in np.where(g.run_end.values)[0]:
        if i + 6 >= len(g) or np.any(np.diff(t[i:i + 7]) > 1.2):
            continue
        nxt = g.iloc[i + 1:i + 7]
        if nxt['cross'].any():
            continue
        z = np.c_[[np.abs(nxt[f'spe_{ax}'].values) / sd[(s, ax)] for ax in AX]].T
        if np.isnan(z).any():
            continue
        inside = (z < 2).all(1)
        rows.append(dict(sub=s, k=int(np.argmax(inside)) + 1 if inside.any() else 7))
RC = pd.DataFrame(rows)
RC['cond'] = RC['sub'].map(cond)
J['recovery_runs'] = int(len(RC)); J['recovery_walkers'] = int(RC['sub'].nunique())
J['recovery_pct'] = {f'by{k}': float(100 * (RC.k <= k).mean()) for k in (1, 2, 3)}
J['recovery_pct_by_group'] = {g: {f'by{k}': float(100 * (RC[RC.cond == g].k <= k).mean()) for k in (1, 2, 3)}
                              for g in G4}
J['recovery_none_by6'] = int((RC.k == 7).sum())
J['recovery_step'] = tests(RC.groupby('sub').k.mean())
w(f"  {len(RC)} runs, {RC['sub'].nunique()} walker-sessions; by step 1/2/3: " +
  ' / '.join(f"{J['recovery_pct'][f'by{k}']:.0f}%" for k in (1, 2, 3)) + f"; none within six: {J['recovery_none_by6']}")
for g in G4:
    w(f"    {g}: " + ' / '.join(f"{J['recovery_pct_by_group'][g][f'by{k}']:.0f}%" for k in (1, 2, 3)))
show('recovery step (mean per walker)', J['recovery_step'], '.2f')

save_json(J, 'crossings.json')
open(res('crossings.txt'), 'w', encoding='utf-8').write('\n'.join(OUT) + '\n')
