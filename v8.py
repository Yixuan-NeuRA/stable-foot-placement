# -*- coding: utf-8 -*-
"""Shared weights, accuracy by the number of steps available, and the pendulum-prior regression.

Pooled tests use one value per participant (n = 30; a PD participant's two sessions averaged); group rows elsewhere
stay per walker-session.

1. Linear mixed model of foot placement (paper §2.4, §3.1, Fig. 2; supplement S3.2): landing, sacrum position about
   the stance foot and velocity / w0 at toe-off, centred within walker x block x foot; correlated random slopes for
   participant, independent random slopes for session within participant and cell within session; condition x
   weight likelihood-ratio test; refit on steady steps; the model written with one intercept per participant.
2. SFP against the Wang & Srinivasan regression by data budget (paper §3.1-3.2, Fig. 3): updated from a cell's first
   step, calibrated once, refitted; frozen offset; velocity term; weights fitted to the other participants; causal
   processing.
3. Pendulum-prior regression (supplement S3.2), offset rules (S3.1), base rate of the recovery criterion (S3.4).
Reads   results/steps.csv, learning_all.csv, calib_all.csv, compare_all.csv, calib_causal.csv, compare_causal.csv
Writes  results/v8.txt, v8.json, lmm_blups.csv, fig3_data.csv
"""
import warnings
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from common import utf8_stdout, res, save_json, CELL, WARM, cond_of, is_obstacle_block

warnings.simplefilter('ignore')
utf8_stdout()
AX = ('ML', 'AP')
LINES, J = [], {}


def w(s=''):
    print(s); LINES.append(s)


def person_test(frame, a, b, tag, key):
    """frame: rows per walker-session (sub, ax, a, b); PD sessions averaged; Wilcoxon over 30 participants.
    diff = b - a (positive: a better)."""
    f = frame.assign(person=frame['sub'].str[:3]).groupby(['person', 'ax'])[[a, b]].mean().reset_index()
    for ax in AX:
        q = f[f.ax == ax]
        d = (q[b] - q[a]).values
        r = dict(a=q[a].mean(), b=q[b].mean(), diff=d.mean(), a_better=int((d > 0).sum()), n=len(q),
                 p=float(stats.wilcoxon(q[a], q[b]).pvalue) if np.any(d != 0) else 1.0)
        J[f'{key}|{ax}'] = r
        w(f"  {tag:36s} {ax}  {a} {r['a']:6.2f}  {b} {r['b']:6.2f}  diff {r['diff']:+6.2f}  "
          f"{a} better {r['a_better']}/{r['n']}  p {r['p']:.4f}")


TIGHT = dict(method='powell', maxiter=40000, xtol=1e-10, ftol=1e-12)


def fit_best(md):
    """Maximum likelihood with tight Powell tolerances, restarted from the last solution until the log-likelihood
    stops rising (the default tolerances stop short of the maximum for these models)."""
    m = md.fit(reml=False, **TIGHT)
    for _ in range(6):
        m2 = md.fit(reml=False, start_params=m.params, **TIGHT)
        if not np.isfinite(m2.llf) or m2.llf <= m.llf + 1e-3:
            break
        m = m2
    return m


# ------------------------------------------------------------------ steps and the steady flag (as crossings.py)
S = pd.read_csv(res('steps.csv')).sort_values(CELL + ['t_hs']).reset_index(drop=True)
S['obst'] = is_obstacle_block(S)
S['cross'] = S['cross'].astype(bool)
S['before'] = 99; S['after'] = 99
for _, g in S.sort_values(['sub', 'blk', 't_hs']).groupby(['sub', 'blk']):
    idx = g.index.values; t = g.t_hs.values; cr = g['cross'].values; n = len(idx)
    seg = np.r_[0, np.cumsum(np.diff(t) > 1.2)]
    same_prev = np.r_[False, seg[1:] == seg[:-1]]; same_next = np.r_[seg[1:] == seg[:-1], False]
    before = np.full(n, 99); after = np.full(n, 99); last = nxt = None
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
S['steady'] = ~S.obst | ((~S['cross']) & (S.before > 2) & (S.after > 3))
S['person'] = S['sub'].str[:3]
S['cell'] = S['sub'] + '|' + S['blk'] + '|' + S['foot']
w(f"steps {len(S)}, participants {S.person.nunique()}, walker-sessions {S['sub'].nunique()}, cells "
  f"{S.cell.nunique()}, steady {int(S.steady.sum())}")

# ------------------------------------------------------------------ 1. mixed model
w("\n1. Linear mixed model, within-cell centred; weights in units of the pendulum's (1 and 1/w0)")
BLUP = []
for ax in AX:
    raw = pd.DataFrame(dict(y=1000 * (S[ax + '_p'] - S[ax + '_stanceTO']),
                            x1=1000 * (S[ax + '_pos'] - S[ax + '_stanceTO']),
                            x2=1000 * S[ax + '_v'] / S.w0,
                            person=S.person, sub=S['sub'], cell=S.cell, cond=S.cond, steady=S.steady))
    m0 = smf.mixedlm('y ~ x1 + x2', raw, groups=raw.person).fit(reml=False)
    J[f'lmm_literal|{ax}'] = dict(b1=m0.params['x1'], b2=m0.params['x2'])
    w(f"  {ax} one intercept per participant, uncentred: position {m0.params['x1']:.3f}, velocity "
      f"{m0.params['x2']:.3f}")
    D = raw.copy()
    for c in ('y', 'x1', 'x2'):
        D[c] = D[c] - D.groupby('cell')[c].transform('mean')
    vc = {'sess_x1': '0 + C(sub):x1', 'sess_x2': '0 + C(sub):x2', 'cell_x1': '0 + C(cell):x1', 'cell_x2': '0 + C(cell):x2'}
    fits = {}
    for tag, data in (('all', D), ('steady', D[D.steady])):
        m = fit_best(smf.mixedlm('y ~ 0 + x1 + x2', data, groups=data.person, re_formula='0 + x1 + x2', vc_formula=vc))
        ci = m.conf_int()
        rec = dict(converged=bool(m.converged), b1=m.params['x1'], b1_lo=ci.loc['x1', 0], b1_hi=ci.loc['x1', 1],
                   b2=m.params['x2'], b2_lo=ci.loc['x2', 0], b2_hi=ci.loc['x2', 1], llf=m.llf,
                   sd_person=np.sqrt(np.diag(m.cov_re)).tolist(),
                   sd_vc={k: float(np.sqrt(v)) for k, v in zip(m.model.exog_vc.names, m.vcomp)}, n=len(data))
        J[f'lmm_{tag}|{ax}'] = rec; fits[tag] = m
        w(f"  {ax} {tag:6s} conv={m.converged}  position {rec['b1']:.3f} ({rec['b1_lo']:.3f}-{rec['b1_hi']:.3f})  "
          f"velocity {rec['b2']:.3f} ({rec['b2_lo']:.3f}-{rec['b2_hi']:.3f})  SD participant "
          f"{np.round(rec['sd_person'], 3)}  SD session/cell "
          f"{{{', '.join(f'{k}: {v:.3f}' for k, v in rec['sd_vc'].items())}}}  n {len(data)}")
    mg = smf.mixedlm('y ~ 0 + x1 + x2 + x1:C(cond, Treatment("OA")) + x2:C(cond, Treatment("OA"))', D,
                     groups=D.person, re_formula='0 + x1 + x2', vc_formula=vc)
    mg = fit_best(mg)
    lr = 2 * (mg.llf - fits['all'].llf)
    J[f'lmm_group|{ax}'] = dict(LR=lr, df=6, p=float(stats.chi2.sf(lr, 6)), converged=bool(mg.converged))
    w(f"  {ax} condition x weight: LR chi2(6) = {lr:.2f}, p = {stats.chi2.sf(lr, 6):.3f} (conv={mg.converged})")
    sd_ws = np.sqrt(np.array(J[f'lmm_all|{ax}']['sd_person']) ** 2 +
                    np.array([J[f'lmm_all|{ax}']['sd_vc']['sess_x1'], J[f'lmm_all|{ax}']['sd_vc']['sess_x2']]) ** 2)
    J[f'lmm_sd_walker_session|{ax}'] = sd_ws.tolist()
    w(f"  {ax} SD of a walker-session's weights (participant and session levels): {sd_ws[0]:.2f}, {sd_ws[1]:.2f}")
    m = fits['all']; re_ = m.random_effects
    for sub in D['sub'].unique():
        r = re_[sub[:3]]
        BLUP.append(dict(sub=sub, ax=ax, cond=cond_of(sub),
                         b1=m.params['x1'] + r.get('x1', 0) + r.get(f'sess_x1[C(sub)[{sub}]:x1]', 0),
                         b2=m.params['x2'] + r.get('x2', 0) + r.get(f'sess_x2[C(sub)[{sub}]:x2]', 0)))
pd.DataFrame(BLUP).to_csv(res('lmm_blups.csv'), index=False)

# ------------------------------------------------------------------ 2. accuracy by data budget, per participant
w("\n2. SFP against W&S (held-out RMSE, mm), per participant (n = 30)")
L = pd.read_csv(res('learning_all.csv'))
fig3 = []
for lo in sorted(L.lo.unique()):
    d = L[L.lo == lo]
    person_test(d, 'SFP', 'WS', f'updated, {lo}+ earlier steps (bin)', f'learn{lo}')
    f = d.assign(person=d['sub'].str[:3]).groupby(['person', 'ax'])[['SFP', 'WS']].mean().reset_index()
    for ax in AX:
        q = f[f.ax == ax]
        fig3.append(dict(kind='learn', lo=lo, hi=int(d.hi.iloc[0]), ax=ax, SFP=q.SFP.mean(), WS=q.WS.mean(),
                         SFP_se=q.SFP.std(ddof=1) / np.sqrt(len(q)), WS_se=q.WS.std(ddof=1) / np.sqrt(len(q))))
C = pd.read_csv(res('calib_all.csv'))
for n in (10, 20, 30, 50, 100):
    person_test(C, f'SFP_{n}', f'WS_{n}', f'calibrated on {n} steps', f'cal{n}')
    f = C.assign(person=C['sub'].str[:3]).groupby(['person', 'ax'])[[f'SFP_{n}', f'WS_{n}']].mean().reset_index()
    for ax in AX:
        q = f[f.ax == ax]; dd = q[f'SFP_{n}'] - q[f'WS_{n}']
        fig3.append(dict(kind='cal', lo=n, ax=ax, diff=dd.mean(), se=dd.std(ddof=1) / np.sqrt(len(dd))))
CO = pd.read_csv(res('compare_all.csv'))
RULES = {'running mean': 'B_MA_expand', 'frozen after 50': 'B_MA_frozen', 'last 10': 'B_MA_window10',
         'last 20': 'B_MA_window20', 'last 30': 'B_MA_window30', 'last 40': 'B_MA_window40',
         'last 50': 'B_MA_window50', 'one lag': 'B_LS_expand', 'two lags': 'B_K2_expand',
         'three lags': 'B_K3_expand', 'linear trend': 'B_LR_expand'}
P = CO.groupby(['sub', 'ax'])[list(RULES.values()) + ['A_MA_expand']].mean().reset_index()
person_test(P, 'B_MA_expand', 'A_MA_expand', 'refitted after every step', 'refit')
person_test(P, 'B_MA_expand', 'B_MA_frozen', 'SFP updated vs frozen after 50', 'freeze')
f = P.assign(person=P['sub'].str[:3]).groupby(['person', 'ax'])[['B_MA_expand', 'A_MA_expand']].mean().reset_index()
for ax in AX:
    q = f[f.ax == ax]; dd = q.B_MA_expand - q.A_MA_expand
    fig3.append(dict(kind='refit', lo=0, ax=ax, diff=dd.mean(), se=dd.std(ddof=1) / np.sqrt(len(dd))))
pd.DataFrame(fig3).to_csv(res('fig3_data.csv'), index=False)
CC_ = pd.read_csv(res('calib_causal.csv'))
person_test(CC_, 'SFP_10', 'WS_10', 'causal, calibrated on 10 steps', 'causal_cal10')
RC = pd.read_csv(res('compare_causal.csv')).groupby(['sub', 'ax'])[['B_MA_expand', 'A_MA_expand']].mean().reset_index()
person_test(RC, 'B_MA_expand', 'A_MA_expand', 'causal, refitted after every step', 'causal_refit')

w("  offset rules with the pendulum's weights, refitted, scored after step 50 (per participant, mm):")
Q = P.assign(person=P['sub'].str[:3]).groupby(['person', 'ax'])[list(RULES.values())].mean().reset_index()
J['offset_rules'] = {}
for nm, c in RULES.items():
    a, b = Q[Q.ax == 'ML'][c].mean(), Q[Q.ax == 'AP'][c].mean()
    J['offset_rules'][nm] = [a, b]
    w(f"    {nm:16s} {a:6.2f} / {b:6.2f}")

# velocity term and other participants' weights, with the running-mean offset
cells = {}
for (sub, blk, foot), g in S.groupby(CELL):
    for ax in AX:
        cells[(sub, blk, foot, ax)] = (g[ax + '_p'].values - g[ax + '_stanceTO'].values,
                                       g[ax + '_pos'].values - g[ax + '_stanceTO'].values,
                                       g[ax + '_v'].values / g.w0.values, g[ax + '_p'].values,
                                       g[ax + '_pos'].values, g[ax + '_xiTO'].values)


def running(z, pred):
    n = len(z); cs = np.cumsum(z); f_ = np.full(n, np.nan)
    f_[WARM:] = pred[WARM:] + cs[WARM - 1:n - 1] / np.arange(WARM, n)
    return f_


vel = []
for (sub, blk, foot, ax), (y, x1, x2, p, r, xi) in cells.items():
    if len(p) > WARM + 20:
        out = {nm: 1000 * np.sqrt(np.nanmean((p - running(p - pred, pred))[WARM:] ** 2))
               for nm, pred in (('pos', r), ('xcom', xi))}
        vel.append(dict(sub=sub, ax=ax, **out))
person_test(pd.DataFrame(vel).groupby(['sub', 'ax']).mean().reset_index(), 'xcom', 'pos',
            'XCoM vs CoM position alone', 'velterm')
pop = []
for person in sorted(S.person.unique()):
    for ax in AX:
        Xs, ys = [], []
        for (sub, blk, foot, a), (y, x1, x2, *_) in cells.items():
            if a == ax and sub[:3] != person:
                X = np.c_[x1, x2]; Xs.append(X - X.mean(0)); ys.append(y - y.mean())
        b = np.linalg.lstsq(np.vstack(Xs), np.concatenate(ys), rcond=None)[0]
        for (sub, blk, foot, a), (y, x1, x2, *_) in cells.items():
            if a == ax and sub[:3] == person and len(y) > WARM + 20:
                for nm, (w1, w2) in (('pend', (1.0, 1.0)), ('pop', tuple(b))):
                    e = y - running(y - w1 * x1 - w2 * x2, w1 * x1 + w2 * x2)
                    pop.append(dict(sub=sub, ax=ax, nm=nm, e=1000 * np.sqrt(np.nanmean(e[WARM:] ** 2))))
person_test(pd.DataFrame(pop).pivot_table(index=['sub', 'ax'], columns='nm', values='e').reset_index(),
            'pend', 'pop', "pendulum vs other participants' weights", 'popw')

# ------------------------------------------------------------------ 3. pendulum prior
w("\n3. Pendulum-prior regression, per participant")
fits = {}
for key, (y, x1, x2, *_) in cells.items():
    Z = np.c_[np.ones(len(y)), x1, x2]
    b = np.linalg.lstsq(Z, y, rcond=None)[0]; r = y - Z @ b; s2 = r @ r / (len(y) - 3)
    fits[key] = dict(b=b[1:], se2=np.diag(s2 * np.linalg.inv(Z.T @ Z))[1:], rss=r @ r, df=len(y) - 3, n=len(y),
                     xvar=np.array([x1.var(), x2.var()]))
lam, n0 = {}, {}
for person in sorted(S.person.unique()):
    for ax in AX:
        ks = [k for k in fits if k[3] == ax and k[0][:3] != person and fits[k]['n'] > 20]
        Bm = np.array([fits[k]['b'] for k in ks]); SE = np.array([fits[k]['se2'] for k in ks])
        tau2 = np.maximum(((Bm - 1) ** 2).mean(0) - SE.mean(0), 1e-6)
        lam[(person, ax)] = sum(fits[k]['rss'] for k in ks) / sum(fits[k]['df'] for k in ks) / tau2
        n0[(person, ax)] = lam[(person, ax)] / np.mean([fits[k]['xvar'] for k in fits if k[3] == ax and k[0][:3] != person], 0)
for ax in AX:
    v = np.array([n0[(p, ax)] for p in sorted(S.person.unique())])
    J[f'pp_n0|{ax}'] = np.median(v, 0).tolist()
    w(f"  {ax} prior worth (median over participants) {np.median(v[:, 0]):.0f} and {np.median(v[:, 1]):.0f} steps")
pp, lc = [], []
for (sub, blk, foot, ax), (y, x1, x2, *_) in cells.items():
    n = len(y); Z = np.c_[np.ones(n), x1, x2]; Pm = np.diag(np.r_[0, lam[(sub[:3], ax)]]); pend = np.r_[0, 1, 1]
    cO = np.cumsum(Z[:, :, None] * Z[:, None, :], 0); cB = np.cumsum(Z * y[:, None], 0)
    i = np.arange(1, n)
    beta = np.einsum('nij,nj->ni', np.linalg.pinv(cO[i - 1] + Pm), cB[i - 1] + Pm @ pend)
    fpp = np.r_[np.nan, np.einsum('ni,ni->n', Z[1:], beta)]
    m = y - x1 - x2; cs = np.cumsum(m)
    fsfp = np.r_[np.nan, x1[1:] + x2[1:] + cs[:-1] / i]
    for k in range(1, n):
        lc.append((sub, ax, k, y[k] - fpp[k], y[k] - fsfp[k]))
    rec = dict(sub=sub, ax=ax)
    if n > WARM + 20:
        rec['PP'] = 1000 * np.sqrt(np.mean((y - fpp)[WARM:] ** 2))
    if n > 120:
        bb = np.linalg.pinv(Z[:10].T @ Z[:10] + Pm) @ (Z[:10].T @ y[:10] + Pm @ pend)
        rec['PP_10'] = 1000 * np.sqrt(np.mean((y[100:] - Z[100:] @ bb) ** 2))
    pp.append(rec)
PP = pd.DataFrame(pp).groupby(['sub', 'ax']).mean().reset_index()
PP = PP.merge(P[['sub', 'ax', 'A_MA_expand']], on=['sub', 'ax']).merge(C[['sub', 'ax', 'WS_10', 'SFP_10']], on=['sub', 'ax'])
person_test(PP, 'PP', 'A_MA_expand', 'pendulum prior vs W&S, refitted', 'pp_refit')
person_test(PP, 'PP_10', 'WS_10', 'pendulum prior vs W&S, 10-step cal.', 'pp_cal10')
person_test(PP, 'PP_10', 'SFP_10', 'pendulum prior vs SFP, 10-step cal.', 'pp_sfp_cal10')
LC = pd.DataFrame(lc, columns=['sub', 'ax', 'i', 'PP', 'SFP'])
for lo, hi in [(1, 3), (3, 5), (5, 10), (10, 20), (20, 30), (30, 50), (50, 100), (100, 10 ** 6)]:
    q = LC[(LC.i >= lo) & (LC.i < hi)].groupby(['sub', 'ax'])[['PP', 'SFP']]\
        .agg(lambda e: 1000 * np.sqrt(np.mean(e ** 2))).reset_index()
    person_test(q, 'PP', 'SFP', f'pendulum prior vs SFP, {lo}+ earlier', f'pp_learn{lo}')

# recovery criterion base rate (crossings.py definitions)
for (sub, blk, foot), g in S.groupby(CELL):
    for ax in AX:
        y = (g[ax + '_p'] - g[ax + '_stanceTO']).values
        m = y - (g[ax + '_pos'] - g[ax + '_stanceTO']).values - g[ax + '_v'].values / g.w0.iloc[0]
        cs = np.r_[0, np.cumsum(m)]
        e = np.full(len(y), np.nan); e[1:] = m[1:] - cs[1:-1] / np.arange(1, len(y)); e[:WARM] = np.nan
        S.loc[g.index, f'spe_{ax}'] = 1000 * e
St = S[S.steady & S.spe_ML.notna()]
rate = []
for sub, g in St.groupby('sub'):
    ok = np.ones(len(g), bool)
    for ax in AX:
        ok &= (g[f'spe_{ax}'].abs() / g[f'spe_{ax}'].std()).values < 2
    rate.append(ok.mean())
J['recovery_base_rate'] = dict(mean=float(np.mean(rate)), min=float(np.min(rate)), max=float(np.max(rate)))
w(f"\nSteady scored steps within 2 SD of the steady SPE on both axes: mean {100 * np.mean(rate):.1f}% "
  f"(range {100 * np.min(rate):.1f}-{100 * np.max(rate):.1f}%) over {len(rate)} walker-sessions")

save_json(J, 'v8.json')
with open(res('v8.txt'), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(LINES) + '\n')
