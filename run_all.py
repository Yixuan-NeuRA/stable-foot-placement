# -*- coding: utf-8 -*-
"""Run every analysis in order: python run_all.py [--from STEP]. Results go to results/."""
import subprocess, sys, time, os
import pandas as pd
from common import res

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
CODES = {'YA': [f'Y{i:02d}' for i in range(1, 11)], 'OA': [f'O{i:02d}' for i in range(1, 11)],
         'PD1': [f'P{i:02d}_1' for i in range(1, 11)], 'PD2': [f'P{i:02d}_2' for i in range(1, 11)]}
ALLSUBS = sum(CODES.values(), [])
V1 = ','.join(f'{s}-V1' for s in ALLSUBS)


def run(*a):
    t = time.time()
    log = res(('_'.join(x.strip('-').replace(',', '') for x in a if len(x) < 25) or 'run') + '.log')
    with open(log, 'w', encoding='utf-8') as f:
        r = subprocess.run([PY] + list(a), cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    print(f"{' '.join(a)[:110]:110s} exit {r.returncode}  {time.time() - t:5.0f} s", flush=True)
    if r.returncode:
        raise SystemExit(f'failed: {a}, see {log}')


STEPS = [
    ('steps', lambda: run('steps.py')),
    ('steps_var', lambda: [run('steps.py', '--cut', '4'), run('steps.py', '--cut', '10'), run('steps.py', '--causal'),
                           run('steps.py', '--legdef', 'vertical')]),
    ('compare_all', lambda: run('compare.py', '--tag', '_all')),
    ('compare_conds', lambda: [run('compare.py', '--keep-subs', ','.join(v), '--tag', f'_{k}', '--quick')
                               for k, v in CODES.items()]),
    ('compare_var', lambda: [run('compare.py', '--drop', V1, '--tag', '_V23', '--quick'),
                             run('compare.py', '--steps', '_causal', '--tag', '_causal', '--quick'),
                             run('compare.py', '--steps', '_hvert', '--tag', '_hvert', '--quick')]),
    ('groups', lambda: [run('groups.py'), run('groups.py', '--tag', '_V23'), run('groups.py', '--tag', '_causal', '--steps', '_causal'),
                        run('groups.py', '--tag', '_hvert', '--steps', '_hvert'),
                        run('compare.py', '--drop', 'P02_1-V1,P02_1-V2', '--tag', '_nodrift', '--quick'),
                        run('groups.py', '--tag', '_nodrift')]),
    ('analyses', lambda: [run('analyses.py', '--keep-subs', ','.join(v), '--tag', f'_{k}') for k, v in CODES.items()]),
    ('extra', lambda: [run(x) for x in ('robust_wilcoxon.py', 'spe_variability.py', 'spe_groups.py', 'weights_icc.py', 'crossings.py',
                                        'supplement.py', 'v8.py', 'figures.py', 'figure1.py')]),
]
start = sys.argv[sys.argv.index('--from') + 1] if '--from' in sys.argv else STEPS[0][0]
go = False
for name, fn in STEPS:
    go = go or name == start
    if go:
        fn()
print('done')
