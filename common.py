# -*- coding: utf-8 -*-
"""Paths, walker codes and small helpers shared by the analysis scripts.

A walker (column `sub`) is one participant in one session: Y01-Y10 (young adults), O01-O10 (older adults), P01_1-P10_1
and P01_2-P10_2 (people with Parkinson's disease in their first and last training session). The number links a matched
triplet (`pair`). The condition (`cond`) is YA, OA, PD1 or PD2.
"""
import io, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('SFP_DATA', os.path.join(ROOT, 'data'))
TRACKING = 'sfp_v2_tracking_100Hz.csv.gz'
BLOCKS = 'sfp_v2_blocks.csv'
RESULTS = os.path.join(ROOT, 'results')
os.makedirs(RESULTS, exist_ok=True)

CELL = ['sub', 'blk', 'foot']
WARM = 50                                   # warm-up: no step before this one is scored
CONDS = ['YA', 'OA', 'PD1', 'PD2']
CNAME = {'YA': 'young adults', 'OA': 'older adults', 'PD1': 'PD, first session', 'PD2': 'PD, last session'}


def walker_code(participant, session):
    """P01 + first -> P01_1, P01 + last -> P01_2; older and young adults keep their code"""
    if session == 'single':
        return participant
    return f"{participant}_{1 if session == 'first' else 2}"


def cond_of(sub):
    if sub.startswith('P'):
        return 'PD1' if sub.endswith('_1') else 'PD2'
    return 'YA' if sub.startswith('Y') else 'OA'


def pair_of(sub):
    return int(sub[1:3])


def subs_of(cond, subs):
    return sorted(s for s in subs if cond_of(s) == cond)


_OBST = None


def obstacle_blocks():
    """(walker, block) pairs with obstacles: every V2 and V3, and V1 in the PD last sessions and in the first
    recorded sessions of P03 and P08 (dataset blocks file, column obstacle_block)."""
    global _OBST
    if _OBST is None:
        B = pd.read_csv(os.path.join(DATA, BLOCKS))
        B['sub'] = [walker_code(p, s) for p, s in zip(B.participant, B.session)]
        ob = B.obstacle_block.astype(bool)
        _OBST = set(zip(B['sub'][ob], B.block[ob]))
    return _OBST


def is_obstacle_block(D):
    ob = obstacle_blocks()
    return pd.Series([(s, b) in ob for s, b in zip(D['sub'], D['blk'])], index=D.index)


def utf8_stdout():
    if getattr(sys.stdout, 'encoding', '').lower().replace('-', '') != 'utf8':
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')


def arg(name, default=''):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def res(name):
    return os.path.join(RESULTS, name)


def load_tracking():
    path = os.path.join(DATA, TRACKING)
    if not os.path.exists(path):
        raise SystemExit(f'{TRACKING} is not in {DATA}. Put the Zenodo files in data/ or set SFP_DATA (see README).')
    D = pd.read_csv(path)
    U = D[['participant', 'session']].drop_duplicates()
    U['sub'] = [walker_code(p, s) for p, s in zip(U.participant, U.session)]
    return D.merge(U, on=['participant', 'session'], how='left')


class Report:
    """Collects printed lines and writes them to a text file."""

    def __init__(self):
        self.lines = []

    def __call__(self, s=''):
        self.lines.append(s)
        print(s, flush=True)

    def save(self, name):
        open(res(name), 'w', encoding='utf-8').write('\n'.join(self.lines) + '\n')


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_json(obj, name):
    json.dump(jsonable(obj), open(res(name), 'w'), indent=1)


def load_json(name):
    return json.load(open(res(name)))
