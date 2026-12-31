"""The numbers behind the figure of the plans (`wide.py plans`): comparisons that end at a number of failures, and comparisons that end at a number of units.

promise   the chance that the worse model is ahead at any time after its k-th mistake, measured, beside the promise exp(-k I) of the theorem
lines     wrong leaders at every rate of failures, table by table

Reads results/ahead, results/rarer and results/failures.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from look import AMBER, PLUM, TEAL  # noqa: E402
from smallsets import store, ties, ties_judge  # noqa: E402

GROUPS = (('failures', 'failure records', TEAL), ('census', 'census', AMBER), ('tables', 'public tables', PLUM))
UNITS, FAILURES = 'units_200', 'failures_10'


def read(kind):
    """The tables of all studies with the name of the study"""
    old, new = sorted((store.RESULTS / kind).glob('*.csv')), sorted((store.RESULTS / 'failures').glob(f'*.{kind}.csv'))
    t = [pd.read_csv(f).assign(study=s) for s, files in ((None, old), ('failures', new)) for f in files if f.stat().st_size > 2]
    t = pd.concat(t, ignore_index=True)
    t['study'] = [s if isinstance(s, str) else ties_judge.study_of(d) if not d.startswith('photos') else d for s, d in zip(t.study, t.data)]
    return t


def promise():
    """-> one row per pair and k: the promise exp(-k I) and the measured chance"""
    a = read('ahead')
    k = np.array(ties.KS)
    top, ever = np.exp(-k * a.exponent.to_numpy(float)[:, None]), a[[f'ever_{v}' for v in k]].to_numpy(float)
    return pd.DataFrame(dict(study=np.repeat(a.study.to_numpy(), len(k)), k=np.tile(k, len(a)), top=top.ravel(), ever=ever.ravel())), a


def lines(t, column):
    """-> {study: table of rates x data sets}, mean of the wrong leaders (%) over the pairs whose order stays the same"""
    t = t[t.same_order.astype(bool)]
    return {s: 100 * g.groupby(['rate', 'data'])[column].mean().unstack('data') for s, g in t.groupby('study')}


def middle(v):
    """The mean over the tables at the rates that all of them reach, and at the table's own rate the mean of those"""
    return v[v.notna().mean(axis=1) > .99].mean(axis=1)
