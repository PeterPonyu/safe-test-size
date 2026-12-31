"""What happens to a comparison when failures become rarer: stop after a number of units, or after a number of failures?

The units of a table stay as they are, but a failed unit is drawn with a smaller chance, so that a share `rate` of the units fails. Every forecast is corrected for the new rate in the usual way
(its odds are multiplied by the odds of the new rate over those of the old one). Then the two models of a pair are compared unit by unit, and the comparison stops after `UNITS` units or at the k-th failure.

If failures are rare, the units that did not fail favour the model that promises fewer failures by a small, nearly constant amount each, and a failure moves the lead by ln(odds of the better / odds of the worse),
whatever the rate is. So for a fixed number of failures the lead has a limit that does not depend on the rate; for a fixed number of units the model that promises fewer failures leads in the end, right or wrong.

python -m smallsets.rarer NAME [...]      -> results/rarer/NAME.csv        NAME: any table with a yes-or-no outcome whose predictions are stored
"""
import math
import sys

import numpy as np
import pandas as pd
from numba import njit

from . import stages, store
from .analyse import CLEAR_BLOCKS, clear_pairs
from .losses import CLIP

RATES, UNITS, FAILURES, DRAWS = (.3, .1, .03, .01, .003, .001), (50, 200, 1000), (3, 10, 30), 4000
POOL, STEP = 40_000, 32                                                       # sums of 32 and of 1,024 ordinary units are drawn beforehand, so that long stretches without a failure cost little


def corrected(p, old, new):
    """Forecasts made where a share `old` fails, for a place where a share `new` does"""
    r = new / (1 - new) * (1 - old) / old
    return r * p / (r * p + 1 - p)


@njit(cache=True)
def _sums(x, size, count, seed):
    np.random.seed(seed)
    out = np.empty(count)
    for k in range(count):
        s = 0.
        for _ in range(size):
            s += x[np.random.randint(0, len(x))]
        out[k] = s
    return out


@njit(cache=True)
def _stretch(m, one, some, many):
    """Sum over m ordinary units"""
    s = 0.
    for _ in range(m // 1024):
        s += many[np.random.randint(0, len(many))]
    m = m % 1024
    for _ in range(m // 32):
        s += some[np.random.randint(0, len(some))]
    for _ in range(m % 32):
        s += one[np.random.randint(0, len(one))]
    return s


@njit(cache=True)
def _plans(fail, one, some, many, rate, units, failures, B, seed):
    """-> chance that the lead is negative (the worse model is ahead) after each number of units, and at each number of failures"""
    np.random.seed(seed)
    U, F = np.zeros(len(units)), np.zeros(len(failures))
    for _ in range(B):
        for c in range(len(units)):
            m = 0
            left, s = units[c], 0.
            while True:                                                       # failures arrive after geometric stretches
                gap = int(math.floor(math.log(1 - np.random.random()) / math.log1p(-rate)))
                if gap >= left:
                    break
                left -= gap + 1
                m += 1
                s += fail[np.random.randint(0, len(fail))]
            U[c] += s + _stretch(units[c] - m, one, some, many) < 0
        s, k = 0., 0
        for c in range(len(failures)):
            while k < failures[c]:
                gap = int(math.floor(math.log(1 - np.random.random()) / math.log1p(-rate)))
                s += _stretch(gap, one, some, many) + fail[np.random.randint(0, len(fail))]
                k += 1
            F[c] += s < 0
    return U / B, F / B


def loss(p, failed):
    return -np.log(np.clip(p if failed else 1 - p, CLIP, 1 - CLIP))


def rarer(name, rates=RATES, draws=DRAWS, pool=POOL):
    names, _, held, _, y, block, _ = stages.probabilities(name, 'log loss', 'as trained')
    held, old, rows = held.astype(float), float(y.mean()), []
    L = stages._losses(held, y, 'log loss', CLIP)
    for q in clear_pairs(L, names, block):
        if q['z_blocks'] < CLEAR_BLOCKS:
            continue
        for rate in (old, *(r for r in rates if r < old)):
            a, b = (corrected(held[:, q[k]], old, rate) for k in ('i', 'j'))              # the worse and the better model of the table itself
            f, o = ((loss(a[y == v], v) - loss(b[y == v], v)) for v in (1, 0))              # loss of the worse minus loss of the better, failed units and ordinary ones
            mean = rate * f.mean() + (1 - rate) * o.mean()
            some = _sums(o, STEP, pool, 1)
            U, F = _plans(f, o, some, _sums(some, STEP, pool, 2), rate, np.array(UNITS), np.array(FAILURES), draws, 5)
            rows.append(dict(data=name, worse=q['worse'], better=q['better'], own=old, rate=rate, same_order=mean > 0, promises_fewer=float(a.mean() < b.mean()),
                             **{f'units_{n}': v for n, v in zip(UNITS, U)}, **{f'failures_{k}': v for k, v in zip(FAILURES, F)}))
    return pd.DataFrame(rows)


def main(name, folder=None):
    p = (folder or store.RESULTS / 'rarer') / f'{name.replace(" ", "-")}.csv'
    if not p.exists():
        t = rarer(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(p.with_suffix('.part'), index=False)
        p.with_suffix('.part').rename(p)
    print(p.name, flush=True)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        main(n)
