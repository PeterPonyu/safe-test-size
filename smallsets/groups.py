"""Units that are tested in groups: ten or fifty from one district, one fleet or one stretch of time. How much larger must the test set be?

Units of one group are alike, so a group tells less than as many single units. What counts for a comparison is how alike their loss differences are, r (intraclass correlation). A test set in groups of m
then holds as much as one that is smaller by 1 + (m - 1) r. This program draws both kinds of test sets from the failure records and compares the safe sizes of the demanding pairs and, for all clear pairs,
how often the worse model is ahead at the tenth and at the thirtieth failure.

python -m smallsets.groups [NAME ...]      -> results/groups/NAME.sizes.csv, one row for each demanding pair and each m; NAME.leaders.csv, one row for each clear pair, each m and each number of failures
It uses the stored predictions of the failure records and their demanding pairs.
"""
import sys

import numpy as np
import pandas as pd
from numba import njit

from . import analyse, failures, stages, store
from .resample import cutoffs

GROUPS = (1, 10, 50)                                    # units from one block; 1: single units, as everywhere else
SIZES = (10, 20, 30, 50, 70, 100, 150, 200, 300, 400, 600, 800, 1200, 1600, 2400, 3200, 4800, 6400, 9600)
ALPHA = .005


def draws_for(n, most=200_000, work=40_000_000):
    return int(max(4000, min(most, work // n)))


@njit(cache=True, fastmath=True)
def _count(x, order, start, length, home, m, n, B, crit, seed):
    """-> test sets of n / m groups whose t statistic names the worse and the better model. A group: the block of a unit drawn at random, then m units of this block"""
    np.random.seed(seed)
    wrong = right = 0
    N = len(x)
    for _ in range(B):
        s = q = 0.
        for _ in range(n // m):
            b = home[np.random.randint(0, N)]
            for _ in range(m):
                v = x[order[start[b] + np.random.randint(0, length[b])]]
                s += v
                q += v * v
        a = s / n
        t = a / np.sqrt(max(q / n - a * a, 1e-18) / (n - 1))
        wrong += t < -crit
        right += t > crit
    return wrong, right


def alike(x, home):
    """Intraclass correlation of a value within blocks of unequal size, from the analysis of variance"""
    n, s = np.bincount(home), np.bincount(home, weights=x)
    N, k, m = len(x), len(n), s / n
    between = (n * (m - x.mean()) ** 2).sum() / (k - 1)
    within = ((x ** 2).sum() - (n * m ** 2).sum()) / (N - k)
    return (between - within) / (between + ((N - (n ** 2).sum() / N) / (k - 1) - 1) * within)


def sizes(x, block, m, seed=0, grid=SIZES, draws=draws_for):
    """x: loss of the worse model minus loss of the better one -> the safe size with groups of m units"""
    home = np.unique(block, return_inverse=True)[1]
    order, length = np.argsort(home, kind='stable'), np.bincount(home)
    start = np.concatenate([[0], np.cumsum(length)[:-1]])
    x, grid = np.asarray(x, float), [n for n in grid if n >= 5 * m or m == 1]
    c = np.array([_count(x, order, start, length, home, m, n, draws(n), cutoffs(n, (ALPHA,))[0], seed + n) for n in grid])
    return analyse.observed_size(np.array(grid), c[:, 0], c[:, 1], np.array([draws(n) for n in grid])), grid, c


@njit(cache=True, fastmath=True)
def _leaders(L, failed, order, start, length, home, m, ks, B, seed):
    """Comparisons that take one group of m units after the other. -> W[k, i, j]: how many of B name model i ahead of model j at the moment of failure ks[k]"""
    np.random.seed(seed)
    N, K = L.shape
    W, s = np.zeros((len(ks), K, K), np.int64), np.empty(K)
    for _ in range(B):
        s[:] = 0.
        seen = k = 0
        while k < len(ks):
            b = home[np.random.randint(0, N)]
            for _ in range(m):
                i = order[start[b] + np.random.randint(0, length[b])]
                for q in range(K):
                    s[q] += L[i, q]
                if failed[i]:
                    seen += 1
                    if k < len(ks) and seen == ks[k]:
                        for q in range(K):
                            for r in range(K):
                                W[k, q, r] += s[q] < s[r]
                        k += 1
    return W


def leaders(name, ks=(10, 30), B=4000):
    """-> for each clear pair, each m and each k: the share of comparisons (%) in which the worse model is ahead at failure k"""
    pairs, _ = failures.cases(failures.gather('pairs'), failures.gather('counts'))
    names, _, p, _, y, block, _ = stages.probabilities(name, 'log loss', 'as trained')
    L, names = np.ascontiguousarray(stages._losses(p, y, 'log loss', stages.CLIP)), list(names)
    home = np.unique(block, return_inverse=True)[1]
    order, length = np.argsort(home, kind='stable'), np.bincount(home)
    start = np.concatenate([[0], np.cumsum(length)[:-1]])
    out = []
    for m in GROUPS:
        W = _leaders(L, np.asarray(y) == 1, order, start, length, home, m, np.array(ks), B, m)
        out += [dict(data=name, worse=r.worse, better=r.better, case=r.case, group=m, failure=k, ahead=100 * W[i, names.index(r.worse), names.index(r.better)] / B)
                for r in pairs[pairs.data == name].itertuples() for i, k in enumerate(ks)]
    return pd.DataFrame(out)


def safe(name, draws=draws_for):
    pairs, _ = failures.cases(failures.gather('pairs'), failures.gather('counts'))
    names, _, p, _, y, block, _ = stages.probabilities(name, 'log loss', 'as trained')
    L, names, out = stages._losses(p, y, 'log loss', stages.CLIP), list(names), []
    home = np.unique(block, return_inverse=True)[1]
    for r in pairs[(pairs.data == name) & pairs.case].itertuples():
        x = L[:, names.index(r.worse)] - L[:, names.index(r.better)]
        q = alike(x, home)
        for m in GROUPS:
            n, grid, _ = sizes(x, block, m, draws=draws)
            out.append(dict(data=name, worse=r.worse, better=r.better, group=m, safe=n, smallest=grid[0], alike=q, effect=1 + (m - 1) * q))
    return pd.DataFrame(out)


if __name__ == '__main__':
    folder = store.RESULTS / 'groups'
    folder.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or failures.listed():
        for kind, make in (('sizes', safe), ('leaders', leaders)):
            make(name).to_csv(folder / f'{name.replace(" ", "-")}.{kind}.csv', index=False)
        print(name, flush=True)
