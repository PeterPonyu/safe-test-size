"""From losses to tables: which pairs have a clear true order, and what small test sets say about them."""
import itertools
import math

import numpy as np
import pandas as pd

from . import law
from .resample import ALPHAS

CLEAR_ROWS, CLEAR_BLOCKS = 5, 3          # a clear pair: standard errors over rows, and with every block as one observation
JUDGE = 5e-4                             # a size counts only if at least 0.05 % of test sets are significant
SMALL = (10, 20, 50)                     # the sizes the rules look at


def block_z(x, block):
    """Mean over its standard error when every block counts as one independent unit."""
    g = np.unique(block, return_inverse=True)[1]
    k = g.max() + 1
    e = np.bincount(g, x - x.mean())
    return float(x.mean() / (math.sqrt((e ** 2).sum() * k / (k - 1)) / len(x)))


def clear_pairs(L, names, block, rows=CLEAR_ROWS, only=None):
    """Pairs whose mean losses differ by at least `rows` standard errors. x > 0 where the truly worse model loses."""
    out = []
    for i, j in itertools.combinations(range(L.shape[1]), 2):
        if only is not None and not only(i, j):
            continue
        x = L[:, i] - L[:, j]
        m, s = x.mean(), x.std()
        if s == 0 or abs(m) < rows * s / math.sqrt(len(x)):
            continue
        worse, better = (i, j) if m > 0 else (j, i)
        x = x * np.sign(m)
        out.append(dict(i=worse, j=better, worse=names[worse], better=names[better], delta=abs(m) / s, skew=float((((x - x.mean()) / s) ** 3).mean()),
                        light=float((x < 0).mean()), z_rows=float(abs(m) / s * math.sqrt(len(x))), z_blocks=block_z(x, block)))
    return out


def observed_size(n, wrong, right, draws):
    """The size above which fewer than half of the significant results name the worse model (log-linear between tested sizes)."""
    n, w, r, B = (np.asarray(v, float) for v in (n, wrong, right, draws))
    ok = (w + r) / B >= JUDGE
    n, s = n[ok], w[ok] / (w + r)[ok]
    above = np.flatnonzero(s > .5)
    if not len(above):
        return math.nan
    k = above[-1]
    if k == len(n) - 1:
        return math.inf
    f = (s[k] - .5) / (s[k] - s[k + 1])
    return float(math.exp(math.log(n[k]) + f * (math.log(n[k + 1]) - math.log(n[k]))))


def tables(L, L_plan, names, block, results, alphas=ALPHAS, only=None):
    """-> one row per clear pair, and one row per clear pair, size and level. L_plan: losses on the calibration rows, used only to plan."""
    pairs, counts = [], []
    for p in clear_pairs(L, names, block, only=only):
        i, j = p.pop('i'), p.pop('j')
        p['d_star'] = law.reversal(L[:, i] - L[:, j])
        x = L_plan[:, i] - L_plan[:, j]
        p['d_star_planned'] = law.reversal(x) if x.mean() > 0 else math.nan
        for q, a in enumerate(alphas):
            w, r, B = (np.array(v) for v in zip(*((W[q, i, j], W[q, j, i], b) for W, b in results.values())))
            n = np.array(list(results))
            p[f'observed_{a}'], p[f'law_{a}'] = observed_size(n, w, r, B), law.size(p['d_star'], a)
            p[f'planned_{a}'], p[f'simple_{a}'] = law.size(p['d_star_planned'], a), law.size_simple(p['skew'], p['delta'], a)
            counts += [dict(worse=p['worse'], better=p['better'], n=int(m), alpha=a, draws=int(b), wrong=int(u), right=int(v)) for m, u, v, b in zip(n, w, r, B)]
        pairs.append(p)
    return pd.DataFrame(pairs), pd.DataFrame(counts)


def share(c):
    """Share of significant results that name the worse model; empty where too few are significant to judge."""
    s = c['wrong'] + c['right']
    return (c['wrong'] / s.clip(lower=1)).where(s / c['draws'] >= JUDGE)


KEY = ['data', 'arm', 'version', 'worse', 'better']


def with_cases(pairs, counts, alpha=.005, sizes=SMALL, blocks=CLEAR_BLOCKS):
    """Keep pairs that are also clear over blocks and mark, per size, whether most significant results are wrong."""
    c = counts[(counts.alpha == alpha) & counts.n.isin(sizes)].copy()
    c['bad'] = share(c) > .5
    wide = c.pivot_table(index=KEY, columns='n', values='bad', aggfunc='first').astype(bool)
    wide.columns = [f'bad_{n}' for n in wide.columns]
    out = pairs[pairs.z_blocks >= blocks].merge(wide.reset_index(), on=KEY, how='left')
    out['case'] = out[[f'bad_{n}' for n in sizes]].any(axis=1)
    return out
