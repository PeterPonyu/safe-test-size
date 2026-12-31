"""Two results that need no calibration data.

ties     cut-offs from the forecasts of the two models themselves. Between two models lies a family of label laws, p_w ~ p_worse^w p_better^(1-w); one member of it makes both models lose the
         same on the examples at hand. Labels drawn from this member give the distribution of the lead if neither model is better. No label and no other data enter the cut-offs.
ahead    the chance that the worse model leads once the leader has made k mistakes itself, beside the bound exp(-k I) and beside test sets of a fixed number of examples

python -m smallsets.ties ties KIND NAME [PART OF]     python -m smallsets.ties ahead KIND NAME [PART OF]
KIND: 'yes or no', 'questions', 'views', 'forecasters', 'photographs'; NAME may be `income-ca in income-ny` for models tested in another state
"""
import math
import sys

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp

from . import campaigns, forecasters, mistakes, more, stages, store
from .analyse import CLEAR_BLOCKS, clear_pairs
from .decide import borrowed_cutoffs
from .losses import CLIP
from .resample import ALPHAS, cutoffs

SIZES, DRAWS, LABELS = (10, 20, 50), 10_000, 399               # examples per test set (views: expected purchases); test sets per pair and size; labels drawn per test set
TESTS = ('t-test', 'borrowed shape', 'tie')
KS, FIXED, WALKS, LONGEST = (1, 2, 3, 5, 10, 20, 30), (10, 50, 200), 4000, 1_000_000


# ---------------------------------------------------------------- the label law under which two models tie

@njit(cache=True)
def _law(a, b, w, out):
    """p_w ~ exp(w a + (1 - w) b) over the answers of one example"""
    top = -np.inf
    for c in range(len(a)):
        out[c] = w * a[c] + (1 - w) * b[c]
        top = max(top, out[c])
    s = 0.
    for c in range(len(a)):
        out[c] = math.exp(out[c] - top)
        s += out[c]
    for c in range(len(a)):
        out[c] /= s


@njit(cache=True)
def weight(la, lb, rows):
    """The w at which the models with log forecasts la and lb (examples x answers) have the same expected loss on these rows. The expected lead falls in w, so there is one."""
    lo, hi, p = 0., 1., np.empty(la.shape[1])
    for _ in range(30):
        w, e = (lo + hi) / 2, 0.
        for i in rows:
            _law(la[i], lb[i], w, p)
            for c in range(len(p)):
                e += p[c] * (lb[i, c] - la[i, c])
        lo, hi = (w, hi) if e > 0 else (lo, w)
    return (lo + hi) / 2


@njit(cache=True)
def _judge(la, lb, y, n, B, R, crit, lo, hi, levels, seed):
    """-> [test, level, worse or better model named]. x: loss of the worse model (la) minus that of the better one (lb)"""
    np.random.seed(seed)
    N, A = la.shape
    K, out, rows, p, cum = len(levels), np.zeros((3, len(levels), 2), np.int64), np.empty(n, np.int64), np.empty(A), np.empty((n, A))
    enough = int(math.floor(levels.max() / 2 * (R + 1)))        # with more hits than this on a side, no level can be reached there
    for _ in range(B):
        s = q = 0.
        for k in range(n):
            i = np.random.randint(0, N)
            rows[k] = i
            v = lb[i, y[i]] - la[i, y[i]]
            s += v
            q += v * v
        m = s / n
        t = m / np.sqrt(max(q / n - m * m, 1e-18) / (n - 1))
        for c in range(K):
            out[0, c, 0] += t < -crit[c]
            out[0, c, 1] += t > crit[c]
            out[1, c, 0] += t < lo[c]
            out[1, c, 1] += t > hi[c]
        w = weight(la, lb, rows)
        for k in range(n):
            _law(la[rows[k]], lb[rows[k]], w, p)
            z = 0.
            for c in range(A):
                z += p[c]
                cum[k, c] = z
        below = above = 0
        for r in range(R):
            e = 0.
            for k in range(n):
                u, c = np.random.random(), 0
                while c < A - 1 and u > cum[k, c]:
                    c += 1
                e += lb[rows[k], c] - la[rows[k], c]
            below += e <= s + 1e-9
            above += e >= s - 1e-9
            if below > enough and above > enough:
                break
        for c in range(K):
            out[2, c, 0] += (below + 1) / (R + 1) <= levels[c] / 2
            out[2, c, 1] += (above + 1) / (R + 1) <= levels[c] / 2
    return out


def p_value(la, lb, y, labels=100_000, seed=0):
    """For one test set: two-sided p of the lead under the tie, the lead in nats (positive: the first model loses more) and the weight"""
    la, lb, y, rng = np.asarray(la, float), np.asarray(lb, float), np.asarray(y, int), np.random.default_rng(seed)
    d, r = lb - la, np.arange(len(y))
    w = weight(la, lb, r)
    p = more.softmax(w * la + (1 - w) * lb)
    c = (rng.random((labels, len(y), 1)) > p.cumsum(1)[None, :, :-1]).sum(-1)
    null, s = d[r, c].sum(1), d[r, y].sum()
    return min(1., 2 * min((1 + (null <= s + 1e-9).sum()) / (labels + 1), (1 + (null >= s - 1e-9).sum()) / (labels + 1))), float(s), w


# ---------------------------------------------------------------- pairs of every study, split as in the study itself

def both(p):
    p = np.clip(p.astype(float), CLIP, 1 - CLIP)
    return np.stack([np.log1p(-p), np.log(p)], -1)


def pairs(name, kind, part=0, of=1):
    """-> per clear pair: labels, log forecasts of the worse and the better model, outcomes, loss differences of the calibration rows, sizes"""
    take = lambda L, names, block: [q for q in clear_pairs(L, names, block) if q['z_blocks'] >= CLEAR_BLOCKS][part::of]          # noqa: E731
    tag = lambda q: dict(data=name, worse=q['worse'], better=q['better'], z_blocks=q['z_blocks'])                                    # noqa: E731
    if kind == 'yes or no':
        home, away = name.split(' in ') if ' in ' in name else (name, 'held')
        names, cal, held, yc, y, block, _ = stages.probabilities(home, 'log loss', 'as trained', away)
        L, C = (stages._losses(p, v, 'log loss', CLIP) for p, v in ((held, y), (cal, yc)))
        l = both(held)                                                                                                             # noqa: E741
        for q in take(L, names, block):
            yield tag(q), l[:, q['i']], l[:, q['j']], y.astype(np.int64), C[:, q['i']] - C[:, q['j']], {n: n for n in SIZES}
    if kind == 'questions':
        s = more.stored(name)
        l, gold, names = np.log(np.clip(more.softmax(s['logp'].astype(float)), CLIP, 1 - CLIP)), s['gold'].astype(np.int64), [str(m) for m in s['names']]
        cal, held = np.split(np.random.default_rng(3).permutation(len(gold)), [round(.25 * len(gold))])
        L = -l[np.arange(len(gold)), :, gold]
        for q in take(L[held], names, s['block'][held]):
            yield tag(q), l[held, q['i']], l[held, q['j']], gold[held], L[cal, q['i']] - L[cal, q['j']], {n: n for n in SIZES}
    if kind == 'views':
        y, campaign, _, L, C, _, _ = campaigns.load(name)
        rate = y.mean()
        for q in take(L, campaigns.KINDS, campaign):
            a, b = (both(np.where(y == 1, np.exp(-L[:, k]), -np.expm1(-L[:, k]))) for k in (q['i'], q['j']))
            yield tag(q), a, b, y.astype(np.int64), C[:, q['i']] - C[:, q['j']], {e: max(5, round(e / rate)) for e in SIZES}
    if kind == 'forecasters':
        s = more.stored(name)
        s = {k: s[k] for k in s.files}
        names = [str(m) for m in s['names']]
        for i, j, rows in forecasters.common(s)[part::of]:
            P, y, block, cal, held = forecasters.splits(s, i, j, rows, .25, 3)
            l = both(P)                                                                                                            # noqa: E741
            L = -l[np.arange(len(y)), :, y]
            for q in [q for q in clear_pairs(L[held], [names[i], names[j]], block[held]) if q['z_blocks'] >= CLEAR_BLOCKS]:
                yield tag(q), l[held, q['i']], l[held, q['j']], y[held].astype(np.int64), L[cal, q['i']] - L[cal, q['j']], {n: n for n in SIZES}


def ties(name, kind, part=0, of=1, draws=DRAWS):
    rows, levels = [], np.array(ALPHAS, float)
    for tag, la, lb, y, ref, sizes in pairs(name, kind, part, of):
        la, lb, few = np.ascontiguousarray(la), np.ascontiguousarray(lb), draws // 4 if kind == 'views' else draws
        for size, n in sizes.items():
            lo, hi = borrowed_cutoffs(np.ascontiguousarray(ref, float), n, ALPHAS, 50_000 if kind == 'views' else 200_000, seed=1)
            W = _judge(la, lb, y, n, few, LABELS, cutoffs(n), lo, hi, levels, n)
            rows += [tag | dict(test=t, size=size, n=n, alpha=a, draws=few, wrong=int(W[i, k, 0]), right=int(W[i, k, 1])) for i, t in enumerate(TESTS) for k, a in enumerate(ALPHAS)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- the leader's mistakes

def exponent(x, a):
    """Rate I per mistake: from the k-th mistake of the worse model on, it is ever ahead with at most probability exp(-k I). x: its loss minus that of the better model, a: it is mistaken.
    Between two of its mistakes the lead moves by a sum of ordinary examples and one mistake, so E exp(-t step) = q E[exp(-t x) | mistake] / (1 - (1-q) E[exp(-t x) | none]).
    -> I and the t at which E exp(-t x) = 1 (one, if the better model's forecasts are right)"""
    x, a = np.asarray(x, float), np.asarray(a, bool)
    N, f = len(x), lambda t: logsumexp(-t * x) - math.log(len(x))
    if x.mean() <= 0 or not a.any():
        return math.nan, math.nan
    hi = 1e-3
    while f(hi) < 0:
        hi *= 2
        if hi > 1e5:
            return math.inf, math.inf
    root = brentq(f, hi / 2 if f(hi / 2) < 0 else 1e-9, hi)

    def g(t):
        u = math.exp(logsumexp(-t * x[~a]) - math.log(N)) if (~a).any() else 0.
        return logsumexp(-t * x[a]) - math.log(N) - math.log1p(-u) if u < 1 else 1e9
    return -minimize_scalar(g, bounds=(0, root), method='bounded', options=dict(xatol=1e-7 * root)).fun, root


@njit(cache=True)
def _walk(x, a, b, ks, sizes, B, seed, longest):
    """One example after the other until the leader has made its k-th mistake -> worse model leads then, examples used, not reached, worse model leads at any time after its own k-th mistake;
    and the same share for fixed numbers of examples"""
    np.random.seed(seed)
    K, N, out, fixed = len(ks), len(x), np.zeros((4, len(ks))), np.zeros(len(sizes))
    hit = np.zeros(K, np.bool_)
    for _ in range(B):
        s, u, v, k, n = 0., 0, 0, 0, 0
        hit[:] = False
        while (k < K or n < sizes[-1]) and n < longest:
            i = np.random.randint(0, N)
            s += x[i]
            u += a[i]
            v += b[i]
            n += 1
            for c in range(len(sizes)):
                fixed[c] += n == sizes[c] and s < 0
            if s < 0:
                for c in range(K):
                    if u >= ks[c]:
                        hit[c] = True
            while k < K and ((s > 0 and v >= ks[k]) or (s < 0 and u >= ks[k])):
                out[0, k] += s < 0
                out[1, k] += n
                k += 1
        out[2, k:] += 1
        for c in range(K):
            out[3, c] += hit[c]
    return out / B, fixed / B


def ahead(name, kind, part=0, of=1, draws=WALKS):
    L, W, names, block = mistakes.read(name, kind)
    rows = []
    for q in [q for q in clear_pairs(L, names, block) if q['z_blocks'] >= CLEAR_BLOCKS][part::of]:
        i, j = q['i'], q['j']
        x, a, b = np.ascontiguousarray(L[:, i] - L[:, j]).astype(float), W[:, i].astype(np.int64), W[:, j].astype(np.int64)
        rate, root = exponent(x, a)
        won = -x[a == 0].sum()
        o, f = _walk(x, a, b, np.array(KS), np.array(FIXED), draws, 7, LONGEST)
        rows.append(dict(data=name, worse=q['worse'], better=q['better'], z_blocks=q['z_blocks'], mistakes_worse=a.mean(), mistakes_better=b.mean(), ratio=x[a > 0].sum() / won if won > 0 else math.inf, exponent=rate, root=root,
                         draws=draws, **{f'leads_{k}': v for k, v in zip(KS, o[0])}, **{f'examples_{k}': v for k, v in zip(KS, o[1])}, **{f'open_{k}': v for k, v in zip(KS, o[2])},
                         **{f'ever_{k}': v for k, v in zip(KS, o[3])}, **{f'fixed_{n}': v for n, v in zip(FIXED, f)}))
    return pd.DataFrame(rows)


def main(what, kind, name, part=0, of=1):
    p = store.RESULTS / what / f'{name.replace(" ", "-")}{f"-{int(part):02d}" if int(of) > 1 else ""}.csv'
    if not p.exists():
        t = dict(ties=ties, ahead=ahead)[what](name, kind, int(part), int(of))
        p.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(p.with_suffix('.part'), index=False)
        p.with_suffix('.part').rename(p)
    print(p.name, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
